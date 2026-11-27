"""Fixed-grid expert verification on the pinned Inkling MLX release."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version
from threading import Lock
from typing import NamedTuple

import _inkling_metal_mlx as _native
import mlx.core as mx

TARGET_REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"


class MetalError(RuntimeError):
    code = "INTERNAL"
    status = 7

    def __init__(self, phase, message, operation=None, plan_id=None):
        if operation is None:
            operation = {"open": "open_context", "prepare": "prepare"}.get(phase, "expert_forward")
        super().__init__(f"{phase}/{operation}: {message}")
        self.phase, self.operation, self.plan_id = phase, operation, plan_id


class UnsupportedError(MetalError):
    code = "UNSUPPORTED"
    status = 1


class ValidationError(MetalError):
    code = "INVALID_ARGUMENT"
    status = 2


class ClosedError(MetalError):
    code = "CLOSED"
    status = 3


class VersionError(MetalError):
    code = "VERSION_MISMATCH"
    status = 4


class ResourceError(MetalError):
    code = "RESOURCE_EXHAUSTED"
    status = 5


class DeviceError(MetalError):
    code = "DEVICE_ERROR"
    status = 6


def _call(phase, fn, *args, plan_id=None):
    try:
        return fn(*args)
    except _native.Unsupported as exc:
        kind, message = UnsupportedError, str(exc)
    except (_native.Invalid, ValueError, TypeError, OverflowError) as exc:
        kind, message = ValidationError, str(exc)
    except _native.Fault as exc:
        kind, message = MetalError, str(exc)
    except MemoryError as exc:
        kind, message = ResourceError, str(exc)
    except RuntimeError as exc:
        kind, message = DeviceError, str(exc)
    raise kind(phase, message, plan_id=plan_id)


@dataclass(frozen=True)
class Schedule:
    name: str
    route_slots: int | None = None

    @classmethod
    def reference_grid(cls):
        return cls("reference_grid")

    @classmethod
    def compact_fixed(cls, route_slots):
        return cls("compact_fixed", route_slots)


class Projection(NamedTuple):
    weight: mx.array
    scales: mx.array
    factor: mx.array | None


@dataclass(frozen=True)
class LayerWeights:
    gate: Projection
    up: Projection
    down: Projection
    bias: mx.array


@dataclass(frozen=True)
class LayerSpec:
    revision: str
    layer: int
    bits: tuple[int, int, int]  # Gate, up, down.
    route_scale: float = 8.0
    activation: tuple[float, float] = (4.0, 25.0)


def from_moe(moe, index, revision):
    """Adapt the released loader's full arrays. Materialize broadcast factors explicitly."""
    from mlx_dspark import inkling_kernels as kernels

    if not kernels.moe_spec(moe) or moe.top_k != 8:
        raise UnsupportedError("prepare", "unsupported router")
    sw = moe.switch_mlp
    projections = [sw.gate_proj, sw.up_proj, sw.down_proj]
    bits = tuple(kernels.layer_spec(p)[0] for p in projections)

    def pack(p):
        factor = kernels.global_factor(p)
        if factor is not None:
            factor = mx.contiguous(factor)
        return Projection(p.weight, p.scales, factor)

    return (
        LayerSpec(
            revision, index, bits, moe.route_scale, (sw.activation.gate_cap, sw.activation.up_cap)
        ),
        LayerWeights(*map(pack, projections), moe.e_score_correction_bias),
    )


@dataclass(frozen=True)
class Capabilities:
    api_version: tuple
    abi_version: tuple
    apple_family_9: bool
    hardware_argument_buffer_tier: int
    threadgroup_memory_bytes: int
    schedules: tuple
    indirect_unavailable_reason: str


@dataclass(frozen=True)
class PlanInfo:
    plan_id: int
    schedule: Schedule
    layer: LayerSpec
    rows: int
    kernel_build: str
    geometry: tuple


class Context:
    def __init__(self, device, caps):
        self.device = device
        self._caps = caps
        self._closed = False
        self._next_id = 0
        self._lock = Lock()

    def capabilities(self):
        return self._caps

    def prepare(self, layer, weights, *, rows, schedule):
        with self._lock:
            if self._closed:
                raise ClosedError("prepare", "context closed")
            if not isinstance(layer, LayerSpec) or not isinstance(weights, LayerWeights):
                raise ValidationError("prepare", "expected LayerSpec and LayerWeights")
            if (
                layer.revision != TARGET_REVISION
                or layer.activation != (4.0, 25.0)
                or layer.route_scale != 8.0
            ):
                raise UnsupportedError("prepare", "unsupported model or activation profile")
            if type(layer.layer) is not int or not 0 <= layer.layer < 24:
                raise ValidationError("prepare", "invalid layer index")
            if type(rows) is not int or rows < 1:
                raise ValidationError("prepare", "invalid row count")
            if rows > 8:
                raise UnsupportedError("prepare", "maximum width is eight")
            if not isinstance(schedule, Schedule):
                raise ValidationError("prepare", "expected Schedule")
            if schedule.name not in self._caps.schedules:
                raise UnsupportedError("prepare", f"unavailable schedule {schedule.name}")
            compact = schedule.name == "compact_fixed"
            slots = schedule.route_slots
            if compact and (type(slots) is not int or not 1 <= slots <= 8 * rows):
                raise ValidationError("prepare", "route_slots must be within 1..8*rows")
            if not compact and slots is not None:
                raise ValidationError("prepare", "reference grid has no route_slots")
            if (
                not isinstance(layer.bits, tuple)
                or len(layer.bits) != 3
                or any(type(b) is not int or b not in (4, 8) for b in layer.bits)
            ):
                raise UnsupportedError("prepare", "unknown expert packing")
            arrays = []
            for proj, bits in zip(
                (weights.up, weights.gate, weights.down),
                (layer.bits[1], layer.bits[0], layer.bits[2]),
                strict=True,
            ):
                if not isinstance(proj, Projection):
                    raise ValidationError("prepare", "expected a packed Projection")
                if (bits == 4) != (proj.factor is not None):
                    raise ValidationError("prepare", "packing and effective factor disagree")
                factor = (
                    mx.zeros((8,), mx.float32, stream=self.device)
                    if proj.factor is None
                    else proj.factor
                )
                arrays.extend([proj.weight, proj.scales, factor])
            native = _call(
                "prepare",
                _native.NativePlan,
                self.device,
                rows,
                2 if compact else 1,
                slots or 0,
                arrays,
                weights.bias,
                [layer.bits[1], layer.bits[0], layer.bits[2]],
            )
            self._next_id += 1
            info = PlanInfo(
                self._next_id, schedule, layer, rows, _native.kernel_build, tuple(native.geometry())
            )
            return Plan(self, native, info)

    def close(self):
        with self._lock:
            self._closed = True


class Plan:
    def __init__(self, ctx, native, info):
        self._ctx, self._native, self._info = ctx, native, info

    @property
    def info(self):
        return self._info

    def _graph(self, x, logits, stream, debug):
        with self._ctx._lock:
            native = self._native
            if native is None or self._ctx._closed:
                raise ClosedError("forward", "closed plan or context", plan_id=self.info.plan_id)
        if not isinstance(stream, mx.Stream) or stream.device != self._ctx.device:
            raise ValidationError("forward", "incompatible stream", plan_id=self.info.plan_id)
        with mx.stream(stream):
            return _call(
                "forward", native.graph, x, logits, stream, debug, plan_id=self.info.plan_id
            )

    def forward(self, x, router_logits, *, stream):
        return self._graph(x, router_logits, stream, False)[0]

    def complete(self, output, *, stream):
        """Typed completion boundary. Works after close for an already-built output."""
        if not isinstance(stream, mx.Stream) or stream.device != self._ctx.device:
            raise ValidationError("complete", "incompatible stream", plan_id=self.info.plan_id)
        _call("complete", mx.eval, output, plan_id=self.info.plan_id)
        _call("complete", mx.synchronize, stream, plan_id=self.info.plan_id)
        return output

    def close(self):
        with self._ctx._lock:
            self._native = None


def open_context(device, *, api_major=1, min_minor=0):
    if type(api_major) is not int or type(min_minor) is not int or min_minor < 0:
        raise ValidationError("open", "invalid version requirement")
    abi = _native.abi_version()
    if api_major != 1 or min_minor != 0 or abi >> 16 != 1:
        raise VersionError(
            "open",
            f"requested API {api_major}.{min_minor}, provided API 1.0, "
            f"ABI {abi >> 16}.{abi & 65535}",
        )
    if any(
        version(p) != v
        for p, v in (
            ("mlx", "0.32.5"),
            ("mlx-metal", "0.32.5"),
            ("mlx-dspark", "0.21.3"),
            ("mlx-vlm", "0.8.1"),
        )
    ):
        raise VersionError("open", "unsupported MLX or model runtime")
    family, tier, memory = _call("open", _native.capabilities, device)
    if not family:
        raise UnsupportedError("open", "Apple family 9 is required")
    return Context(
        device,
        Capabilities(
            (1, 0),
            (abi >> 16, abi & 65535),
            family,
            tier + 1,
            memory,
            ("reference_grid", "compact_fixed"),
            "no indirect encoder in adapter",
        ),
    )
