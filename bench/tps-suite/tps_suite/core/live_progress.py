"""Zero-GPU live progress emitter and Tufte HTML writer for experiment runs."""

from __future__ import annotations

import html
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from tps_suite.core import results

LIVE_DIR = results.REPO_ROOT / "experiments" / ".live"
MAX_RECENT_ROWS = 20
EMA_ALPHA = 0.35
VALID_STATUSES = ("running", "complete", "failed")


def format_duration(seconds: float | None) -> str:
    """Format a duration in seconds compactly for stdout and HTML readouts."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "estimating…"
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes > 0:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def _fmt_opt_float(value: float | None, digits: int = 1, suffix: str = "") -> str:
    if value is None or not math.isfinite(value):
        return "—"
    return f"{value:.{digits}f}{suffix}"


def render_live_progress_html(state: Mapping[str, Any]) -> str:
    """Render a zero-JS, zero-animation Edward Tufte HTML progress snapshot."""
    status = str(state.get("status") or "running")
    if status not in VALID_STATUSES:
        status = "running"
    experiment = str(state.get("experiment") or "")
    stage = str(state.get("stage") or "")
    title = str(state.get("title") or f"Exp {experiment} · {stage}")
    phase = str(state.get("phase") or status)
    completed = max(0, int(state.get("completed") or 0))
    total = max(0, int(state.get("total") or 0))
    pct = 100.0 if (total > 0 and completed >= total) else (100.0 * completed / total if total > 0 else 0.0)
    pct = max(0.0, min(100.0, pct))
    elapsed_s = state.get("elapsed_s")
    eta_s = state.get("eta_s")
    eta_attr = "" if eta_s is None or not math.isfinite(float(eta_s)) else str(int(round(max(0.0, float(eta_s)))))
    updated_utc = str(state.get("updated_utc") or "")
    retry_count = state.get("retry_count")
    retries_txt = "—" if retry_count is None else str(int(retry_count))
    drift_a = _fmt_opt_float(state.get("max_drift_a"), 2, "%")
    drift_b = _fmt_opt_float(state.get("max_drift_b"), 2, "%")
    drift_txt = f"{drift_a} / {drift_b}" if (drift_a != "—" or drift_b != "—") else "—"
    mhz = _fmt_opt_float(state.get("gpu_freq_mhz"), 0, " MHz")
    watts = _fmt_opt_float(state.get("gpu_watts"), 1, " W")
    thermal = str(state.get("thermal") or "")
    gpu_parts = [p for p in (mhz if mhz != "—" else "", watts if watts != "—" else "", thermal) if p]
    gpu_txt = " · ".join(gpu_parts) if gpu_parts else "—"
    detail = str(state.get("detail") or "")
    run_name = str(state.get("run_name") or "")
    rows = list(state.get("rows") or [])

    row_html = []
    for item in reversed(rows[-MAX_RECENT_ROWS:]):
        label = html.escape(str(item.get("label") or ""))
        a_tps = _fmt_opt_float(item.get("a_tps"), 1)
        b_tps = _fmt_opt_float(item.get("b_tps"), 1)
        ratio = _fmt_opt_float(item.get("ratio"), 3, "×")
        drift = html.escape(str(item.get("drift") or "—"))
        row_mhz = _fmt_opt_float(item.get("mhz"), 0)
        row_html.append(
            f"<tr><td>{label}</td><td>{a_tps}</td><td>{b_tps}</td>"
            f'<td class="accent">{ratio}</td><td class="muted">{drift}</td>'
            f'<td class="muted">{row_mhz}</td></tr>'
        )
    table_block = ""
    if row_html:
        table_block = (
            '<div class="scroll"><table><thead><tr>'
            "<th>Step</th><th>A tok/s</th><th>B tok/s</th><th>Ratio</th><th>Drift</th><th>MHz</th>"
            "</tr></thead><tbody>"
            + "".join(row_html)
            + "</tbody></table></div>"
        )
    foot_parts = [p for p in (detail, f"Updated {updated_utc}" if updated_utc else "", run_name) if p]
    foot_html = f'<p class="foot">{html.escape(" · ".join(foot_parts))}</p>' if foot_parts else ""

    return (
        "<!doctype html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '<meta charset="utf-8">\n'
        f"<title>{html.escape(title)}</title>\n"
        '<meta name="t3-live-progress" content="1"'
        f' data-status="{html.escape(status)}"'
        f' data-experiment="{html.escape(experiment)}"'
        f' data-stage="{html.escape(stage)}"'
        f' data-completed="{completed}"'
        f' data-total="{total}"'
        f' data-eta-s="{html.escape(eta_attr)}"'
        f' data-updated-utc="{html.escape(updated_utc)}">\n'
        "<style>\n"
        "  * { box-sizing: border-box; }\n"
        "  html, body { margin: 0; padding: 0; font-family: var(--font-sans, -apple-system, BlinkMacSystemFont, sans-serif); color: var(--foreground); font-size: 13px; line-height: 1.45; font-variant-numeric: tabular-nums; }\n"
        "  .wrap { padding: 4px 0 6px; }\n"
        "  h1 { font-size: 16px; font-weight: 600; margin: 0 0 2px; letter-spacing: -0.01em; }\n"
        "  .sub { font-size: 11px; color: var(--muted-foreground); margin: 0 0 10px; }\n"
        "  .bar-track { width: 100%; height: 4px; border-top: 1px solid var(--border); border-bottom: 1px solid var(--border); margin: 0 0 12px; }\n"
        "  .bar-fill { height: 100%; background: var(--accent); }\n"
        "  .metrics { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px 16px; margin: 0 0 12px; padding-bottom: 10px; border-bottom: 1px solid var(--border); }\n"
        "  .metric-label { font-size: 11px; color: var(--muted-foreground); }\n"
        "  .metric-val { font-size: 13px; font-weight: 600; }\n"
        "  table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }\n"
        "  th { font-size: 11px; font-weight: 500; color: var(--muted-foreground); text-align: right; padding: 4px 6px; border-bottom: 1px solid var(--border); }\n"
        "  th:first-child, td:first-child { text-align: left; padding-left: 0; }\n"
        "  td { text-align: right; padding: 5px 6px; border-bottom: 1px solid var(--border); }\n"
        "  td:last-child, th:last-child { padding-right: 0; }\n"
        "  .accent { color: var(--accent); font-weight: 600; }\n"
        "  .muted { color: var(--muted-foreground); }\n"
        "  .foot { font-size: 11px; color: var(--muted-foreground); margin: 8px 0 0; padding-top: 6px; border-top: 1px solid var(--border); overflow-wrap: anywhere; }\n"
        "  .scroll { overflow-x: auto; }\n"
        "</style>\n"
        "</head>\n"
        "<body>\n"
        '<div class="wrap">\n'
        f"<h1>{html.escape(title)}</h1>\n"
        f'<p class="sub">{html.escape(status.upper())} · {html.escape(phase)} · {completed}/{total} ({pct:.0f}%)</p>\n'
        f'<div class="bar-track" aria-hidden="true"><div class="bar-fill" style="width:{pct:.1f}%"></div></div>\n'
        '<div class="metrics">'
        f'<div><div class="metric-label">Progress</div><div class="metric-val">{completed} / {total}</div></div>'
        f'<div><div class="metric-label">Elapsed</div><div class="metric-val">{html.escape(format_duration(elapsed_s))}</div></div>'
        f'<div><div class="metric-label">ETA</div><div class="metric-val accent">{html.escape(format_duration(eta_s))}</div></div>'
        f'<div><div class="metric-label">Retries</div><div class="metric-val">{html.escape(retries_txt)}</div></div>'
        f'<div><div class="metric-label">Max Drift (A / B)</div><div class="metric-val">{html.escape(drift_txt)}</div></div>'
        f'<div><div class="metric-label">GPU</div><div class="metric-val">{html.escape(gpu_txt)}</div></div>'
        "</div>\n"
        f"{table_block}"
        f"{foot_html}"
        "</div>\n"
        "</body>\n"
        "</html>\n"
    )


class LiveProgress:
    """Atomic JSON + Tufte HTML + stdout ETA reporter safe between timed blocks."""

    def __init__(
        self,
        *,
        experiment: int | str,
        stage: str,
        run_dir: Path,
        total_steps: int,
        title: str | None = None,
        live_dir: Path = LIVE_DIR,
        emit_stdout: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if total_steps < 0:
            raise ValueError(f"total_steps must be non-negative, got {total_steps}")
        self.experiment = experiment
        self.stage = stage
        self.run_dir = Path(run_dir)
        self.total_steps = int(total_steps)
        self.title = title or f"Exp {experiment} · {stage}"
        self.live_dir = Path(live_dir)
        self.emit_stdout = emit_stdout
        self._clock = clock
        self._started_mono = self._clock()
        self._last_mono = self._started_mono
        self._completed = 0
        self._overall_ema: float | None = None
        self._class_ema: dict[str, float] = {}
        self._rows: list[dict[str, Any]] = []
        self._retry_count: int | None = None
        self._max_drift_a: float | None = None
        self._max_drift_b: float | None = None
        self._gpu_freq_mhz: float | None = None
        self._gpu_watts: float | None = None
        self._thermal: str | None = None

    def _update_ema(self, duration_s: float, class_key: str | None) -> None:
        if not math.isfinite(duration_s) or duration_s < 0:
            return
        if self._overall_ema is None:
            self._overall_ema = duration_s
        else:
            self._overall_ema = EMA_ALPHA * duration_s + (1.0 - EMA_ALPHA) * self._overall_ema
        if class_key:
            prev = self._class_ema.get(class_key)
            if prev is None:
                self._class_ema[class_key] = duration_s
            else:
                self._class_ema[class_key] = EMA_ALPHA * duration_s + (1.0 - EMA_ALPHA) * prev

    def estimate_eta_s(self, remaining_classes: Sequence[str] | None = None) -> float | None:
        """Estimate remaining seconds using class-bucketed EMA with overall EMA fallback."""
        if self.total_steps > 0 and self._completed >= self.total_steps:
            return 0.0
        if self._completed <= 0 or self._overall_ema is None:
            return None
        if remaining_classes is not None:
            return float(sum(self._class_ema.get(c, self._overall_ema) for c in remaining_classes))
        remaining = max(0, self.total_steps - self._completed)
        return float(remaining * self._overall_ema)

    def _write(self, state: dict[str, Any]) -> dict[str, Any]:
        page = render_live_progress_html(state)
        results.write_json_atomic(self.run_dir / "progress.json", state)
        results.write_text_atomic(self.run_dir / "progress.html", page)
        results.write_json_atomic(self.live_dir / "current.json", state)
        results.write_text_atomic(self.live_dir / "current.html", page)
        return state

    def _emit_line(
        self,
        *,
        status: str,
        completed: int,
        elapsed_s: float,
        eta_s: float | None,
        step_label: str,
        extra: str = "",
    ) -> None:
        if not self.emit_stdout:
            return
        pct = 100.0 if (self.total_steps > 0 and completed >= self.total_steps) else (
            100.0 * completed / self.total_steps if self.total_steps > 0 else 0.0
        )
        parts = [
            f"exp{self.experiment} {self.stage} {completed}/{self.total_steps}",
            f"{pct:.0f}%",
            f"elapsed {format_duration(elapsed_s)}",
            f"ETA {format_duration(eta_s)}",
        ]
        if status != "running":
            parts.append(status.upper())
        if step_label:
            parts.append(step_label)
        if extra:
            parts.append(extra)
        print("[" + " | ".join(parts) + "]", flush=True)

    def _build_state(
        self,
        *,
        status: str,
        phase: str,
        elapsed_s: float,
        eta_s: float | None,
        detail: str,
    ) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "status": status,
            "experiment": self.experiment,
            "stage": self.stage,
            "title": self.title,
            "phase": phase,
            "run_name": self.run_dir.name,
            "completed": self._completed,
            "total": self.total_steps,
            "elapsed_s": float(elapsed_s),
            "eta_s": None if eta_s is None else float(eta_s),
            "retry_count": self._retry_count,
            "max_drift_a": self._max_drift_a,
            "max_drift_b": self._max_drift_b,
            "gpu_freq_mhz": self._gpu_freq_mhz,
            "gpu_watts": self._gpu_watts,
            "thermal": self._thermal,
            "detail": detail,
            "rows": list(self._rows[-MAX_RECENT_ROWS:]),
            "updated_utc": results.utc_now_iso(),
        }

    def start(self, *, phase: str = "running", detail: str = "") -> dict[str, Any]:
        now = self._clock()
        self._started_mono = now
        self._last_mono = now
        self._completed = 0
        state = self._build_state(
            status="running",
            phase=phase,
            elapsed_s=0.0,
            eta_s=None,
            detail=detail,
        )
        self._write(state)
        self._emit_line(status="running", completed=0, elapsed_s=0.0, eta_s=None, step_label=phase)
        return state

    def update(
        self,
        *,
        completed: int,
        phase: str = "running",
        step_label: str = "",
        class_key: str | None = None,
        step_duration_s: float | None = None,
        remaining_classes: Sequence[str] | None = None,
        retry_count: int | None = None,
        max_drift_a: float | None = None,
        max_drift_b: float | None = None,
        gpu_freq_mhz: float | None = None,
        gpu_watts: float | None = None,
        thermal: str | None = None,
        row: Mapping[str, Any] | None = None,
        detail: str = "",
    ) -> dict[str, Any]:
        now = self._clock()
        delta_steps = completed - self._completed
        elapsed_since_last = max(0.0, now - self._last_mono)
        self._last_mono = now
        if step_duration_s is not None:
            self._update_ema(step_duration_s, class_key)
        elif delta_steps > 0:
            self._update_ema(elapsed_since_last / delta_steps, class_key)
        self._completed = max(0, int(completed))
        if retry_count is not None:
            self._retry_count = int(retry_count)
        if max_drift_a is not None:
            self._max_drift_a = max(max_drift_a, self._max_drift_a or 0.0)
        if max_drift_b is not None:
            self._max_drift_b = max(max_drift_b, self._max_drift_b or 0.0)
        if gpu_freq_mhz is not None:
            self._gpu_freq_mhz = float(gpu_freq_mhz)
        if gpu_watts is not None:
            self._gpu_watts = float(gpu_watts)
        if thermal is not None:
            self._thermal = str(thermal)
        if row is not None:
            self._rows.append(dict(row))
            if len(self._rows) > MAX_RECENT_ROWS:
                self._rows = self._rows[-MAX_RECENT_ROWS:]
        elapsed_s = max(0.0, now - self._started_mono)
        eta_s = self.estimate_eta_s(remaining_classes)
        state = self._build_state(
            status="running",
            phase=phase,
            elapsed_s=elapsed_s,
            eta_s=eta_s,
            detail=detail,
        )
        self._write(state)
        extras = []
        if row is not None and row.get("a_tps") is not None and row.get("b_tps") is not None:
            extras.append(f"A {float(row['a_tps']):.1f} / B {float(row['b_tps']):.1f} tok/s")
        if self._gpu_freq_mhz is not None:
            extras.append(f"{self._gpu_freq_mhz:.0f} MHz")
        self._emit_line(
            status="running",
            completed=self._completed,
            elapsed_s=elapsed_s,
            eta_s=eta_s,
            step_label=step_label or phase,
            extra=" | ".join(extras),
        )
        return state

    def finish(self, *, status: str = "complete", detail: str = "") -> dict[str, Any]:
        if status not in ("complete", "failed"):
            raise ValueError(f"finish status must be 'complete' or 'failed', got {status!r}")
        now = self._clock()
        elapsed_s = max(0.0, now - self._started_mono)
        eta_s = 0.0 if status == "complete" else self.estimate_eta_s()
        state = self._build_state(
            status=status,
            phase=status,
            elapsed_s=elapsed_s,
            eta_s=eta_s,
            detail=detail,
        )
        self._write(state)
        self._emit_line(
            status=status,
            completed=self._completed,
            elapsed_s=elapsed_s,
            eta_s=eta_s,
            step_label=detail or status,
        )
        return state
