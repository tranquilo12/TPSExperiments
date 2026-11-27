// MLX owns the queue, dependency graph and command buffers. This adapter only
// encodes fixed grids on the stream assigned to each lazy primitive.
#include "planner.h"
#include "shaders.h"
#include <mlx/array.h>
#include <mlx/backend/metal/device.h>
#include <mlx/ops.h>
#include <mlx/primitives.h>
#include <mlx/transforms.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <array>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nb = nanobind;
namespace mx = mlx::core;
using mx::array;
using Arrays = std::vector<array>;
using Shapes = std::vector<mx::Shape>;
constexpr uint32_t ABI_V1 = 1u << 16;
struct Invalid : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};
struct Unsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct Fault : std::runtime_error {
    using std::runtime_error::runtime_error;
};

void require(bool condition, const char *message) {
    if (!condition)
        throw Invalid(message);
}
void metadata(const array &a, const mx::Shape &shape, mx::Dtype dtype) {
    require(a.shape() == shape && a.dtype() == dtype, "tensor shape or dtype contradicts plan");
    if (a.has_primitive())
        require(a.primitive().device().type == mx::Device::gpu, "tensor belongs to CPU graph");
    if (a.is_available())
        require(a.flags().row_contiguous, "tensor must be row contiguous");
}
void bounds(const array &a, size_t bytes) {
    require(a.flags().row_contiguous && a.offset() >= 0 && size_t(a.offset()) % a.itemsize() == 0,
            "invalid tensor stride or byte offset");
    size_t length = a.buffer_size(), offset = size_t(a.offset());
    require(offset <= length && bytes <= length - offset, "binding exceeds allocation");
}

struct Pipeline {
    MTL::ComputePipelineState *state;
    std::string name;
};
Pipeline pipeline(mx::Device dev, std::string name) {
    auto &metal = mx::metal::device(dev);
    auto lib = metal.get_library(shader_key, mx::fast::CompileOptions{},
                                 [] { return std::string(shader_source); });
    auto state = metal.get_kernel(name, lib);
    return {state, std::move(name)};
}
void check_grid(const Pipeline &p, const Dispatch &d, mx::Device device) {
    auto *metal = mx::metal::device(device).mtl_device();
    const auto limits = metal->maxThreadsPerThreadgroup();
    const uint64_t local = uint64_t(d.local[0]) * d.local[1] * d.local[2];
    if (local > p.state->maxTotalThreadsPerThreadgroup() || d.local[0] > limits.width ||
        d.local[1] > limits.height || d.local[2] > limits.depth ||
        p.state->staticThreadgroupMemoryLength() > metal->maxThreadgroupMemoryLength())
        throw Unsupported("pipeline exceeds Metal threadgroup limits");
}
class FixedOp final : public mx::Primitive {
    Pipeline pipeline_;
    Dispatch grid_;
    int routes_;
    std::vector<size_t> read_bytes_;

  public:
    FixedOp(mx::Stream stream, Pipeline pipe, Dispatch grid, int routes, std::vector<size_t> bytes)
        : Primitive(stream), pipeline_(std::move(pipe)), grid_(grid), routes_(routes),
          read_bytes_(std::move(bytes)) {}
    const char *name() const override { return pipeline_.name.c_str(); }
    void eval_cpu(const Arrays &, Arrays &) override { throw Unsupported("GPU stream required"); }
    void eval_gpu(const Arrays &in, Arrays &out) override {
        auto &enc = mx::metal::get_command_encoder(stream());
        for (size_t i = 0; i < in.size(); ++i)
            bounds(in[i], read_bytes_.empty() ? in[i].nbytes() : read_bytes_.at(i));
        for (auto &a : out)
            a.set_data(mx::allocator::malloc(a.nbytes()));
        enc.set_compute_pipeline_state(pipeline_.state);
        int index = 0;
        for (auto &a : in)
            enc.set_input_array(a, index++);
        for (auto &a : out)
            enc.set_output_array(a, index++);
        if (routes_ != 0)
            enc.set_bytes(routes_, index);
        enc.dispatch_threadgroups(MTL::Size(grid_.groups[0], grid_.groups[1], grid_.groups[2]),
                                  MTL::Size(grid_.local[0], grid_.local[1], grid_.local[2]));
    }
};

// Small binding views count only eight elements in MLX's command-buffer budget.
// Prove identity, offset and full extent before retaining the view.
array binding(const array &owner, mx::Stream stream) {
    auto view = mx::as_strided(owner, {8}, {1}, 0, stream);
    mx::eval({owner, view});
    bounds(owner, owner.nbytes());
    require(view.buffer().ptr() == owner.buffer().ptr() && view.offset() == owner.offset(),
            "weight binding is not a view of the full owner");
    bounds(view, owner.nbytes());
    return view;
}
struct Projection {
    array w, s, g;
    size_t w_bytes, s_bytes;
    Pipeline pipe;
    Dispatch grid;
    int k, n;
};
class NativePlan {
    mx::Device device_;
    int rows_, routes_, schedule_;
    array bias_, identity_;
    Pipeline router_;
    Dispatch router_grid_;
    std::vector<Projection> projections_;
    nb::object activate_, combine_;

  public:
    NativePlan(mx::Device device, int rows, int schedule, int slots, const Arrays &weights,
               const array &bias, const std::vector<int> &bits)
        : device_(device), rows_(rows), routes_(0), schedule_(schedule), bias_(bias), identity_(0),
          router_{nullptr, ""}, router_grid_{} {
        if (device.type != mx::Device::gpu || device.index != 0)
            throw Unsupported("Apple GPU 0 required");
        if (rows < 1 || rows > 8)
            throw Unsupported("verification width outside 1..8");
        if (schedule != 1 && schedule != 2)
            throw Unsupported("unavailable schedule");
        require(schedule == 1 ? slots == 0 : slots > 0 && slots <= 8 * rows, "invalid route_slots");
        require(weights.size() == 9 && bits.size() == 3, "expected three packed projections");
        metadata(bias, {128}, mx::float32);
        routes_ = rows * 8;
        auto stream = mx::default_stream(device_);
        identity_ = mx::arange(routes_, mx::int32, stream);
        auto &device_api = mx::metal::device(device_);
        auto metal = device_api.mtl_device();
        const bool family = metal->supportsFamily(MTL::GPUFamilyApple9);
        if (!family)
            throw Unsupported("Apple family 9 required");
        router_ = pipeline(device, "imc_route_" + std::to_string(rows) + "_" +
                                       std::to_string(schedule == 2));
        router_grid_ = {
            sizeof(Dispatch), uint32_t(schedule), {1, 1, 1}, {uint32_t(rows * 128), 1, 1}};
        check_grid(router_, router_grid_, device);
        for (int j = 0; j < 3; ++j) {
            int k = j == 2 ? 1152 : 2304, n = j == 2 ? 2304 : 1152, b = bits[j];
            if (b != 4 && b != 8)
                throw Unsupported("unsupported packing");
            int group = b == 4 ? 16 : 32;
            const auto &w = weights[3 * j];
            const auto &s = weights[3 * j + 1];
            const auto &g = weights[3 * j + 2];
            metadata(w, {128, n, k * b / 32}, mx::uint32);
            metadata(s, {128, n, k / group}, mx::uint8);
            metadata(g, {b == 4 ? 128 : 8}, mx::float32);
            auto pipe = pipeline(device, "imc_proj_" + std::to_string(b) + "_" + std::to_string(n) +
                                             "_" + std::to_string(schedule == 2));
            Caps caps{sizeof(Caps), uint32_t(family), uint32_t(pipe.state->threadExecutionWidth()),
                      uint32_t(pipe.state->maxTotalThreadsPerThreadgroup())};
            Layer layer{sizeof(Layer),  128, 8, uint32_t(k), uint32_t(n), uint32_t(b),
                        uint32_t(group)};
            Request req{sizeof(Request), uint32_t(schedule), uint32_t(rows), uint32_t(slots)};
            Dispatch grid{sizeof(Dispatch)};
            Error err{sizeof(Error), 0};
            auto code = imc_make_plan_v1(&caps, &layer, &req, &grid, &err);
            if (code == 1)
                throw Unsupported("native planner rejected field " + std::to_string(err.field));
            if (code != 0 && code != 2)
                throw Fault("native planner failed");
            if (code != 0)
                throw Invalid("invalid native plan field " + std::to_string(err.field));
            check_grid(pipe, grid, device);
            projections_.push_back({binding(w, stream), binding(s, stream), g, w.nbytes(),
                                    s.nbytes(), pipe, grid, k, n});
        }
        activate_ =
            nb::module_::import_("mlx_vlm.models.inkling2.language").attr("_softcapped_swiglu");
        combine_ = nb::module_::import_("mlx_dspark.inkling_kernels").attr("combine_routes");
    }
    nb::list geometry() const {
        nb::list result;
        auto add = [&](const Pipeline &p, const Dispatch &d) {
            result.append(nb::make_tuple(p.name,
                                         nb::make_tuple(d.groups[0], d.groups[1], d.groups[2]),
                                         nb::make_tuple(d.local[0], d.local[1], d.local[2])));
        };
        add(router_, router_grid_);
        for (auto &p : projections_)
            add(p.pipe, p.grid);
        result.append(nb::make_tuple("combine_routes", nb::make_tuple(rows_ * 2304 / 256, 1, 1),
                                     nb::make_tuple(256, 1, 1)));
        return result;
    }
    Arrays graph(const array &x, const array &logits, mx::Stream stream, bool debug) const {
        require(stream.device == device_ && mx::default_stream(device_) == stream,
                "incorrect MLX stream scope");
        metadata(x, {rows_, 2304}, mx::bfloat16);
        metadata(logits, {rows_, 128}, mx::float32);
        Shapes shapes(4, mx::Shape{routes_});
        std::vector<mx::Dtype> types{mx::int32, mx::int32, mx::int32, mx::float32};
        if (schedule_ == 2) {
            shapes.push_back({routes_, 3});
            shapes.push_back({1});
            types.push_back(mx::uint32);
            types.push_back(mx::uint32);
        }
        auto router =
            std::make_shared<FixedOp>(stream, router_, router_grid_, 0, std::vector<size_t>{});
        auto routes = array::make_arrays(shapes, types, router, {logits, bias_});
        auto project = [&](int j, const array &input, const array &src, const array &dst) {
            auto &p = projections_[j];
            Arrays args{input, p.w, p.s, p.g, routes[0], src, dst};
            if (schedule_ == 2) {
                args.push_back(routes[4]);
                args.push_back(routes[5]);
            }
            std::vector<size_t> sizes;
            for (auto &a : args)
                sizes.push_back(a.nbytes());
            sizes[1] = p.w_bytes;
            sizes[2] = p.s_bytes;
            return array(
                {routes_, p.n}, mx::bfloat16,
                std::make_shared<FixedOp>(stream, p.pipe, p.grid, routes_, std::move(sizes)),
                std::move(args));
        };
        auto up = project(0, x, routes[1], identity_);
        auto gate = project(1, x, routes[1], identity_);
        auto hidden = nb::cast<array>(activate_(up, gate, 4.0, 25.0));
        auto down = project(2, hidden, identity_, routes[2]);
        auto out = nb::cast<array>(combine_(down, routes[3], 8));
        if (!debug)
            return {out};
        routes.insert(routes.end(), {up, gate, down, out});
        return routes;
    }
};
NB_MODULE(_inkling_metal_mlx, m) {
    nb::exception<Unsupported>(m, "Unsupported");
    nb::exception<Invalid>(m, "Invalid");
    nb::exception<Fault>(m, "Fault");
    m.attr("kernel_build") = shader_key;
    m.def("abi_version", &imc_abi_version);
    m.def("capabilities", [](mx::Device d) {
        if (d.type != mx::Device::gpu || d.index != 0)
            throw Unsupported("Apple GPU 0 required");
        auto *hw = mx::metal::device(d).mtl_device();
        return nb::make_tuple(hw->supportsFamily(MTL::GPUFamilyApple9),
                              uint32_t(hw->argumentBuffersSupport()),
                              hw->maxThreadgroupMemoryLength());
    });
    nb::class_<NativePlan>(m, "NativePlan")
        .def(nb::init<mx::Device, int, int, int, const Arrays &, const array &,
                      const std::vector<int> &>())
        .def("geometry", &NativePlan::geometry)
        .def("graph", &NativePlan::graph);
}
