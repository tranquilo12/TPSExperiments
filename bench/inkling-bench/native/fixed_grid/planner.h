#pragma once
#include <cstdint>
#include <cstddef>
struct Caps {
    uint32_t size, family9, simd, thread_limit;
};
struct Layer {
    uint32_t size, experts, top_k, k, n, bits, group;
};
struct Request {
    uint32_t size, schedule, rows, slots;
};
struct Dispatch {
    uint32_t size, schedule, groups[3], local[3];
};
struct Error {
    uint32_t size, field;
};
static_assert(sizeof(Caps) == 16 && alignof(Caps) == 4 && offsetof(Caps, thread_limit) == 12);
static_assert(sizeof(Layer) == 28 && alignof(Layer) == 4 && offsetof(Layer, group) == 24);
static_assert(sizeof(Request) == 16 && alignof(Request) == 4 && offsetof(Request, slots) == 12);
static_assert(sizeof(Error) == 8 && alignof(Error) == 4 && offsetof(Error, field) == 4);
static_assert(alignof(Dispatch) == 4 && offsetof(Dispatch, groups) == 8);
static_assert(sizeof(Dispatch) == 32 && offsetof(Dispatch, local) == 20);
extern "C" uint32_t imc_abi_version();
extern "C" uint32_t imc_make_plan_v1(const Caps *, const Layer *, const Request *, Dispatch *,
                                     Error *);
