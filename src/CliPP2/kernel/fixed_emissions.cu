// Fixed-dose specialization of the archived CUDA grid-stride scoring pattern.
// Host SciPy supplies the log basis; keep the CPU operation order, including
// zero-count endpoint rules, and do not contract products with additions.
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>

namespace {
template <class T> struct Buffer {
    T* ptr = nullptr;
    ~Buffer() { if (ptr) cudaFree(ptr); }

    cudaError_t allocate(std::size_t count, const T* source = nullptr) {
        const auto bytes = count * sizeof(T);
        const auto status = cudaMalloc(&ptr, bytes);
        return status == cudaSuccess && source
            ? cudaMemcpy(ptr, source, bytes, cudaMemcpyHostToDevice) : status;
    }
};

struct Emissions {
    std::size_t count, bases;
    Buffer<std::size_t> index;
    Buffer<double> cells, logs, result;
};

__global__ void assemble(std::size_t count, std::size_t bases, const std::size_t* index,
                         const double* cells, const double* logs, double* result) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += std::size_t{gridDim.x} * blockDim.x) {
        const auto j = index[i];
        const double alt = cells[i], ref = cells[count + i];
        const double a = alt == 0. ? 0. : __dmul_rn(alt, logs[j]);
        const double b = ref == 0. ? 0. : __dmul_rn(ref, logs[bases + j]);
        result[i] = __dadd_rn(__dadd_rn(cells[2 * count + i], a), b);
    }
}
}  // namespace

// Versioned symbols distinguish this private ABI from the old forest library.
extern "C" int clipp2_fixed_v1_open(void** handle, std::size_t count, std::size_t bases,
                                   const std::size_t* index, const double* cells) {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (!handle || !index || !cells || !count || !bases || bases > count ||
        count > limit / (3 * sizeof(double)) || count > limit / sizeof(std::size_t))
        return cudaErrorInvalidValue;
    *handle = nullptr;
    auto state = std::unique_ptr<Emissions>(new (std::nothrow) Emissions{});
    if (!state) return cudaErrorMemoryAllocation;
    state->count = count;
    state->bases = bases;
    auto status = state->index.allocate(count, index);
    if (status == cudaSuccess) status = state->cells.allocate(3 * count, cells);
    if (status == cudaSuccess) status = state->logs.allocate(2 * bases);
    if (status == cudaSuccess) status = state->result.allocate(count);
    if (status == cudaSuccess) *handle = state.release();
    return status;
}

extern "C" int clipp2_fixed_v1_eval(void* handle, const double* logs, double* result) {
    if (!handle || !logs || !result) return cudaErrorInvalidValue;
    auto& state = *static_cast<Emissions*>(handle);
    auto status = cudaMemcpy(state.logs.ptr, logs, 2 * state.bases * sizeof(double),
                             cudaMemcpyHostToDevice);
    if (status != cudaSuccess) return status;
    constexpr unsigned threads = 256;
    const auto blocks = std::min<std::size_t>(4096, (state.count - 1) / threads + 1);
    assemble<<<blocks, threads>>>(state.count, state.bases, state.index.ptr,
                                 state.cells.ptr, state.logs.ptr, state.result.ptr);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    return cudaMemcpy(result, state.result.ptr, state.count * sizeof(double), cudaMemcpyDeviceToHost);
}

extern "C" void clipp2_fixed_v1_close(void* handle) { delete static_cast<Emissions*>(handle); }

extern "C" const char* clipp2_fixed_v1_error(int status) {
    return cudaGetErrorString(static_cast<cudaError_t>(status));
}
