// emu_host_runtime.h: the shim's HOST mode (cuda_shim.cu built with -DK3Q_SHIM_HOST): the CUDA runtime calls it uses,
// over host memory, and K3Q_LAUNCH as the emulator's launch, so every entry point's plumbing (sizes, copies, arguments)
// runs on the CPU against the same checkers. Not used on a GPU.
#include "emu_preamble.h"
#include <cstring>

typedef int cudaError_t;
static const cudaError_t cudaSuccess = 0;
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
static inline cudaError_t cudaMalloc(void **p, size_t n) {
    *p = std::malloc(n);
    if (*p) std::memset(*p, 0xA5, n); /* poisoned, as device memory is uninitialized */
    return *p ? cudaSuccess : 1;
}
static inline cudaError_t cudaFree(void *p) {
    std::free(p);
    return cudaSuccess;
}
static inline cudaError_t cudaMemcpy(void *d, const void *s, size_t n, cudaMemcpyKind) {
    std::memcpy(d, s, n);
    return cudaSuccess;
}
static inline cudaError_t cudaGetLastError() { return cudaSuccess; }
static inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
static inline const char *cudaGetErrorString(cudaError_t) { return "host"; }
// The launch's OWN block size, as the GPU's launch uses it: a kernel written for 256 threads a block (K1C, K1D)
// runs at 256 whatever K3Q_EMU_THREADS says, and the shim's block argument is part of the plumbing checked here.
#define K3Q_LAUNCH(kernel, grid, block, ...) emu_launch_n((grid), (block), [&] { kernel(__VA_ARGS__); })
