// emu_preamble.h: the CPU emulation of CUDA that emu_kernels.cpp and the shim's host mode (emu_host_runtime.h) share:
// each GPU thread a std::thread, __syncthreads() a std::barrier, __shared__ a static, the kernels of k3q_kernels.cu, and
// emu_launch. (Moved out of emu_kernels.cpp, unchanged.)
#ifndef K3Q_EMU_PREAMBLE_H
#define K3Q_EMU_PREAMBLE_H
// emu_kernels.cpp: the CUDA kernels of k3q_kernels.cu run on the CPU, for the check before any GPU.
// Each GPU thread is a std::thread, __syncthreads() a std::barrier, __shared__ a static (one block runs at a time),
// atomics the compiler's. Linked with check_exact.c built with -DK3Q_EMULATE, whose three calls then go through the
// kernels instead of the header's sequential reference. Build:
//   g++ -std=c++20 -O2 -c emu_kernels.cpp && gcc -O2 -std=c11 -DK3Q_EMULATE -c check_exact.c && g++ -pthread -o emu ...
// The block size is K3Q_EMU_THREADS (environment), default 256: the GPU's.

#include <barrier>
#include <cmath>
#include <cstring>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <thread>
#include <vector>

struct k3q_emu_dim {
    unsigned x;
};
static thread_local k3q_emu_dim threadIdx, blockIdx;
static k3q_emu_dim blockDim, gridDim;
static std::barrier<> *k3q_emu_bar;

#define __global__
#define __device__
#define __shared__ static
#define __syncthreads() k3q_emu_bar->arrive_and_wait()
static unsigned long long atomicAdd(unsigned long long *p, unsigned long long v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
static int atomicOr(int *p, int v) { return __atomic_fetch_or(p, v, __ATOMIC_SEQ_CST); }
static unsigned atomicMax(unsigned *p, unsigned v) {
    unsigned o = __atomic_load_n(p, __ATOMIC_SEQ_CST);
    while (o < v && !__atomic_compare_exchange_n(p, &o, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
    }
    return o;
}
static unsigned long long atomicMax(unsigned long long *p, unsigned long long v) {
    unsigned long long old = __atomic_load_n(p, __ATOMIC_SEQ_CST);
    while (old < v && !__atomic_compare_exchange_n(p, &old, v, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
    }
    return old;
}
static long long __double_as_longlong(double x) {
    long long r;
    memcpy(&r, &x, sizeof r);
    return r;
}

#include "k3q_kernels.cu"

static unsigned emu_threads() {
    const char *s = std::getenv("K3Q_EMU_THREADS");
    unsigned n = s ? (unsigned)std::atoi(s) : 256u;
    return (n >= 1 && n <= K3Q_THREADS && (n & (n - 1)) == 0) ? n : 256u;
}

// One launch of `grid` blocks at an EXPLICIT block size: a kernel that tiles its work to a fixed block (K1C's four
// accumulators a thread at 256) is checked at the size the backend launches, whatever K3Q_EMU_THREADS says.
template <class F> static void emu_launch_n(unsigned grid, unsigned block, F body) {
    blockDim.x = block;
    gridDim.x = grid;
    static std::barrier<> *bars[K3Q_K6P_THREADS + 1];   // one per block size (up to K6P's), made once, never freed
    if (!bars[block]) bars[block] = new std::barrier<>((std::ptrdiff_t)block);
    std::barrier<> &bar = *bars[block];
    k3q_emu_bar = &bar;
    std::vector<std::thread> ts;
    for (unsigned t = 0; t < block; t++)
        ts.emplace_back([&, t] {
            threadIdx.x = t;
            for (unsigned b = 0; b < grid; b++) {
                blockIdx.x = b;
                body();
                bar.arrive_and_wait();
            }
        });
    for (auto &th : ts) th.join();
}

// One launch of `grid` blocks at the emulator's own block size (K3Q_EMU_THREADS, default 256).
template <class F> static void emu_launch(unsigned grid, F body) {
    emu_launch_n(grid, emu_threads(), body);
}


#endif
