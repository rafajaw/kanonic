// k3q_kernels.cu: K1, K2 and K3 on the GPU, every value through k3q_exact.h (the header the CPU check validated).
// Exactness never depends on the reduction order: every reduction here is an integer sum, min or max.
// Compile: nvcc -arch=<sm> -ptx -O3 k3q_kernels.cu -o k3q_kernels.ptx (the header sits beside it).

#include "k3q_exact.h"
#include <stddef.h>   /* offsetof: K3PDAM's item layout, asserted */

#define K3Q_THREADS 256
#define K3Q_WARP 32

// Sixteen bytes read in one load: the GPU's int4, and in the CPU emulation a 16-byte struct filled by memcpy (no
// aliasing of the source's type). The caller checks the address is 16-byte aligned.
#if defined(__CUDACC__)
typedef int4 k3q_v16;
static __device__ inline k3q_v16 k3q_load16(const void *p) { return *(const int4 *)p; }
#else
struct k3q_v16 {
    int32_t x, y, z, w;
};
static __device__ inline k3q_v16 k3q_load16(const void *p) {
    k3q_v16 v;
    if (((uintptr_t)p & 15u) != 0) __builtin_trap();   /* a card faults on a misaligned 16-byte load: so does this */
    memcpy(&v, p, 16);
    return v;
}
#endif

// A warp's 32 values summed: lane 0 holds the sum. Every lane of the warp calls it.
static __device__ inline long long k3q_warp_sum64(long long v) {
    for (int s = K3Q_WARP / 2; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffu, v, s);
    return v;
}

// Eight i16 weights (one 16-byte word, little-endian halves) against eight i32 activations (two words), in i64.
static __device__ inline long long k3q_k1_mac8(k3q_v16 q, k3q_v16 xa, k3q_v16 xb) {
    const int32_t qw[4] = {q.x, q.y, q.z, q.w}, xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    long long s = 0;
    for (int i = 0; i < 4; i++) {
        uint32_t u = (uint32_t)qw[i];
        s += (long long)(int16_t)(uint16_t)(u & 0xffffu) * (long long)xv[2 * i];
        s += (long long)(int16_t)(uint16_t)(u >> 16) * (long long)xv[2 * i + 1];
    }
    return s;
}

// K1: a WARP a row, blockDim.x / 32 rows a block; dots[r] = Σ q[r][j] · x[j], exact in int64. A lane reads eight
// weights a 16-byte load (and their eight activations) where the row's and the activation's addresses are 16-byte
// aligned, the rest of the row (or all of it, unaligned) one value at a time; the lanes' partials are summed by
// shuffles. Every sum is an integer sum, so neither the columns a lane takes nor the order changes a dot.
extern "C" __global__ void k3q_k1_dense(const int16_t *q, const int32_t *x, int rows, int cols, long long *dots) {
    int w = (int)(threadIdx.x / K3Q_WARP), lane = (int)(threadIdx.x % K3Q_WARP);
    int r = (int)blockIdx.x * (int)(blockDim.x / K3Q_WARP) + w;
    long long acc = 0;
    if (r < rows) {
        const int16_t *row = q + (size_t)r * (size_t)cols;
        int c8 = 0;
        if ((((uintptr_t)row | (uintptr_t)x) & 15u) == 0) {
            c8 = cols & ~7;
#if defined(__CUDACC__)
#pragma unroll 4
#endif
            for (int c = lane * 8; c < c8; c += K3Q_WARP * 8)
                acc += k3q_k1_mac8(k3q_load16(row + c), k3q_load16(x + c), k3q_load16(x + c + 4));
        }
        for (int c = c8 + lane; c < cols; c += K3Q_WARP) acc += (long long)row[c] * (long long)x[c];
    }
    acc = k3q_warp_sum64(acc);
    if (lane == 0 && r < rows) dots[r] = acc;
}

// K1M: K1 over T activations (2..K3Q_K1M_MAX) in ONE launch, in K1's shape (a warp a row, blockDim.x / 32 rows a
// block), each lane holding T accumulators, so a row's weights are read once for the T activations instead of once
// each. x is [T][cols] i32, dots [T][rows] i64 (K1C's and K1D's layout). The 16-byte loads need the row, x and every
// activation row aligned (cols % 4 == 0); otherwise the scalar path. T is a template constant so the accumulators stay
// in registers; the kernel switches on T, the same for the whole grid. Exact for K1's reason: integer sums only.
#define K3Q_K1M_MAX 16
template <int T>
static __device__ inline void k3q_k1m_body(const int16_t *q, const int32_t *x, int rows, int cols, long long *dots) {
    int w = (int)(threadIdx.x / K3Q_WARP), lane = (int)(threadIdx.x % K3Q_WARP);
    int r = (int)blockIdx.x * (int)(blockDim.x / K3Q_WARP) + w;
    long long acc[T];
    for (int j = 0; j < T; j++) acc[j] = 0;
    if (r < rows) {
        const int16_t *row = q + (size_t)r * (size_t)cols;
        int c8 = 0;
        if ((((uintptr_t)row | (uintptr_t)x) & 15u) == 0 && (cols & 3) == 0) {
            c8 = cols & ~7;
            for (int c = lane * 8; c < c8; c += K3Q_WARP * 8) {
                k3q_v16 wq = k3q_load16(row + c);
#if defined(__CUDACC__)
#pragma unroll
#endif
                for (int j = 0; j < T; j++) {
                    const int32_t *xj = x + (size_t)j * (size_t)cols + c;
                    acc[j] += k3q_k1_mac8(wq, k3q_load16(xj), k3q_load16(xj + 4));
                }
            }
        }
        for (int c = c8 + lane; c < cols; c += K3Q_WARP) {
            long long qv = (long long)row[c];
            for (int j = 0; j < T; j++) acc[j] += qv * (long long)x[(size_t)j * (size_t)cols + c];
        }
    }
    for (int j = 0; j < T; j++) {
        long long s = k3q_warp_sum64(acc[j]);
        if (lane == 0 && r < rows) dots[(size_t)j * (size_t)rows + r] = s;
    }
}
extern "C" __global__ void k3q_k1m_dense(const int16_t *q, const int32_t *x, int rows, int cols, int T, long long *dots) {
    switch (T) {
    case 2: k3q_k1m_body<2>(q, x, rows, cols, dots); break;
    case 3: k3q_k1m_body<3>(q, x, rows, cols, dots); break;
    case 4: k3q_k1m_body<4>(q, x, rows, cols, dots); break;
    case 5: k3q_k1m_body<5>(q, x, rows, cols, dots); break;
    case 6: k3q_k1m_body<6>(q, x, rows, cols, dots); break;
    case 7: k3q_k1m_body<7>(q, x, rows, cols, dots); break;
    case 8: k3q_k1m_body<8>(q, x, rows, cols, dots); break;
    case 9: k3q_k1m_body<9>(q, x, rows, cols, dots); break;
    case 10: k3q_k1m_body<10>(q, x, rows, cols, dots); break;
    case 11: k3q_k1m_body<11>(q, x, rows, cols, dots); break;
    case 12: k3q_k1m_body<12>(q, x, rows, cols, dots); break;
    case 13: k3q_k1m_body<13>(q, x, rows, cols, dots); break;
    case 14: k3q_k1m_body<14>(q, x, rows, cols, dots); break;
    case 15: k3q_k1m_body<15>(q, x, rows, cols, dots); break;
    case 16: k3q_k1m_body<16>(q, x, rows, cols, dots); break;
    default: break;   // the backend launches 2..K3Q_K1M_MAX only
    }
}

// K2: one block per vector of n rows: the finest nonzero grid, the largest aligned magnitude, the base, then every
// row's KF19 encoding. The body is a device function: K5 runs it for g and u. Each thread returns ITS OWN
// rows' saturation count and error flag; *amax_out and *gmin_out (the vector's, the same in every thread) are what the
// machine's store observes (zero amax: an all-zero vector, nothing observed). It ends on a barrier, so a second call
// may reuse its shared arrays.
static __device__ k3q_i128 k3q_block_umax128(unsigned long long *lo_s, unsigned long long *hi_s, k3q_i128 v);
static __device__ int32_t k3q_k2_body(const long long *dots, const int32_t *grids, int n, int32_t *out,
                                      unsigned long long *my_sat, int *my_err, k3q_i128 *amax_out, int32_t *gmin_out) {
    __shared__ int gmin_s[K3Q_WARP];
    __shared__ int found_s[K3Q_WARP];
    __shared__ unsigned long long lo_s[K3Q_WARP], hi_s[K3Q_WARP];
    int t = threadIdx.x, lane = t % K3Q_WARP, wp = t / K3Q_WARP;
    int nw = ((int)blockDim.x + K3Q_WARP - 1) / K3Q_WARP;
    int nl = (int)blockDim.x - wp * K3Q_WARP < K3Q_WARP ? (int)blockDim.x - wp * K3Q_WARP : K3Q_WARP;
    int found = 0, gmin = 0;
    for (int i = t; i < n; i += blockDim.x) {
        if (dots[i] == 0) continue;
        if (!found || grids[i] < gmin) gmin = grids[i];
        found = 1;
    }
    // The finest grid over the nonzero rows: each warp's by shuffles (a lane past the block's last thread not counted),
    // then every thread combines the warps' (the same minimum whatever the order).
    for (int s = K3Q_WARP / 2; s > 0; s >>= 1) {
        int of = __shfl_down_sync(0xffffffffu, found, s), og = __shfl_down_sync(0xffffffffu, gmin, s);
        if (lane + s < nl && of && (!found || og < gmin)) {
            gmin = og;
            found = 1;
        }
    }
    if (lane == 0) {
        gmin_s[wp] = gmin;
        found_s[wp] = found;
    }
    __syncthreads();
    found = 0;
    gmin = 0;
    for (int i = 0; i < nw; i++)
        if (found_s[i] && (!found || gmin_s[i] < gmin)) {
            gmin = gmin_s[i];
            found = 1;
        }
    int32_t base;
    k3q_i128 zero = {0, 0};
    if (!found) {
        for (int i = t; i < n; i += blockDim.x) out[i] = 0;
        base = K3Q_AF1_ZERO_BASE;
        *amax_out = zero;
        *gmin_out = 0;
    } else {
        int g0 = gmin;
        int e = 0;
        k3q_i128 amax = {0, 0};
        for (int i = t; i < n; i += blockDim.x) {
            k3q_i128 m = k3q_uabs(k3q_af1_aligned(dots[i], grids[i], g0, &e));
            if (k3q_ucmp(m, amax) > 0) amax = m;
        }
        k3q_i128 m = k3q_block_umax128(lo_s, hi_s, amax);
        base = k3q_af1_base(m, g0);
        for (int i = t; i < n; i += blockDim.x) {
            uint64_t s1 = 0;
            out[i] = k3q_kf19_encode(k3q_af1_aligned(dots[i], grids[i], g0, &e), g0, base, &s1, &e);
            *my_sat += s1;
        }
        if (e) *my_err = 1;
        *amax_out = m;
        *gmin_out = g0;
    }
    __syncthreads();
    return base;
}

// K2B: K2 over `vecs` vectors of n rows each, ONE BLOCK PER VECTOR, vector k at k·n (the selected experts'
// w2 outputs). K2's body (`k3q_k2_body`), so no arithmetic is new: per vector, its base, its saturation count, the store's
// observation (the aligned amax as lo/hi and the finest grid; zero amax for an all-zero vector, which the machine does
// not observe), and an error flag. `sat` and `err` must be zero before the launch.
extern "C" __global__ void k3q_k2b_to_af1(const long long *dots, const int32_t *grids, int n, int32_t *out,
                                          int32_t *out_base, unsigned long long *sat, unsigned long long *amax_lo,
                                          unsigned long long *amax_hi, int32_t *gmin, int *err) {
    size_t k = blockIdx.x;
    size_t off = k * (size_t)n;
    unsigned long long my_sat = 0;
    int my_err = 0;
    k3q_i128 amax;
    int32_t g;
    int32_t base = k3q_k2_body(dots + off, grids + off, n, out + off, &my_sat, &my_err, &amax, &g);
    if (threadIdx.x == 0) {
        out_base[k] = base;
        amax_lo[k] = amax.lo;
        amax_hi[k] = amax.hi;
        gmin[k] = g;
    }
    if (my_sat) atomicAdd(&sat[k], my_sat);
    if (my_err) atomicOr(&err[k], 1);
}

// Block reductions: an unsigned 128-bit max and a 64-bit sum. Every thread calls them, and every thread gets the result.
// Each warp reduces its lanes by shuffles (a lane past the block's last thread is not counted, so a block of fewer than
// 32 threads, the CPU emulation's, reduces right), lane 0 posts the warp's value at its warp's index (the arrays need one
// entry a warp), and after ONE barrier every thread combines the posted values itself (the same max or sum whatever the
// order); a trailing barrier lets the next call reuse the arrays.
static __device__ k3q_i128 k3q_block_umax128(unsigned long long *lo_s, unsigned long long *hi_s, k3q_i128 v) {
    int t = threadIdx.x, lane = t % K3Q_WARP, wp = t / K3Q_WARP;
    int nw = ((int)blockDim.x + K3Q_WARP - 1) / K3Q_WARP;
    int nl = (int)blockDim.x - wp * K3Q_WARP < K3Q_WARP ? (int)blockDim.x - wp * K3Q_WARP : K3Q_WARP;
    for (int s = K3Q_WARP / 2; s > 0; s >>= 1) {
        k3q_i128 o = {__shfl_down_sync(0xffffffffu, v.lo, s), __shfl_down_sync(0xffffffffu, v.hi, s)};
        if (lane + s < nl && k3q_ucmp(o, v) > 0) v = o;
    }
    if (lane == 0) {
        lo_s[wp] = v.lo;
        hi_s[wp] = v.hi;
    }
    __syncthreads();
    k3q_i128 r = {lo_s[0], hi_s[0]};
    for (int i = 1; i < nw; i++) {
        k3q_i128 b = {lo_s[i], hi_s[i]};
        if (k3q_ucmp(b, r) > 0) r = b;
    }
    __syncthreads();
    return r;
}

static __device__ unsigned long long k3q_block_sum64(unsigned long long *u_s, unsigned long long v) {
    int t = threadIdx.x, lane = t % K3Q_WARP, wp = t / K3Q_WARP;
    int nw = ((int)blockDim.x + K3Q_WARP - 1) / K3Q_WARP;
    int nl = (int)blockDim.x - wp * K3Q_WARP < K3Q_WARP ? (int)blockDim.x - wp * K3Q_WARP : K3Q_WARP;
    for (int s = K3Q_WARP / 2; s > 0; s >>= 1) {
        unsigned long long o = __shfl_down_sync(0xffffffffu, v, s);
        if (lane + s < nl) v += o;
    }
    if (lane == 0) u_s[wp] = v;
    __syncthreads();
    unsigned long long r = 0;
    for (int i = 0; i < nw; i++) r += u_s[i];
    __syncthreads();
    return r;
}

// K2M: to_af1 of ONE vector of n rows over G blocks (blockIdx.x = b, G passed in: the emulator has no
// gridDim), in three launches, so a long single vector does not run on one SM. Block b takes the contiguous rows
// [b·per, min(n, (b+1)·per)), per = ceil(n / G). The partials are per block; every block of a later pass reduces ALL G
// partials itself (G <= 256: cheap, redundant, the same value in every block by construction), so no extra launch.
// Min, max and the u128 comparison are exact and order-independent, and so is the saturation sum (u64 atomics).
static __device__ void k3q_k2m_slice(int n, int G, int b, int *lo, int *hi) {
    int per = (n + G - 1) / G;
    *lo = b * per;
    *hi = *lo + per < n ? *lo + per : n;
    if (*lo > n) *lo = n;
}

// Pass 1: each block's (found, finest nonzero grid).
static __device__ void k3q_k2m_grid_at(const long long *dots, const int32_t *grids, int n, int G, int *part_found,
                                        int32_t *part_gmin, int b) {
    __shared__ int gmin_s[K3Q_THREADS];
    __shared__ int found_s[K3Q_THREADS];
    int t = threadIdx.x, lo, hi;
    k3q_k2m_slice(n, G, b, &lo, &hi);
    int found = 0, gmin = 0;
    for (int i = lo + t; i < hi; i += blockDim.x) {
        if (dots[i] == 0) continue;
        if (!found || grids[i] < gmin) gmin = grids[i];
        found = 1;
    }
    gmin_s[t] = gmin;
    found_s[t] = found;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s && found_s[t + s] && (!found_s[t] || gmin_s[t + s] < gmin_s[t])) {
            gmin_s[t] = gmin_s[t + s];
            found_s[t] = 1;
        }
        __syncthreads();
    }
    if (t == 0) {
        part_found[b] = found_s[0];
        part_gmin[b] = gmin_s[0];
    }
}

extern "C" __global__ void k3q_k2m_grid(const long long *dots, const int32_t *grids, int n, int G, int *part_found,
                                        int32_t *part_gmin) {
    k3q_k2m_grid_at(dots, grids, n, G, part_found, part_gmin, (int)blockIdx.x);
}

// The global (found, finest grid) from the G partials (every thread reads them: G is small).
static __device__ int k3q_k2m_global_grid(int G, const int *part_found, const int32_t *part_gmin, int32_t *gmin) {
    int found = 0;
    *gmin = 0;
    for (int b = 0; b < G; b++) {
        if (!part_found[b]) continue;
        if (!found || part_gmin[b] < *gmin) *gmin = part_gmin[b];
        found = 1;
    }
    return found;
}

// Pass 2: each block's aligned amax (u128) on the global grid.
static __device__ void k3q_k2m_amax_at(const long long *dots, const int32_t *grids, int n, int G, const int *part_found,
                                        const int32_t *part_gmin, unsigned long long *part_lo, unsigned long long *part_hi,
                                        int *err, int b) {
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS];
    int t = threadIdx.x, lo, hi, e = 0;
    k3q_k2m_slice(n, G, b, &lo, &hi);
    int32_t gmin;
    int found = k3q_k2m_global_grid(G, part_found, part_gmin, &gmin);
    k3q_i128 amax = {0, 0};
    if (found)
        for (int i = lo + t; i < hi; i += blockDim.x) {
            k3q_i128 m = k3q_uabs(k3q_af1_aligned(dots[i], grids[i], gmin, &e));
            if (k3q_ucmp(m, amax) > 0) amax = m;
        }
    amax = k3q_block_umax128(lo_s, hi_s, amax);
    if (t == 0) {
        part_lo[b] = amax.lo;
        part_hi[b] = amax.hi;
    }
    if (e) atomicOr(err, 1);
}

extern "C" __global__ void k3q_k2m_amax(const long long *dots, const int32_t *grids, int n, int G, const int *part_found,
                                        const int32_t *part_gmin, unsigned long long *part_lo, unsigned long long *part_hi,
                                        int *err) {
    k3q_k2m_amax_at(dots, grids, n, G, part_found, part_gmin, part_lo, part_hi, err, (int)blockIdx.x);
}

// Pass 3: the base from the global amax, then every row's KF19 encode; block 0 writes the base and the store's
// observation (amax lo/hi, grid; all zero for an all-zero vector, which the machine does not observe).
static __device__ void k3q_k2m_encode_at(const long long *dots, const int32_t *grids, int n, int G, const int *part_found,
                                          const int32_t *part_gmin, const unsigned long long *part_lo,
                                          const unsigned long long *part_hi, int32_t *out, int32_t *out_base,
                                          unsigned long long *amax_lo, unsigned long long *amax_hi, int32_t *out_gmin,
                                          unsigned long long *sat, int *err, int b) {
    __shared__ unsigned long long u_s[K3Q_THREADS];
    int t = threadIdx.x, lo, hi, e = 0;
    k3q_k2m_slice(n, G, b, &lo, &hi);
    int32_t gmin;
    int found = k3q_k2m_global_grid(G, part_found, part_gmin, &gmin);
    k3q_i128 amax = {0, 0};
    for (int b = 0; b < G; b++) {
        k3q_i128 m = {part_lo[b], part_hi[b]};
        if (k3q_ucmp(m, amax) > 0) amax = m;
    }
    int32_t base = found ? k3q_af1_base(amax, gmin) : K3Q_AF1_ZERO_BASE;
    uint64_t s = 0;
    for (int i = lo + t; i < hi; i += blockDim.x) {
        if (!found) {
            out[i] = 0;
            continue;
        }
        uint64_t s1 = 0;
        out[i] = k3q_kf19_encode(k3q_af1_aligned(dots[i], grids[i], gmin, &e), gmin, base, &s1, &e);
        s += s1;
    }
    unsigned long long st = k3q_block_sum64(u_s, (unsigned long long)s);
    if (t == 0) {
        if (st) atomicAdd(sat, st);
        if (b == 0) {
            *out_base = base;
            *amax_lo = found ? amax.lo : 0;
            *amax_hi = found ? amax.hi : 0;
            *out_gmin = found ? gmin : 0;
        }
    }
    if (e) atomicOr(err, 1);
}

extern "C" __global__ void k3q_k2m_encode(const long long *dots, const int32_t *grids, int n, int G, const int *part_found,
                                          const int32_t *part_gmin, const unsigned long long *part_lo,
                                          const unsigned long long *part_hi, int32_t *out, int32_t *out_base,
                                          unsigned long long *amax_lo, unsigned long long *amax_hi, int32_t *out_gmin,
                                          unsigned long long *sat, int *err) {
    k3q_k2m_encode_at(dots, grids, n, G, part_found, part_gmin, part_lo, part_hi, out, out_base, amax_lo, amax_hi, out_gmin, sat, err, (int)blockIdx.x);
}

// K2MB: K2M for `vecs` vectors of n rows at once, over vecs·G blocks: block bx serves vector bx / G, its
// block bx % G, through the SAME bodies as K2M. Each vector's partials sit at [v·G, v·G + G), and its observation at
// index v (base, amax lo/hi, finest grid, saturations, error), as K2B's. The caller zeroes sat and err.
extern "C" __global__ void k3q_k2mb_grid(const long long *dots, const int32_t *grids, int n, int G, int *part_found,
                                         int32_t *part_gmin) {
    size_t v = blockIdx.x / (unsigned)G, off = v * (size_t)n;
    k3q_k2m_grid_at(dots + off, grids + off, n, G, part_found + v * G, part_gmin + v * G, (int)(blockIdx.x % (unsigned)G));
}
extern "C" __global__ void k3q_k2mb_amax(const long long *dots, const int32_t *grids, int n, int G, const int *part_found,
                                         const int32_t *part_gmin, unsigned long long *part_lo, unsigned long long *part_hi,
                                         int *err) {
    size_t v = blockIdx.x / (unsigned)G, off = v * (size_t)n;
    k3q_k2m_amax_at(dots + off, grids + off, n, G, part_found + v * G, part_gmin + v * G, part_lo + v * G, part_hi + v * G,
                    err + v, (int)(blockIdx.x % (unsigned)G));
}
extern "C" __global__ void k3q_k2mb_encode(const long long *dots, const int32_t *grids, int n, int G, const int *part_found,
                                           const int32_t *part_gmin, const unsigned long long *part_lo,
                                           const unsigned long long *part_hi, int32_t *out, int32_t *out_base,
                                           unsigned long long *amax_lo, unsigned long long *amax_hi, int32_t *out_gmin,
                                           unsigned long long *sat, int *err) {
    size_t v = blockIdx.x / (unsigned)G, off = v * (size_t)n;
    k3q_k2m_encode_at(dots + off, grids + off, n, G, part_found + v * G, part_gmin + v * G, part_lo + v * G, part_hi + v * G,
                      out + off, out_base + v, amax_lo + v, amax_hi + v, out_gmin + v, sat + v, err + v,
                      (int)(blockIdx.x % (unsigned)G));
}

// K2F: K2M in ONE launch (G blocks; blockIdx.x = b, G passed in). Every block reduces ALL n rows itself, with integer
// operations only: whether a row is nonzero, the finest nonzero grid gmin, E = max(⌈log2 |d|⌉ + g) and
// L = max(bitlen |d| + g) over the nonzero rows. Then:
// - the base is K2M's: for m >= 1, ⌈log2(m·2^s)⌉ = ⌈log2 m⌉ + s, and ⌈log2⌉ is monotone, so E is ⌈log2⌉ of K2M's
//   amax aligned to gmin, plus gmin;
// - K2M's alignment fails iff some row has bitlen + (g − gmin) > 127, i.e. iff L − gmin > 127: the same error flag;
// - each block encodes its own rows [b·per, min(n, (b+1)·per)) from their OWN grids. That is the same exact value as
//   K2M's aligned one, so the same KF19 value: regrid_sat rounds or saturates on the value alone;
// - block 0 alone computes the observation's aligned amax, as K2M's pass 2 does.
// `grids` gives each row's grid. Without it (a null pointer) row r's grid is e_rows[r] + *gbase: the dot's row exponents
// and its input's base, so no `grids_from_base` launch comes first. The caller zeroes sat and err.
static __device__ int32_t k3q_k2f_grid(const int32_t *grids, const int32_t *e_rows, int32_t gb, int i) {
    return grids ? grids[i] : e_rows[i] + gb;
}

static __device__ void k3q_k2f_at(const long long *dots, const int32_t *grids, const int32_t *e_rows, const int32_t *gbase,
                                   int n, int G, int32_t *out, int32_t *out_base, unsigned long long *amax_lo,
                                   unsigned long long *amax_hi, int32_t *out_gmin, unsigned long long *sat, int *err, int b) {
    __shared__ int found_s[K3Q_THREADS], gmin_s[K3Q_THREADS], emax_s[K3Q_THREADS], lmax_s[K3Q_THREADS];
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS];
    int t = threadIdx.x, lo, hi;
    int32_t gb = grids ? 0 : *gbase;
    int found = 0, gmin = 0, emax = 0, lmax = 0;
    for (int i = t; i < n; i += blockDim.x) {
        long long d = dots[i];
        if (d == 0) continue;
        int32_t g = k3q_k2f_grid(grids, e_rows, gb, i);
        uint64_t m = d < 0 ? (uint64_t)0 - (uint64_t)d : (uint64_t)d;
        int e = k3q_bitlen64(m - 1) + g, l = k3q_bitlen64(m) + g;
        if (!found || g < gmin) gmin = g;
        if (!found || e > emax) emax = e;
        if (!found || l > lmax) lmax = l;
        found = 1;
    }
    found_s[t] = found;
    gmin_s[t] = gmin;
    emax_s[t] = emax;
    lmax_s[t] = lmax;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s && found_s[t + s]) {
            int f = found_s[t];
            if (!f || gmin_s[t + s] < gmin_s[t]) gmin_s[t] = gmin_s[t + s];
            if (!f || emax_s[t + s] > emax_s[t]) emax_s[t] = emax_s[t + s];
            if (!f || lmax_s[t + s] > lmax_s[t]) lmax_s[t] = lmax_s[t + s];
            found_s[t] = 1;
        }
        __syncthreads();
    }
    found = found_s[0];
    gmin = gmin_s[0];
    emax = emax_s[0];
    lmax = lmax_s[0];
    int bad = found && lmax - gmin > 127;
    int e = emax - 14;
    if (e < K3Q_AF1_E_MIN) e = K3Q_AF1_E_MIN;
    if (e > K3Q_AF1_E_MAX) e = K3Q_AF1_E_MAX;
    int32_t base = found ? e - K3Q_AF1_BASE_OFFSET : K3Q_AF1_ZERO_BASE;
    k3q_k2m_slice(n, G, b, &lo, &hi);
    uint64_t s = 0;
    int e_enc = 0;
    for (int i = lo + t; i < hi; i += blockDim.x) {
        if (!found) {
            out[i] = 0;
            continue;
        }
        uint64_t s1 = 0;
        out[i] = k3q_kf19_encode(k3q_from_i64(dots[i]), k3q_k2f_grid(grids, e_rows, gb, i), base, &s1, &e_enc);
        s += s1;
    }
    unsigned long long st = k3q_block_sum64(lo_s, (unsigned long long)s);
    if (t == 0 && st) atomicAdd(sat, st);
    if (b == 0) {
        // The observation (and only block 0's): K2M's aligned amax over every row, on gmin.
        k3q_i128 amax = {0, 0};
        int e_al = 0;
        if (found)
            for (int i = t; i < n; i += blockDim.x) {
                k3q_i128 m = k3q_uabs(k3q_af1_aligned(dots[i], k3q_k2f_grid(grids, e_rows, gb, i), gmin, &e_al));
                if (k3q_ucmp(m, amax) > 0) amax = m;
            }
        amax = k3q_block_umax128(lo_s, hi_s, amax);
        if (t == 0) {
            *out_base = base;
            *amax_lo = found ? amax.lo : 0;
            *amax_hi = found ? amax.hi : 0;
            *out_gmin = found ? gmin : 0;
            if (bad) atomicOr(err, 1);
        }
    }
}

extern "C" __global__ void k3q_k2f(const long long *dots, const int32_t *grids, int n, int G, int32_t *out, int32_t *out_base,
                                   unsigned long long *amax_lo, unsigned long long *amax_hi, int32_t *out_gmin,
                                   unsigned long long *sat, int *err) {
    k3q_k2f_at(dots, grids, NULL, NULL, n, G, out, out_base, amax_lo, amax_hi, out_gmin, sat, err, (int)blockIdx.x);
}

// K2FR: K2F with each row's grid e_rows[r] + *gbase (a dot's row exponents and its input's base), so no
// `grids_from_base` launch comes first. The caller zeroes sat and err.
extern "C" __global__ void k3q_k2fr(const long long *dots, const int32_t *e_rows, const int32_t *gbase, int n, int G,
                                    int32_t *out, int32_t *out_base, unsigned long long *amax_lo, unsigned long long *amax_hi,
                                    int32_t *out_gmin, unsigned long long *sat, int *err) {
    k3q_k2f_at(dots, NULL, e_rows, gbase, n, G, out, out_base, amax_lo, amax_hi, out_gmin, sat, err, (int)blockIdx.x);
}

// K2FB: K2F for `vecs` vectors of n rows at once, over vecs·G blocks (K2MB's layout: block bx serves vector bx / G, its
// block bx % G; vector v's observation at index v). The caller zeroes sat and err.
extern "C" __global__ void k3q_k2fb(const long long *dots, const int32_t *grids, int n, int G, int32_t *out,
                                    int32_t *out_base, unsigned long long *amax_lo, unsigned long long *amax_hi,
                                    int32_t *out_gmin, unsigned long long *sat, int *err) {
    size_t v = blockIdx.x / (unsigned)G, off = v * (size_t)n;
    k3q_k2f_at(dots + off, grids + off, NULL, NULL, n, G, out + off, out_base + v, amax_lo + v, amax_hi + v,
               out_gmin + v, sat + v, err + v, (int)(blockIdx.x % (unsigned)G));
}

// The dense middle over G blocks, after K2M stored g and u (ga, ua; their bases at *gbase, *ubase).
// Pass A, element-wise: each element's Q6.9 conversions and SiTU-GLU into act (i64), as K5's body does; per block the
// partial maxima (6 u64 at part[6b]: g's Q6.9 pre-clamp amax lo/hi, u's, and |act|'s), the Q6.9 saturations atomically.
extern "C" __global__ void k3q_mid_act(const int32_t *ga, const int32_t *gbase, const int32_t *ua, const int32_t *ubase,
                                       int n, int G, const int16_t *tanh4, const uint16_t *sig, const int16_t *tanh25,
                                       long long *act, unsigned long long *part, unsigned long long *q69_sat, int *err) {
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS], u_s[K3Q_THREADS];
    int t = threadIdx.x, lo, hi, e = 0;
    k3q_k2m_slice(n, G, blockIdx.x, &lo, &hi);
    int32_t gb = *gbase, ub = *ubase;
    uint64_t s = 0;
    k3q_i128 gq = {0, 0}, uq = {0, 0}, am = {0, 0};
    for (int i = lo + t; i < hi; i += blockDim.x) {
        int16_t g9, u9;
        k3q_q69_elem(ga[i], gb, &g9, &s, &gq, &e);
        k3q_q69_elem(ua[i], ub, &u9, &s, &uq, &e);
        act[i] = k3q_situ_glu(g9, u9, tanh4, sig, tanh25);
        k3q_i128 m = k3q_uabs(k3q_from_i64(act[i]));
        if (k3q_ucmp(m, am) > 0) am = m;
    }
    gq = k3q_block_umax128(lo_s, hi_s, gq);
    uq = k3q_block_umax128(lo_s, hi_s, uq);
    am = k3q_block_umax128(lo_s, hi_s, am);
    unsigned long long st = k3q_block_sum64(u_s, (unsigned long long)s);
    if (t == 0) {
        unsigned long long *pb = part + 6 * (size_t)blockIdx.x;
        pb[0] = gq.lo; pb[1] = gq.hi; pb[2] = uq.lo; pb[3] = uq.hi; pb[4] = am.lo; pb[5] = am.hi;
        if (st) atomicAdd(q69_sat, st);
    }
    if (e) atomicOr(err, 1);
}

// Pass B, the activation's AF1 store: the global |act| amax from the G partials (redundantly in every block), the base
// (af1_base on the GLU grid, or the zero base), every element's KF19 encode; the store's saturations atomically. Block 0
// writes the base and the observations: the activation's amax (lo/hi) and the two Q6.9 pre-clamp amaxes, capped as the
// machine observes them.
extern "C" __global__ void k3q_mid_store(const long long *act, int n, int G, const unsigned long long *part, int32_t *aa,
                                         int32_t *abase, long long *q69_amax, unsigned long long *act_lo,
                                         unsigned long long *act_hi, int32_t *act_grid, unsigned long long *sat, int *err) {
    __shared__ unsigned long long u_s[K3Q_THREADS];
    int t = threadIdx.x, lo, hi, e = 0;
    k3q_k2m_slice(n, G, blockIdx.x, &lo, &hi);
    k3q_i128 gq = {0, 0}, uq = {0, 0}, am = {0, 0};
    for (int b = 0; b < G; b++) {
        const unsigned long long *pb = part + 6 * (size_t)b;
        k3q_i128 x = {pb[0], pb[1]}, y = {pb[2], pb[3]}, z = {pb[4], pb[5]};
        if (k3q_ucmp(x, gq) > 0) gq = x;
        if (k3q_ucmp(y, uq) > 0) uq = y;
        if (k3q_ucmp(z, am) > 0) am = z;
    }
    int zero = k3q_is_zero(am);
    int32_t ab = zero ? K3Q_AF1_ZERO_BASE : k3q_af1_base(am, K3Q_GLU_GRID);
    uint64_t s = 0;
    for (int i = lo + t; i < hi; i += blockDim.x) {
        if (zero) {
            aa[i] = 0;
            continue;
        }
        uint64_t s1 = 0;
        aa[i] = k3q_kf19_encode(k3q_from_i64(act[i]), K3Q_GLU_GRID, ab, &s1, &e);
        s += s1;
    }
    unsigned long long st = k3q_block_sum64(u_s, (unsigned long long)s);
    if (t == 0) {
        if (st) atomicAdd(sat, st);
        if (blockIdx.x == 0) {
            *abase = ab;
            q69_amax[0] = k3q_q69_amax_cap(gq);
            q69_amax[1] = k3q_q69_amax_cap(uq);
            *act_lo = am.lo;
            *act_hi = am.hi;
            *act_grid = K3Q_GLU_GRID; /* reported, so the host never restates it */
        }
    }
    if (e) atomicOr(err, 1);
}

// K8: the KDA head norm and gate, ONE BLOCK A HEAD (blockIdx.x = h), on the head's dv outputs o (int64 on
// grid e, K6's output, still on the device): ops::rmsnorm(o, e, w) then kf19_scale_q115(·, gate) per element. Σx² is a
// block sum (u128); the scale (the isqrt) is computed once, by thread 0; then every element by its own thread. Outputs:
// the normed values `on` and the gated values (int32, h·dv each), and per head 8 u64 of observations: [0] the
// norm-input rule fired, [1] [2] v lo/hi, [3] the rms_out saturations, [4] the pre-clamp amax, [5] whether it was
// observed (s != 0), [6] the gate's saturations, [7] unused; and an error flag. The constants are the machine's, passed in.
static __device__ k3q_i128 k3q_block_sum128(unsigned long long *lo_s, unsigned long long *hi_s, k3q_i128 v) {
    int t = threadIdx.x;
    lo_s[t] = v.lo;
    hi_s[t] = v.hi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) {
            k3q_i128 a = {lo_s[t], hi_s[t]}, b = {lo_s[t + s], hi_s[t + s]};
            k3q_i128 c = k3q_add(a, b);
            lo_s[t] = c.lo;
            hi_s[t] = c.hi;
        }
        __syncthreads();
    }
    k3q_i128 r = {lo_s[0], hi_s[0]};
    __syncthreads();
    return r;
}

extern "C" __global__ void k3q_k8_kda_norm_gate(const long long *o, int dv, int e, const int16_t *w, int e_w, int out_grid,
                                                int eps_e_min, unsigned long long eps_den, const long long *gate,
                                                int32_t *on, int32_t *gated, unsigned long long *obs, int *errs) {
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS];
    __shared__ unsigned long long s_lo, s_hi;
    size_t h = blockIdx.x;
    const long long *oh = o + h * (size_t)dv;
    int t = threadIdx.x, err = 0;
    k3q_i128 part = {0, 0};
    for (int i = t; i < dv; i += blockDim.x) {
        int64_t x = k3q_norm_in((int64_t)oh[i], e, eps_e_min, &err);
        uint64_t m = x < 0 ? (uint64_t)0 - (uint64_t)x : (uint64_t)x;
        part = k3q_add(part, k3q_umul64(m, m));
        /* Reject a partial sum at the §11 bound, not only after the block sum. */
        if (part.hi >> 36) err = 1;
    }
    k3q_i128 ss = k3q_block_sum128(lo_s, hi_s, part);
    if (t == 0) {
        if (ss.hi >> 36) err = 1;
        k3q_i128 v;
        k3q_i128 s = k3q_norm_scale(ss, dv, e < eps_e_min ? eps_e_min : e, (uint64_t)eps_den, &v, &err);
        s_lo = s.lo;
        s_hi = s.hi;
        obs[h * 8 + 0] = e < eps_e_min;
        obs[h * 8 + 1] = v.lo;
        obs[h * 8 + 2] = v.hi;
        obs[h * 8 + 5] = !k3q_is_zero(s);
        obs[h * 8 + 7] = 0;
    }
    __syncthreads();
    k3q_i128 s = {s_lo, s_hi};
    int k = e_w + 10 - out_grid;
    uint64_t sat = 0, gsat = 0;
    int64_t amax = 0;
    for (int i = t; i < dv; i += blockDim.x) {
        int32_t v = 0;
        if (!k3q_is_zero(s)) v = k3q_norm_elem(k3q_norm_in((int64_t)oh[i], e, eps_e_min, &err), w[i], s, k, &sat, &amax, &err);
        on[h * dv + i] = v;
        gated[h * dv + i] = k3q_kf19_scale_q115(v, (int64_t)gate[h * dv + i], &gsat, &err);
    }
    unsigned long long sat_t = k3q_block_sum64(lo_s, (unsigned long long)sat);
    unsigned long long gsat_t = k3q_block_sum64(lo_s, (unsigned long long)gsat);
    k3q_i128 am = {(uint64_t)amax, 0};
    k3q_i128 amax_t = k3q_block_umax128(lo_s, hi_s, am);
    if (t == 0) {
        obs[h * 8 + 3] = sat_t;
        obs[h * 8 + 4] = amax_t.lo;
        obs[h * 8 + 6] = gsat_t;
    }
    if (err) atomicOr(&errs[h], 1);
}

// The MoE middle's body, one vector (K5's; a device function, so the dense middle K5D shares it, not
// a copy). K2's body for g and u; per element k3q_q69_elem and k3q_situ_glu (each element stays with one thread from its
// AF1 value to its activation, so no barrier is needed between those steps); the activation's AF1 store (a block max,
// then k3q_kf19_encode per element); a barrier; then, for K5, per MXFP8 block k3q_mxfp8_block. The pointers are already this block's. The activation's AF1 store goes to `aa`, its base to *abase when abase is
// not NULL (K5D), and its MXFP8 blocks to ahat / scale_exps when ahat is not NULL (K5). Every counter and maximum is
// reduced and written to *stats and *errs by thread 0.
static __device__ void k3q_k5_body(const long long *gd, const int32_t *gg, const long long *ud, const int32_t *ug, int n,
                                   const int16_t *tanh4, const uint16_t *sig, const int16_t *tanh25, int32_t *ga,
                                   int32_t *ua, int16_t *g9, int16_t *u9, long long *act, int32_t *aa, int32_t *abase,
                                   int32_t *ahat, int16_t *scale_exps, k3q_mid_stats *stats, int *errs) {
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS], u_s[K3Q_THREADS];
    int t = threadIdx.x;
    unsigned long long store_sat = 0;
    uint64_t q69_sat = 0, clamp = 0;
    int err = 0;
    k3q_i128 g_amax, u_amax;
    int32_t g_gmin, u_gmin;
    int32_t gb = k3q_k2_body(gd, gg, n, ga, &store_sat, &err, &g_amax, &g_gmin);
    int32_t ub = k3q_k2_body(ud, ug, n, ua, &store_sat, &err, &u_amax, &u_gmin);
    k3q_i128 gq = {0, 0}, uq = {0, 0}, am = {0, 0};
    for (int i = t; i < n; i += blockDim.x) {
        k3q_q69_elem(ga[i], gb, &g9[i], &q69_sat, &gq, &err);
        k3q_q69_elem(ua[i], ub, &u9[i], &q69_sat, &uq, &err);
        act[i] = k3q_situ_glu(g9[i], u9[i], tanh4, sig, tanh25);
        k3q_i128 m = k3q_uabs(k3q_from_i64(act[i]));
        if (k3q_ucmp(m, am) > 0) am = m;
    }
    gq = k3q_block_umax128(lo_s, hi_s, gq);
    uq = k3q_block_umax128(lo_s, hi_s, uq);
    am = k3q_block_umax128(lo_s, hi_s, am);
    int32_t ab = K3Q_AF1_ZERO_BASE;
    if (k3q_is_zero(am)) {
        for (int i = t; i < n; i += blockDim.x) aa[i] = 0;
    } else {
        ab = k3q_af1_base(am, K3Q_GLU_GRID);
        for (int i = t; i < n; i += blockDim.x) {
            uint64_t s1 = 0;
            aa[i] = k3q_kf19_encode(k3q_from_i64(act[i]), K3Q_GLU_GRID, ab, &s1, &err);
            store_sat += s1;
        }
    }
    __syncthreads();
    if (ahat)
        for (int b = t; b < n / K3Q_MXFP8_BLOCK; b += blockDim.x) scale_exps[b] = k3q_mxfp8_block(aa, ab, b, ahat, &clamp);
    unsigned long long sat_all = k3q_block_sum64(u_s, store_sat);
    unsigned long long q69_all = k3q_block_sum64(u_s, q69_sat);
    unsigned long long clamp_all = k3q_block_sum64(u_s, clamp);
    unsigned long long err_all = k3q_block_sum64(u_s, (unsigned long long)err);
    if (t == 0) {
        k3q_mid_stats st;
        st.af1_store_sat = sat_all;
        st.q69_sat = q69_all;
        st.e4m3_clamp = clamp_all;
        st.store_amax[0] = g_amax;
        st.store_grid[0] = g_gmin;
        st.store_amax[1] = u_amax;
        st.store_grid[1] = u_gmin;
        st.store_amax[2] = am;
        st.store_grid[2] = K3Q_GLU_GRID;
        st.q69_amax[0] = k3q_q69_amax_cap(gq);
        st.q69_amax[1] = k3q_q69_amax_cap(uq);
        *stats = st;
        *errs = err_all != 0;
        if (abase) *abase = ab;
    }
}

// K5: `experts` MoE middles, one a block; blockIdx.x is the expert, its rows at e·n and its scale exponents
// at e·n/32: the body with its MXFP8 tail.
#define K3Q_K5_THREADS 512   /* K5's and K5D's block: 16 warps a vector (the backend's K5_THREADS) */
extern "C" __global__ void __launch_bounds__(K3Q_K5_THREADS) k3q_k5_moe_middle(const long long *gd, const int32_t *gg, const long long *ud,
                                             const int32_t *ug, int n, const int16_t *tanh4, const uint16_t *sig,
                                             const int16_t *tanh25, int32_t *ga, int32_t *ua, int16_t *g9, int16_t *u9,
                                             long long *act, int32_t *aa, int32_t *ahat, int16_t *scale_exps,
                                             k3q_mid_stats *stats, int *errs) {
    size_t off = (size_t)blockIdx.x * (size_t)n;
    k3q_k5_body(gd + off, gg + off, ud + off, ug + off, n, tanh4, sig, tanh25, ga + off, ua + off, g9 + off, u9 + off,
                act + off, aa + off, NULL, ahat + off, scale_exps + (size_t)blockIdx.x * (size_t)(n / K3Q_MXFP8_BLOCK),
                &stats[blockIdx.x], &errs[blockIdx.x]);
}

// K5D: the DENSE middle (the shared expert's `mlp_bf16`), one vector a block: the same body, stopping at
// the activation's AF1 store; its base to abase[blockIdx.x]. No MXFP8: the down product is a dense K1 dot.
extern "C" __global__ void __launch_bounds__(K3Q_K5_THREADS) k3q_k5d_dense_middle(const long long *gd, const int32_t *gg, const long long *ud,
                                                const int32_t *ug, int n, const int16_t *tanh4, const uint16_t *sig,
                                                const int16_t *tanh25, int32_t *ga, int32_t *ua, int16_t *g9,
                                                int16_t *u9, long long *act, int32_t *aa, int32_t *abase,
                                                k3q_mid_stats *stats, int *errs) {
    size_t off = (size_t)blockIdx.x * (size_t)n;
    k3q_k5_body(gd + off, gg + off, ud + off, ug + off, n, tanh4, sig, tanh25, ga + off, ua + off, g9 + off, u9 + off,
                act + off, aa + off, &abase[blockIdx.x], NULL, NULL, &stats[blockIdx.x], &errs[blockIdx.x]);
}

// The down product's row grids from the activation's base, ON THE DEVICE, so the chain does not stop for
// the host: grid[r] = e_rows[r] + *base, one block.
extern "C" __global__ void k3q_grids_from_base(const int32_t *e_rows, const int32_t *base, int n, int32_t *out) {
    int b = *base;
    for (int r = threadIdx.x; r < n; r += blockDim.x) out[r] = e_rows[r] + b;
}
// KGRB: the grids kernel for `vecs` vectors in ONE launch, a block a vector: vector v's base and output at
// their bases plus v times their byte strides; the row exponents are every vector's.
extern "C" __global__ void k3q_grids_from_base_b(const int32_t *e_rows, const int32_t *base, long long bs, int n, int32_t *out,
                                                 long long os) {
    unsigned v = blockIdx.x;
    int b = *(const int32_t *)((const char *)base + (size_t)v * (size_t)bs);
    int32_t *o = (int32_t *)((char *)out + (size_t)v * (size_t)os);
    for (int r = threadIdx.x; r < n; r += blockDim.x) o[r] = e_rows[r] + b;
}

// K6: one KDA head's recurrence step a block; blockIdx.x is the head h (its state at h·dk·dv, its α, k, q
// at h·dk, its v and o at h·dv, β[h]); a thread a state column j (j = threadIdx.x, threadIdx.x + blockDim.x, …), each
// through the header's k3q_kda_head_column; the state's amax and the saturation count reduced in shared memory and
// written to amax_out[h] and sat_out[h] by thread 0. The state is updated IN PLACE: it stays resident across tokens.
// The shifts are the machine's derived ops::SK_RSHR and ops::V_TO_SK_ALIGN, passed in, never restated.
extern "C" __global__ void k3q_k6_kda_heads(int32_t *st, int dk, int dv, const uint16_t *alpha, const uint16_t *beta,
                                            const int16_t *k, const int16_t *q, const int32_t *v, unsigned sk_rshr,
                                            unsigned v_align, long long *o, long long *amax_out,
                                            unsigned long long *sat_out) {
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS], u_s[K3Q_THREADS];
    int h = blockIdx.x;
    int32_t *sh = st + (size_t)h * (size_t)dk * (size_t)dv;
    uint64_t sat = 0;
    int64_t amax = 0;
    for (int j = threadIdx.x; j < dv; j += blockDim.x) {
        int64_t oj = 0;
        k3q_kda_head_column(sh, dk, dv, j, alpha + (size_t)h * dk, beta[h], k + (size_t)h * dk, q + (size_t)h * dk,
                            v + (size_t)h * dv, sk_rshr, v_align, &oj, &sat, &amax);
        o[(size_t)h * dv + j] = oj;
    }
    k3q_i128 am = k3q_block_umax128(lo_s, hi_s, k3q_from_i64(amax));
    unsigned long long s = k3q_block_sum64(u_s, sat);
    if (threadIdx.x == 0) {
        amax_out[h] = (long long)am.lo;
        sat_out[h] = s;
    }
}

// K6P: K6 with SEVERAL threads a state column. Block h is head h;
// with P = blockDim / dv (at least 1), the (column, part) pair c = p·dv + j takes column j's rows i ≡ p (mod P), and a
// thread takes the pairs t, t + blockDim, … (so a block of fewer threads than columns loops over them, as K6 does). The
// header's column step (k3q_kda_head_column) in its two phases: the decay and the partial Σ s·k of the pair's rows;
// sk_j as the exact i64 sum of the column's P parts (the header's bound: |Σ| < 2^53, so any order is the machine's
// ascending one); δ_j; the update and the partial Σ s·q; o_j as the exact sum of its parts. The decay and the update stay
// per element, so every state value, o, the amax and the saturations are K6's. Shared memory for blockDim <=
// K3Q_K6P_THREADS and dv <= K3Q_K6P_THREADS.
#define K3Q_K6P_THREADS 512
extern "C" __global__ void k3q_k6p_kda_heads(int32_t *st, int dk, int dv, const uint16_t *alpha, const uint16_t *beta,
                                             const int16_t *k, const int16_t *q, const int32_t *v, unsigned sk_rshr,
                                             unsigned v_align, long long *o, long long *amax_out,
                                             unsigned long long *sat_out) {
    __shared__ long long part[K3Q_K6P_THREADS];
    __shared__ long long delta_s[K3Q_K6P_THREADS];
    __shared__ unsigned long long lo_s[K3Q_K6P_THREADS], hi_s[K3Q_K6P_THREADS], u_s[K3Q_K6P_THREADS];
    int h = blockIdx.x, t = threadIdx.x, bd = (int)blockDim.x;
    int P = bd >= dv ? bd / dv : 1, pairs = dv * P;
    int32_t *sh = st + (size_t)h * (size_t)dk * (size_t)dv;
    const uint16_t *al = alpha + (size_t)h * dk;
    const int16_t *kh = k + (size_t)h * dk, *qh = q + (size_t)h * dk;
    const int32_t *vh = v + (size_t)h * dv;
    uint64_t sat = 0;
    int64_t amax = 0;
    for (int c = t; c < pairs; c += bd) {
        int j = c % dv, p = c / dv;
        int64_t sk = 0;
        for (int i = p; i < dk; i += P) {
            int32_t s = (int32_t)k3q_rshr64((int64_t)sh[i * dv + j] * (int64_t)al[i], 16); /* the decay */
            sh[i * dv + j] = s;
            sk += (int64_t)s * (int64_t)kh[i];
        }
        part[c] = sk;
    }
    __syncthreads();
    for (int j = t; j < dv; j += bd) {
        int64_t sk = 0;
        for (int r = 0; r < P; r++) sk += part[r * dv + j];
        sk = k3q_rshr64(sk, sk_rshr);
        delta_s[j] = k3q_rshr64((int64_t)beta[h] * ((int64_t)vh[j] * ((int64_t)1 << v_align) - sk), 15);
    }
    __syncthreads();
    for (int c = t; c < pairs; c += bd) {
        int j = c % dv, p = c / dv;
        int64_t delta = delta_s[j], acc = 0;
        for (int i = p; i < dk; i += P) {
            int64_t upd = (int64_t)sh[i * dv + j] + k3q_rshr64((int64_t)kh[i] * delta, 16);
            int32_t cl = k3q_sat32(upd);
            if ((int64_t)cl != upd) sat += 1;
            sh[i * dv + j] = cl;
            int64_t m = cl < 0 ? -(int64_t)cl : (int64_t)cl;
            if (m > amax) amax = m;
            acc += (int64_t)cl * (int64_t)qh[i];
        }
        part[c] = acc;
    }
    __syncthreads();
    for (int j = t; j < dv; j += bd) {
        int64_t acc = 0;
        for (int r = 0; r < P; r++) acc += part[r * dv + j];
        o[(size_t)h * dv + j] = k3q_rshr64(acc, 7);
    }
    k3q_i128 am = k3q_block_umax128(lo_s, hi_s, k3q_from_i64(amax));
    unsigned long long s = k3q_block_sum64(u_s, sat);
    if (t == 0) {
        amax_out[h] = (long long)am.lo;
        sat_out[h] = s;
    }
}

// K24: BLAKE3 (the hash mode: no key, a 32-byte digest) of `leaves` messages, a block a message (the state's
// leaves on the card). Message m is `prefix` (plen bytes: a tag) followed by `elems` int32 values LE read in
// place at data + m·stride (elements); its digest's 8 words (LE) at out + 8m. Each thread takes the 1 KiB chunks t,
// t + blockDim, …: its blocks' compressions (CHUNK_START on the first, CHUNK_END on the last, the chunk's index the
// counter); the chaining values in shared memory (at most K3Q_B3_MAX_CHUNKS a message, the caller's bound); thread 0
// merges them in the reference's order (a chunk's CV merged with the stack while its count's low bit is 0, then the
// stack folded right to left), PARENT on each merge and ROOT on the last compression: the single chunk's last block when
// the message is one chunk. A message of 0 bytes is one empty block (CHUNK_START | CHUNK_END | ROOT).
#define K3Q_B3_MAX_CHUNKS 128
#define K3Q_B3_CHUNK_START 1u
#define K3Q_B3_CHUNK_END 2u
#define K3Q_B3_PARENT 4u
#define K3Q_B3_ROOT 8u
/* BLAKE3's IV (SHA-256's), word i. */
static __device__ uint32_t k3q_b3_iv(int i) {
    const uint32_t iv[8] = {0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au, 0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u};
    return iv[i];
}
static __device__ uint32_t k3q_b3_rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static __device__ void k3q_b3_g(uint32_t *s, int a, int b, int c, int d, uint32_t mx, uint32_t my) {
    s[a] = s[a] + s[b] + mx;
    s[d] = k3q_b3_rotr(s[d] ^ s[a], 16);
    s[c] = s[c] + s[d];
    s[b] = k3q_b3_rotr(s[b] ^ s[c], 12);
    s[a] = s[a] + s[b] + my;
    s[d] = k3q_b3_rotr(s[d] ^ s[a], 8);
    s[c] = s[c] + s[d];
    s[b] = k3q_b3_rotr(s[b] ^ s[c], 7);
}
/* The compression function: `cv` (8 words) and a 64-byte block (`m`, 16 words), the 64-bit counter, the block's length
 * and the flags; the first 8 output words (a chaining value, or the root's digest) into `out`. */
static __device__ void k3q_b3_compress(const uint32_t *cv, const uint32_t *m, uint64_t counter, uint32_t blen, uint32_t flags,
                                       uint32_t *out) {
    const int perm[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
    uint32_t s[16], w[16], t[16];
    for (int i = 0; i < 8; i++) s[i] = cv[i];
    for (int i = 0; i < 4; i++) s[8 + i] = k3q_b3_iv(i);
    s[12] = (uint32_t)counter;
    s[13] = (uint32_t)(counter >> 32);
    s[14] = blen;
    s[15] = flags;
    for (int i = 0; i < 16; i++) w[i] = m[i];
    for (int r = 0; r < 7; r++) {
        k3q_b3_g(s, 0, 4, 8, 12, w[0], w[1]);
        k3q_b3_g(s, 1, 5, 9, 13, w[2], w[3]);
        k3q_b3_g(s, 2, 6, 10, 14, w[4], w[5]);
        k3q_b3_g(s, 3, 7, 11, 15, w[6], w[7]);
        k3q_b3_g(s, 0, 5, 10, 15, w[8], w[9]);
        k3q_b3_g(s, 1, 6, 11, 12, w[10], w[11]);
        k3q_b3_g(s, 2, 7, 8, 13, w[12], w[13]);
        k3q_b3_g(s, 3, 4, 9, 14, w[14], w[15]);
        for (int i = 0; i < 16; i++) t[i] = w[perm[i]];
        for (int i = 0; i < 16; i++) w[i] = t[i];
    }
    for (int i = 0; i < 8; i++) out[i] = s[i] ^ s[i + 8];
}
/* Byte `i` of message m: the prefix, then the values' little-endian bytes. */
static __device__ uint32_t k3q_b3_byte(const uint8_t *prefix, int plen, const uint8_t *vals, size_t i) {
    return i < (size_t)plen ? prefix[i] : vals[i - (size_t)plen];
}
extern "C" __global__ void k3q_blake3_leaves(const uint8_t *prefix, int plen, const int32_t *data, long long stride, long long elems,
                                             uint32_t *out) {
    __shared__ uint32_t cvs[K3Q_B3_MAX_CHUNKS * 8];
    int t = threadIdx.x;
    const uint8_t *vals = (const uint8_t *)(data + (size_t)blockIdx.x * (size_t)stride);
    size_t len = (size_t)plen + 4 * (size_t)elems;
    unsigned chunks = len == 0 ? 1u : (unsigned)((len + 1023) / 1024);
    if (chunks == 0 || chunks > K3Q_B3_MAX_CHUNKS) return;   // past the caller's bound (it asserts it): nothing written
    for (unsigned c = t; c < chunks; c += blockDim.x) {
        size_t start = (size_t)c * 1024, clen = len - start < 1024 ? len - start : 1024;
        int blocks = clen == 0 ? 1 : (int)((clen + 63) / 64);
        uint32_t cv[8], m[16];
        for (int i = 0; i < 8; i++) cv[i] = k3q_b3_iv(i);
        for (int b = 0; b < blocks; b++) {
            size_t b0 = start + 64 * (size_t)b, blen = clen - 64 * (size_t)b < 64 ? clen - 64 * (size_t)b : 64;
            for (int i = 0; i < 16; i++) {
                uint32_t wv = 0;
                for (int k = 0; k < 4; k++) {
                    size_t at = 4 * (size_t)i + (size_t)k;
                    if (at < blen) wv |= k3q_b3_byte(prefix, plen, vals, b0 + at) << (8 * k);
                }
                m[i] = wv;
            }
            uint32_t flags = (b == 0 ? K3Q_B3_CHUNK_START : 0u) | (b == blocks - 1 ? K3Q_B3_CHUNK_END : 0u) |
                             (chunks == 1u && b == blocks - 1 ? K3Q_B3_ROOT : 0u);
            k3q_b3_compress(cv, m, (uint64_t)c, (uint32_t)blen, flags, cv);
        }
        for (int i = 0; i < 8; i++) cvs[8 * c + i] = cv[i];
    }
    __syncthreads();
    if (t != 0) return;
    uint32_t *o = out + 8 * (size_t)blockIdx.x;
    if (chunks == 1) {
        for (int i = 0; i < 8; i++) o[i] = cvs[i];
        return;
    }
    // The reference's stack of subtree CVs (at most log2(chunks) + 1 deep).
    uint32_t stack[9][8], m[16], iv[8];
    for (int i = 0; i < 8; i++) iv[i] = k3q_b3_iv(i);
    int depth = 0;
    for (unsigned c = 0; c + 1 < chunks; c++) {
        uint32_t cv[8];
        for (int i = 0; i < 8; i++) cv[i] = cvs[8 * c + i];
        for (uint64_t total = (uint64_t)c + 1; (total & 1) == 0; total >>= 1) {
            depth--;
            for (int i = 0; i < 8; i++) {
                m[i] = stack[depth][i];
                m[8 + i] = cv[i];
            }
            k3q_b3_compress(iv, m, 0, 64, K3Q_B3_PARENT, cv);
        }
        for (int i = 0; i < 8; i++) stack[depth][i] = cv[i];
        depth++;
    }
    uint32_t cv[8];
    unsigned last = (chunks - 1u) % K3Q_B3_MAX_CHUNKS;   // chunks is 2..K3Q_B3_MAX_CHUNKS here: the bound, stated
    for (int i = 0; i < 8; i++) cv[i] = cvs[8 * last + i];
    for (int d = depth - 1; d >= 0; d--) {
        for (int i = 0; i < 8; i++) {
            m[i] = stack[d][i];
            m[8 + i] = cv[i];
        }
        k3q_b3_compress(iv, m, 0, 64, K3Q_B3_PARENT | (d == 0 ? K3Q_B3_ROOT : 0u), cv);
    }
    for (int i = 0; i < 8; i++) o[i] = cv[i];
}

// K3 and K3P: an MXFP4 matrix (cols a multiple of 32, at most 32·K3Q_MAX_BLOCKS) a WARP per row,
// blockDim.x / 32 rows a block; its codes doubled (K3, one int8 a value) or packed as the checkpoint ships them (K3P,
// two a byte). One body, `packed` choosing the block sum. Each lane takes the row's blocks lane, lane + 32, …, so a
// warp's loads are contiguous, and keeps their sums and grids for the second pass. Both reductions (the top grid, then
// the aligned sum) are per warp, in shared memory; every warp steps through the same barriers, and a warp past the
// last row computes and writes nothing. Grid: ceil(rows / (blockDim.x / 32)).
#define K3Q_MAX_BLOCKS 512
#define K3Q_K3_ROWS (K3Q_THREADS / K3Q_WARP)
#define K3Q_K3_PER_LANE (K3Q_MAX_BLOCKS / K3Q_WARP)
/* Rows of at most this many 32-value blocks stage the activation in shared memory, each block at a stride of 33
 * (lane j, value e on bank (j + e + k) mod 32: no two lanes of a warp on one bank): 256 · 33 · 4 = 33.8 kB. */
#define K3Q_K3_STAGE_BLOCKS 256
#define K3Q_K3_STAGE_STRIDE (K3Q_MXFP8_BLOCK + 1)
// With `spread` and `hits` (both NULL or both not), the body also reports ops::mxfp4_align's two Sites:
// each row's largest spread e_top − g over its nonzero blocks (atomicMax into *spread) and its blocks past Δmax
// (atomicAdd into *hits), reduced per warp first, so one atomic pair a row. The caller zeroes both words.
// With `planes` (the activation's three balanced byte planes, k3q_planes' layout: plane p's word q of the
// whole vector at planes[p·(cols/4) + q]), a PACKED staged row's block sums go by dp4a (k3q_mxfp4_block_sum_dp4a_w):
// the planes are staged in shared memory at a stride of 9 words a block (lane j, word q on bank (9j + q) mod 32: no two
// lanes of a warp on one bank), in the space the int32 staging uses otherwise. `ahat` is unused on that path.
#define K3Q_K3_PLANE_STRIDE 9
static __device__ void k3q_k3_body(const void *codes, int packed, const int16_t *w_se, const int32_t *ahat,
                                   const int16_t *x_se, int rows, int cols, long long *dots, int32_t *e_acc,
                                   unsigned *spread, unsigned long long *hits, const uint32_t *planes, int blk) {
    __shared__ int top_s[K3Q_K3_ROWS][K3Q_WARP];
    __shared__ unsigned spr_s[K3Q_K3_ROWS][K3Q_WARP];
    __shared__ unsigned long long hit_s[K3Q_K3_ROWS][K3Q_WARP];
    __shared__ int found_s[K3Q_K3_ROWS][K3Q_WARP];
    __shared__ long long part[K3Q_K3_ROWS][K3Q_WARP];
    __shared__ int32_t a_s[K3Q_K3_STAGE_BLOCKS * K3Q_K3_STAGE_STRIDE];
    int w = threadIdx.x / K3Q_WARP, lane = threadIdx.x % K3Q_WARP;
    int r = blk * (int)(blockDim.x / K3Q_WARP) + w;   // blk: the block's index among this product's blocks
    int valid = r < rows;
    int nb = cols / K3Q_MXFP8_BLOCK;
    int staged = nb <= K3Q_K3_STAGE_BLOCKS;
    int dp = planes != 0 && packed && staged;
    uint32_t *pl_s = (uint32_t *)a_s;
    const int pstride = K3Q_K3_STAGE_BLOCKS * K3Q_K3_PLANE_STRIDE;
    if (dp) {
        int nw = cols / 4;
        for (int e = threadIdx.x; e < 3 * nw; e += blockDim.x) {
            int p = e / nw, q = e % nw;
            pl_s[p * pstride + (q / 8) * K3Q_K3_PLANE_STRIDE + q % 8] = planes[e];
        }
    } else if (staged)
        for (int e = threadIdx.x; e < nb * K3Q_MXFP8_BLOCK; e += blockDim.x)
            a_s[(e / K3Q_MXFP8_BLOCK) * K3Q_K3_STAGE_STRIDE + e % K3Q_MXFP8_BLOCK] = ahat[e];
    __syncthreads();
    long long sums[K3Q_K3_PER_LANE];
    int grids[K3Q_K3_PER_LANE];
    int found = 0, top = 0, k = 0;
    if (valid) {
        const void *row = packed ? (const void *)((const uint8_t *)codes + (size_t)r * (size_t)(cols / 2))
                                 : (const void *)((const int8_t *)codes + (size_t)r * (size_t)cols);
        const int16_t *wse = w_se + (size_t)r * (size_t)nb;
        for (int b = lane; b < nb; b += K3Q_WARP, k++) {
            long long s;
            if (dp) {
                // A marked group (k3q_planes: every Â a multiple of 8) on two planes; the same for every lane of this step.
                const uint32_t *pb = pl_s + b * K3Q_K3_PLANE_STRIDE;
                const uint32_t *w4 = (const uint32_t *)((const uint8_t *)row + b * (K3Q_MXFP8_BLOCK / 2));
                s = pb[2 * pstride] == K3Q_PLANES_DIV8 ? k3q_mxfp4_block_sum_dp4a8_w(w4, pb, pb + pstride)
                                                       : k3q_mxfp4_block_sum_dp4a_w(w4, pb, pb + pstride, pb + 2 * pstride);
            } else {
                const int32_t *ab = staged ? a_s + b * K3Q_K3_STAGE_STRIDE : ahat + b * K3Q_MXFP8_BLOCK;
                s = packed ? k3q_mxfp4_block_sum_packed((const uint8_t *)row + b * (K3Q_MXFP8_BLOCK / 2), ab)
                           : k3q_mxfp4_block_sum((const int8_t *)row + b * K3Q_MXFP8_BLOCK, ab);
            }
            int g = k3q_mxfp4_block_grid(wse[b], x_se[b]);
            sums[k] = s;
            grids[k] = g;
            if (s != 0 && (!found || g > top)) {
                top = g;
                found = 1;
            }
        }
    }
    top_s[w][lane] = top;
    found_s[w][lane] = found;
    __syncthreads();
    for (int s = K3Q_WARP / 2; s > 0; s >>= 1) {
        if (lane < s && found_s[w][lane + s] && (!found_s[w][lane] || top_s[w][lane + s] > top_s[w][lane])) {
            top_s[w][lane] = top_s[w][lane + s];
            found_s[w][lane] = 1;
        }
        __syncthreads();
    }
    int any = found_s[w][0];
    int ea = any ? k3q_mxfp4_acc_grid(top_s[w][0]) : 0;
    long long acc = 0;
    unsigned my_spr = 0;
    unsigned long long my_hits = 0;
    if (valid && any)
        for (int j = 0; j < k; j++) {
            if (sums[j] == 0) continue;
            acc += k3q_mxfp4_term(sums[j], grids[j] - ea);
            unsigned sp = (unsigned)(ea + K3Q_MXFP4_DMAX - grids[j]);
            if (sp > my_spr) my_spr = sp;
            if (sp > (unsigned)K3Q_MXFP4_DMAX) my_hits++;
        }
    part[w][lane] = acc;
    spr_s[w][lane] = my_spr;
    hit_s[w][lane] = my_hits;
    __syncthreads();
    for (int s = K3Q_WARP / 2; s > 0; s >>= 1) {
        if (lane < s) {
            part[w][lane] += part[w][lane + s];
            if (spr_s[w][lane + s] > spr_s[w][lane]) spr_s[w][lane] = spr_s[w][lane + s];
            hit_s[w][lane] += hit_s[w][lane + s];
        }
        __syncthreads();
    }
    if (valid && lane == 0) {
        dots[r] = any ? part[w][0] : 0;
        e_acc[r] = ea;
        if (spread && any) {
            atomicMax(spread, spr_s[w][0]);
            if (hit_s[w][0]) atomicAdd(hits, hit_s[w][0]);
        }
    }
}

#if defined(__CUDACC__)
// The two conversions the FP64 route needs: the weights (i16, row-major) to doubles once per layer-chunk, and the
// activations (i32, token-major [t][c]) to the COLUMN-MAJOR T x cols operand cublas wants (element (t,c) at t + c*T).
extern "C" __global__ void k3q_i16_to_f64(const int16_t *in, double *out, long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        out[i] = (double)in[i];
}
extern "C" __global__ void k3q_i32_to_f64_cm(const int32_t *in, double *out, int T, int cols) {
    long long n = (long long)T * cols;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        int t = (int)(i / cols), c = (int)(i % cols);
        out[(size_t)c * (size_t)T + (size_t)t] = (double)in[i];
    }
}
// The route's output left on the device, cublas' C (T x m, COLUMN-major: token t, row r at t + r*T) into a
// chunk's dots ([t][rows] i64) at rows r0..r0+m. Every value is an exact integer below 2^53 in magnitude (the route's
// bound, checked before it is taken), so the conversion is exact.
extern "C" __global__ void k3q_f64_cm_to_dots(const double *c, int T, int m, long long *dots, int rows, int r0) {
    long long n = (long long)T * m;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x) {
        int t = (int)(i % T), r = (int)(i / T);
        dots[(size_t)t * (size_t)rows + (size_t)(r0 + r)] = (long long)c[i];
    }
}
#endif

// K3A: a warp a row over DOUBLED codes, with the alignment Sites words (see k3q_k3_body). The backend sends it the
// experts it holds as doubled codes (the DenseBf16 fixture's); a packed one (the default fixture's, K3.1's) takes K3PDA,
// which stages at most 256 blocks a row (the qualification's widest K3 record is 224); a wider packed one is refused.
extern "C" __global__ void k3q_k3a_mxfp4(const int8_t *codes, const int16_t *w_se, const int32_t *ahat, const int16_t *x_se,
                                         int rows, int cols, long long *dots, int32_t *e_acc, unsigned *spread,
                                         unsigned long long *hits) {
    k3q_k3_body(codes, 0, w_se, ahat, x_se, rows, cols, dots, e_acc, spread, hits, 0, (int)blockIdx.x);
}

// An activation's three balanced byte planes (k3q_ahat_digits), `vecs` vectors of n each (n a multiple of
// 32): vector v's plane p word q at planes[v·3·(n/4) + p·(n/4) + q], grid-strided.
// The planes, a group at a time: a group is 32 MXFP8 blocks (256 words), the blocks one warp of K3PDA takes in one step
// (lane = block mod 32), so a group's form is the same for the 32 lanes. A group whose every Â is a multiple of 8 with
// |Â / 8| within two balanced bytes is MARKED: planes 0 and 1 hold Â / 8's digits, every third-plane word is
// K3Q_PLANES_DIV8, and K3PDA sums it on two planes (k3q_mxfp4_block_sum_dp4a8_w). Any other group holds Â's three
// planes, as before. The units (vector, group) are grid-strided, so any grid works.
#define K3Q_PLANES_GROUP_WORDS 256
extern "C" __global__ void k3q_planes(const int32_t *ahat, int n, int vecs, uint32_t *planes) {
    __shared__ int bad_s;
    int nw = n / 4, ng = (nw + K3Q_PLANES_GROUP_WORDS - 1) / K3Q_PLANES_GROUP_WORDS, t = threadIdx.x;
    for (int u = (int)blockIdx.x; u < vecs * ng; u += (int)gridDim.x) {
        int v = u / ng, q0 = (u % ng) * K3Q_PLANES_GROUP_WORDS;
        int q1 = q0 + K3Q_PLANES_GROUP_WORDS < nw ? q0 + K3Q_PLANES_GROUP_WORDS : nw;
        const int32_t *av = ahat + (size_t)v * n;
        if (t == 0) bad_s = 0;
        __syncthreads();
        for (int q = q0 + t; q < q1; q += blockDim.x)
            for (int k = 0; k < 4; k++) {
                int32_t a = av[4 * q + k];
                if (a % 8 != 0 || a / 8 < -32896 || a / 8 > 32639) atomicOr(&bad_s, 1);
            }
        __syncthreads();
        int div8 = !bad_s;
        uint32_t *pv = planes + (size_t)v * 3 * nw;
        for (int q = q0 + t; q < q1; q += blockDim.x) {
            uint32_t w0 = 0, w1 = 0, w2 = div8 ? K3Q_PLANES_DIV8 : 0u;
            for (int k = 0; k < 4; k++) {
                int32_t a = av[4 * q + k], d0, d1, d2;
                k3q_ahat_digits(div8 ? a / 8 : a, &d0, &d1, &d2);
                w0 |= (uint32_t)(uint8_t)(int8_t)d0 << (8u * k);
                w1 |= (uint32_t)(uint8_t)(int8_t)d1 << (8u * k);
                if (!div8) w2 |= (uint32_t)(uint8_t)(int8_t)d2 << (8u * k);
            }
            pv[q] = w0;
            pv[nw + q] = w1;
            pv[2 * nw + q] = w2;
        }
        __syncthreads();
    }
}

// K3PDA: K3A's body over PACKED codes with the activation as planes (k3q_planes' layout for ONE vector).
extern "C" __global__ void k3q_k3pda_mxfp4(const uint8_t *bytes, const int16_t *w_se, const uint32_t *planes, const int16_t *x_se,
                                           int rows, int cols, long long *dots, int32_t *e_acc, unsigned *spread,
                                           unsigned long long *hits) {
    k3q_k3_body(bytes, 1, w_se, 0, x_se, rows, cols, dots, e_acc, spread, hits, planes, (int)blockIdx.x);
}

// K3PDAM: K3PDA over MANY (weights, activation) pairs in ONE launch (not one launch per pair and matrix). An item
// is one K3PDA launch's arguments; its blocks are the grid's [block0, block0 +
// ceil(rows / rows a block)), the items in ascending block0 from 0 with no gap. A block finds its item by binary search
// and runs the SAME body on the item's rows with its index among the item's blocks, so every dot, grid and alignment word
// is the one the item's own K3PDA launch gives. The layout is the host's (`backend::K3pdaItem::to_bytes`), asserted here.
struct k3q_k3pda_item {
    unsigned long long bytes, w_se, planes, x_se, dots, e_acc;
    int rows, cols, block0, pad;
};
static_assert(sizeof(struct k3q_k3pda_item) == 64, "a K3PDAM item is 64 bytes");
static_assert(offsetof(struct k3q_k3pda_item, planes) == 16 && offsetof(struct k3q_k3pda_item, e_acc) == 40, "K3PDAM: the pointers");
static_assert(offsetof(struct k3q_k3pda_item, rows) == 48 && offsetof(struct k3q_k3pda_item, cols) == 52 &&
              offsetof(struct k3q_k3pda_item, block0) == 56, "K3PDAM: the integers");
extern "C" __global__ void k3q_k3pda_many(const struct k3q_k3pda_item *items, int n, unsigned *spread,
                                          unsigned long long *hits) {
    int b = (int)blockIdx.x, lo = 0, hi = n - 1;
    while (lo < hi) {   // the last item whose first block is at or before this one
        int mid = (lo + hi + 1) / 2;
        if (items[mid].block0 <= b) lo = mid;
        else hi = mid - 1;
    }
    const struct k3q_k3pda_item *it = items + lo;
    k3q_k3_body((const void *)it->bytes, 1, (const int16_t *)it->w_se, 0, (const int16_t *)it->x_se, it->rows, it->cols,
                (long long *)it->dots, (int32_t *)it->e_acc, spread, hits, (const uint32_t *)it->planes, b - it->block0);
}

// K22: the MLA cache's fixed-base KF19 stores: the machine's `mla_kv_store` (h_n heads of dn + dvh values: k_pass, v)
// and `encode_cache_row` (one head of kv_lora + d_rope values: c_kv, k_rot). `h_n` heads of dn + dvh values, head-major in
// dots / grids. Each value's exact dot is KF19-encoded onto a fixed base: `base_k` for the first dn of a head, `base_v`
// for the rest. Outputs: out_k[h·dn + d] and out_v[h·dvh + d]; `out_wide`, when not null, the out_k values widened to i64
// (a norm's input). The observations, into four words the caller zeroed (grid-strided over the values, a block's
// maxima reduced in shared memory, then one atomic each):
// - w[0], w[1]: the largest pre-clamp magnitude |dot|·2^grid of the k and of the v values, the machine's own
//   (double)|dot| scaled exactly (ldexp), as f64 bits. The magnitudes are non-negative doubles, whose bit patterns order
//   as unsigned integers, so atomicMax on the bits is the max; a row with no k (or v) value leaves its word 0;
// - w[2]: the saturations; w[3]: the stored values' largest magnitudes, k in its low 32 bits and v in its high 32.
extern "C" __global__ void k3q_kv_store(const long long *dots, const int32_t *grids, int h_n, int dn, int dvh, int base_k,
                                        int base_v, int32_t *out_k, int32_t *out_v, long long *out_wide,
                                        unsigned long long *w) {
    __shared__ unsigned long long fk_s[K3Q_THREADS], fv_s[K3Q_THREADS];
    __shared__ unsigned long long u_s[K3Q_THREADS];
    int t = threadIdx.x, wd = dn + dvh, n = h_n * wd, e = 0;
    unsigned long long fk = 0, fv = 0;
    unsigned km = 0, vm = 0;
    uint64_t s = 0;
    for (int i = (int)(blockIdx.x * blockDim.x) + t; i < n; i += (int)(gridDim.x * blockDim.x)) {
        int h = i / wd, d = i % wd;
        long long x = dots[i];
        int32_t g = grids[i];
        unsigned long long m = x < 0 ? (unsigned long long)0 - (unsigned long long)x : (unsigned long long)x;
        double mag = ldexp((double)m, g);
        unsigned long long bits = (unsigned long long)__double_as_longlong(mag);
        uint64_t s1 = 0;
        int k = d < dn;
        int32_t v = k3q_kf19_encode(k3q_from_i64(x), g, k ? base_k : base_v, &s1, &e);
        unsigned a = (unsigned)(v < 0 ? -v : v);
        if (k) {
            out_k[h * dn + d] = v;
            if (out_wide) out_wide[h * dn + d] = v;
            if (a > km) km = a;
            if (bits > fk) fk = bits;
        } else {
            out_v[h * dvh + (d - dn)] = v;
            if (a > vm) vm = a;
            if (bits > fv) fv = bits;
        }
        s += s1;
    }
    fk_s[t] = fk;
    fv_s[t] = fv;
    __syncthreads();
    for (int r = blockDim.x / 2; r > 0; r >>= 1) {
        if (t < r) {
            if (fk_s[t + r] > fk_s[t]) fk_s[t] = fk_s[t + r];
            if (fv_s[t + r] > fv_s[t]) fv_s[t] = fv_s[t + r];
        }
        __syncthreads();
    }
    if (t == 0) {
        if (fk_s[0]) atomicMax(&w[0], fk_s[0]);
        if (fv_s[0]) atomicMax(&w[1], fv_s[0]);
    }
    unsigned long long st = k3q_block_sum64(u_s, (unsigned long long)s);
    if (t == 0 && st) atomicAdd(&w[2], st);
    if (km) atomicMax((unsigned *)&w[3], km);
    if (vm) atomicMax((unsigned *)&w[3] + 1, vm);
}

// K23: the MLA gate, ops::sig_gate_q115 over n AF1 values (`vals`, the base at `base`): each value to Q6.9
// (k3q_q69_elem: to_fixed_i16 onto 2^-9, its saturations counted, the running pre-clamp |value| on 2^-9) and through
// the sigmoid LUT (`sig_t`: 65,536 u16 indexed by the Q6.9 value's bits) into `out`. Grid-strided over the values; into
// three words the caller zeroed: w[0] the saturations (atomicAdd), w[1] the largest pre-clamp magnitude capped at
// INT64_MAX (k3q_q69_amax_cap, as the machine's `min(i64::MAX)`; atomicMax), w[2] nonzero if a regrid failed.
extern "C" __global__ void k3q_sig_gate(const int32_t *vals, const int32_t *base, int n, const uint16_t *sig_t, uint16_t *out,
                                        unsigned long long *w) {
    __shared__ unsigned long long u_s[K3Q_THREADS], a_s[K3Q_THREADS];
    int t = threadIdx.x, e = base[0], err = 0;
    uint64_t sat = 0;
    k3q_i128 amax = {0, 0};
    for (int i = (int)(blockIdx.x * blockDim.x) + t; i < n; i += (int)(gridDim.x * blockDim.x)) {
        int16_t q;
        k3q_q69_elem(vals[i], e, &q, &sat, &amax, &err);
        out[i] = sig_t[(uint16_t)q];
    }
    a_s[t] = (unsigned long long)k3q_q69_amax_cap(amax);
    __syncthreads();
    for (int r = blockDim.x / 2; r > 0; r >>= 1) {
        if (t < r && a_s[t + r] > a_s[t]) a_s[t] = a_s[t + r];
        __syncthreads();
    }
    if (t == 0 && a_s[0]) atomicMax(&w[1], a_s[0]);
    unsigned long long st = k3q_block_sum64(u_s, (unsigned long long)sat);
    if (t == 0 && st) atomicAdd(&w[0], st);
    if (err) atomicMax((unsigned *)&w[2], 1u);
}

// K3PDAS: K3PDAM with its items derived on the card from the router's selection, so no table crosses the bus and the
// host does not read `sel` mid-layer. `table` holds, for each expert e of the layer and matrix m (w1, w3, w2), the
// resident tensor's codes, scale exponents and form at table[3·(3e + m)], [+1] and [+2] (nonzero: packed codes on
// the activation's planes, K3PDA's form; zero: doubled codes on the activation itself, K3A's).
// - Batch 1 (`which` 0): items 2s (w1) and 2s + 1 (w3) of slot s < k, `rows` rows of `cols` over the latent (its
//   planes `planes0`, its values `ahat0`) and scales `xse0`, into dots0 / eacc0 (w1) and dots1 / eacc1 (w3) at
//   s·opitch.
// - Batch 2 (`which` 1): item s (w2) over its own activation (planes at planes0 + s·3·(cols/4) words, values at
//   ahat0 + s·cols) and scales (xse0 + s·(cols/32)), into dots0 / eacc0 at s·opitch.
// `opitch` is `rows` for a whole matrix; for a card of a sharded backend, whose table holds its row slices, it is the
// whole matrix's rows when the outputs are the home card's vectors (the slice at their start).
// Every item has `rows` rows, so block b serves item b / bpi, its block b % bpi (bpi = ⌈rows / rows a block⌉): the
// block K3PDAM's search would find for the same items in this order. An id outside [0, n_experts) sets *errs and its
// blocks do nothing.
extern "C" __global__ void k3q_k3pda_sel(const unsigned long long *table, const int32_t *sel, int k, int n_experts, int which,
                                         int rows, int cols, int opitch, const uint32_t *planes0, const int32_t *ahat0,
                                         const int16_t *xse0, long long *dots0, int32_t *eacc0, long long *dots1, int32_t *eacc1,
                                         unsigned *spread, unsigned long long *hits, int *errs) {
    int per = (int)(blockDim.x / K3Q_WARP);
    int bpi = (rows + per - 1) / per;
    int item = (int)blockIdx.x / bpi, lb = (int)blockIdx.x % bpi;
    int s = which ? item : item / 2, m = which ? 2 : item % 2;
    if (s >= k) return; /* the same for the whole block */
    int e = sel[s];
    if (e < 0 || e >= n_experts) {
        if (threadIdx.x == 0) atomicOr(errs, 1);
        return;
    }
    const unsigned long long *te = table + 3 * (3 * (size_t)e + (size_t)m);
    int packed = te[2] != 0;
    const uint32_t *pl = !packed ? 0 : which ? planes0 + (size_t)s * 3 * (size_t)(cols / 4) : planes0;
    const int32_t *ah = packed ? 0 : which ? ahat0 + (size_t)s * (size_t)cols : ahat0;
    const int16_t *xs = which ? xse0 + (size_t)s * (size_t)(cols / 32) : xse0;
    long long *d = (m == 1 ? dots1 : dots0) + (size_t)s * (size_t)opitch;
    int32_t *ea = (m == 1 ? eacc1 : eacc0) + (size_t)s * (size_t)opitch;
    k3q_k3_body((const void *)(uintptr_t)te[0], packed, (const int16_t *)(uintptr_t)te[1], ah, xs, rows, cols, d, ea, spread,
                hits, pl, lb);
}

// K1C: K1 over T activations in one launch, with the accumulators in REGISTERS: a fixed four per thread, so ptxas
// keeps them in registers (32 in a local array take 256 bytes of stack frame: 2x slower than K1 x T, measured on an
// A100). Tile: 32 rows x 32 tokens a block, 256 threads; thread (row = tid mod 32,
// token base = (tid / 32) * 4). The k dimension is walked in 32-column chunks staged in shared memory; the weight
// row is read once per chunk and used by the thread's four tokens. Products are exact: q is i16, x is i32, the
// accumulator is i64 (the same bound as K1's).
#define K3Q_K1C_R 32
#define K3Q_K1C_T 32
#define K3Q_K1C_C 32
extern "C" __global__ void k3q_k1c_dense(const int16_t *q, const int32_t *x, int rows, int cols, int T, long long *dots) {
    __shared__ int16_t w_s[K3Q_K1C_R][K3Q_K1C_C + 1];
    __shared__ int32_t x_s[K3Q_K1C_T][K3Q_K1C_C + 1];
    int nrt = (rows + K3Q_K1C_R - 1) / K3Q_K1C_R;
    int r0 = (int)(blockIdx.x % (unsigned)nrt) * K3Q_K1C_R, k0 = (int)(blockIdx.x / (unsigned)nrt) * K3Q_K1C_T;
    int tid = threadIdx.x;
    if (tid >= K3Q_K1C_R * (K3Q_K1C_T / 4)) return;   // 32 rows x 8 token groups = 256 threads
    int r = tid & (K3Q_K1C_R - 1), tg = tid / K3Q_K1C_R;   // this thread's row and 4-token group
    long long a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int c0 = 0; c0 < cols; c0 += K3Q_K1C_C) {
        // Stage this chunk's weight tile and activation tile.
        for (int e = tid; e < K3Q_K1C_R * K3Q_K1C_C; e += blockDim.x) {
            int i = e / K3Q_K1C_C, c = e - i * K3Q_K1C_C;
            int rr = r0 + i, cc = c0 + c;
            w_s[i][c] = (rr < rows && cc < cols) ? q[(size_t)rr * (size_t)cols + (size_t)cc] : (int16_t)0;
        }
        for (int e = tid; e < K3Q_K1C_T * K3Q_K1C_C; e += blockDim.x) {
            int j = e / K3Q_K1C_C, c = e - j * K3Q_K1C_C;
            int kk = k0 + j, cc = c0 + c;
            x_s[j][c] = (kk < T && cc < cols) ? x[(size_t)kk * (size_t)cols + (size_t)cc] : 0;
        }
        __syncthreads();
        // Four fixed accumulators: the inner loop is unrolled so ptxas can keep them in registers.
        int j = 4 * tg;
        for (int c = 0; c < K3Q_K1C_C; c++) {
            long long w = (long long)w_s[r][c];
            a0 += w * (long long)x_s[j + 0][c];
            a1 += w * (long long)x_s[j + 1][c];
            a2 += w * (long long)x_s[j + 2][c];
            a3 += w * (long long)x_s[j + 3][c];
        }
        __syncthreads();
    }
    int rr = r0 + r;
    long long *out = dots + (size_t)(k0 + 4 * tg) * (size_t)rows + (size_t)rr;
    if (rr < rows) {
        int kk = k0 + 4 * tg;
        if (kk + 0 < T) out[0 * (size_t)rows] = a0;
        if (kk + 1 < T) out[1 * (size_t)rows] = a1;
        if (kk + 2 < T) out[2 * (size_t)rows] = a2;
        if (kk + 3 < T) out[3 * (size_t)rows] = a3;
    }
}


// K1D: K1C with the WHOLE token chunk inside the block. One block owns 32 rows and up to 128 tokens (8 warps, 16
// tokens a warp, 16 i64 accumulators a thread in registers), so the weight tile is read ONCE per chunk instead of
// ceil(T/32) times — K1C's measured limit at T = 128 (1.83 TMAC/s, 19 % of INT32 peak, 114 GB/s). Warp w handles
// tokens 16w..16w+15; a warp whose first token is past T skips its MAC loop uniformly (no divergence, the barriers
// stay). The activation tile is shared by every block and small enough to stay in L2.
#define K3Q_K1D_R 32
#define K3Q_K1D_T 128
#define K3Q_K1D_C 32
extern "C" __global__ void k3q_k1d_dense(const int16_t *q, const int32_t *x, int rows, int cols, int T, long long *dots) {
    __shared__ int16_t w_s[K3Q_K1D_R][K3Q_K1D_C + 1];
    __shared__ int32_t x_s[K3Q_K1D_T][K3Q_K1D_C + 1];
    int r0 = (int)blockIdx.x * K3Q_K1D_R;
    int tid = threadIdx.x;
    int r = tid & (K3Q_K1D_R - 1), warp = tid / K3Q_K1D_R;   // warp 0..7; this thread's row and token group
    int t0 = 16 * warp;
    int active = t0 < T;
    long long a[16];
    for (int j = 0; j < 16; j++) a[j] = 0;
    for (int c0 = 0; c0 < cols; c0 += K3Q_K1D_C) {
        for (int e = tid; e < K3Q_K1D_R * K3Q_K1D_C; e += blockDim.x) {
            int i = e / K3Q_K1D_C, c = e - i * K3Q_K1D_C;
            int rr = r0 + i, cc = c0 + c;
            w_s[i][c] = (rr < rows && cc < cols) ? q[(size_t)rr * (size_t)cols + (size_t)cc] : (int16_t)0;
        }
        for (int e = tid; e < K3Q_K1D_T * K3Q_K1D_C; e += blockDim.x) {
            int j = e / K3Q_K1D_C, c = e - j * K3Q_K1D_C;
            int kk = j, cc = c0 + c;
            x_s[j][c] = (kk < T && cc < cols) ? x[(size_t)kk * (size_t)cols + (size_t)cc] : 0;
        }
        __syncthreads();
        if (active) {
                    for (int c = 0; c < K3Q_K1D_C; c++) {
                long long w = (long long)w_s[r][c];
                            for (int j = 0; j < 16; j++) a[j] += w * (long long)x_s[t0 + j][c];
            }
        }
        __syncthreads();
    }
    int rr = r0 + r;
    if (rr < rows) {
            for (int j = 0; j < 16; j++)
            if (t0 + j < T) dots[(size_t)(t0 + j) * (size_t)rows + (size_t)rr] = a[j];
    }
}

// ---- K9: the KDA prep, from the projections to K6's and K8's inputs ----------------------------------

#define K3Q_K9_OBS 12

// One head's l2norm_q015_exact on the exact values in (plo, phi)[0..dk) on grid g, then (q_scale != 0) the q scale; the
// observations (renorm shift, −g2, s = 0) returned to every thread. The shared arrays are the caller's.
static __device__ void k3q_k9_l2(const unsigned long long *plo, const unsigned long long *phi, int dk, int g, long long q_scale,
                                 unsigned long long *lo_s, unsigned long long *hi_s, unsigned long long *s_sh, int16_t *out,
                                 uint64_t *round_sat, int *sh_out, int *neg_g2_out, int *zero_out, int *err) {
    int t = threadIdx.x;
    k3q_i128 am = {0, 0};
    for (int i = t; i < dk; i += blockDim.x) {
        k3q_i128 a = {plo[i], phi[i]};
        a = k3q_uabs(a);
        if (k3q_ucmp(a, am) > 0) am = a;
    }
    am = k3q_block_umax128(lo_s, hi_s, am);
    int bl = k3q_ubitlen(am);
    int sh = bl - 46 > 0 ? bl - 46 : 0;
    int g2 = g + sh;
    if (g > 0 || g < -120) *err = 1;
    k3q_i128 part = {0, 0};
    for (int i = t; i < dk; i += blockDim.x) {
        k3q_i128 x = {plo[i], phi[i]};
        k3q_i128 v = k3q_regrid(x, g, g2, err);
        int64_t s64 = (int64_t)v.lo;
        if (v.hi != (s64 < 0 ? ~(uint64_t)0 : 0)) *err = 1;
        uint64_t m = s64 < 0 ? (uint64_t)0 - (uint64_t)s64 : (uint64_t)s64;
        part = k3q_add(part, k3q_umul64(m, m));
        /* Reject a partial sum at the §11 bound, not only after the block sum. */
        if (part.hi >> 36) *err = 1;
    }
    k3q_i128 ss = k3q_block_sum128(lo_s, hi_s, part);
    if (t == 0) {
        k3q_i128 s = k3q_isqrt128(k3q_add(ss, k3q_l2_eps(g2, err)), err);
        s_sh[0] = s.lo;
        s_sh[1] = s.hi;
    }
    __syncthreads();
    k3q_i128 s = {s_sh[0], s_sh[1]};
    for (int i = t; i < dk; i += blockDim.x) {
        int16_t q = 0;
        if (!k3q_is_zero(s)) {
            k3q_i128 x = {plo[i], phi[i]};
            k3q_i128 v = k3q_regrid(x, g, g2, err);
            int64_t r = k3q_div_rne(v, s, 15, err);
            if (r < -32768 || r > 32767) {
                *round_sat += 1;
                r = r < 0 ? -32768 : 32767;
            }
            q = (int16_t)r;
            if (q_scale) q = k3q_q_scale(q, q_scale);
        }
        out[i] = q;
    }
    __syncthreads();
    *sh_out = sh;
    *neg_g2_out = -g2 > 0 ? -g2 : 0;
    *zero_out = k3q_is_zero(s);
}

// K9: one block a head, a channel a thread (dk <= the block). Per channel: the three conv windows read (oldest first:
// slots ring, ring+1, ring+2 mod 3) with the current projection; q and k by k3q_conv4_silu_exact into shared memory, v by
// k3q_conv4_silu_store; the current projection written over the oldest slot (each channel's own thread reads it first);
// z, α, the gate. Thread 0: β. Then the two head L2-norms (q with its scale). Per head K3Q_K9_OBS words: σ-domain clamps,
// kda_v saturations, L2 round saturations, the conv_preact_q69 and kda_v_preclamp maxima (capped), the renorm shift's and
// −g2's maxima, all-zero heads, af1_q69 saturations and its pre-clamp maximum (capped), |v|'s maximum. The new
// slot's bases are K9b's (a later launch: another block may still read the old base).
extern "C" __global__ void k3q_k9_kda_prep(int dk, int ring, const int32_t *cur, const int32_t *cur_base, int32_t *win,
                                           const int32_t *win_base, const int16_t *taps, int ew_q, int ew_k, int ew_v,
                                           const long long *zdots, const int32_t *zgrids, const int16_t *dt, int e_dt,
                                           const int16_t *exp_a, int branch_a, const long long *bdots, const int32_t *bgrids,
                                           const int32_t *gvals, const int32_t *gbase, long long q_scale,
                                           const uint16_t *sig, const uint16_t *expg, const int16_t *sp, const uint16_t *exp_t,
                                           uint16_t *alpha, uint16_t *beta, int16_t *qn, int16_t *kn, int32_t *v,
                                           long long *gate, unsigned long long *obs, int *errs) {
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS];
    __shared__ unsigned long long pq_lo[K3Q_THREADS], pq_hi[K3Q_THREADS], pk_lo[K3Q_THREADS], pk_hi[K3Q_THREADS];
    __shared__ unsigned long long s_sh[2];
    size_t h = blockIdx.x;
    size_t d = (size_t)gridDim.x * (size_t)dk;
    int t = threadIdx.x, err = 0;
    if (dk > (int)blockDim.x) {
        if (t == 0) atomicOr(&errs[h], 1);
        return;
    }
    int slot[3] = {ring % 3, (ring + 1) % 3, (ring + 2) % 3};
    int32_t e[3][4];
    for (int p = 0; p < 3; p++) {
        for (int i = 0; i < 3; i++) e[p][i] = win_base[p * 3 + slot[i]];
        e[p][3] = cur_base[p];
    }
    int ew[3] = {ew_q, ew_k, ew_v};
    uint64_t lut = 0, vsat = 0, rsat = 0, q69sat = 0;
    k3q_i128 amax_pre = {0, 0}, amax_store = {0, 0}, g_amax = {0, 0}, vstored = {0, 0};
    for (int j = t; j < dk; j += blockDim.x) {
        size_t c = h * (size_t)dk + j;
        int32_t v4[3][4];
        for (int p = 0; p < 3; p++) {
            for (int i = 0; i < 3; i++) v4[p][i] = win[((size_t)p * 3 + slot[i]) * d + c];
            v4[p][3] = cur[(size_t)p * d + c];
        }
        k3q_i128 q69;
        k3q_i128 pq = k3q_conv4_silu_exact(v4[0], e[0], taps + 4 * c, ew[0], sig, &lut, &q69, &err);
        k3q_i128 pk = k3q_conv4_silu_exact(v4[1], e[1], taps + 4 * d + 4 * c, ew[1], sig, &lut, &q69, &err);
        pq_lo[j] = pq.lo;
        pq_hi[j] = pq.hi;
        pk_lo[j] = pk.lo;
        pk_hi[j] = pk.hi;
        int32_t vv = k3q_conv4_silu_store(v4[2], e[2], taps + 8 * d + 4 * c, ew[2], sig, &lut, &vsat, &amax_pre, &amax_store, &err);
        v[c] = vv;
        k3q_i128 va = k3q_uabs(k3q_from_i64(vv));
        if (k3q_ucmp(va, vstored) > 0) vstored = va;
        for (int p = 0; p < 3; p++) win[((size_t)p * 3 + slot[0]) * d + c] = v4[p][3];
        int16_t z = k3q_kda_z9((int64_t)zdots[c], zgrids[c], dt[c], e_dt, &lut, &err);
        alpha[c] = k3q_kda_alpha(z, exp_a[h], branch_a, sig, expg, sp, exp_t, &lut);
        int16_t g9;
        k3q_q69_elem(gvals[c], gbase[0], &g9, &q69sat, &g_amax, &err);
        gate[c] = (long long)sig[(uint16_t)g9];
    }
    if (t == 0) beta[h] = k3q_kda_beta((int64_t)bdots[h], bgrids[h], sig, &lut, &err);
    __syncthreads();
    int gmin[2];
    for (int p = 0; p < 2; p++) {
        int m = e[p][0];
        for (int i = 1; i < 4; i++) m = e[p][i] < m ? e[p][i] : m;
        gmin[p] = m + ew[p] - 15;
    }
    int shq, ngq, zq, shk, ngk, zk;
    k3q_k9_l2(pq_lo, pq_hi, dk, gmin[0], q_scale, lo_s, hi_s, s_sh, qn + h * dk, &rsat, &shq, &ngq, &zq, &err);
    k3q_k9_l2(pk_lo, pk_hi, dk, gmin[1], 0, lo_s, hi_s, s_sh, kn + h * dk, &rsat, &shk, &ngk, &zk, &err);
    unsigned long long w[4];
    w[0] = k3q_block_sum64(lo_s, (unsigned long long)lut);
    w[1] = k3q_block_sum64(lo_s, (unsigned long long)vsat);
    w[2] = k3q_block_sum64(lo_s, (unsigned long long)rsat);
    w[3] = k3q_block_sum64(lo_s, (unsigned long long)q69sat);
    k3q_i128 m0 = k3q_block_umax128(lo_s, hi_s, amax_pre);
    k3q_i128 m1 = k3q_block_umax128(lo_s, hi_s, amax_store);
    k3q_i128 m2 = k3q_block_umax128(lo_s, hi_s, g_amax);
    k3q_i128 m3 = k3q_block_umax128(lo_s, hi_s, vstored);
    if (t == 0) {
        unsigned long long *o = obs + h * K3Q_K9_OBS;
        o[0] = w[0];
        o[1] = w[1];
        o[2] = w[2];
        o[3] = (unsigned long long)k3q_amax_cap(m0);
        o[4] = (unsigned long long)k3q_amax_cap(m1);
        o[5] = (unsigned long long)(shq > shk ? shq : shk);
        o[6] = (unsigned long long)(ngq > ngk ? ngq : ngk);
        o[7] = (unsigned long long)(zq + zk);
        o[8] = w[3];
        o[9] = (unsigned long long)k3q_amax_cap(m2);
        o[10] = (unsigned long long)k3q_amax_cap(m3);
        o[11] = 0;
    }
    if (err) atomicOr(&errs[h], 1);
}

// K9b: the new window slot's bases (the current projections' AF1 bases), after K9 has read the old ones.
extern "C" __global__ void k3q_k9b_window_bases(int ring, const int32_t *cur_base, int32_t *win_base) {
    if (blockIdx.x == 0 && threadIdx.x < 3) win_base[threadIdx.x * 3 + ring % 3] = cur_base[threadIdx.x];
}

// ---- K11 / K12: the AttnRes mix and the residual add -------------------------------------

// K11: ONE mix (Model::mix), one block: per entry the Σx² and Σx·w block sums, the score (thread 0); the softmax
// numerators (thread 0); each output element's aggregate and sat32. obs[0]: p_grid_sat; obs[1]: σ-domain clamps.
extern "C" __global__ void k3q_k11_mix(const long long *entries, int nent, int n, const int16_t *w, int e_w,
                                       unsigned long long den, const uint16_t *exp_t, long long *out,
                                       unsigned long long *obs, int *errs) {
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS];
    __shared__ long long scores[K3Q_MIX_MAX];
    __shared__ uint16_t ehat[K3Q_MIX_MAX];
    __shared__ long long den_s;
    int t = threadIdx.x, err = 0;
    if (nent < 1 || nent > K3Q_MIX_MAX) {
        if (t == 0) atomicOr(errs, 1);
        return;
    }
    for (int i = 0; i < nent; i++) {
        k3q_i128 ss = {0, 0}, dot = {0, 0};
        k3q_mix_parts((const int64_t *)entries + (size_t)i * n, w, t, n, blockDim.x, &ss, &dot);
        ss = k3q_block_sum128(lo_s, hi_s, ss);
        dot = k3q_block_sum128(lo_s, hi_s, dot);
        if (t == 0) scores[i] = k3q_mix_score(ss, dot, n, K3Q_P_GRID, e_w, (uint64_t)den, &err);
    }
    __syncthreads();
    if (t == 0) {
        uint64_t clamp = 0;
        den_s = k3q_softmax_num((const int64_t *)scores, nent, -10, exp_t, ehat, &clamp, &err);
        obs[1] = clamp;
        if (den_s <= 0) err = 1;
    }
    __syncthreads();
    uint64_t sat = 0;
    if (den_s > 0)
        for (int j = t; j < n; j += blockDim.x)
            out[j] = k3q_mix_out(ehat, (const int64_t *)entries, nent, n, j, den_s, &sat, &err);
    unsigned long long st = k3q_block_sum64(lo_s, (unsigned long long)sat);
    if (t == 0) obs[0] = st;
    if (err) atomicOr(errs, 1);
}

// K11M: the mix (K11) over G blocks, in three launches, for the hidden-width mixes K11 ran on ONE block.
// Pass 1: each block's partial Σx² and Σx·w of every entry over its slice (K2M's slices), at part[4·(i·G + b) ..]
// (ss lo, hi, dot lo, hi; the dot's sum is mod 2^128, as K11's block sum). Pass 2 (one block): entry i's G partials
// summed and its score; thread 0 the softmax numerators and their sum, written to mw (ehat at mw[0 .. nent), the sum at
// mw[K3Q_MIX_MAX]), obs[1] the clamps, obs[0] ZEROED for pass 3. Pass 3: the elements over the G blocks, each block's
// saturations added to obs[0]. Every sum is exact and order-free, so the result does not depend on G.
// A per-vector argument of a batched kernel: vector v's at the base plus v times its stride in BYTES (a
// chunk's rows, bases and observation words sit at uniform strides, so no argument table is written per launch).
#define K3Q_VEC(T, base, v, stride) ((T)((const char *)(base) + (size_t)(v) * (size_t)(stride)))
static __device__ void k3q_k11m_parts_at(const long long *entries, int nent, int n, const int16_t *w, int G,
                                         unsigned long long *part, int *errs, int bi) {
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS];
    int t = threadIdx.x, lo, hi;
    if (nent < 1 || nent > K3Q_MIX_MAX) {
        if (t == 0) atomicOr(errs, 1);
        return;
    }
    k3q_k2m_slice(n, G, bi, &lo, &hi);
    for (int i = 0; i < nent; i++) {
        k3q_i128 ss = {0, 0}, dot = {0, 0};
        if (lo < hi) k3q_mix_parts((const int64_t *)entries + (size_t)i * n + lo, w + lo, t, hi - lo, blockDim.x, &ss, &dot);
        ss = k3q_block_sum128(lo_s, hi_s, ss);
        dot = k3q_block_sum128(lo_s, hi_s, dot);
        if (t == 0) {
            size_t q = 4 * ((size_t)i * G + bi);
            part[q] = ss.lo;
            part[q + 1] = ss.hi;
            part[q + 2] = dot.lo;
            part[q + 3] = dot.hi;
        }
    }
}

static __device__ void k3q_k11m_score_at(int nent, int n, int e_w, unsigned long long den, const uint16_t *exp_t, int G,
                                         const unsigned long long *part, long long *mw, unsigned long long *obs, int *errs) {
    __shared__ long long scores[K3Q_MIX_MAX];
    __shared__ uint16_t ehat[K3Q_MIX_MAX];
    int t = threadIdx.x, err = 0;
    if (nent < 1 || nent > K3Q_MIX_MAX) return;   /* pass 1 flagged it */
    for (int i = t; i < nent; i += blockDim.x) {
        k3q_i128 ss = {0, 0}, dot = {0, 0};
        for (int b = 0; b < G; b++) {
            size_t q = 4 * ((size_t)i * G + b);
            k3q_i128 a = {part[q], part[q + 1]}, d = {part[q + 2], part[q + 3]};
            ss = k3q_add(ss, a);
            dot = k3q_add(dot, d);
        }
        scores[i] = k3q_mix_score(ss, dot, n, K3Q_P_GRID, e_w, (uint64_t)den, &err);
    }
    __syncthreads();
    if (t == 0) {
        uint64_t clamp = 0;
        int64_t d = k3q_softmax_num((const int64_t *)scores, nent, -10, exp_t, ehat, &clamp, &err);
        for (int i = 0; i < nent; i++) mw[i] = ehat[i];
        mw[K3Q_MIX_MAX] = d;
        obs[0] = 0;
        obs[1] = clamp;
        if (d <= 0) err = 1;
    }
    if (err) atomicOr(errs, 1);
}

static __device__ void k3q_k11m_out_at(const long long *entries, int nent, int n, int G, const long long *mw, long long *out,
                                       unsigned long long *obs, int *errs, int bi) {
    __shared__ unsigned long long u_s[K3Q_THREADS];
    __shared__ uint16_t ehat[K3Q_MIX_MAX];
    int t = threadIdx.x, lo, hi, err = 0;
    if (nent < 1 || nent > K3Q_MIX_MAX) return;   /* pass 1 flagged it */
    k3q_k2m_slice(n, G, bi, &lo, &hi);
    for (int i = t; i < nent; i += blockDim.x) ehat[i] = (uint16_t)mw[i];
    __syncthreads();
    int64_t den = mw[K3Q_MIX_MAX];
    uint64_t sat = 0;
    if (den > 0)
        for (int j = lo + t; j < hi; j += blockDim.x)
            out[j] = k3q_mix_out(ehat, (const int64_t *)entries, nent, n, j, den, &sat, &err);
    unsigned long long st = k3q_block_sum64(u_s, (unsigned long long)sat);
    if (t == 0 && st) atomicAdd(&obs[0], st);
    if (err) atomicOr(errs, 1);
}

extern "C" __global__ void k3q_k11m_parts(const long long *entries, int nent, int n, const int16_t *w, int G,
                                          unsigned long long *part, int *errs) {
    k3q_k11m_parts_at(entries, nent, n, w, G, part, errs, (int)blockIdx.x);
}
extern "C" __global__ void k3q_k11m_score(int nent, int n, int e_w, unsigned long long den, const uint16_t *exp_t, int G,
                                          const unsigned long long *part, long long *mw, unsigned long long *obs, int *errs) {
    k3q_k11m_score_at(nent, n, e_w, den, exp_t, G, part, mw, obs, errs);
}
extern "C" __global__ void k3q_k11m_out(const long long *entries, int nent, int n, int G, const long long *mw, long long *out,
                                        unsigned long long *obs, int *errs) {
    k3q_k11m_out_at(entries, nent, n, G, mw, out, obs, errs, (int)blockIdx.x);
}

// K11MB: K11M over `vecs` vectors in the same three launches, as K13MB: vector v = blockIdx.x / G in the
// two passes over the elements (vecs·G blocks), a block a vector in the score pass; each argument at its base plus v
// times its byte stride (a stride of 0 shares one: the mix's weight).
extern "C" __global__ void k3q_k11mb_parts(const long long *entries, long long ens, int nent, int n, const int16_t *w, long long wsr, int G,
                                           unsigned long long *part, long long ps, int *errs, long long es) {
    unsigned v = blockIdx.x / (unsigned)G;
    k3q_k11m_parts_at(K3Q_VEC(const long long *, entries, v, ens), nent, n, K3Q_VEC(const int16_t *, w, v, wsr), G,
                      K3Q_VEC(unsigned long long *, part, v, ps), K3Q_VEC(int *, errs, v, es), (int)(blockIdx.x % (unsigned)G));
}
extern "C" __global__ void k3q_k11mb_score(int nent, int n, int e_w, unsigned long long den, const uint16_t *exp_t, int G,
                                           const unsigned long long *part, long long ps, long long *mw, long long mws,
                                           unsigned long long *obs, long long os, int *errs, long long es) {
    unsigned v = blockIdx.x;
    k3q_k11m_score_at(nent, n, e_w, den, exp_t, G, K3Q_VEC(const unsigned long long *, part, v, ps), K3Q_VEC(long long *, mw, v, mws),
                      K3Q_VEC(unsigned long long *, obs, v, os), K3Q_VEC(int *, errs, v, es));
}
extern "C" __global__ void k3q_k11mb_out(const long long *entries, long long ens, int nent, int n, int G, const long long *mw, long long mws,
                                         long long *out, long long outs, unsigned long long *obs, long long os, int *errs, long long es) {
    unsigned v = blockIdx.x / (unsigned)G;
    k3q_k11m_out_at(K3Q_VEC(const long long *, entries, v, ens), nent, n, G, K3Q_VEC(const long long *, mw, v, mws),
                    K3Q_VEC(long long *, out, v, outs), K3Q_VEC(unsigned long long *, obs, v, os), K3Q_VEC(int *, errs, v, es),
                    (int)(blockIdx.x % (unsigned)G));
}

// K12: the residual add dst = src + regrid(a, a's base, P) with sat32 over n elements (zero_first: from 0, af1_to_p; src
// may equal dst), grid-strided over the blocks. Per block: obs[2b] p_grid_sat, obs[2b + 1] the |p| maximum (attnres_p).
static __device__ void k3q_k12_at(const long long *src, long long *p, const int32_t *a, const int32_t *a_base, int n, int zero_first,
                                  unsigned long long *obs, int *errs, int b, int G) {
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS];
    int t = threadIdx.x, err = 0;
    uint64_t sat = 0;
    k3q_i128 amax = {0, 0};
    int ea = a_base[0];
    for (size_t j = (size_t)b * blockDim.x + t; j < (size_t)n; j += (size_t)G * blockDim.x) {
        int64_t c = k3q_add_af1_p(zero_first ? 0 : (int64_t)src[j], a[j], ea, &sat, &err);
        p[j] = c;
        k3q_i128 m = k3q_uabs(k3q_from_i64(c));
        if (k3q_ucmp(m, amax) > 0) amax = m;
    }
    unsigned long long st = k3q_block_sum64(lo_s, (unsigned long long)sat);
    k3q_i128 am = k3q_block_umax128(lo_s, hi_s, amax);
    if (t == 0) {
        obs[2 * b] = st;
        obs[2 * b + 1] = am.lo;
    }
    if (err) atomicOr(errs, 1);
}
extern "C" __global__ void k3q_k12_add_af1_p(const long long *src, long long *p, const int32_t *a, const int32_t *a_base, int n,
                                             int zero_first, unsigned long long *obs, int *errs) {
    k3q_k12_at(src, p, a, a_base, n, zero_first, obs, errs, (int)blockIdx.x, (int)gridDim.x);
}
// K12B: K12 over `vecs` vectors in ONE launch of vecs·G blocks; vector v = blockIdx.x / G, each of its
// arguments at its base plus v times its byte stride, its blocks K12's blocks 0..G.
extern "C" __global__ void k3q_k12b_add_af1_p(const long long *src, long long ss, long long *p, long long ps, const int32_t *a,
                                              long long as, const int32_t *a_base, long long bs, int n, int zero_first,
                                              unsigned long long *obs, long long os, int *errs, long long es, int G) {
    unsigned v = blockIdx.x / (unsigned)G;
    k3q_k12_at(K3Q_VEC(const long long *, src, v, ss), K3Q_VEC(long long *, p, v, ps), K3Q_VEC(const int32_t *, a, v, as),
               K3Q_VEC(const int32_t *, a_base, v, bs), n, zero_first, K3Q_VEC(unsigned long long *, obs, v, os),
               K3Q_VEC(int *, errs, v, es), (int)(blockIdx.x % (unsigned)G), G);
}

// ---- K13 / K14 / K15: the router, the aggregation, the tail's combination ----------------

// K13: the router, one block. Each expert's score (σ of its gate dot), then each expert's rank by score + bias (ties to the
// lower index; a thread an expert, independent), the k selected written at their ranks; thread 0 the weights. r is
// written too (the trace's). obs[0]: σ-domain clamps.
extern "C" __global__ void k3q_k13_router(const long long *dots, const int32_t *grids, const long long *bias, int n, int k,
                                          int renorm, const uint16_t *sig, long long *r, int32_t *sel, long long *w,
                                          unsigned long long *obs, int *errs) {
    __shared__ unsigned long long u_s[K3Q_THREADS];
    int t = threadIdx.x, err = 0;
    uint64_t clamp = 0;
    for (int i = t; i < n; i += blockDim.x) r[i] = k3q_router_score((int64_t)dots[i], grids[i], sig, &clamp, &err);
    __syncthreads();
    for (int i = t; i < n; i += blockDim.x) {
        int rank = k3q_router_rank((const int64_t *)r, (const int64_t *)bias, n, i);
        if (rank < k) sel[rank] = i;
    }
    __syncthreads();
    if (t == 0) k3q_router_weights((const int64_t *)r, sel, k, renorm, (int64_t *)w, &err);
    unsigned long long c = k3q_block_sum64(u_s, (unsigned long long)clamp);
    if (t == 0) obs[0] = c;
    if (err) atomicOr(errs, 1);
}

// K13M: the router (K13) over G blocks, three launches. Pass 1: the scores, grid-strided over every
// block's threads; each block's clamp count at part[b]. Pass 2: the ranks, an expert a thread over all the blocks (each
// rank is independent of the others), sel[rank] = i for rank < k. Pass 3 (one thread): the weights, and obs[0] the sum
// of the G clamp counts.
static __device__ void k3q_k13m_score_at(const long long *dots, const int32_t *grids, int n, const uint16_t *sig, long long *r,
                                         unsigned long long *part, int *errs, int bi, int G) {
    __shared__ unsigned long long u_s[K3Q_THREADS];
    int t = threadIdx.x, err = 0;
    uint64_t clamp = 0;
    for (int i = bi * (int)blockDim.x + t; i < n; i += G * (int)blockDim.x)
        r[i] = k3q_router_score((int64_t)dots[i], grids[i], sig, &clamp, &err);
    unsigned long long c = k3q_block_sum64(u_s, (unsigned long long)clamp);
    if (t == 0) part[bi] = c;
    if (err) atomicOr(errs, 1);
}
extern "C" __global__ void k3q_k13m_score(const long long *dots, const int32_t *grids, int n, const uint16_t *sig, long long *r,
                                          unsigned long long *part, int *errs) {
    k3q_k13m_score_at(dots, grids, n, sig, r, part, errs, (int)blockIdx.x, (int)gridDim.x);
}

static __device__ void k3q_k13m_rank_at(const long long *r, const long long *bias, int n, int k, int32_t *sel, int bi, int G) {
    for (int i = bi * (int)blockDim.x + (int)threadIdx.x; i < n; i += G * (int)blockDim.x) {
        int rank = k3q_router_rank((const int64_t *)r, (const int64_t *)bias, n, i);
        if (rank < k) sel[rank] = i;
    }
}
extern "C" __global__ void k3q_k13m_rank(const long long *r, const long long *bias, int n, int k, int32_t *sel) {
    k3q_k13m_rank_at(r, bias, n, k, sel, (int)blockIdx.x, (int)gridDim.x);
}

static __device__ void k3q_k13m_weights_at(const long long *r, const int32_t *sel, int k, int renorm, int G,
                                           const unsigned long long *part, long long *w, unsigned long long *obs, int *errs) {
    int err = 0;
    k3q_router_weights((const int64_t *)r, sel, k, renorm, (int64_t *)w, &err);
    unsigned long long c = 0;
    for (int b = 0; b < G; b++) c += part[b];
    obs[0] = c;
    if (err) atomicOr(errs, 1);
}
extern "C" __global__ void k3q_k13m_weights(const long long *r, const int32_t *sel, int k, int renorm, int G,
                                            const unsigned long long *part, long long *w, unsigned long long *obs, int *errs) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    k3q_k13m_weights_at(r, sel, k, renorm, G, part, w, obs, errs);
}

// K13F: K13M in ONE launch of ONE block. It computes the scores (into r, and the keys r + bias into shared memory), the
// selection ranked in two stages, and the weights. Each expert's grid is e_rows[i] + *gbase (the gate's row exponents and
// its input's base), so no `grids_from_base` launch comes first.
// - Stage 1 ranks each expert within its group of gs = ⌈n / 8⌉ (k3q_router_rank's order: the key descending, ties to the
//   lower index). The experts whose group rank is below k are the candidates, at most 8·k.
// - Stage 2 ranks each candidate among the candidates; sel[rank] for rank < k.
// - The order is strict and total. For an expert in the global top k, every expert above it is in the global top k,
//   hence in its own group's top k, hence a candidate. So a top-k expert's candidate rank is its global rank, and any
//   other candidate ranks k or more.
// - K3.1: 8·112² + 128² = 116,736 comparisons, against K13M's 896² = 802,816.
// The bounds (n <= K3Q_K13F_NMAX, k <= K3Q_K13F_KMAX) are the caller's (CudaDevice takes K13M beyond them).
#define K3Q_K13F_NMAX 1024
#define K3Q_K13F_KMAX 32
#define K3Q_K13F_GROUPS 8
extern "C" __global__ void k3q_k13f(const long long *dots, const int32_t *e_rows, const int32_t *gbase, int n,
                                    const long long *bias, int k, int renorm, const uint16_t *sig, long long *r, int32_t *sel,
                                    long long *w, unsigned long long *obs, int *errs) {
    __shared__ long long key_s[K3Q_K13F_NMAX];
    __shared__ int cand_s[K3Q_K13F_GROUPS * K3Q_K13F_KMAX];
    __shared__ unsigned long long u_s[K3Q_THREADS];
    int t = threadIdx.x, err = 0;
    int32_t gb = *gbase;
    uint64_t clamp = 0;
    for (int i = t; i < n; i += blockDim.x) {
        long long ri = (long long)k3q_router_score((int64_t)dots[i], e_rows[i] + gb, sig, &clamp, &err);
        r[i] = ri;
        key_s[i] = ri + bias[i];
    }
    int nc = K3Q_K13F_GROUPS * k;
    for (int c = t; c < nc; c += blockDim.x) cand_s[c] = -1;
    unsigned long long cl = k3q_block_sum64(u_s, (unsigned long long)clamp); /* its barriers also order key_s, cand_s */
    if (t == 0) obs[0] = cl;
    int gs = (n + K3Q_K13F_GROUPS - 1) / K3Q_K13F_GROUPS;
    for (int i = t; i < n; i += blockDim.x) {
        int lo = (i / gs) * gs, hi = lo + gs < n ? lo + gs : n, rank = 0;
        long long key = key_s[i];
        for (int j = lo; j < hi; j++) {
            long long kj = key_s[j];
            if (kj > key || (kj == key && j < i)) rank++;
        }
        if (rank < k) cand_s[(i / gs) * k + rank] = i;
    }
    __syncthreads();
    for (int c = t; c < nc; c += blockDim.x) {
        int i = cand_s[c];
        if (i < 0) continue;
        long long key = key_s[i];
        int rank = 0;
        for (int c2 = 0; c2 < nc; c2++) {
            int j = cand_s[c2];
            if (j < 0) continue;
            long long kj = key_s[j];
            if (kj > key || (kj == key && j < i)) rank++;
        }
        if (rank < k) sel[rank] = i;
    }
    __syncthreads();
    if (t == 0) k3q_router_weights((const int64_t *)r, sel, k, renorm, (int64_t *)w, &err);
    if (err) atomicOr(errs, 1);
}

// K13MB: K13M over `vecs` vectors in the same three launches, as K12B: vector v = blockIdx.x / G in the
// score and rank passes (vecs·G blocks), a block a vector in the weights pass; each argument at its base plus v times its
// byte stride (a stride of 0 shares an argument: the chunk's row grids and bias are every token's).
extern "C" __global__ void k3q_k13mb_score(const long long *dots, long long ds, const int32_t *grids, long long gs, int n,
                                           const uint16_t *sig, long long *r, long long rs, unsigned long long *part, long long ps,
                                           int *errs, long long es, int G) {
    unsigned v = blockIdx.x / (unsigned)G;
    k3q_k13m_score_at(K3Q_VEC(const long long *, dots, v, ds), K3Q_VEC(const int32_t *, grids, v, gs), n, sig,
                      K3Q_VEC(long long *, r, v, rs), K3Q_VEC(unsigned long long *, part, v, ps), K3Q_VEC(int *, errs, v, es),
                      (int)(blockIdx.x % (unsigned)G), G);
}
extern "C" __global__ void k3q_k13mb_rank(const long long *r, long long rs, const long long *bias, long long bs, int n, int k,
                                          int32_t *sel, long long ss, int G) {
    unsigned v = blockIdx.x / (unsigned)G;
    k3q_k13m_rank_at(K3Q_VEC(const long long *, r, v, rs), K3Q_VEC(const long long *, bias, v, bs), n, k,
                     K3Q_VEC(int32_t *, sel, v, ss), (int)(blockIdx.x % (unsigned)G), G);
}
extern "C" __global__ void k3q_k13mb_weights(const long long *r, long long rs, const int32_t *sel, long long ss, int k, int renorm,
                                             int G, const unsigned long long *part, long long ps, long long *w, long long ws,
                                             unsigned long long *obs, long long os, int *errs, long long es) {
    if (threadIdx.x != 0) return;
    unsigned v = blockIdx.x;
    k3q_k13m_weights_at(K3Q_VEC(const long long *, r, v, rs), K3Q_VEC(const int32_t *, sel, v, ss), k, renorm, G,
                        K3Q_VEC(const unsigned long long *, part, v, ps), K3Q_VEC(long long *, w, v, ws),
                        K3Q_VEC(unsigned long long *, obs, v, os), K3Q_VEC(int *, errs, v, es));
}

// The shared body of K14 and K15: the floor from the operands' bases over the NONZERO operands, each element's exact
// aligned weighted sum, its AF1 store on `floor + g_off` (the zero vector on grid 0 when every operand is zero and
// zero_grid0), and the observations. obs: [0] right alignments, [1] store saturations, [2..3] |acc| max lo/hi, [4] base
// (as i32), [5] g_top − g_min, [6] the accumulator's bit length, [7] 1 if every operand was zero, [8] the store grid g (as
// i32: the af1_store observation's scale).
static __device__ void k3q_agg_body(const long long *w, const int32_t *vals, const int32_t *bases, int k, int dim, int g_off,
                                    int zero_grid0, k3q_i128 *acc, int32_t *out, unsigned long long *obs, int *errs) {
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS];
    __shared__ int nz_s[K3Q_MIX_MAX];
    __shared__ int32_t base_s;
    int t = threadIdx.x, err = 0;
    if (k > K3Q_MIX_MAX) {
        if (t == 0) atomicOr(errs, 1);
        return;
    }
    for (int i = 0; i < k; i++) {
        unsigned long long any = 0;
        for (int j = t; j < dim; j += blockDim.x) any |= vals[(size_t)i * dim + j] != 0;
        any = k3q_block_sum64(lo_s, any);
        if (t == 0) nz_s[i] = any != 0;
    }
    __syncthreads();
    int32_t gmin = 0, gtop = 0;
    int none;
    int32_t floor = k3q_agg_floor(bases, nz_s, k, &gmin, &gtop, &none);
    int g = (none && zero_grid0) ? 0 : floor + g_off;
    uint64_t clamp = 0;
    k3q_i128 am = {0, 0};
    for (int j = t; j < dim; j += blockDim.x) {
        acc[j] = k3q_agg_elem((const int64_t *)w, vals, bases, k, dim, j, floor, &clamp, &err);
        k3q_i128 m = k3q_uabs(acc[j]);
        if (k3q_ucmp(m, am) > 0) am = m;
    }
    am = k3q_block_umax128(lo_s, hi_s, am);
    if (t == 0) base_s = k3q_is_zero(am) ? K3Q_AF1_ZERO_BASE : k3q_af1_base(am, g);
    __syncthreads();
    uint64_t sat = 0;
    for (int j = t; j < dim; j += blockDim.x)
        out[j] = k3q_is_zero(am) ? 0 : k3q_kf19_encode(acc[j], g, base_s, &sat, &err);
    unsigned long long c = k3q_block_sum64(lo_s, (unsigned long long)clamp);
    unsigned long long st = k3q_block_sum64(lo_s, (unsigned long long)sat);
    if (t == 0) {
        obs[0] = c;
        obs[1] = st;
        obs[2] = am.lo;
        obs[3] = am.hi;
        obs[4] = (unsigned long long)(uint32_t)base_s;
        obs[5] = (unsigned long long)(uint32_t)(gtop - gmin);
        obs[6] = (unsigned long long)k3q_ubitlen(am);
        obs[7] = (unsigned long long)none;
        obs[8] = (unsigned long long)(uint32_t)g;
    }
    if (err) atomicOr(errs, 1);
}

// K14: the MoE aggregation (ops::moe_aggregate), one block: k experts' AF1 outputs (k × dim, bases) with their Q1.15
// weights; stored on floor − 15 (the zero vector on grid 0 when every output is zero). `acc` is dim i128 of scratch.
extern "C" __global__ void k3q_k14_moe_aggregate(const long long *w, const int32_t *vals, const int32_t *bases, int k, int dim,
                                                 k3q_i128 *acc, int32_t *out, unsigned long long *obs, int *errs) {
    k3q_agg_body(w, vals, bases, k, dim, -15, 1, acc, out, obs, errs);
}

// K15: the tail's combination (ops::moe_combine), one block: routed and shared (2 × dim, entry-major; their two bases),
// unit weights, stored on the floor.
extern "C" __global__ void k3q_k15_moe_combine(const long long *unit_w, const int32_t *vals, const int32_t *bases, int dim,
                                               k3q_i128 *acc, int32_t *out, unsigned long long *obs, int *errs) {
    k3q_agg_body(unit_w, vals, bases, 2, dim, 0, 0, acc, out, obs, errs);
}

// K14M / K15M: the MoE aggregation and the tail's combination (k3q_agg_body) over G blocks, in three
// launches, for the vectors K14 / K15 ran on ONE block. Pass 1: each block's per-entry "any nonzero" flags over its slice
// (K2M's slices) at nzp[b·K3Q_MIX_MAX + i]. Pass 2: every block ORs ALL G flags (the same floor in every block by
// construction); its slice's accumulators into acc; its clamps and its |acc| maximum at part[3b ..]; block 0 zeroes
// obs[1]. Pass 3: every block reduces the G maxima and clamps (the same base in every block), stores its slice (KF19)
// and adds its saturations to obs[1]; block 0 writes the other words (K14's layout). Every reduction is exact and
// order-free, so the result does not depend on G.
static __device__ void k3q_aggm_nz_at(const int32_t *vals, int k, int dim, int G, int *nzp, int *errs, int bi) {
    __shared__ unsigned long long u_s[K3Q_THREADS];
    int t = threadIdx.x, lo, hi;
    if (k < 1 || k > K3Q_MIX_MAX) {
        if (t == 0 && bi == 0) atomicOr(errs, 1);
        return;
    }
    k3q_k2m_slice(dim, G, bi, &lo, &hi);
    for (int i = 0; i < k; i++) {
        unsigned long long any = 0;
        for (int j = lo + t; j < hi; j += blockDim.x) any |= vals[(size_t)i * dim + j] != 0;
        any = k3q_block_sum64(u_s, any);
        if (t == 0) nzp[bi * K3Q_MIX_MAX + i] = any != 0;
    }
}

static __device__ int32_t k3q_aggm_floor(const int32_t *bases, int k, int G, const int *nzp, int32_t *gmin, int32_t *gtop,
                                         int *none) {
    int nz[K3Q_MIX_MAX];
    for (int i = 0; i < k; i++) {
        nz[i] = 0;
        for (int b = 0; b < G; b++) nz[i] |= nzp[b * K3Q_MIX_MAX + i];
    }
    return k3q_agg_floor(bases, nz, k, gmin, gtop, none);
}

static __device__ void k3q_aggm_acc_at(const long long *w, const int32_t *vals, const int32_t *bases, int k, int dim, int G,
                                       const int *nzp, k3q_i128 *acc, unsigned long long *part, unsigned long long *obs,
                                       int *errs, int bi) {
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS];
    int t = threadIdx.x, lo, hi, err = 0;
    if (k < 1 || k > K3Q_MIX_MAX) return;   /* pass 1 flagged it */
    k3q_k2m_slice(dim, G, bi, &lo, &hi);
    int32_t gmin = 0, gtop = 0;
    int none;
    int32_t floor = k3q_aggm_floor(bases, k, G, nzp, &gmin, &gtop, &none);
    uint64_t clamp = 0;
    k3q_i128 am = {0, 0};
    for (int j = lo + t; j < hi; j += blockDim.x) {
        acc[j] = k3q_agg_elem((const int64_t *)w, vals, bases, k, dim, j, floor, &clamp, &err);
        k3q_i128 m = k3q_uabs(acc[j]);
        if (k3q_ucmp(m, am) > 0) am = m;
    }
    am = k3q_block_umax128(lo_s, hi_s, am);
    unsigned long long c = k3q_block_sum64(lo_s, (unsigned long long)clamp);
    if (t == 0) {
        part[3 * bi] = c;
        part[3 * bi + 1] = am.lo;
        part[3 * bi + 2] = am.hi;
        if (bi == 0) obs[1] = 0;
    }
    if (err) atomicOr(errs, 1);
}

static __device__ void k3q_aggm_store_at(const int32_t *bases, int k, int dim, int g_off, int zero_grid0, int G, const int *nzp,
                                         const k3q_i128 *acc, const unsigned long long *part, int32_t *out,
                                         unsigned long long *obs, int *errs, int bi) {
    __shared__ unsigned long long u_s[K3Q_THREADS];
    int t = threadIdx.x, lo, hi, err = 0;
    if (k < 1 || k > K3Q_MIX_MAX) return;   /* pass 1 flagged it */
    k3q_k2m_slice(dim, G, bi, &lo, &hi);
    int32_t gmin = 0, gtop = 0;
    int none;
    int32_t floor = k3q_aggm_floor(bases, k, G, nzp, &gmin, &gtop, &none);
    int g = (none && zero_grid0) ? 0 : floor + g_off;
    k3q_i128 am = {0, 0};
    unsigned long long clamp = 0;
    for (int b = 0; b < G; b++) {
        k3q_i128 m = {part[3 * b + 1], part[3 * b + 2]};
        if (k3q_ucmp(m, am) > 0) am = m;
        clamp += part[3 * b];
    }
    int32_t base = k3q_is_zero(am) ? K3Q_AF1_ZERO_BASE : k3q_af1_base(am, g);
    uint64_t sat = 0;
    for (int j = lo + t; j < hi; j += blockDim.x) out[j] = k3q_is_zero(am) ? 0 : k3q_kf19_encode(acc[j], g, base, &sat, &err);
    unsigned long long st = k3q_block_sum64(u_s, (unsigned long long)sat);
    if (t == 0) {
        if (st) atomicAdd(&obs[1], st);
        if (bi == 0) {
            obs[0] = clamp;
            obs[2] = am.lo;
            obs[3] = am.hi;
            obs[4] = (unsigned long long)(uint32_t)base;
            obs[5] = (unsigned long long)(uint32_t)(gtop - gmin);
            obs[6] = (unsigned long long)k3q_ubitlen(am);
            obs[7] = (unsigned long long)none;
            obs[8] = (unsigned long long)(uint32_t)g;
        }
    }
    if (err) atomicOr(errs, 1);
}

extern "C" __global__ void k3q_aggm_nz(const int32_t *vals, int k, int dim, int G, int *nzp, int *errs) {
    k3q_aggm_nz_at(vals, k, dim, G, nzp, errs, (int)blockIdx.x);
}
extern "C" __global__ void k3q_aggm_acc(const long long *w, const int32_t *vals, const int32_t *bases, int k, int dim, int G,
                                        const int *nzp, k3q_i128 *acc, unsigned long long *part, unsigned long long *obs,
                                        int *errs) {
    k3q_aggm_acc_at(w, vals, bases, k, dim, G, nzp, acc, part, obs, errs, (int)blockIdx.x);
}
extern "C" __global__ void k3q_aggm_store(const int32_t *bases, int k, int dim, int g_off, int zero_grid0, int G, const int *nzp,
                                          const k3q_i128 *acc, const unsigned long long *part, int32_t *out,
                                          unsigned long long *obs, int *errs) {
    k3q_aggm_store_at(bases, k, dim, g_off, zero_grid0, G, nzp, acc, part, out, obs, errs, (int)blockIdx.x);
}

// K14MB / K15MB: K14M / K15M over `vecs` vectors in the same three launches of vecs·G blocks, as K13MB:
// vector v = blockIdx.x / G, each argument at its base plus v times its byte stride (a stride of 0 shares one: the
// combination's unit weights).
extern "C" __global__ void k3q_aggmb_nz(const int32_t *vals, long long vs, int k, int dim, int G, int *nzp, long long ns, int *errs,
                                        long long es) {
    unsigned v = blockIdx.x / (unsigned)G;
    k3q_aggm_nz_at(K3Q_VEC(const int32_t *, vals, v, vs), k, dim, G, K3Q_VEC(int *, nzp, v, ns), K3Q_VEC(int *, errs, v, es),
                   (int)(blockIdx.x % (unsigned)G));
}
extern "C" __global__ void k3q_aggmb_acc(const long long *w, long long ws, const int32_t *vals, long long vs, const int32_t *bases,
                                         long long bs, int k, int dim, int G, const int *nzp, long long ns, k3q_i128 *acc,
                                         long long as, unsigned long long *part, long long ps, unsigned long long *obs, long long os,
                                         int *errs, long long es) {
    unsigned v = blockIdx.x / (unsigned)G;
    k3q_aggm_acc_at(K3Q_VEC(const long long *, w, v, ws), K3Q_VEC(const int32_t *, vals, v, vs), K3Q_VEC(const int32_t *, bases, v, bs),
                    k, dim, G, K3Q_VEC(const int *, nzp, v, ns), K3Q_VEC(k3q_i128 *, acc, v, as),
                    K3Q_VEC(unsigned long long *, part, v, ps), K3Q_VEC(unsigned long long *, obs, v, os), K3Q_VEC(int *, errs, v, es),
                    (int)(blockIdx.x % (unsigned)G));
}
extern "C" __global__ void k3q_aggmb_store(const int32_t *bases, long long bs, int k, int dim, int g_off, int zero_grid0, int G,
                                           const int *nzp, long long ns, const k3q_i128 *acc, long long as,
                                           const unsigned long long *part, long long ps, int32_t *out, long long outs,
                                           unsigned long long *obs, long long os, int *errs, long long es) {
    unsigned v = blockIdx.x / (unsigned)G;
    k3q_aggm_store_at(K3Q_VEC(const int32_t *, bases, v, bs), k, dim, g_off, zero_grid0, G, K3Q_VEC(const int *, nzp, v, ns),
                      K3Q_VEC(const k3q_i128 *, acc, v, as), K3Q_VEC(const unsigned long long *, part, v, ps),
                      K3Q_VEC(int32_t *, out, v, outs), K3Q_VEC(unsigned long long *, obs, v, os), K3Q_VEC(int *, errs, v, es),
                      (int)(blockIdx.x % (unsigned)G));
}

// ---- K16 / K17: the latent's MXFP8 conversion and its AF1-input norm ----------------------

// K16: ops::af1_to_mxfp8 of n values whose AF1 base is ON THE DEVICE (*base), a thread a 32-block, grid-strided. Per CUDA
// block: obs[blockIdx.x] the E4M3 clamps.
static __device__ void k3q_k16_at(const int32_t *vals, const int32_t *base, int n, int32_t *ahat, int16_t *scale_exps,
                                  unsigned long long *obs, int bi, int G) {
    __shared__ unsigned long long u_s[K3Q_THREADS];
    uint64_t clamp = 0;
    int e = base[0];
    for (int b = bi * blockDim.x + threadIdx.x; b < n / K3Q_MXFP8_BLOCK; b += G * blockDim.x)
        scale_exps[b] = k3q_mxfp8_block(vals, e, b, ahat, &clamp);
    unsigned long long c = k3q_block_sum64(u_s, (unsigned long long)clamp);
    if (threadIdx.x == 0) obs[bi] = c;
}
extern "C" __global__ void k3q_k16_af1_to_mxfp8(const int32_t *vals, const int32_t *base, int n, int32_t *ahat,
                                                int16_t *scale_exps, unsigned long long *obs) {
    k3q_k16_at(vals, base, n, ahat, scale_exps, obs, (int)blockIdx.x, (int)gridDim.x);
}
// K16B: K16 over `vecs` vectors in ONE launch of vecs·G blocks, as K12B: vector v = blockIdx.x / G, each
// argument at its base plus v times its byte stride.
extern "C" __global__ void k3q_k16b_af1_to_mxfp8(const int32_t *vals, long long vs, const int32_t *base, long long bs, int n,
                                                 int32_t *ahat, long long as, int16_t *scale_exps, long long ss,
                                                 unsigned long long *obs, long long os, int G) {
    unsigned v = blockIdx.x / (unsigned)G;
    k3q_k16_at(K3Q_VEC(const int32_t *, vals, v, vs), K3Q_VEC(const int32_t *, base, v, bs), n, K3Q_VEC(int32_t *, ahat, v, as),
               K3Q_VEC(int16_t *, scale_exps, v, ss), K3Q_VEC(unsigned long long *, obs, v, os), (int)(blockIdx.x % (unsigned)G), G);
}

// K17: ops::rmsnorm_af1 of ONE vector whose AF1 base is on the device (*base), one block: the regrid to max(base + 7,
// eps_e_min), then K8's steps. obs: K8's eight words (obs[0] = the floor fired; no gate, obs[6] = 0). `scratch` is n i64.
extern "C" __global__ void k3q_k17_rmsnorm_af1(const int32_t *vals, const int32_t *base, int n, const int16_t *w, int e_w,
                                               int out_grid, int eps_e_min, unsigned long long eps_den, long long *scratch,
                                               int32_t *out, unsigned long long *obs, int *errs) {
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS];
    __shared__ unsigned long long s_lo, s_hi;
    int t = threadIdx.x, err = 0;
    int rep = base[0] + K3Q_AF1_BASE_OFFSET;
    int g = rep > eps_e_min ? rep : eps_e_min;
    k3q_i128 part = {0, 0};
    for (int i = t; i < n; i += blockDim.x) {
        int64_t x = (int64_t)k3q_regrid(k3q_from_i64(vals[i]), base[0], g, &err).lo;
        scratch[i] = x;
        uint64_t m = x < 0 ? (uint64_t)0 - (uint64_t)x : (uint64_t)x;
        part = k3q_add(part, k3q_umul64(m, m));
        /* Reject a partial sum at the §11 bound, not only after the block sum. */
        if (part.hi >> 36) err = 1;
    }
    k3q_i128 ss = k3q_block_sum128(lo_s, hi_s, part);
    if (t == 0) {
        if (ss.hi >> 36) err = 1;
        k3q_i128 v;
        k3q_i128 s = k3q_norm_scale(ss, n, g, (uint64_t)eps_den, &v, &err);
        s_lo = s.lo;
        s_hi = s.hi;
        obs[0] = rep < eps_e_min;
        obs[1] = v.lo;
        obs[2] = v.hi;
        obs[5] = !k3q_is_zero(s);
        obs[6] = 0;
        obs[7] = 0;
    }
    __syncthreads();
    k3q_i128 s = {s_lo, s_hi};
    int k = e_w + 10 - out_grid;
    uint64_t sat = 0;
    int64_t amax = 0;
    for (int i = t; i < n; i += blockDim.x)
        out[i] = k3q_is_zero(s) ? 0 : k3q_norm_elem((int64_t)scratch[i], w[i], s, k, &sat, &amax, &err);
    unsigned long long st = k3q_block_sum64(lo_s, (unsigned long long)sat);
    k3q_i128 am = {(uint64_t)amax, 0};
    k3q_i128 amax_t = k3q_block_umax128(lo_s, hi_s, am);
    if (t == 0) {
        obs[3] = st;
        obs[4] = amax_t.lo;
    }
    if (err) atomicOr(errs, 1);
}

// KNM: ONE RMSNorm over G blocks, in three launches, for the vectors K8 (as one head over the hidden
// width) and K17 ran on ONE block. Block b takes the contiguous elements [b·per, min(n, (b+1)·per)), per = ceil(n / G)
// (K2M's slices). Two input modes:
//   K8's   (x64 != NULL): the norm input is k3q_norm_in(x64[i], e, eps_e_min), the input grid e;
//   K17's  (x64 == NULL): AF1 values `vals` on base[0], regridded to g = max(base[0] + K3Q_AF1_BASE_OFFSET, eps_e_min),
//          the input grid e = base[0] + K3Q_AF1_BASE_OFFSET.
// Pass 1: each element's norm input into `scratch` (i64) and the block's partial Σx² (u128) at part[2b], part[2b + 1].
// Pass 2: every block sums ALL G partials itself (G <= 256: the same value in every block by construction), thread 0
// the scale s; block 0 writes the observation words 0, 1, 2, 5, 7 (K8's layout); then the elements, the KF19 store
// through k3q_norm_elem, and with a gate (gate != NULL) the gated values; the block's (saturations, gate saturations,
// amax) at part2[3b ..]. Pass 3 (one block): obs[3] = Σ saturations, obs[4] = max amax, obs[6] = Σ gate saturations.
// Every sum is of u64 or u128 and every max order-free, so the result does not depend on G.
static __device__ int k3q_knm_grid_in(const long long *x64, const int32_t *base, int e) {
    return x64 ? e : base[0] + K3Q_AF1_BASE_OFFSET;
}

static __device__ void k3q_knm_sumsq_at(const long long *x64, const int32_t *vals, const int32_t *base, int e, int n,
                                        int eps_e_min, int G, long long *scratch, unsigned long long *part, int *errs, int bi) {
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS];
    int t = threadIdx.x, lo, hi, err = 0;
    k3q_k2m_slice(n, G, bi, &lo, &hi);
    int g = 0;
    if (!x64) {
        int rep = base[0] + K3Q_AF1_BASE_OFFSET;
        g = rep > eps_e_min ? rep : eps_e_min;
    }
    k3q_i128 p = {0, 0};
    for (int i = lo + t; i < hi; i += blockDim.x) {
        int64_t x = x64 ? k3q_norm_in((int64_t)x64[i], e, eps_e_min, &err)
                        : (int64_t)k3q_regrid(k3q_from_i64(vals[i]), base[0], g, &err).lo;
        scratch[i] = x;
        uint64_t m = x < 0 ? (uint64_t)0 - (uint64_t)x : (uint64_t)x;
        p = k3q_add(p, k3q_umul64(m, m));
        /* Reject a partial sum at the §11 bound, not only after the block sum. */
        if (p.hi >> 36) err = 1;
    }
    k3q_i128 ss = k3q_block_sum128(lo_s, hi_s, p);
    if (t == 0) {
        part[2 * bi] = ss.lo;
        part[2 * bi + 1] = ss.hi;
    }
    if (err) atomicOr(errs, 1);
}

static __device__ void k3q_knm_elems_at(const long long *x64, const int32_t *base, int e, int n, const int16_t *w, int e_w,
                                        int out_grid, int eps_e_min, unsigned long long eps_den, const long long *gate,
                                        const long long *scratch, int G, const unsigned long long *part, int32_t *out,
                                        int32_t *gated, unsigned long long *part2, unsigned long long *obs, int *errs, int bi) {
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS];
    __shared__ unsigned long long s_lo, s_hi;
    int t = threadIdx.x, lo, hi, err = 0;
    k3q_k2m_slice(n, G, bi, &lo, &hi);
    if (t == 0) {
        k3q_i128 ss = {0, 0};
        for (int b = 0; b < G; b++) {
            k3q_i128 pb = {part[2 * b], part[2 * b + 1]};
            ss = k3q_add(ss, pb);
        }
        int ein = k3q_knm_grid_in(x64, base, e);
        if (ss.hi >> 36) err = 1;
        k3q_i128 v;
        k3q_i128 s = k3q_norm_scale(ss, n, ein < eps_e_min ? eps_e_min : ein, (uint64_t)eps_den, &v, &err);
        s_lo = s.lo;
        s_hi = s.hi;
        if (bi == 0) {
            obs[0] = ein < eps_e_min;
            obs[1] = v.lo;
            obs[2] = v.hi;
            obs[5] = !k3q_is_zero(s);
            obs[7] = 0;
        }
    }
    __syncthreads();
    k3q_i128 s = {s_lo, s_hi};
    int k = e_w + 10 - out_grid;
    uint64_t sat = 0, gsat = 0;
    int64_t amax = 0;
    for (int i = lo + t; i < hi; i += blockDim.x) {
        int32_t v = k3q_is_zero(s) ? 0 : k3q_norm_elem((int64_t)scratch[i], w[i], s, k, &sat, &amax, &err);
        out[i] = v;
        if (gate) gated[i] = k3q_kf19_scale_q115(v, (int64_t)gate[i], &gsat, &err);
    }
    unsigned long long sat_t = k3q_block_sum64(lo_s, (unsigned long long)sat);
    unsigned long long gsat_t = k3q_block_sum64(lo_s, (unsigned long long)gsat);
    k3q_i128 am = {(uint64_t)amax, 0};
    k3q_i128 amax_t = k3q_block_umax128(lo_s, hi_s, am);
    if (t == 0) {
        part2[3 * bi] = sat_t;
        part2[3 * bi + 1] = gsat_t;
        part2[3 * bi + 2] = amax_t.lo;
    }
    if (err) atomicOr(errs, 1);
}

static __device__ void k3q_knm_final_at(int G, const unsigned long long *part2, unsigned long long *obs) {
    unsigned long long sat = 0, gsat = 0, amax = 0;
    for (int b = 0; b < G; b++) {
        sat += part2[3 * b];
        gsat += part2[3 * b + 1];
        if (part2[3 * b + 2] > amax) amax = part2[3 * b + 2];
    }
    obs[3] = sat;
    obs[4] = amax;
    obs[6] = gsat;
}

extern "C" __global__ void k3q_knm_sumsq(const long long *x64, const int32_t *vals, const int32_t *base, int e, int n,
                                         int eps_e_min, int G, long long *scratch, unsigned long long *part, int *errs) {
    k3q_knm_sumsq_at(x64, vals, base, e, n, eps_e_min, G, scratch, part, errs, (int)blockIdx.x);
}
extern "C" __global__ void k3q_knm_elems(const long long *x64, const int32_t *base, int e, int n, const int16_t *w, int e_w,
                                         int out_grid, int eps_e_min, unsigned long long eps_den, const long long *gate,
                                         const long long *scratch, int G, const unsigned long long *part, int32_t *out,
                                         int32_t *gated, unsigned long long *part2, unsigned long long *obs, int *errs) {
    k3q_knm_elems_at(x64, base, e, n, w, e_w, out_grid, eps_e_min, eps_den, gate, scratch, G, part, out, gated, part2, obs, errs,
                     (int)blockIdx.x);
}
extern "C" __global__ void k3q_knm_final(int G, const unsigned long long *part2, unsigned long long *obs) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    k3q_knm_final_at(G, part2, obs);
}

// KNMB: KNM in its AF1-input mode (K17's: the values and their base, no gate) over `vecs` vectors in the
// same three launches, as K13MB: vector v = blockIdx.x / G in the two passes over the elements (vecs·G blocks), a block a
// vector in the final pass; each argument at its base plus v times its byte stride (a stride of 0 shares one: the
// weight).
extern "C" __global__ void k3q_knmb_sumsq(const int32_t *vals, long long vs, const int32_t *base, long long bs, int n, int eps_e_min,
                                          int G, long long *scratch, long long ss, unsigned long long *part, long long ps, int *errs,
                                          long long es) {
    unsigned v = blockIdx.x / (unsigned)G;
    k3q_knm_sumsq_at(NULL, K3Q_VEC(const int32_t *, vals, v, vs), K3Q_VEC(const int32_t *, base, v, bs), 0, n, eps_e_min, G,
                     K3Q_VEC(long long *, scratch, v, ss), K3Q_VEC(unsigned long long *, part, v, ps), K3Q_VEC(int *, errs, v, es),
                     (int)(blockIdx.x % (unsigned)G));
}
extern "C" __global__ void k3q_knmb_elems(const int32_t *base, long long bs, int n, const int16_t *w, long long wsr, int e_w, int out_grid,
                                          int eps_e_min, unsigned long long eps_den, const long long *scratch, long long ss, int G,
                                          const unsigned long long *part, long long ps, int32_t *out, long long os,
                                          unsigned long long *part2, long long p2s, unsigned long long *obs, long long obss, int *errs,
                                          long long es) {
    unsigned v = blockIdx.x / (unsigned)G;
    k3q_knm_elems_at(NULL, K3Q_VEC(const int32_t *, base, v, bs), 0, n, K3Q_VEC(const int16_t *, w, v, wsr), e_w, out_grid, eps_e_min,
                     eps_den, NULL, K3Q_VEC(const long long *, scratch, v, ss), G, K3Q_VEC(const unsigned long long *, part, v, ps),
                     K3Q_VEC(int32_t *, out, v, os), NULL, K3Q_VEC(unsigned long long *, part2, v, p2s),
                     K3Q_VEC(unsigned long long *, obs, v, obss), K3Q_VEC(int *, errs, v, es), (int)(blockIdx.x % (unsigned)G));
}
extern "C" __global__ void k3q_knmb_final(int G, const unsigned long long *part2, long long p2s, unsigned long long *obs, long long obss) {
    if (threadIdx.x != 0) return;
    unsigned v = blockIdx.x;
    k3q_knm_final_at(G, K3Q_VEC(const unsigned long long *, part2, v, p2s), K3Q_VEC(unsigned long long *, obs, v, obss));
}

// K18: the MLA attention core, a block per head (ops::mla_attention_core). T <= K3Q_MLA_MAX_T positions
// of the set, `att` their cache rows. Phase 1: each thread's positions' logits into shared memory, and the |max|; phase 2:
// the logits' max (block), each thread's numerators (the header's k3q_softmax_num arithmetic, element by element) and
// their sum and clamps (block sums); phase 3: a thread an output element j < dvh, its aggregate over the set, the gate.
// Per head obs[4h ..]: logit |max|, clamps, gated saturations, error.
extern "C" __global__ void k3q_k18_mla_core(const int32_t *q, int q_e, const int32_t *att, int T, const int32_t *k_pass,
                                            const int32_t *k_rot, const int32_t *v, const uint16_t *gate, int h_n, int dn,
                                            int dr, int dvh, long long scale, const uint16_t *exp_t, int32_t *gated,
                                            unsigned long long *obs) {
    __shared__ long long lg[K3Q_MLA_MAX_T];
    __shared__ uint16_t eh[K3Q_MLA_MAX_T];
    __shared__ unsigned long long u_s[K3Q_THREADS];
    __shared__ unsigned long long lo_s[K3Q_THREADS], hi_s[K3Q_THREADS];
    int h = blockIdx.x, t0 = threadIdx.x, err = 0;
    if (T < 1 || T > K3Q_MLA_MAX_T) {
        if (t0 == 0) obs[4 * h + 3] = 1;
        return;
    }
    const int32_t *qh = q + (size_t)h * (dn + dr);
    long long am = 0;
    for (int t = t0; t < T; t += blockDim.x) {
        size_t p = (size_t)att[t];
        lg[t] = k3q_mla_logit(qh, k_pass + p * (size_t)(h_n * dn) + (size_t)h * dn, k_rot + p * (size_t)dr, dn, dr, q_e, scale, &err);
        long long m = lg[t] < 0 ? -lg[t] : lg[t];
        if (m > am) am = m;
    }
    k3q_i128 amx = k3q_block_umax128(lo_s, hi_s, k3q_from_i64(am));
    // The max logit (as a u128 over a biased key: lg + 2^63 orders the signed values).
    long long mx = INT64_MIN;
    for (int t = t0; t < T; t += blockDim.x) mx = lg[t] > mx ? lg[t] : mx;
    k3q_i128 mk = {(uint64_t)mx ^ ((uint64_t)1 << 63), 0};
    mk = k3q_block_umax128(lo_s, hi_s, mk);
    long long m = (long long)(mk.lo ^ ((uint64_t)1 << 63));
    uint64_t clamp = 0, sum = 0;
    for (int t = t0; t < T; t += blockDim.x) {
        /* The exact max subtraction in 128 bits (the i64 difference wrapped before any error). */
        k3q_i128 qq = k3q_regrid_sat(k3q_sub(k3q_from_i64(lg[t]), k3q_from_i64(m)), -10, -10);
        k3q_i128 fl = k3q_from_i64(-32768);
        long long c;
        if (k3q_scmp(qq, fl) < 0) {
            clamp++;
            c = -32768;
        } else {
            c = (long long)qq.lo;
        }
        eh[t] = exp_t[(uint16_t)(int16_t)c];
        sum += eh[t];
    }
    unsigned long long cl = k3q_block_sum64(u_s, (unsigned long long)clamp);
    unsigned long long d = k3q_block_sum64(u_s, (unsigned long long)sum);
    __syncthreads();
    if (d == 0) err = 1;
    uint64_t sat = 0;
    k3q_i128 den = {(uint64_t)d, 0};
    for (int j = t0; j < dvh; j += blockDim.x) {
        int64_t a = k3q_mla_agg(eh, att, T, v, h_n * dvh, h * dvh + j, den, &err);
        if (a > INT32_MAX || a < INT32_MIN) err = 1;
        gated[(size_t)h * dvh + j] = k3q_kf19_scale_q115((int32_t)a, (int64_t)gate[(size_t)h * dvh + j], &sat, &err);
    }
    unsigned long long st = k3q_block_sum64(u_s, (unsigned long long)sat);
    if (t0 == 0) {
        obs[4 * h] = amx.lo;
        obs[4 * h + 1] = cl;
        obs[4 * h + 2] = st;
    }
    if (err) atomicOr((int *)&obs[4 * h + 3], 1);
}

#if defined(__CUDACC__)
// The K3P microbenchmark's read ceiling: n16 16-byte words read once each, xor-folded (the result is written only on a
// value that random data almost never folds to, so the loads stay). No arithmetic, the same bytes as a matmul.
extern "C" __global__ void k3q_bench_read(const uint4 *p, long long n16, unsigned *out) {
    unsigned acc = 0;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += (long long)gridDim.x * blockDim.x) {
        uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9E3779B9u) out[0] = acc;
}
#endif

// An empty kernel, so the launch overhead is measured apart from any work.
extern "C" __global__ void k3q_noop(int *p) {
    if (p && threadIdx.x == 0 && blockIdx.x == 0) p[0] = 0;
}

// K19: the DSA indexer's score of every cached position, ops::dsa_score_checked. A warp a position:
// lane l takes heads l, l + 32, ... (their terms in i128, k3q_dsa_head); lane 0 sums the 32 lanes' parts (exact, any
// order), checks the §11 domain of the stored key and the i64 bound. scores[s] = the score,
// or 0 with *err incremented where the machine would refuse or assert.
extern "C" __global__ void k3q_k19_dsa_scores(const int32_t *q, const int32_t *w, const int32_t *keys, int n, int heads, int d,
                                              long long *scores, unsigned long long *err) {
    __shared__ uint64_t lo_s[K3Q_K3_ROWS][K3Q_WARP];
    __shared__ uint64_t hi_s[K3Q_K3_ROWS][K3Q_WARP];
    int wi = threadIdx.x / K3Q_WARP, lane = threadIdx.x % K3Q_WARP;
    int rows = (int)(blockDim.x / K3Q_WARP);
    int s = (int)blockIdx.x * rows + wi;
    k3q_i128 acc = {0, 0};
    int bad_key = 0;
    if (lane == 0 && s < n && d <= K3Q_DSA_MAX_D) {
        for (int j = 0; j < d; j++)
            if (!k3q_dsa_key_in_domain(keys[(size_t)s * d + j], heads, d)) { bad_key = 1; break; }
    }
    if (s < n && d <= K3Q_DSA_MAX_D)
        for (int h = lane; h < heads; h += K3Q_WARP) acc = k3q_add(acc, k3q_dsa_head(q, w, keys + (size_t)s * d, h, d));
    lo_s[wi][lane] = acc.lo;
    hi_s[wi][lane] = acc.hi;
    __syncthreads();
    if (lane == 0 && s < n) {
        k3q_i128 t = {0, 0};
        for (int i = 0; i < K3Q_WARP; i++) {
            k3q_i128 x = {lo_s[wi][i], hi_s[wi][i]};
            t = k3q_add(t, x);
        }
        int e = d > K3Q_DSA_MAX_D || bad_key || !k3q_fits_i64(t);
        scores[s] = e ? 0 : (long long)t.lo;
        if (e) atomicAdd(err, 1ULL);
    }
}
