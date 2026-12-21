// cuda_shim.cu: the C checkers' `emu_*` entry points with the REAL kernels of k3q_kernels.cu on a GPU, so
// check_kprep.c, check_mix.c and check_moe.c, built with -DK3Q_EMULATE and linked against this file, check the CUDA
// kernels on the same vectors as the CPU emulation. Each entry point copies its inputs to the device, launches, copies the
// outputs back. The block size is K3Q_EMU_THREADS (default 256), as the emulator's.
//
//   nvcc -O2 -arch=sm_80 -c -o cuda_shim.o cuda_shim.cu
//   gcc -O2 -std=c11 -DK3Q_EMULATE -c -o check_kprep.o check_kprep.c && nvcc -o check_kprep_cuda check_kprep.o cuda_shim.o -lm
//
// Built with -DK3Q_SHIM_HOST (g++, with emu_kernels.cpp's launch and a host stand-in for the CUDA runtime), the same file
// runs the kernels on the CPU: the plumbing of every entry point (the sizes, the copies, the arguments) is then checked
// locally, before any GPU. tests/exact.rs builds it so (warnings as errors) and links it into seven of its eleven checks;
// it RUNS those checkers on their vectors only with K3Q_SHIM_HOST=1, and says so when it skips.
//
// Not here: K2B, K5, K5D and K6 (check_af1b, check_mid, check_kda), which the Rust backend launches and the
// kanonic-gpu-check binary checks on a GPU.

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef K3Q_SHIM_HOST
#include "emu_host_runtime.h"
#else
#include <cuda_runtime.h>
#include "k3q_kernels.cu"
#define K3Q_LAUNCH(kernel, grid, block, ...) kernel<<<(grid), (block)>>>(__VA_ARGS__)
#endif

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            fprintf(stderr, "cuda_shim: %s failed: %s\n", #x, cudaGetErrorString(e_));           \
            exit(3);                                                                             \
        }                                                                                        \
    } while (0)

static unsigned shim_threads() {
    const char *s = std::getenv("K3Q_EMU_THREADS");
    unsigned n = s ? (unsigned)std::atoi(s) : 256u;
    return (n >= 1 && n <= K3Q_THREADS && (n & (n - 1)) == 0) ? n : 256u;
}

template <class T> static T *up(const T *h, size_t n) {
    T *d = nullptr;
    CK(cudaMalloc((void **)&d, n * sizeof(T) + 16));
    if (h && n) CK(cudaMemcpy(d, h, n * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T> static void down(T *h, const T *d, size_t n) {
    if (n) CK(cudaMemcpy(h, d, n * sizeof(T), cudaMemcpyDeviceToHost));
}
static void sync_check() {
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
}

extern "C" void emu_kda_prep(int heads, int dk, int ring, const int32_t *cur, const int32_t *cur_base, int32_t *win,
                             int32_t *win_base, const int16_t *taps, int ew_q, int ew_k, int ew_v, const int64_t *zdots,
                             const int32_t *zgrids, const int16_t *dt, int e_dt, const int16_t *exp_a, int branch_a,
                             const int64_t *bdots, const int32_t *bgrids, const int32_t *gvals, const int32_t *gbase,
                             int64_t q_scale, const uint16_t *sig, const uint16_t *expg, const int16_t *sp,
                             const uint16_t *exp_t, uint16_t *alpha, uint16_t *beta, int16_t *qn, int16_t *kn, int32_t *v,
                             int64_t *gate, uint64_t *obs, int *errs) {
    size_t d = (size_t)heads * dk, h = (size_t)heads;
    int32_t *dcur = up(cur, 3 * d), *dcb = up(cur_base, 3), *dwin = up(win, 9 * d), *dwb = up(win_base, 9);
    int16_t *dtaps = up(taps, 12 * d), *ddt = up(dt, d), *dea = up(exp_a, h);
    long long *dzd = up((const long long *)zdots, d), *dbd = up((const long long *)bdots, h);
    int32_t *dzg = up(zgrids, d), *dbg = up(bgrids, h), *dgv = up(gvals, d), *dgb = up(gbase, 1);
    uint16_t *dsig = up(sig, 65536), *dexpg = up(expg, 65536), *dexp = up(exp_t, 65536);
    int16_t *dsp = up(sp, 65536);
    uint16_t *dal = up<uint16_t>(nullptr, d), *dbe = up<uint16_t>(nullptr, h);
    int16_t *dqn = up<int16_t>(nullptr, d), *dkn = up<int16_t>(nullptr, d);
    int32_t *dv = up<int32_t>(nullptr, d);
    long long *dga = up<long long>(nullptr, d);
    unsigned long long *dob = up<unsigned long long>(nullptr, h * 12);
    for (size_t i = 0; i < h; i++) errs[i] = 0;
    int *der = up(errs, h);
    K3Q_LAUNCH(k3q_k9_kda_prep, (unsigned)heads, shim_threads(), dk, ring, dcur, dcb, dwin, dwb, dtaps, ew_q, ew_k, ew_v, dzd, dzg,
               ddt, e_dt, dea, branch_a, dbd, dbg, dgv, dgb, (long long)q_scale, dsig, dexpg, dsp, dexp, dal, dbe, dqn, dkn, dv,
               dga, dob, der);
    K3Q_LAUNCH(k3q_k9b_window_bases, 1u, 32u, ring, dcb, dwb);
    sync_check();
    down(win, dwin, 9 * d);
    down(win_base, dwb, 9);
    down(alpha, dal, d);
    down(beta, dbe, h);
    down(qn, dqn, d);
    down(kn, dkn, d);
    down(v, dv, d);
    down((long long *)gate, dga, d);
    down((unsigned long long *)obs, dob, h * 12);
    down(errs, der, h);
    void *all[] = {dcur, dcb, dwin, dwb, dtaps, ddt, dea, dzd, dbd, dzg, dbg, dgv, dgb, dsig, dexpg, dexp, dsp, dal, dbe, dqn, dkn, dv, dga, dob, der};
    for (void *p : all) CK(cudaFree(p));
}

extern "C" void emu_mix(const int64_t *entries, int nent, int n, const int16_t *w, int e_w, uint64_t den, const uint16_t *exp_t,
                        int64_t *out, uint64_t *obs, int *errs) {
    long long *de = up((const long long *)entries, (size_t)nent * n), *dout = up<long long>(nullptr, n);
    int16_t *dw = up(w, n);
    uint16_t *dexp = up(exp_t, 65536);
    unsigned long long *dob = up<unsigned long long>(nullptr, 2);
    errs[0] = 0;
    int *der = up(errs, 1);
    K3Q_LAUNCH(k3q_k11_mix, 1u, shim_threads(), de, nent, n, dw, e_w, (unsigned long long)den, dexp, dout, dob, der);
    sync_check();
    down((long long *)out, dout, n);
    down((unsigned long long *)obs, dob, 2);
    down(errs, der, 1);
    void *all[] = {de, dout, dw, dexp, dob, der};
    for (void *p : all) CK(cudaFree(p));
}

extern "C" void emu_add_af1_p(int64_t *p, const int32_t *a, const int32_t *a_base, int n, int zero_first, unsigned grid,
                              uint64_t *obs, int *errs) {
    long long *dp = up((const long long *)p, n);
    int32_t *da = up(a, n), *dab = up(a_base, 1);
    unsigned long long *dob = up<unsigned long long>(nullptr, 2 * (size_t)grid);
    errs[0] = 0;
    int *der = up(errs, 1);
    K3Q_LAUNCH(k3q_k12_add_af1_p, grid, shim_threads(), dp, dp, da, dab, n, zero_first, dob, der);
    sync_check();
    down((long long *)p, dp, n);
    down((unsigned long long *)obs, dob, 2 * (size_t)grid);
    down(errs, der, 1);
    void *all[] = {dp, da, dab, dob, der};
    for (void *q : all) CK(cudaFree(q));
}

extern "C" void emu_add_af1_p_batch(int64_t *p, int ps, const int32_t *a, int as, const int32_t *a_base, int bs, int n,
                                    int zero_first, int vecs, int G, uint64_t *obs, int os, int *errs, int es) {
    size_t np = (size_t)vecs * ps, na = (size_t)vecs * as, nb = (size_t)vecs * bs, no = (size_t)vecs * os, ne = (size_t)vecs * es;
    long long *dp = up((const long long *)p, np);
    int32_t *da = up(a, na), *dab = up(a_base, nb);
    unsigned long long *dob = up((const unsigned long long *)obs, no);
    for (int v = 0; v < vecs; v++) errs[(size_t)v * es] = 0;
    int *der = up(errs, ne);
    K3Q_LAUNCH(k3q_k12b_add_af1_p, (unsigned)(vecs * G), shim_threads(), dp, 8LL * ps, dp, 8LL * ps, da, 4LL * as, dab, 4LL * bs, n,
               zero_first, dob, 8LL * os, der, 4LL * es, G);
    sync_check();
    down((long long *)p, dp, np);
    down((unsigned long long *)obs, dob, no);
    down(errs, der, ne);
    void *all[] = {dp, da, dab, dob, der};
    for (void *q : all) CK(cudaFree(q));
}

extern "C" void emu_router(const int64_t *dots, const int32_t *grids, const int64_t *bias, int n, int k, int renorm,
                           const uint16_t *sig, int64_t *r, int32_t *sel, int64_t *w, uint64_t *obs, int *errs) {
    long long *dd = up((const long long *)dots, n), *db = up((const long long *)bias, n), *dr = up<long long>(nullptr, n),
              *dw = up<long long>(nullptr, k);
    int32_t *dg = up(grids, n), *ds = up(sel, k);
    uint16_t *dsig = up(sig, 65536);
    unsigned long long *dob = up<unsigned long long>(nullptr, 1);
    errs[0] = 0;
    int *der = up(errs, 1);
    K3Q_LAUNCH(k3q_k13_router, 1u, shim_threads(), dd, dg, db, n, k, renorm, dsig, dr, ds, dw, dob, der);
    sync_check();
    down((long long *)r, dr, n);
    down(sel, ds, k);
    down((long long *)w, dw, k);
    down((unsigned long long *)obs, dob, 1);
    down(errs, der, 1);
    void *all[] = {dd, db, dr, dw, dg, ds, dsig, dob, der};
    for (void *q : all) CK(cudaFree(q));
}

extern "C" void emu_aggregate(const int64_t *w, const int32_t *vals, const int32_t *bases, int k, int dim, int combine,
                              void *acc, int32_t *out, uint64_t *obs, int *errs) {
    (void)acc; /* the device's own scratch */
    long long *dw = up((const long long *)w, k);
    int32_t *dv = up(vals, (size_t)k * dim), *db = up(bases, k), *dout = up<int32_t>(nullptr, dim);
    k3q_i128 *dacc = up<k3q_i128>(nullptr, dim);
    unsigned long long *dob = up<unsigned long long>(nullptr, 9);
    errs[0] = 0;
    int *der = up(errs, 1);
    if (combine)
        K3Q_LAUNCH(k3q_k15_moe_combine, 1u, shim_threads(), dw, dv, db, dim, dacc, dout, dob, der);
    else
        K3Q_LAUNCH(k3q_k14_moe_aggregate, 1u, shim_threads(), dw, dv, db, k, dim, dacc, dout, dob, der);
    sync_check();
    down(out, dout, dim);
    down((unsigned long long *)obs, dob, 9);
    down(errs, der, 1);
    void *all[] = {dw, dv, db, dout, dacc, dob, der};
    for (void *q : all) CK(cudaFree(q));
}

extern "C" void emu_af1_to_mxfp8(const int32_t *vals, const int32_t *base, int n, unsigned grid, int32_t *ahat, int16_t *se,
                                 uint64_t *obs) {
    int32_t *dv = up(vals, n), *db = up(base, 1), *da = up<int32_t>(nullptr, n);
    int16_t *ds = up<int16_t>(nullptr, n / 32);
    unsigned long long *dob = up<unsigned long long>(nullptr, grid);
    K3Q_LAUNCH(k3q_k16_af1_to_mxfp8, grid, shim_threads(), dv, db, n, da, ds, dob);
    sync_check();
    down(ahat, da, n);
    down(se, ds, n / 32);
    down((unsigned long long *)obs, dob, grid);
    void *all[] = {dv, db, da, ds, dob};
    for (void *q : all) CK(cudaFree(q));
}

extern "C" void emu_af1_to_mxfp8_batch(const int32_t *vals, int vs, const int32_t *base, int bs, int n, int vecs, int G, int32_t *ahat,
                                       int as, int16_t *se, int ss, uint64_t *obs, int os) {
    size_t nv = (size_t)vecs * vs, nb = (size_t)vecs * bs, na = (size_t)vecs * as, ns = (size_t)vecs * ss, no = (size_t)vecs * os;
    int32_t *dv = up(vals, nv), *db = up(base, nb), *da = up((const int32_t *)ahat, na);
    int16_t *ds = up((const int16_t *)se, ns);
    unsigned long long *dob = up((const unsigned long long *)obs, no);
    K3Q_LAUNCH(k3q_k16b_af1_to_mxfp8, (unsigned)(vecs * G), shim_threads(), dv, 4LL * vs, db, 4LL * bs, n, da, 4LL * as, ds, 2LL * ss, dob, 8LL * os, G);
    sync_check();
    down(ahat, da, na);
    down(se, ds, ns);
    down((unsigned long long *)obs, dob, no);
    void *all[] = {dv, db, da, ds, dob};
    for (void *q : all) CK(cudaFree(q));
}

extern "C" void emu_rmsnorm_af1(const int32_t *vals, const int32_t *base, int n, const int16_t *w, int e_w, int out_grid,
                                int eps_e_min, uint64_t eps_den, int64_t *scratch, int32_t *out, uint64_t *obs, int *errs) {
    (void)scratch; /* the device's own scratch */
    int32_t *dv = up(vals, n), *db = up(base, 1), *dout = up<int32_t>(nullptr, n);
    int16_t *dw = up(w, n);
    long long *dsc = up<long long>(nullptr, n);
    unsigned long long *dob = up<unsigned long long>(nullptr, 8);
    errs[0] = 0;
    int *der = up(errs, 1);
    K3Q_LAUNCH(k3q_k17_rmsnorm_af1, 1u, shim_threads(), dv, db, n, dw, e_w, out_grid, eps_e_min, (unsigned long long)eps_den, dsc,
               dout, dob, der);
    sync_check();
    down(out, dout, n);
    down((unsigned long long *)obs, dob, 8);
    down(errs, der, 1);
    void *all[] = {dv, db, dout, dw, dsc, dob, der};
    for (void *q : all) CK(cudaFree(q));
}

extern "C" void emu_to_af1_multib(const int64_t *dots, const int32_t *grids, int n, int vecs, int G, int32_t *out,
                                  int32_t *base, uint64_t *sat, uint64_t *amax_lo, uint64_t *amax_hi, int32_t *gmin, int *err) {
    size_t vn = (size_t)vecs * n, vg = (size_t)vecs * G;
    long long *dd = up((const long long *)dots, vn);
    int32_t *dg = up(grids, vn), *dout = up<int32_t>(nullptr, vn), *db = up<int32_t>(nullptr, vecs), *dgm = up<int32_t>(nullptr, vecs);
    int *pf = up<int>(nullptr, vg);
    int32_t *pg = up<int32_t>(nullptr, vg);
    unsigned long long *pl = up<unsigned long long>(nullptr, vg), *ph = up<unsigned long long>(nullptr, vg);
    unsigned long long *dlo = up<unsigned long long>(nullptr, vecs), *dhi = up<unsigned long long>(nullptr, vecs);
    for (int v = 0; v < vecs; v++) {
        sat[v] = 0;
        err[v] = 0;
    }
    unsigned long long *ds = up((const unsigned long long *)sat, vecs);
    int *de = up(err, vecs);
    unsigned grid = (unsigned)vg, th = shim_threads();
    K3Q_LAUNCH(k3q_k2mb_grid, grid, th, dd, dg, n, G, pf, pg);
    K3Q_LAUNCH(k3q_k2mb_amax, grid, th, dd, dg, n, G, pf, pg, pl, ph, de);
    K3Q_LAUNCH(k3q_k2mb_encode, grid, th, dd, dg, n, G, pf, pg, pl, ph, dout, db, dlo, dhi, dgm, ds, de);
    sync_check();
    down(out, dout, vn);
    down(base, db, vecs);
    down((unsigned long long *)amax_lo, dlo, vecs);
    down((unsigned long long *)amax_hi, dhi, vecs);
    down(gmin, dgm, vecs);
    down((unsigned long long *)sat, ds, vecs);
    down(err, de, vecs);
    void *all[] = {dd, dg, dout, db, dgm, pf, pg, pl, ph, dlo, dhi, ds, de};
    for (void *q : all) CK(cudaFree(q));
}

extern "C" void emu_norm_multi(const int64_t *x64, const int32_t *vals, const int32_t *base, int e, int n, const int16_t *w,
                               int e_w, int out_grid, int eps_e_min, uint64_t eps_den, const int64_t *gate, int G, int32_t *out,
                               int32_t *gated, uint64_t *obs, int *errs) {
    long long *dx = x64 ? up((const long long *)x64, n) : nullptr, *dgate = gate ? up((const long long *)gate, n) : nullptr;
    int32_t *dv = vals ? up(vals, n) : nullptr, *db = base ? up(base, 1) : nullptr;
    int16_t *dw = up(w, n);
    long long *dsc = up<long long>(nullptr, n);
    unsigned long long *dp = up<unsigned long long>(nullptr, 2 * (size_t)G), *dp2 = up<unsigned long long>(nullptr, 3 * (size_t)G);
    unsigned long long *dob = up((const unsigned long long *)obs, 8);   /* uploaded, as above */
    int32_t *dout = up<int32_t>(nullptr, n), *dgt = gated ? up<int32_t>(nullptr, n) : nullptr;
    errs[0] = 0;
    int *der = up(errs, 1);
    unsigned th = shim_threads();
    K3Q_LAUNCH(k3q_knm_sumsq, (unsigned)G, th, dx, dv, db, e, n, eps_e_min, G, dsc, dp, der);
    K3Q_LAUNCH(k3q_knm_elems, (unsigned)G, th, dx, db, e, n, dw, e_w, out_grid, eps_e_min, (unsigned long long)eps_den, dgate, dsc, G,
               dp, dout, dgt, dp2, dob, der);
    K3Q_LAUNCH(k3q_knm_final, 1u, 32u, G, dp2, dob);
    sync_check();
    down(out, dout, n);
    if (gated) down(gated, dgt, n);
    down((unsigned long long *)obs, dob, 8);
    down(errs, der, 1);
    void *all[] = {dx, dgate, dv, db, dw, dsc, dp, dp2, dob, dout, dgt, der};
    for (void *q : all)
        if (q) CK(cudaFree(q));
}

extern "C" void emu_norm_af1_multib(const int32_t *vals, int vs, const int32_t *base, int bs, int n, const int16_t *w, int wsr, int e_w,
                                    int out_grid, int eps_e_min, uint64_t eps_den, int G, int vecs, int32_t *out, int os, uint64_t *obs,
                                    int obss, int *errs, int es) {
    size_t vv = (size_t)vecs;
    int32_t *dv = up(vals, vv * vs), *db = up(base, vv * bs), *dout = up((const int32_t *)out, vv * os);
    int16_t *dw = up(w, vv * wsr > 0 ? vv * wsr : (size_t)n);
    long long *dsc = up<long long>(nullptr, vv * n);
    unsigned long long *dp = up<unsigned long long>(nullptr, vv * 2 * G), *dp2 = up<unsigned long long>(nullptr, vv * 3 * G);
    unsigned long long *dob = up((const unsigned long long *)obs, vv * obss);
    for (int v = 0; v < vecs; v++) errs[(size_t)v * es] = 0;
    int *der = up(errs, vv * es);
    unsigned grid = (unsigned)(vecs * G), th = shim_threads();
    K3Q_LAUNCH(k3q_knmb_sumsq, grid, th, dv, 4LL * vs, db, 4LL * bs, n, eps_e_min, G, dsc, 8LL * n, dp, 16LL * G, der, 4LL * es);
    K3Q_LAUNCH(k3q_knmb_elems, grid, th, db, 4LL * bs, n, dw, 2LL * wsr, e_w, out_grid, eps_e_min, (unsigned long long)eps_den, dsc, 8LL * n, G,
               dp, 16LL * G, dout, 4LL * os, dp2, 24LL * G, dob, 8LL * obss, der, 4LL * es);
    K3Q_LAUNCH(k3q_knmb_final, (unsigned)vecs, 32u, G, dp2, 24LL * G, dob, 8LL * obss);
    sync_check();
    down(out, dout, vv * os);
    down((unsigned long long *)obs, dob, vv * obss);
    down(errs, der, vv * es);
    void *all[] = {dv, db, dout, dw, dsc, dp, dp2, dob, der};
    for (void *q : all) CK(cudaFree(q));
}

extern "C" void emu_kda_norm_gate(const int64_t *o, int dv, int heads, int e, const int16_t *w, int e_w, int out_grid, int eps_e_min,
                                  uint64_t eps_den, const int64_t *gate, int32_t *on, int32_t *gated, uint64_t *obs, int *errs) {
    size_t d = (size_t)heads * dv;
    long long *dvo = up((const long long *)o, d), *dg = up((const long long *)gate, d);
    int16_t *dw = up(w, dv);
    int32_t *don = up<int32_t>(nullptr, d), *dgt = up<int32_t>(nullptr, d);
    unsigned long long *dob = up<unsigned long long>(nullptr, 8 * (size_t)heads);
    for (int h = 0; h < heads; h++) errs[h] = 0;
    int *der = up(errs, heads);
    unsigned block = 1;
    while (block < (unsigned)dv && block < shim_threads()) block <<= 1;
    K3Q_LAUNCH(k3q_k8_kda_norm_gate, (unsigned)heads, block, dvo, dv, e, dw, e_w, out_grid, eps_e_min, (unsigned long long)eps_den, dg,
               don, dgt, dob, der);
    sync_check();
    down(on, don, d);
    down(gated, dgt, d);
    down((unsigned long long *)obs, dob, 8 * (size_t)heads);
    down(errs, der, heads);
    void *all[] = {dvo, dg, dw, don, dgt, dob, der};
    for (void *q : all) CK(cudaFree(q));
}

extern "C" void emu_mix_multi(const int64_t *entries, int nent, int n, const int16_t *w, int e_w, uint64_t den,
                              const uint16_t *exp_t, int G, int64_t *out, uint64_t *obs, int *errs) {
    size_t ne = (size_t)(nent > 0 ? nent : 1);
    long long *de = up((const long long *)entries, ne * n), *dout = up<long long>(nullptr, n), *dmw = up<long long>(nullptr, K3Q_MIX_MAX + 1);
    int16_t *dw = up(w, n);
    uint16_t *dexp = up(exp_t, 65536);
    /* the caller's observation words UPLOADED (a checker poisons them), so a pass that must zero one is checked on the GPU too */
    unsigned long long *dp = up<unsigned long long>(nullptr, 4 * ne * G), *dob = up((const unsigned long long *)obs, 2);
    errs[0] = 0;
    int *der = up(errs, 1);
    unsigned th = shim_threads();
    K3Q_LAUNCH(k3q_k11m_parts, (unsigned)G, th, de, nent, n, dw, G, dp, der);
    K3Q_LAUNCH(k3q_k11m_score, 1u, th, nent, n, e_w, (unsigned long long)den, dexp, G, dp, dmw, dob, der);
    K3Q_LAUNCH(k3q_k11m_out, (unsigned)G, th, de, nent, n, G, dmw, dout, dob, der);
    sync_check();
    down((long long *)out, dout, n);
    down((unsigned long long *)obs, dob, 2);
    down(errs, der, 1);
    void *all[] = {de, dout, dmw, dw, dexp, dp, dob, der};
    for (void *q : all) CK(cudaFree(q));
}

extern "C" void emu_mix_multib(const int64_t *entries, int ens, int nent, int n, const int16_t *w, int wsr, int e_w, uint64_t den,
                               const uint16_t *exp_t, int G, int vecs, int64_t *out, int outs, uint64_t *obs, int os, int *errs, int es) {
    size_t vv = (size_t)vecs, ne = (size_t)(nent > 0 ? nent : 1);
    long long *de = up((const long long *)entries, vv * ens), *dout = up((const long long *)out, vv * outs);
    long long *dmw = up<long long>(nullptr, vv * (K3Q_MIX_MAX + 1));
    int16_t *dw = up(w, vv * wsr > 0 ? vv * wsr : (size_t)n);
    uint16_t *dexp = up(exp_t, 65536);
    unsigned long long *dp = up<unsigned long long>(nullptr, vv * 4 * ne * G), *dob = up((const unsigned long long *)obs, vv * os);
    for (int v = 0; v < vecs; v++) errs[(size_t)v * es] = 0;
    int *der = up(errs, vv * es);
    long long ps = 32LL * (long long)ne * G, mws = 8LL * (K3Q_MIX_MAX + 1);
    unsigned grid = (unsigned)(vecs * G), th = shim_threads();
    K3Q_LAUNCH(k3q_k11mb_parts, grid, th, de, 8LL * ens, nent, n, dw, 2LL * wsr, G, dp, ps, der, 4LL * es);
    K3Q_LAUNCH(k3q_k11mb_score, (unsigned)vecs, th, nent, n, e_w, (unsigned long long)den, dexp, G, dp, ps, dmw, mws, dob, 8LL * os, der, 4LL * es);
    K3Q_LAUNCH(k3q_k11mb_out, grid, th, de, 8LL * ens, nent, n, G, dmw, mws, dout, 8LL * outs, dob, 8LL * os, der, 4LL * es);
    sync_check();
    down((long long *)out, dout, vv * outs);
    down((unsigned long long *)obs, dob, vv * os);
    down(errs, der, vv * es);
    void *all[] = {de, dout, dmw, dw, dexp, dp, dob, der};
    for (void *q : all) CK(cudaFree(q));
}

extern "C" void emu_aggregate_multi(const int64_t *w, const int32_t *vals, const int32_t *bases, int k, int dim, int combine,
                                    int G, void *acc, int32_t *out, uint64_t *obs, int *errs) {
    (void)acc; /* the device's own scratch */
    int kk = combine ? 2 : k, g_off = combine ? 0 : -15, z0 = combine ? 0 : 1;
    long long *dw = up((const long long *)w, kk);
    int32_t *dv = up(vals, (size_t)kk * dim), *db = up(bases, kk), *dout = up<int32_t>(nullptr, dim);
    k3q_i128 *dacc = up<k3q_i128>(nullptr, dim);
    int *dnz = up<int>(nullptr, (size_t)G * K3Q_MIX_MAX);
    unsigned long long *dp = up<unsigned long long>(nullptr, 3 * (size_t)G), *dob = up((const unsigned long long *)obs, 9);   /* uploaded, as above */
    errs[0] = 0;
    int *der = up(errs, 1);
    unsigned th = shim_threads();
    K3Q_LAUNCH(k3q_aggm_nz, (unsigned)G, th, dv, kk, dim, G, dnz, der);
    K3Q_LAUNCH(k3q_aggm_acc, (unsigned)G, th, dw, dv, db, kk, dim, G, dnz, dacc, dp, dob, der);
    K3Q_LAUNCH(k3q_aggm_store, (unsigned)G, th, db, kk, dim, g_off, z0, G, dnz, dacc, dp, dout, dob, der);
    sync_check();
    down(out, dout, dim);
    down((unsigned long long *)obs, dob, 9);
    down(errs, der, 1);
    void *all[] = {dw, dv, db, dout, dacc, dnz, dp, dob, der};
    for (void *q : all) CK(cudaFree(q));
}

extern "C" void emu_router_multi(const int64_t *dots, const int32_t *grids, const int64_t *bias, int n, int k, int renorm,
                                 const uint16_t *sig, int G, int64_t *r, int32_t *sel, int64_t *w, uint64_t *obs, int *errs) {
    long long *dd = up((const long long *)dots, n), *db = up((const long long *)bias, n), *dr = up<long long>(nullptr, n),
              *dw = up<long long>(nullptr, k);
    int32_t *dg = up(grids, n), *ds = up(sel, k);
    uint16_t *dsig = up(sig, 65536);
    unsigned long long *dp = up<unsigned long long>(nullptr, G), *dob = up<unsigned long long>(nullptr, 1);
    errs[0] = 0;
    int *der = up(errs, 1);
    unsigned th = shim_threads();
    K3Q_LAUNCH(k3q_k13m_score, (unsigned)G, th, dd, dg, n, dsig, dr, dp, der);
    K3Q_LAUNCH(k3q_k13m_rank, (unsigned)G, th, dr, db, n, k, ds);
    K3Q_LAUNCH(k3q_k13m_weights, 1u, 32u, dr, ds, k, renorm, G, dp, dw, dob, der);
    sync_check();
    down((long long *)r, dr, n);
    down(sel, ds, k);
    down((long long *)w, dw, k);
    down((unsigned long long *)obs, dob, 1);
    down(errs, der, 1);
    void *all[] = {dd, db, dr, dw, dg, ds, dsig, dp, dob, der};
    for (void *q : all) CK(cudaFree(q));
}

extern "C" void emu_router_multib(const int64_t *dots, int ds, const int32_t *grids, int gs, const int64_t *bias, int bs, int n, int k,
                                  int renorm, const uint16_t *sig, int G, int vecs, int64_t *r, int rs, int32_t *sel, int ss,
                                  int64_t *w, int ws, uint64_t *obs, int os, int *errs, int es) {
    size_t vv = (size_t)vecs;
    long long *dd = up((const long long *)dots, vv * ds), *db = up((const long long *)bias, vv * bs), *dr = up((const long long *)r, vv * rs);
    long long *dw = up((const long long *)w, vv * ws);
    int32_t *dg = up(grids, vv * gs), *dsel = up((const int32_t *)sel, vv * ss);
    uint16_t *dsig = up(sig, 65536);
    unsigned long long *dp = up<unsigned long long>(nullptr, vv * G), *dob = up((const unsigned long long *)obs, vv * os);
    for (int v = 0; v < vecs; v++) errs[(size_t)v * es] = 0;
    int *der = up(errs, vv * es);
    unsigned grid = (unsigned)(vecs * G), th = shim_threads();
    K3Q_LAUNCH(k3q_k13mb_score, grid, th, dd, 8LL * ds, dg, 4LL * gs, n, dsig, dr, 8LL * rs, dp, 8LL * G, der, 4LL * es, G);
    K3Q_LAUNCH(k3q_k13mb_rank, grid, th, dr, 8LL * rs, db, 8LL * bs, n, k, dsel, 4LL * ss, G);
    K3Q_LAUNCH(k3q_k13mb_weights, (unsigned)vecs, 32u, dr, 8LL * rs, dsel, 4LL * ss, k, renorm, G, dp, 8LL * G, dw, 8LL * ws, dob, 8LL * os, der, 4LL * es);
    sync_check();
    down((long long *)r, dr, vv * rs);
    down(sel, dsel, vv * ss);
    down((long long *)w, dw, vv * ws);
    down((unsigned long long *)obs, dob, vv * os);
    down(errs, der, vv * es);
    void *all[] = {dd, db, dr, dw, dg, dsel, dsig, dp, dob, der};
    for (void *q : all) CK(cudaFree(q));
}

extern "C" void emu_aggregate_multib(const int64_t *w, int ws, const int32_t *vals, int vs, const int32_t *bases, int bs, int k, int dim,
                                     int combine, int G, int vecs, void *acc, int as, int32_t *out, int outs, uint64_t *obs, int os,
                                     int *errs, int es) {
    (void)acc; /* the accumulators live on the device (dacc) */
    size_t vv = (size_t)vecs;
    int kk = combine ? 2 : k, g_off = combine ? 0 : -15, z0 = combine ? 0 : 1;
    long long *dw = up((const long long *)w, vv * ws);
    int32_t *dv = up(vals, vv * vs), *db = up(bases, vv * bs), *dout = up((const int32_t *)out, vv * outs);
    int *dnz = up<int>(nullptr, vv * G * K3Q_MIX_MAX);
    unsigned long long *dp = up<unsigned long long>(nullptr, vv * 3 * G), *dob = up((const unsigned long long *)obs, vv * os);
    k3q_i128 *dacc = up<k3q_i128>(nullptr, vv * as);
    for (int v = 0; v < vecs; v++) errs[(size_t)v * es] = 0;
    int *der = up(errs, vv * es);
    long long ns = 4LL * G * K3Q_MIX_MAX, ps = 24LL * G;
    unsigned grid = (unsigned)(vecs * G), th = shim_threads();
    K3Q_LAUNCH(k3q_aggmb_nz, grid, th, dv, 4LL * vs, kk, dim, G, dnz, ns, der, 4LL * es);
    K3Q_LAUNCH(k3q_aggmb_acc, grid, th, dw, 8LL * ws, dv, 4LL * vs, db, 4LL * bs, kk, dim, G, dnz, ns, dacc, 16LL * as, dp, ps, dob, 8LL * os, der, 4LL * es);
    K3Q_LAUNCH(k3q_aggmb_store, grid, th, db, 4LL * bs, kk, dim, g_off, z0, G, dnz, ns, dacc, 16LL * as, dp, ps, dout, 4LL * outs, dob, 8LL * os, der, 4LL * es);
    sync_check();
    down(out, dout, vv * outs);
    down((unsigned long long *)obs, dob, vv * os);
    down(errs, der, vv * es);
    void *all[] = {dw, dv, db, dout, dnz, dp, dob, dacc, der};
    for (void *q : all) CK(cudaFree(q));
}

// ---- check_exact.c's entry points: K1, K2 (through K2B), K3 (through K3A) and K3A on a GPU, so the exact-arithmetic checker and
// the alignment words run against the real kernels. Each row a launch, as the emulator runs them.
extern "C" int64_t emu_dense_dot(const int16_t *q, const int32_t *x, int n) {
    int16_t *dq = up(q, n);
    int32_t *dx = up(x, n);
    long long *dd = up<long long>(nullptr, 1), out = 0;
    K3Q_LAUNCH(k3q_k1_dense, 1u, shim_threads() < 32u ? 32u : shim_threads(), dq, dx, 1, n, dd);   // whole warps
    sync_check();
    down(&out, dd, 1);
    void *all[] = {dq, dx, dd};
    for (void *p : all) CK(cudaFree(p));
    return out;
}

// K1 over `rows` rows in ONE launch at the card's block (a warp a row, 8 rows a block). The activation lands on the
// device at the host pointer's offset modulo 16 bytes, so a shifted activation takes the same (scalar) path there.
extern "C" void emu_k1_rows(const int16_t *q, const int32_t *x, int rows, int cols, int64_t *dots) {
    int16_t *dq = up(q, (size_t)rows * (size_t)cols);
    size_t sh = ((uintptr_t)x & 15u) / 4u;
    int32_t *dxb = up<int32_t>(nullptr, (size_t)cols + 4);
    CK(cudaMemcpy(dxb + sh, x, 4 * (size_t)cols, cudaMemcpyHostToDevice));
    long long *dd = up<long long>(nullptr, (size_t)rows);
    unsigned per = K3Q_THREADS / K3Q_WARP;
    K3Q_LAUNCH(k3q_k1_dense, (unsigned)((rows + (int)per - 1) / (int)per), (unsigned)K3Q_THREADS, dq, dxb + sh, rows, cols, dd);
    sync_check();
    down((long long *)dots, dd, (size_t)rows);
    void *all[] = {dq, dxb, dd};
    for (void *p : all) CK(cudaFree(p));
}

extern "C" int32_t emu_to_af1(const int64_t *dots, const int32_t *grids, int n, int32_t *out, uint64_t *sat, int *err) {
    long long *dd = up((const long long *)dots, n);
    int32_t *dg = up(grids, n), *dout = up<int32_t>(nullptr, n), *db = up<int32_t>(nullptr, 1);
    unsigned long long zero = 0, s = 0;
    unsigned long long *ds = up(&zero, 1);
    int ez = 0, e = 0;
    int *de = up(&ez, 1);
    int32_t base = 0;
    unsigned long long *dlo = up<unsigned long long>(nullptr, 1), *dhi = up<unsigned long long>(nullptr, 1);
    int32_t *dgm = up<int32_t>(nullptr, 1);
    K3Q_LAUNCH(k3q_k2b_to_af1, 1u, shim_threads(), dd, dg, n, dout, db, ds, dlo, dhi, dgm, de);
    sync_check();
    down(out, dout, n);
    down(&base, db, 1);
    down(&s, ds, 1);
    down(&e, de, 1);
    *sat += s;
    if (e) *err = 1;
    void *all[] = {dd, dg, dout, db, ds, de, dlo, dhi, dgm};
    for (void *p : all) CK(cudaFree(p));
    return base;
}

// One row of doubled codes through K3A; the alignment words folded into *spread / *hits when they are asked for.
static int64_t shim_mxfp4_row(const int8_t *codes, const int16_t *w_se, const int32_t *ahat, const int16_t *x_se, int cols,
                              int32_t *e_acc, uint32_t *spread, uint64_t *hits) {
    size_t nb = (size_t)cols / 32;
    int8_t *dc = up(codes, (size_t)cols);
    int16_t *dws = up(w_se, nb), *dxs = up(x_se, nb);
    int32_t *da = up(ahat, cols), *de = up<int32_t>(nullptr, 1);
    long long *dd = up<long long>(nullptr, 1), out = 0;
    unsigned sp0 = spread ? *spread : 0;
    unsigned long long h0 = hits ? *hits : 0;
    unsigned *dsp = up(&sp0, 1);
    unsigned long long *dh = up(&h0, 1);
    unsigned th = shim_threads();
    K3Q_LAUNCH(k3q_k3a_mxfp4, 1u, th, (const int8_t *)dc, dws, da, dxs, 1, cols, dd, de, dsp, dh);
    sync_check();
    down(&out, dd, 1);
    down(e_acc, de, 1);
    if (spread) {
        down(&sp0, dsp, 1);
        down(&h0, dh, 1);
        *spread = sp0;
        *hits = h0;
    }
    void *all[] = {dc, dws, dxs, da, de, dd, dsp, dh};
    for (void *p : all) CK(cudaFree(p));
    return out;
}
extern "C" int64_t emu_mxfp4_row(const int8_t *codes, const int16_t *w_se, const int32_t *ahat, const int16_t *x_se, int cols,
                                 int32_t *e_acc) {
    return shim_mxfp4_row(codes, w_se, ahat, x_se, cols, e_acc, nullptr, nullptr);
}
extern "C" int64_t emu_mxfp4_row_align(const int8_t *codes, const int16_t *w_se, const int32_t *ahat,
                                       const int16_t *x_se, int cols, int32_t *e_acc, uint32_t *spread, uint64_t *hits) {
    return shim_mxfp4_row(codes, w_se, ahat, x_se, cols, e_acc, spread, hits);
}

extern "C" void emu_k1c_dense(const int16_t *q, const int32_t *x, int rows, int cols, int T, int64_t *dots) {
    int16_t *dq = up(q, (size_t)rows * cols);
    int32_t *dx = up(x, (size_t)T * cols);
    long long *dd = up<long long>(nullptr, (size_t)T * rows);
    unsigned grid = (unsigned)(((rows + K3Q_K1C_R - 1) / K3Q_K1C_R) * ((T + K3Q_K1C_T - 1) / K3Q_K1C_T));
    K3Q_LAUNCH(k3q_k1c_dense, grid, 256, dq, dx, rows, cols, T, dd);
    sync_check();
    down((long long *)dots, dd, (size_t)T * rows);
    void *all[] = {dq, dx, dd};
    for (void *p : all) CK(cudaFree(p));
}

// K1M keeps the activations' offset modulo 16 (as emu_k1_rows), so an unaligned case takes the scalar path here too.
extern "C" void emu_k1m_dense(const int16_t *q, const int32_t *x, int rows, int cols, int T, int64_t *dots) {
    int16_t *dq = up(q, (size_t)rows * (size_t)cols);
    size_t sh = ((uintptr_t)x & 15u) / 4u;
    int32_t *dxb = up<int32_t>(nullptr, (size_t)T * (size_t)cols + 4);
    CK(cudaMemcpy(dxb + sh, x, 4 * (size_t)T * (size_t)cols, cudaMemcpyHostToDevice));
    long long *dd = up<long long>(nullptr, (size_t)T * (size_t)rows);
    unsigned per = K3Q_THREADS / K3Q_WARP;
    K3Q_LAUNCH(k3q_k1m_dense, (unsigned)((rows + (int)per - 1) / (int)per), (unsigned)K3Q_THREADS, dq, dxb + sh, rows, cols, T, dd);
    sync_check();
    down((long long *)dots, dd, (size_t)T * (size_t)rows);
    void *all[] = {dq, dxb, dd};
    for (void *p : all) CK(cudaFree(p));
}

extern "C" void emu_k1d_dense(const int16_t *q, const int32_t *x, int rows, int cols, int T, int64_t *dots) {
    int16_t *dq = up(q, (size_t)rows * cols);
    int32_t *dx = up(x, (size_t)T * cols);
    long long *dd = up<long long>(nullptr, (size_t)T * rows);
    unsigned grid = (unsigned)((rows + K3Q_K1D_R - 1) / K3Q_K1D_R);
    K3Q_LAUNCH(k3q_k1d_dense, grid, 256, dq, dx, rows, cols, T, dd);
    sync_check();
    down((long long *)dots, dd, (size_t)T * rows);
    void *all[] = {dq, dx, dd};
    for (void *p : all) CK(cudaFree(p));
}




extern "C" int64_t emu_mxfp4_row_dp4a(const uint8_t *bytes, const int16_t *w_se, const int32_t *ahat, const int16_t *x_se,
                                      int cols, int32_t *e_acc, uint32_t *spread, uint64_t *hits) {
    size_t nb = (size_t)cols / 32, nw = (size_t)cols / 4;
    uint8_t *dc = up(bytes, (size_t)cols / 2);
    int16_t *dws = up(w_se, nb), *dxs = up(x_se, nb);
    int32_t *da = up(ahat, cols), *de = up<int32_t>(nullptr, 1);
    uint32_t *dp = up<uint32_t>(nullptr, 3 * nw);
    long long *dd = up<long long>(nullptr, 1), out = 0;
    unsigned sp0 = *spread;
    unsigned long long h0 = *hits;
    unsigned *dsp = up(&sp0, 1);
    unsigned long long *dh = up(&h0, 1);
    unsigned th = shim_threads();
    K3Q_LAUNCH(k3q_planes, 2u, th, (const int32_t *)da, cols, 1, dp);
    K3Q_LAUNCH(k3q_k3pda_mxfp4, 1u, th, (const uint8_t *)dc, dws, (const uint32_t *)dp, dxs, 1, cols, dd, de, dsp, dh);
    sync_check();
    down(&out, dd, 1);
    down(e_acc, de, 1);
    down(&sp0, dsp, 1);
    down(&h0, dh, 1);
    *spread = sp0;
    *hits = h0;
    void *all[] = {dc, dws, dxs, da, de, dp, dd, dsp, dh};
    for (void *p : all) CK(cudaFree(p));
    return out;
}

// K3PDAM over one record's packed rows: emu_kernels.cpp's emu_k3pda_many_rows through the CUDA runtime (a decoy item 0
// over a zero activation, then the rows as items of sizes[k % n_sizes] rows; one launch of 256 threads a block).
extern "C" void emu_k3pda_many_rows(const uint8_t *packed, const int16_t *w_se, int n_rows, const int32_t *ahat,
                                    const int16_t *x_se, int cols, const int *sizes, int n_sizes, int64_t *dots,
                                    int32_t *e_acc, uint32_t *spread, uint64_t *hits, int *n_items) {
    size_t nb = (size_t)cols / 32, nw = (size_t)cols / 4;
    uint8_t *dc = up(packed, (size_t)n_rows * (size_t)(cols / 2));
    // The decoy's zero activation, uploaded from zeroed host buffers (the host-mode runtime has no cudaMemset).
    std::vector<int16_t> zse(nb, 0);
    std::vector<uint32_t> zpl(3 * nw, 0u);
    int16_t *dws = up(w_se, (size_t)n_rows * nb), *dxs = up(x_se, nb), *dzs = up(zse.data(), nb);
    int32_t *da = up(ahat, cols), *de = up<int32_t>(nullptr, (size_t)n_rows + 1);
    uint32_t *dp = up<uint32_t>(nullptr, 3 * nw), *dz = up(zpl.data(), 3 * nw);
    long long *dd = up<long long>(nullptr, (size_t)n_rows + 1);
    unsigned sp0 = *spread;
    unsigned long long h0 = *hits;
    unsigned *dsp = up(&sp0, 1);
    unsigned long long *dh = up(&h0, 1);
    std::vector<k3q_k3pda_item> items;
    const int per = 256 / K3Q_WARP;
    int block0 = 0;
    auto add = [&](const uint8_t *b, const int16_t *ws, const uint32_t *pl, const int16_t *xs, int rows, long long *d, int32_t *ea) {
        k3q_k3pda_item it{};
        it.bytes = (unsigned long long)(uintptr_t)b;
        it.w_se = (unsigned long long)(uintptr_t)ws;
        it.planes = (unsigned long long)(uintptr_t)pl;
        it.x_se = (unsigned long long)(uintptr_t)xs;
        it.dots = (unsigned long long)(uintptr_t)d;
        it.e_acc = (unsigned long long)(uintptr_t)ea;
        it.rows = rows;
        it.cols = cols;
        it.block0 = block0;
        items.push_back(it);
        block0 += (rows + per - 1) / per;
    };
    // The decoy writes the slot past the rows' (index n_rows), never read back.
    add(dc, dws, dz, dzs, 1, dd + n_rows, de + n_rows);
    for (int k = 0, r0 = 0; r0 < n_rows; k++) {
        int n = sizes[k % n_sizes] < n_rows - r0 ? sizes[k % n_sizes] : n_rows - r0;
        add(dc + (size_t)r0 * (size_t)(cols / 2), dws + (size_t)r0 * nb, dp, dxs, n, dd + r0, de + r0);
        r0 += n;
    }
    k3q_k3pda_item *dit = up(items.data(), items.size());
    unsigned th = shim_threads();
    K3Q_LAUNCH(k3q_planes, 2u, th, (const int32_t *)da, cols, 1, dp);
    K3Q_LAUNCH(k3q_k3pda_many, (unsigned)block0, 256u, (const k3q_k3pda_item *)dit, (int)items.size(), dsp, dh);
    sync_check();
    down((long long *)dots, dd, (size_t)n_rows);
    down(e_acc, de, (size_t)n_rows);
    down(&sp0, dsp, 1);
    down(&h0, dh, 1);
    *spread = sp0;
    *hits = h0;
    *n_items = (int)items.size();
    void *all[] = {dc, dws, dxs, dzs, da, de, dp, dz, dd, dsp, dh, dit};
    for (void *p : all) CK(cudaFree(p));
}

extern "C" void emu_mla_core(const int32_t *q, int q_e, const int32_t *att, int T, const int32_t *k_pass, const int32_t *k_rot,
                             const int32_t *v, const uint16_t *gate, int h_n, int dn, int dr, int dvh, int64_t scale,
                             const uint16_t *exp_t, int32_t *gated, uint64_t *obs, int P) {
    int32_t *dq = up(q, (size_t)h_n * (dn + dr)), *da = up(att, T), *dkp = up(k_pass, (size_t)P * h_n * dn), *dkr = up(k_rot, (size_t)P * dr),
            *dv = up(v, (size_t)P * h_n * dvh), *dg = up<int32_t>(nullptr, (size_t)h_n * dvh);
    uint16_t *dgate = up(gate, (size_t)h_n * dvh), *dexp = up(exp_t, 65536);
    for (int i = 0; i < 4 * h_n; i++) obs[i] = 0;
    unsigned long long *dob = up((const unsigned long long *)obs, 4 * (size_t)h_n);
    K3Q_LAUNCH(k3q_k18_mla_core, (unsigned)h_n, shim_threads(), dq, q_e, da, T, dkp, dkr, dv, dgate, h_n, dn, dr, dvh, (long long)scale,
               dexp, dg, dob);
    sync_check();
    down(gated, dg, (size_t)h_n * dvh);
    down((unsigned long long *)obs, dob, 4 * (size_t)h_n);
    void *all[] = {dq, da, dkp, dkr, dv, dg, dgate, dexp, dob};
    for (void *p : all) CK(cudaFree(p));
}

extern "C" void emu_dsa_scores(const int32_t *q, const int32_t *w, const int32_t *keys, int n, int heads, int d, int64_t *scores,
                               uint64_t *err) {
    int32_t *dq = up(q, (size_t)heads * d), *dw = up(w, (size_t)heads), *dk = up(keys, (size_t)n * d);
    long long *ds = up((const long long *)scores, (size_t)n); /* the caller's poisoned words: nothing comes from a zeroed buffer */
    *err = 0;
    unsigned long long *de = up((const unsigned long long *)err, 1);
    unsigned rows = shim_threads() / 32;
    K3Q_LAUNCH(k3q_k19_dsa_scores, ((unsigned)n + rows - 1) / rows, shim_threads(), dq, dw, dk, n, heads, d, ds, de);
    sync_check();
    down((long long *)scores, ds, (size_t)n);
    down((unsigned long long *)err, de, 1);
    void *all[] = {dq, dw, dk, ds, de};
    for (void *p : all) CK(cudaFree(p));
}
