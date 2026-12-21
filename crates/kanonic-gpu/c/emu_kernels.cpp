// emu_kernels.cpp: the CUDA kernels of k3q_kernels.cu run on the CPU, for the check before any GPU.
// Each GPU thread is a std::thread, __syncthreads() a std::barrier, __shared__ a static (one block runs at a time),
// atomics the compiler's. Linked with check_exact.c built with -DK3Q_EMULATE, whose three calls then go through the
// kernels instead of the header's sequential reference. Build:
//   g++ -std=c++20 -O2 -c emu_kernels.cpp && gcc -O2 -std=c11 -DK3Q_EMULATE -c check_exact.c && g++ -pthread -o emu ...
// The block size is K3Q_EMU_THREADS (environment), default 256: the GPU's.

#include "emu_preamble.h"

extern "C" int64_t emu_dense_dot(const int16_t *q, const int32_t *x, int n) {
    long long out = 0;
    unsigned b = emu_threads() < K3Q_WARP ? K3Q_WARP : emu_threads();   // K1 runs whole warps (a warp a row)
    emu_launch_n(1, b, [&] { k3q_k1_dense(q, x, 1, n, &out); });
    return out;
}

// K1 over `rows` rows in ONE launch at the card's block (K3Q_THREADS: 8 rows a block, a warp a row), as the backend
// launches it: the row index across warps and blocks, a last block with fewer rows, and the per-row alignment.
extern "C" void emu_k1_rows(const int16_t *q, const int32_t *x, int rows, int cols, int64_t *dots) {
    unsigned per = K3Q_THREADS / K3Q_WARP;
    emu_launch_n((unsigned)((rows + (int)per - 1) / (int)per), K3Q_THREADS,
                 [&] { k3q_k1_dense(q, x, rows, cols, (long long *)dots); });
}

// K2's records through K2B with ONE vector: the backend's stores have no single-vector entry, and K2B's body is K2's.
extern "C" int32_t emu_to_af1(const int64_t *dots, const int32_t *grids, int n, int32_t *out, uint64_t *sat, int *err) {
    int32_t base = 0, gmin = 0;
    unsigned long long s = 0, lo = 0, hi = 0;
    int e = 0;
    emu_launch(1, [&] { k3q_k2b_to_af1((const long long *)dots, grids, n, out, &base, &s, &lo, &hi, &gmin, &e); });
    *sat += s;
    if (e) *err = 1;
    return base;
}

// K2B: `vecs` vectors at once, a block each; sat and err are per vector and zeroed here, as the backend does.
extern "C" void emu_to_af1_batch(const int64_t *dots, const int32_t *grids, int n, int vecs, int32_t *out, int32_t *base,
                                 uint64_t *sat, uint64_t *amax_lo, uint64_t *amax_hi, int32_t *gmin, int *err) {
    for (int k = 0; k < vecs; k++) {
        sat[k] = 0;
        err[k] = 0;
    }
    emu_launch((unsigned)vecs, [&] {
        k3q_k2b_to_af1((const long long *)dots, grids, n, out, base, (unsigned long long *)sat,
                       (unsigned long long *)amax_lo, (unsigned long long *)amax_hi, gmin, err);
    });
}

// K8: `heads` head norms and gates, a block each; errs zeroed here, as the backend does.
extern "C" void emu_kda_norm_gate(const int64_t *o, int dv, int heads, int e, const int16_t *w, int e_w, int out_grid,
                                  int eps_e_min, uint64_t eps_den, const int64_t *gate, int32_t *on, int32_t *gated,
                                  uint64_t *obs, int *errs) {
    for (int h = 0; h < heads; h++) errs[h] = 0;
    emu_launch((unsigned)heads, [&] {
        k3q_k8_kda_norm_gate((const long long *)o, dv, e, w, e_w, out_grid, eps_e_min, (unsigned long long)eps_den,
                             (const long long *)gate, on, gated, (unsigned long long *)obs, errs);
    });
}

// K5D: the dense middle, each vector launched as TWO blocks (the vector twice), so a block reads its own
// offset; the first block's outputs are returned. Then the grids kernel on a probe e_rows, checked against the base.
extern "C" void emu_dense_middle(const int64_t *gd, const int32_t *gg, const int64_t *ud, const int32_t *ug, int n,
                                 const int16_t *tanh4, const uint16_t *sig, const int16_t *tanh25, int32_t *aa,
                                 int32_t *abase, k3q_mid_stats *st, int *err) {
    size_t N = (size_t)n;
    std::vector<long long> gd2(2 * N), ud2(2 * N), act2(2 * N);
    std::vector<int32_t> gg2(2 * N), ug2(2 * N), ga2(2 * N), ua2(2 * N), aa2(2 * N), ab2(2);
    std::vector<int16_t> g92(2 * N), u92(2 * N);
    for (size_t s = 0; s < 2; s++)
        for (size_t i = 0; i < N; i++) {
            gd2[s * N + i] = gd[i];
            ud2[s * N + i] = ud[i];
            gg2[s * N + i] = gg[i];
            ug2[s * N + i] = ug[i];
        }
    k3q_mid_stats st2[2];
    int err2[2] = {0, 0};
    emu_launch_n(2, K3Q_K5_THREADS, [&] {   // the card's block
        k3q_k5d_dense_middle(gd2.data(), gg2.data(), ud2.data(), ug2.data(), n, tanh4, sig, tanh25, ga2.data(), ua2.data(),
                             g92.data(), u92.data(), act2.data(), aa2.data(), ab2.data(), st2, err2);
    });
    bool same = ab2[0] == ab2[1] && err2[0] == err2[1];
    for (size_t i = 0; i < N && same; i++) same = aa2[i] == aa2[N + i];
    for (size_t i = 0; i < N; i++) aa[i] = aa2[i];
    *abase = ab2[0];
    *st = st2[0];
    *err = err2[0] || !same;
    // The grids kernel: e_rows = 0..63 shifted, against the base just computed.
    std::vector<int32_t> er(64), gr(64);
    for (int r = 0; r < 64; r++) er[r] = r - 30;
    emu_launch(1, [&] { k3q_grids_from_base(er.data(), &ab2[0], 64, gr.data()); });
    for (int r = 0; r < 64; r++)
        if (gr[r] != er[r] + ab2[0]) *err = 1;
    // KGRB: two vectors in one launch, the bases two ints apart (the second three below), the outputs 69 apart with a
    // poisoned gap.
    int32_t bb[3] = {ab2[0], 0x7fff, ab2[0] - 3};
    std::vector<int32_t> g2(2 * 69, INT32_MIN);
    emu_launch(2, [&] { k3q_grids_from_base_b(er.data(), bb, 8, 64, g2.data(), 4 * 69); });
    for (int r = 0; r < 64; r++)
        if (g2[r] != er[r] + ab2[0] || g2[69 + r] != er[r] + ab2[0] - 3) *err = 1;
    if (g2[64] != INT32_MIN || g2[69 + 64] != INT32_MIN) *err = 1;
}

// K3Q_EMU_K2F=1 in the environment: the multi-block stores below run as K2F / K2FB (ONE launch) instead of K2M / K2MB
// (three), so tests/exact.rs checks both on the same vectors. K3Q_EMU_K2F=2: the one-vector store runs as K2FR, its
// grids given as row exponents (each grid minus 37) and a base of 37.
static bool emu_k2f() {
    const char *s = std::getenv("K3Q_EMU_K2F");
    return s && (s[0] == '1' || s[0] == '2');
}
static bool emu_k2fr() {
    const char *s = std::getenv("K3Q_EMU_K2F");
    return s && s[0] == '2';
}

// K2F: one vector's to_af1 over G blocks in ONE launch; sat and err zeroed here (check_k2f.c calls it beside K2M).
extern "C" void emu_to_af1_fused(const int64_t *dots, const int32_t *grids, int n, int G, int32_t *out, int32_t *base,
                                 uint64_t *sat, uint64_t *amax_lo, uint64_t *amax_hi, int32_t *gmin, int *err) {
    *sat = 0;
    *err = 0;
    emu_launch((unsigned)G, [&] {
        k3q_k2f((const long long *)dots, grids, n, G, out, base, (unsigned long long *)amax_lo,
                (unsigned long long *)amax_hi, gmin, (unsigned long long *)sat, err);
    });
}

// K2M: one vector's to_af1 over G blocks, the three passes as three launches (as the backend launches
// them); sat and err zeroed here. With K3Q_EMU_K2F=1, K2F's one launch.
extern "C" void emu_to_af1_multi(const int64_t *dots, const int32_t *grids, int n, int G, int32_t *out, int32_t *base,
                                 uint64_t *sat, uint64_t *amax_lo, uint64_t *amax_hi, int32_t *gmin, int *err) {
    std::vector<int> pf((size_t)G);
    std::vector<int32_t> pg((size_t)G);
    std::vector<unsigned long long> pl((size_t)G), ph((size_t)G);
    *sat = 0;
    *err = 0;
    const long long *d = (const long long *)dots;
    if (emu_k2fr()) {
        std::vector<int32_t> er((size_t)n);
        for (int i = 0; i < n; i++) er[(size_t)i] = grids[i] - 37;
        const int32_t gb = 37;
        emu_launch((unsigned)G, [&] {
            k3q_k2fr(d, er.data(), &gb, n, G, out, base, (unsigned long long *)amax_lo, (unsigned long long *)amax_hi, gmin,
                     (unsigned long long *)sat, err);
        });
        return;
    }
    if (emu_k2f()) {
        emu_to_af1_fused(dots, grids, n, G, out, base, sat, amax_lo, amax_hi, gmin, err);
        return;
    }
    emu_launch((unsigned)G, [&] { k3q_k2m_grid(d, grids, n, G, pf.data(), pg.data()); });
    emu_launch((unsigned)G, [&] { k3q_k2m_amax(d, grids, n, G, pf.data(), pg.data(), pl.data(), ph.data(), err); });
    emu_launch((unsigned)G, [&] {
        k3q_k2m_encode(d, grids, n, G, pf.data(), pg.data(), pl.data(), ph.data(), out, base,
                       (unsigned long long *)amax_lo, (unsigned long long *)amax_hi, gmin, (unsigned long long *)sat, err);
    });
}

// K2MB: a batch of `vecs` vectors over vecs·G blocks, the three passes as three launches; sat and err
// (one a vector) zeroed here.
extern "C" void emu_to_af1_multib(const int64_t *dots, const int32_t *grids, int n, int vecs, int G, int32_t *out,
                                  int32_t *base, uint64_t *sat, uint64_t *amax_lo, uint64_t *amax_hi, int32_t *gmin, int *err) {
    size_t vg = (size_t)vecs * (size_t)G;
    std::vector<int> pf(vg);
    std::vector<int32_t> pg(vg);
    std::vector<unsigned long long> pl(vg), ph(vg);
    for (int v = 0; v < vecs; v++) {
        sat[v] = 0;
        err[v] = 0;
    }
    const long long *d = (const long long *)dots;
    unsigned grid = (unsigned)vg;
    if (emu_k2f()) {
        emu_launch(grid, [&] {
            k3q_k2fb(d, grids, n, G, out, base, (unsigned long long *)amax_lo, (unsigned long long *)amax_hi, gmin,
                     (unsigned long long *)sat, err);
        });
        return;
    }
    emu_launch(grid, [&] { k3q_k2mb_grid(d, grids, n, G, pf.data(), pg.data()); });
    emu_launch(grid, [&] { k3q_k2mb_amax(d, grids, n, G, pf.data(), pg.data(), pl.data(), ph.data(), err); });
    emu_launch(grid, [&] {
        k3q_k2mb_encode(d, grids, n, G, pf.data(), pg.data(), pl.data(), ph.data(), out, base, (unsigned long long *)amax_lo,
                        (unsigned long long *)amax_hi, gmin, (unsigned long long *)sat, err);
    });
}

// The dense middle over G blocks, as the backend chains it: K2M (g), K2M (u), the element-wise pass, the
// activation's store. Reported in K5's k3q_mid_stats layout (the three stores' saturations summed, their observations,
// the Q6.9 counters), so the D records' checker applies unchanged.
extern "C" void emu_dense_middle_multi(const int64_t *gd, const int32_t *gg, const int64_t *ud, const int32_t *ug, int n,
                                       int G, const int16_t *tanh4, const uint16_t *sig, const int16_t *tanh25, int32_t *aa,
                                       int32_t *abase, k3q_mid_stats *st, int *err) {
    size_t N = (size_t)n;
    std::vector<int32_t> ga(N), ua(N);
    int32_t gb, ub, gg0, ug0;
    uint64_t gs, us, glo, ghi, ulo, uhi;
    int ge, ue;
    emu_to_af1_multi(gd, gg, n, G, ga.data(), &gb, &gs, &glo, &ghi, &gg0, &ge);
    emu_to_af1_multi(ud, ug, n, G, ua.data(), &ub, &us, &ulo, &uhi, &ug0, &ue);
    std::vector<long long> act(N);
    std::vector<unsigned long long> part(6 * (size_t)G);
    unsigned long long q69s = 0, asat = 0, alo = 0, ahi = 0;
    long long q69a[2] = {0, 0};
    int32_t agrid = 0;
    int e = 0;
    emu_launch((unsigned)G, [&] {
        k3q_mid_act(ga.data(), &gb, ua.data(), &ub, n, G, tanh4, sig, tanh25, act.data(), part.data(), &q69s, &e);
    });
    emu_launch((unsigned)G, [&] { k3q_mid_store(act.data(), n, G, part.data(), aa, abase, q69a, &alo, &ahi, &agrid, &asat, &e); });
    st->af1_store_sat = gs + us + asat;
    st->q69_sat = q69s;
    st->e4m3_clamp = 0;
    st->store_amax[0].lo = glo; st->store_amax[0].hi = ghi; st->store_grid[0] = gg0;
    st->store_amax[1].lo = ulo; st->store_amax[1].hi = uhi; st->store_grid[1] = ug0;
    st->store_amax[2].lo = alo; st->store_amax[2].hi = ahi; st->store_grid[2] = agrid;
    st->q69_amax[0] = q69a[0];
    st->q69_amax[1] = q69a[1];
    *err = ge || ue || e;
}

// K3's records through K3A (the backend's kernel for doubled codes), its alignment words dropped.
extern "C" int64_t emu_mxfp4_row(const int8_t *codes, const int16_t *w_se, const int32_t *ahat, const int16_t *x_se, int cols,
                                 int32_t *e_acc) {
    long long out = 0;
    unsigned sp = 0;
    unsigned long long h = 0;
    emu_launch(1, [&] { k3q_k3a_mxfp4(codes, w_se, ahat, x_se, 1, cols, &out, e_acc, &sp, &h); });
    return out;
}

// One row of doubled codes through K3A, the alignment words folded into *spread / *hits.
extern "C" int64_t emu_mxfp4_row_align(const int8_t *codes, const int16_t *w_se, const int32_t *ahat,
                                       const int16_t *x_se, int cols, int32_t *e_acc, uint32_t *spread, uint64_t *hits) {
    long long out = 0;
    unsigned sp = *spread;
    unsigned long long h = *hits;
    emu_launch(1, [&] { k3q_k3a_mxfp4(codes, w_se, ahat, x_se, 1, cols, &out, e_acc, &sp, &h); });
    *spread = sp;
    *hits = h;
    return out;
}

// K3PDAS: one batch from the router's ids and a table of host pointers (check_k3pdas.c), at the emulator's block size.
extern "C" void emu_k3pda_sel(const uint64_t *table, const int32_t *sel, int k, int n_experts, int which, int rows, int cols,
                              int opitch, const uint32_t *planes, const int32_t *ahat, const int16_t *xse, int64_t *d0,
                              int32_t *e0, int64_t *d1, int32_t *e1, uint32_t *spread, uint64_t *hits, int *errs) {
    unsigned per = emu_threads() / K3Q_WARP;
    unsigned items = which ? (unsigned)k : 2u * (unsigned)k, bpi = ((unsigned)rows + per - 1) / per;
    unsigned sp = *spread;
    unsigned long long h = *hits;
    *errs = 0;
    emu_launch(items * bpi, [&] {
        k3q_k3pda_sel((const unsigned long long *)table, sel, k, n_experts, which, rows, cols, opitch, planes, ahat, xse,
                      (long long *)d0, e0, (long long *)d1, e1, &sp, &h, errs);
    });
    *spread = sp;
    *hits = h;
}

// K22, the MLA cache's fixed-base stores, over `blocks` blocks (check_kvstore.c); its four words zeroed here.
extern "C" void emu_kv_store(const int64_t *dots, const int32_t *grids, int h_n, int dn, int dvh, int base_k, int base_v,
                             int32_t *out_k, int32_t *out_v, int64_t *out_wide, unsigned blocks, uint64_t *words) {
    unsigned long long w[4] = {0, 0, 0, 0};
    emu_launch(blocks, [&] {
        k3q_kv_store((const long long *)dots, grids, h_n, dn, dvh, base_k, base_v, out_k, out_v, (long long *)out_wide, w);
    });
    for (int i = 0; i < 4; i++) words[i] = w[i];
}

// K23, the MLA gate, over `blocks` blocks (check_gate.c); its three words zeroed here.
extern "C" void emu_sig_gate(const int32_t *vals, const int32_t *base, int n, const uint16_t *sig_t, uint16_t *out, unsigned blocks,
                             uint64_t *words) {
    unsigned long long w[3] = {0, 0, 0};
    emu_launch(blocks, [&] { k3q_sig_gate(vals, base, n, sig_t, out, w); });
    for (int i = 0; i < 3; i++) words[i] = w[i];
}

// K24, BLAKE3 of `leaves` messages (check_blake3.c), a block a message.
extern "C" void emu_blake3_leaves(const uint8_t *prefix, int plen, const int32_t *data, long long stride, long long elems, int leaves,
                                  uint32_t *out) {
    emu_launch((unsigned)leaves, [&] { k3q_blake3_leaves(prefix, plen, data, stride, elems, out); });
}

// k3q_planes alone (check_k3dp8.c reads the groups' marks).
extern "C" void emu_planes(const int32_t *ahat, int n, int vecs, uint32_t *planes) {
    emu_launch(2, [&] { k3q_planes(ahat, n, vecs, planes); });
}

// One packed row through k3q_planes then K3PDA, the alignment words folded into *spread / *hits.
extern "C" int64_t emu_mxfp4_row_dp4a(const uint8_t *bytes, const int16_t *w_se, const int32_t *ahat, const int16_t *x_se,
                                      int cols, int32_t *e_acc, uint32_t *spread, uint64_t *hits) {
    std::vector<uint32_t> planes(3 * (size_t)cols / 4);
    emu_launch(2, [&] { k3q_planes(ahat, cols, 1, planes.data()); });
    long long out = 0;
    unsigned sp = *spread;
    unsigned long long h = *hits;
    emu_launch(1, [&] { k3q_k3pda_mxfp4(bytes, w_se, planes.data(), x_se, 1, cols, &out, e_acc, &sp, &h); });
    *spread = sp;
    *hits = h;
    return out;
}

// K3PDAM over one record's packed rows: the rows as items of sizes[k % n_sizes] rows each, after a
// DECOY item 0 (the first row over a ZERO activation, into scratch words): a kernel that gave item 0's activation to
// every item would zero every real dot. ONE launch at the backend's block size (256 threads: 8 rows a block), so an
// item of 1, 7, 9 or 17 rows ends mid-block and the binary search crosses item edges inside a block's span.
extern "C" void emu_k3pda_many_rows(const uint8_t *packed, const int16_t *w_se, int n_rows, const int32_t *ahat,
                                    const int16_t *x_se, int cols, const int *sizes, int n_sizes, int64_t *dots,
                                    int32_t *e_acc, uint32_t *spread, uint64_t *hits, int *n_items) {
    size_t nb = (size_t)cols / 32, nw = (size_t)cols / 4;
    std::vector<uint32_t> planes(3 * nw), zplanes(3 * nw, 0u);
    std::vector<int16_t> zse(nb, 0);
    emu_launch(2, [&] { k3q_planes(ahat, cols, 1, planes.data()); });
    long long scratch_d = 0;
    int32_t scratch_e = 0;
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
    add(packed, w_se, zplanes.data(), zse.data(), 1, &scratch_d, &scratch_e);
    for (int k = 0, r0 = 0; r0 < n_rows; k++) {
        int n = sizes[k % n_sizes] < n_rows - r0 ? sizes[k % n_sizes] : n_rows - r0;
        add(packed + (size_t)r0 * (size_t)(cols / 2), w_se + (size_t)r0 * nb, planes.data(), x_se, n, (long long *)dots + r0, e_acc + r0);
        r0 += n;
    }
    unsigned sp = *spread;
    unsigned long long h = *hits;
    emu_launch_n((unsigned)block0, 256u, [&] { k3q_k3pda_many(items.data(), (int)items.size(), &sp, &h); });
    *spread = sp;
    *hits = h;
    *n_items = (int)items.size();
}

// K1C: the register-tiled batch (32 rows x 32 tokens a block, four accumulators a thread).
extern "C" void emu_k1c_dense(const int16_t *q, const int32_t *x, int rows, int cols, int T, int64_t *dots) {
    unsigned grid = (unsigned)(((rows + K3Q_K1C_R - 1) / K3Q_K1C_R) * ((T + K3Q_K1C_T - 1) / K3Q_K1C_T));
    emu_launch_n(grid, 256, [&] { k3q_k1c_dense(q, x, rows, cols, T, (long long *)dots); });
}

// K1M: K1 over T activations in one launch at the card's block (8 rows a block, a warp a row).
extern "C" void emu_k1m_dense(const int16_t *q, const int32_t *x, int rows, int cols, int T, int64_t *dots) {
    unsigned per = K3Q_THREADS / K3Q_WARP;
    emu_launch_n((unsigned)((rows + (int)per - 1) / (int)per), K3Q_THREADS,
                 [&] { k3q_k1m_dense(q, x, rows, cols, T, (long long *)dots); });
}

// K1D: the whole chunk (up to 128 tokens) in the block, 16 accumulators a thread.
extern "C" void emu_k1d_dense(const int16_t *q, const int32_t *x, int rows, int cols, int T, int64_t *dots) {
    unsigned grid = (unsigned)((rows + K3Q_K1D_R - 1) / K3Q_K1D_R);
    emu_launch_n(grid, 256, [&] { k3q_k1d_dense(q, x, rows, cols, T, (long long *)dots); });
}

// K5: one expert's MoE middle, run as a TWO-expert launch (the record in both slots), so the kernel's
// per-expert offsets are exercised; slot 1's results are returned, and any difference between the slots is an error.
extern "C" void emu_moe_middle(const int64_t *gd, const int32_t *gg, const int64_t *ud, const int32_t *ug, int n,
                               const int16_t *tanh4, const uint16_t *sig, const int16_t *tanh25, int32_t *ga,
                               int32_t *ua, int16_t *g9, int16_t *u9, int64_t *act, int32_t *aa, int32_t *ahat,
                               int16_t *scale_exps, k3q_mid_stats *st, int *err) {
    size_t N = (size_t)n, nb = N / K3Q_MXFP8_BLOCK;
    std::vector<long long> gd2(2 * N), ud2(2 * N), act2(2 * N);
    std::vector<int32_t> gg2(2 * N), ug2(2 * N), ga2(2 * N), ua2(2 * N), aa2(2 * N), ahat2(2 * N);
    std::vector<int16_t> g92(2 * N), u92(2 * N), se2(2 * nb);
    for (size_t s = 0; s < 2; s++)
        for (size_t i = 0; i < N; i++) {
            gd2[s * N + i] = gd[i];
            ud2[s * N + i] = ud[i];
            gg2[s * N + i] = gg[i];
            ug2[s * N + i] = ug[i];
        }
    k3q_mid_stats st2[2];
    int errs[2] = {0, 0};
    emu_launch_n(2, K3Q_K5_THREADS, [&] {   // the card's block
        k3q_k5_moe_middle(gd2.data(), gg2.data(), ud2.data(), ug2.data(), n, tanh4, sig, tanh25, ga2.data(), ua2.data(),
                          g92.data(), u92.data(), act2.data(), aa2.data(), ahat2.data(), se2.data(), st2, errs);
    });
    int differ = 0;
    for (size_t i = 0; i < N; i++) differ |= ahat2[i] != ahat2[N + i];
    for (size_t b = 0; b < nb; b++) differ |= se2[b] != se2[nb + b];
    for (size_t i = 0; i < N; i++) {
        ga[i] = ga2[N + i];
        ua[i] = ua2[N + i];
        g9[i] = g92[N + i];
        u9[i] = u92[N + i];
        act[i] = act2[N + i];
        aa[i] = aa2[N + i];
        ahat[i] = ahat2[N + i];
    }
    for (size_t b = 0; b < nb; b++) scale_exps[b] = se2[nb + b];
    *st = st2[1];
    if (errs[0] || errs[1] || differ) *err = 1;
}

// K6: one KDA head's step, run as a TWO-head launch (the record in both slots), so the kernel's per-head
// offsets are exercised; slot 1's results are returned, and any difference between the slots counts as a saturation
// mismatch (the checker then fails).
extern "C" int64_t emu_kda_head_step(int32_t *st, int dk, int dv, const uint16_t *alpha, uint16_t beta, const int16_t *k,
                                     const int16_t *q, const int32_t *v, unsigned sk_rshr, unsigned v_align, int64_t *o,
                                     uint64_t *sat) {
    size_t n = (size_t)dk * (size_t)dv;
    std::vector<int32_t> st2(2 * n), v2(2 * (size_t)dv);
    std::vector<uint16_t> a2(2 * (size_t)dk), b2 = {beta, beta};
    std::vector<int16_t> k2(2 * (size_t)dk), q2(2 * (size_t)dk);
    std::vector<long long> o2(2 * (size_t)dv), am(2);
    std::vector<unsigned long long> sa(2);
    for (size_t s = 0; s < 2; s++) {
        for (size_t i = 0; i < n; i++) st2[s * n + i] = st[i];
        for (int i = 0; i < dk; i++) { a2[s * dk + i] = alpha[i]; k2[s * dk + i] = k[i]; q2[s * dk + i] = q[i]; }
        for (int j = 0; j < dv; j++) v2[s * dv + j] = v[j];
    }
    // K3Q_EMU_K6P in the environment: K6P (several threads a column) instead of K6, on the same records; =1 at
    // K3Q_EMU_THREADS, =512 at the card's block (K3Q_K6P_THREADS).
    const char *p6 = std::getenv("K3Q_EMU_K6P");
    if (p6 && std::atoi(p6) == K3Q_K6P_THREADS)
        emu_launch_n(2, K3Q_K6P_THREADS, [&] {
            k3q_k6p_kda_heads(st2.data(), dk, dv, a2.data(), b2.data(), k2.data(), q2.data(), v2.data(), sk_rshr, v_align,
                              o2.data(), am.data(), sa.data());
        });
    else if (p6 && p6[0] == '1')
        emu_launch(2, [&] {
            k3q_k6p_kda_heads(st2.data(), dk, dv, a2.data(), b2.data(), k2.data(), q2.data(), v2.data(), sk_rshr, v_align,
                              o2.data(), am.data(), sa.data());
        });
    else
        emu_launch(2, [&] {
            k3q_k6_kda_heads(st2.data(), dk, dv, a2.data(), b2.data(), k2.data(), q2.data(), v2.data(), sk_rshr, v_align,
                             o2.data(), am.data(), sa.data());
        });
    int differ = am[0] != am[1] || sa[0] != sa[1];
    for (size_t i = 0; i < n; i++) differ |= st2[i] != st2[n + i];
    for (int j = 0; j < dv; j++) differ |= o2[j] != o2[dv + j];
    for (size_t i = 0; i < n; i++) st[i] = st2[n + i];
    for (int j = 0; j < dv; j++) o[j] = o2[dv + j];
    *sat += sa[1] + (differ ? 1u : 0u);
    return am[1];
}

// K9 + K9b: the KDA prep, a block a head; then the new window slot's bases. errs zeroed here, as the
// backend does.
extern "C" void emu_kda_prep(int heads, int dk, int ring, const int32_t *cur, const int32_t *cur_base, int32_t *win,
                             int32_t *win_base, const int16_t *taps, int ew_q, int ew_k, int ew_v, const int64_t *zdots,
                             const int32_t *zgrids, const int16_t *dt, int e_dt, const int16_t *exp_a, int branch_a,
                             const int64_t *bdots, const int32_t *bgrids, const int32_t *gvals, const int32_t *gbase,
                             int64_t q_scale, const uint16_t *sig, const uint16_t *expg, const int16_t *sp,
                             const uint16_t *exp_t, uint16_t *alpha, uint16_t *beta, int16_t *qn, int16_t *kn, int32_t *v,
                             int64_t *gate, uint64_t *obs, int *errs) {
    for (int h = 0; h < heads; h++) errs[h] = 0;
    emu_launch((unsigned)heads, [&] {
        k3q_k9_kda_prep(dk, ring, cur, cur_base, win, win_base, taps, ew_q, ew_k, ew_v, (const long long *)zdots, zgrids, dt,
                        e_dt, exp_a, branch_a, (const long long *)bdots, bgrids, gvals, gbase, (long long)q_scale, sig, expg,
                        sp, exp_t, alpha, beta, qn, kn, v, (long long *)gate, (unsigned long long *)obs, errs);
    });
    emu_launch(1, [&] { k3q_k9b_window_bases(ring, cur_base, win_base); });
}

// K11: one mix, one block; errs zeroed here, as the backend does.
extern "C" void emu_mix(const int64_t *entries, int nent, int n, const int16_t *w, int e_w, uint64_t den, const uint16_t *exp_t,
                        int64_t *out, uint64_t *obs, int *errs) {
    errs[0] = 0;
    emu_launch(1, [&] {
        k3q_k11_mix((const long long *)entries, nent, n, w, e_w, (unsigned long long)den, exp_t, (long long *)out,
                    (unsigned long long *)obs, errs);
    });
}

// K12: the residual add over `grid` blocks; errs zeroed here.
extern "C" void emu_add_af1_p(int64_t *p, const int32_t *a, const int32_t *a_base, int n, int zero_first, unsigned grid,
                              uint64_t *obs, int *errs) {
    errs[0] = 0;
    emu_launch(grid, [&] { k3q_k12_add_af1_p((const long long *)p, (long long *)p, a, a_base, n, zero_first, (unsigned long long *)obs, errs); });
}

// K12B: `vecs` residual adds in ONE launch of vecs·G blocks, each argument at its own stride (in elements) from one vector
// to the next; errs zeroed here.
extern "C" void emu_add_af1_p_batch(int64_t *p, int ps, const int32_t *a, int as, const int32_t *a_base, int bs, int n,
                                    int zero_first, int vecs, int G, uint64_t *obs, int os, int *errs, int es) {
    for (int v = 0; v < vecs; v++) errs[(size_t)v * es] = 0;
    emu_launch((unsigned)(vecs * G), [&] {
        k3q_k12b_add_af1_p((const long long *)p, 8LL * ps, (long long *)p, 8LL * ps, a, 4LL * as, a_base, 4LL * bs, n, zero_first,
                           (unsigned long long *)obs, 8LL * os, errs, 4LL * es, G);
    });
}

// K13 / K14 / K15; errs zeroed here.
extern "C" void emu_router(const int64_t *dots, const int32_t *grids, const int64_t *bias, int n, int k, int renorm,
                           const uint16_t *sig, int64_t *r, int32_t *sel, int64_t *w, uint64_t *obs, int *errs) {
    errs[0] = 0;
    emu_launch(1, [&] {
        k3q_k13_router((const long long *)dots, grids, (const long long *)bias, n, k, renorm, sig, (long long *)r, sel,
                       (long long *)w, (unsigned long long *)obs, errs);
    });
}
extern "C" void emu_aggregate(const int64_t *w, const int32_t *vals, const int32_t *bases, int k, int dim, int combine,
                              void *acc, int32_t *out, uint64_t *obs, int *errs) {
    errs[0] = 0;
    emu_launch(1, [&] {
        if (combine)
            k3q_k15_moe_combine((const long long *)w, vals, bases, dim, (k3q_i128 *)acc, out, (unsigned long long *)obs, errs);
        else
            k3q_k14_moe_aggregate((const long long *)w, vals, bases, k, dim, (k3q_i128 *)acc, out, (unsigned long long *)obs, errs);
    });
}

// K16 / K17; errs zeroed here. K16 over `grid` blocks.
extern "C" void emu_af1_to_mxfp8(const int32_t *vals, const int32_t *base, int n, unsigned grid, int32_t *ahat, int16_t *se,
                                 uint64_t *obs) {
    emu_launch(grid, [&] { k3q_k16_af1_to_mxfp8(vals, base, n, ahat, se, (unsigned long long *)obs); });
}
// K16B: `vecs` conversions in ONE launch of vecs·G blocks, each argument at its own stride (in elements).
extern "C" void emu_af1_to_mxfp8_batch(const int32_t *vals, int vs, const int32_t *base, int bs, int n, int vecs, int G, int32_t *ahat,
                                       int as, int16_t *se, int ss, uint64_t *obs, int os) {
    emu_launch((unsigned)(vecs * G), [&] {
        k3q_k16b_af1_to_mxfp8(vals, 4LL * vs, base, 4LL * bs, n, ahat, 4LL * as, se, 2LL * ss, (unsigned long long *)obs, 8LL * os, G);
    });
}
extern "C" void emu_rmsnorm_af1(const int32_t *vals, const int32_t *base, int n, const int16_t *w, int e_w, int out_grid,
                                int eps_e_min, uint64_t eps_den, int64_t *scratch, int32_t *out, uint64_t *obs, int *errs) {
    errs[0] = 0;
    emu_launch(1, [&] {
        k3q_k17_rmsnorm_af1(vals, base, n, w, e_w, out_grid, eps_e_min, (unsigned long long)eps_den, (long long *)scratch, out,
                            (unsigned long long *)obs, errs);
    });
}

// KNM: one RMSNorm over G blocks, three launches (as the backend launches them); errs zeroed here. K8's
// input mode with x64 (vals and base unused), K17's with x64 NULL.
extern "C" void emu_norm_multi(const int64_t *x64, const int32_t *vals, const int32_t *base, int e, int n, const int16_t *w,
                               int e_w, int out_grid, int eps_e_min, uint64_t eps_den, const int64_t *gate, int G, int32_t *out,
                               int32_t *gated, uint64_t *obs, int *errs) {
    std::vector<long long> scratch((size_t)n);
    std::vector<unsigned long long> part(2 * (size_t)G), part2(3 * (size_t)G);
    *errs = 0;
    const long long *x = (const long long *)x64, *gt = (const long long *)gate;
    unsigned long long *ob = (unsigned long long *)obs;
    emu_launch((unsigned)G, [&] { k3q_knm_sumsq(x, vals, base, e, n, eps_e_min, G, scratch.data(), part.data(), errs); });
    emu_launch((unsigned)G, [&] {
        k3q_knm_elems(x, base, e, n, w, e_w, out_grid, eps_e_min, (unsigned long long)eps_den, gt, scratch.data(), G, part.data(),
                      out, gated, part2.data(), ob, errs);
    });
    emu_launch(1u, [&] { k3q_knm_final(G, part2.data(), ob); });
}

// KNMB: `vecs` AF1-input norms in the three launches, each argument at its own stride in elements; the scratch and the
// partials a vector; errs zeroed here.
extern "C" void emu_norm_af1_multib(const int32_t *vals, int vs, const int32_t *base, int bs, int n, const int16_t *w, int wsr, int e_w,
                                    int out_grid, int eps_e_min, uint64_t eps_den, int G, int vecs, int32_t *out, int os, uint64_t *obs,
                                    int obss, int *errs, int es) {
    std::vector<long long> scratch((size_t)vecs * n);
    std::vector<unsigned long long> part((size_t)vecs * 2 * G), part2((size_t)vecs * 3 * G);
    for (int v = 0; v < vecs; v++) errs[(size_t)v * es] = 0;
    unsigned grid = (unsigned)(vecs * G);
    emu_launch(grid, [&] {
        k3q_knmb_sumsq(vals, 4LL * vs, base, 4LL * bs, n, eps_e_min, G, scratch.data(), 8LL * n, part.data(), 16LL * G, errs, 4LL * es);
    });
    emu_launch(grid, [&] {
        k3q_knmb_elems(base, 4LL * bs, n, w, 2LL * wsr, e_w, out_grid, eps_e_min, (unsigned long long)eps_den, scratch.data(), 8LL * n, G,
                       part.data(), 16LL * G, out, 4LL * os, part2.data(), 24LL * G, (unsigned long long *)obs, 8LL * obss, errs, 4LL * es);
    });
    emu_launch((unsigned)vecs, [&] { k3q_knmb_final(G, part2.data(), 24LL * G, (unsigned long long *)obs, 8LL * obss); });
}

// K11M: the mix over G blocks, three launches; errs zeroed here.
extern "C" void emu_mix_multi(const int64_t *entries, int nent, int n, const int16_t *w, int e_w, uint64_t den,
                              const uint16_t *exp_t, int G, int64_t *out, uint64_t *obs, int *errs) {
    std::vector<unsigned long long> part(4 * (size_t)(nent > 0 ? nent : 1) * (size_t)G);
    std::vector<long long> mw(K3Q_MIX_MAX + 1);
    *errs = 0;
    const long long *e = (const long long *)entries;
    unsigned long long *ob = (unsigned long long *)obs;
    emu_launch((unsigned)G, [&] { k3q_k11m_parts(e, nent, n, w, G, part.data(), errs); });
    emu_launch(1u, [&] { k3q_k11m_score(nent, n, e_w, (unsigned long long)den, exp_t, G, part.data(), mw.data(), ob, errs); });
    emu_launch((unsigned)G, [&] { k3q_k11m_out(e, nent, n, G, mw.data(), (long long *)out, ob, errs); });
}

// K11MB: `vecs` mixes in the three launches, each argument at its own stride in elements; the partials and the weights'
// words a vector; errs zeroed here.
extern "C" void emu_mix_multib(const int64_t *entries, int ens, int nent, int n, const int16_t *w, int wsr, int e_w, uint64_t den,
                               const uint16_t *exp_t, int G, int vecs, int64_t *out, int outs, uint64_t *obs, int os, int *errs, int es) {
    size_t ne = (size_t)(nent > 0 ? nent : 1);
    std::vector<unsigned long long> part((size_t)vecs * 4 * ne * G);
    std::vector<long long> mw((size_t)vecs * (K3Q_MIX_MAX + 1));
    for (int v = 0; v < vecs; v++) errs[(size_t)v * es] = 0;
    long long ps = 32LL * (long long)ne * G, mws = 8LL * (K3Q_MIX_MAX + 1);
    unsigned grid = (unsigned)(vecs * G);
    emu_launch(grid, [&] { k3q_k11mb_parts((const long long *)entries, 8LL * ens, nent, n, w, 2LL * wsr, G, part.data(), ps, errs, 4LL * es); });
    emu_launch((unsigned)vecs, [&] {
        k3q_k11mb_score(nent, n, e_w, (unsigned long long)den, exp_t, G, part.data(), ps, mw.data(), mws, (unsigned long long *)obs, 8LL * os,
                        errs, 4LL * es);
    });
    emu_launch(grid, [&] {
        k3q_k11mb_out((const long long *)entries, 8LL * ens, nent, n, G, mw.data(), mws, (long long *)out, 8LL * outs, (unsigned long long *)obs,
                      8LL * os, errs, 4LL * es);
    });
}

// K14M / K15M: the aggregation (combine 0) or the combination (combine 1, k = 2, unit weights) over G
// blocks, three launches; errs zeroed here.
extern "C" void emu_aggregate_multi(const int64_t *w, const int32_t *vals, const int32_t *bases, int k, int dim, int combine,
                                    int G, void *acc, int32_t *out, uint64_t *obs, int *errs) {
    std::vector<int> nzp((size_t)G * K3Q_MIX_MAX);
    std::vector<unsigned long long> part(3 * (size_t)G);
    errs[0] = 0;
    int kk = combine ? 2 : k, g_off = combine ? 0 : -15, z0 = combine ? 0 : 1;
    unsigned long long *ob = (unsigned long long *)obs;
    emu_launch((unsigned)G, [&] { k3q_aggm_nz(vals, kk, dim, G, nzp.data(), errs); });
    emu_launch((unsigned)G, [&] {
        k3q_aggm_acc((const long long *)w, vals, bases, kk, dim, G, nzp.data(), (k3q_i128 *)acc, part.data(), ob, errs);
    });
    emu_launch((unsigned)G, [&] {
        k3q_aggm_store(bases, kk, dim, g_off, z0, G, nzp.data(), (const k3q_i128 *)acc, part.data(), out, ob, errs);
    });
}

// K14MB / K15MB: `vecs` aggregations (or combinations) in the three launches, each argument at its own stride in elements
// (`as` in 16-byte accumulators); the flags' and partials' scratch a vector; errs zeroed here.
extern "C" void emu_aggregate_multib(const int64_t *w, int ws, const int32_t *vals, int vs, const int32_t *bases, int bs, int k, int dim,
                                     int combine, int G, int vecs, void *acc, int as, int32_t *out, int outs, uint64_t *obs, int os,
                                     int *errs, int es) {
    std::vector<int> nzp((size_t)vecs * G * K3Q_MIX_MAX);
    std::vector<unsigned long long> part((size_t)vecs * 3 * G);
    for (int v = 0; v < vecs; v++) errs[(size_t)v * es] = 0;
    int kk = combine ? 2 : k, g_off = combine ? 0 : -15, z0 = combine ? 0 : 1;
    long long ns = 4LL * G * K3Q_MIX_MAX, ps = 24LL * G;
    unsigned grid = (unsigned)(vecs * G);
    emu_launch(grid, [&] { k3q_aggmb_nz(vals, 4LL * vs, kk, dim, G, nzp.data(), ns, errs, 4LL * es); });
    emu_launch(grid, [&] {
        k3q_aggmb_acc((const long long *)w, 8LL * ws, vals, 4LL * vs, bases, 4LL * bs, kk, dim, G, nzp.data(), ns, (k3q_i128 *)acc, 16LL * as,
                      part.data(), ps, (unsigned long long *)obs, 8LL * os, errs, 4LL * es);
    });
    emu_launch(grid, [&] {
        k3q_aggmb_store(bases, 4LL * bs, kk, dim, g_off, z0, G, nzp.data(), ns, (const k3q_i128 *)acc, 16LL * as, part.data(), ps, out,
                        4LL * outs, (unsigned long long *)obs, 8LL * os, errs, 4LL * es);
    });
}

// K13F: the router in ONE launch of one block, its grids as the row exponents and a base; errs zeroed here.
extern "C" void emu_router_fused(const int64_t *dots, const int32_t *e_rows, int32_t gbase, const int64_t *bias, int n, int k,
                                 int renorm, const uint16_t *sig, int64_t *r, int32_t *sel, int64_t *w, uint64_t *obs, int *errs) {
    errs[0] = 0;
    emu_launch(1u, [&] {
        k3q_k13f((const long long *)dots, e_rows, &gbase, n, (const long long *)bias, k, renorm, sig, (long long *)r, sel,
                 (long long *)w, (unsigned long long *)obs, errs);
    });
}

// K13M: the router over G blocks, three launches; errs zeroed here. With K3Q_EMU_K13F=1 in the environment, K13F's one
// launch instead (G unused; its grids given as row exponents, each grid minus 37, and a base of 37).
extern "C" void emu_router_multi(const int64_t *dots, const int32_t *grids, const int64_t *bias, int n, int k, int renorm,
                                 const uint16_t *sig, int G, int64_t *r, int32_t *sel, int64_t *w, uint64_t *obs, int *errs) {
    const char *f = std::getenv("K3Q_EMU_K13F");
    if (f && f[0] == '1') {
        std::vector<int32_t> er((size_t)n);
        for (int i = 0; i < n; i++) er[(size_t)i] = grids[i] - 37;
        emu_router_fused(dots, er.data(), 37, bias, n, k, renorm, sig, r, sel, w, obs, errs);
        return;
    }
    std::vector<unsigned long long> part((size_t)G);
    errs[0] = 0;
    emu_launch((unsigned)G, [&] { k3q_k13m_score((const long long *)dots, grids, n, sig, (long long *)r, part.data(), errs); });
    emu_launch((unsigned)G, [&] { k3q_k13m_rank((const long long *)r, (const long long *)bias, n, k, sel); });
    emu_launch(1u, [&] {
        k3q_k13m_weights((const long long *)r, sel, k, renorm, G, part.data(), (long long *)w, (unsigned long long *)obs, errs);
    });
}

// K13MB: `vecs` routers in the three launches, each argument at its own stride (in elements); errs zeroed here.
extern "C" void emu_router_multib(const int64_t *dots, int ds, const int32_t *grids, int gs, const int64_t *bias, int bs, int n, int k,
                                  int renorm, const uint16_t *sig, int G, int vecs, int64_t *r, int rs, int32_t *sel, int ss,
                                  int64_t *w, int ws, uint64_t *obs, int os, int *errs, int es) {
    std::vector<unsigned long long> part((size_t)vecs * G);
    for (int v = 0; v < vecs; v++) errs[(size_t)v * es] = 0;
    unsigned grid = (unsigned)(vecs * G);
    emu_launch(grid, [&] {
        k3q_k13mb_score((const long long *)dots, 8LL * ds, grids, 4LL * gs, n, sig, (long long *)r, 8LL * rs, part.data(), 8LL * G, errs, 4LL * es, G);
    });
    emu_launch(grid, [&] { k3q_k13mb_rank((const long long *)r, 8LL * rs, (const long long *)bias, 8LL * bs, n, k, sel, 4LL * ss, G); });
    emu_launch((unsigned)vecs, [&] {
        k3q_k13mb_weights((const long long *)r, 8LL * rs, sel, 4LL * ss, k, renorm, G, part.data(), 8LL * G, (long long *)w, 8LL * ws,
                          (unsigned long long *)obs, 8LL * os, errs, 4LL * es);
    });
}

// K18: the MLA core, one launch of h_n blocks; obs 4 words a head.
extern "C" void emu_mla_core(const int32_t *q, int q_e, const int32_t *att, int T, const int32_t *k_pass, const int32_t *k_rot,
                             const int32_t *v, const uint16_t *gate, int h_n, int dn, int dr, int dvh, int64_t scale,
                             const uint16_t *exp_t, int32_t *gated, uint64_t *obs, int P) {
    (void)P; /* the cache's positions: the shim uploads that many */
    for (int i = 0; i < 4 * h_n; i++) obs[i] = 0;
    emu_launch((unsigned)h_n, [&] {
        k3q_k18_mla_core(q, q_e, att, T, k_pass, k_rot, v, gate, h_n, dn, dr, dvh, (long long)scale, exp_t, gated,
                         (unsigned long long *)obs);
    });
}

// K19: n positions' DSA scores, (block / 32) positions a block.
extern "C" void emu_dsa_scores(const int32_t *q, const int32_t *w, const int32_t *keys, int n, int heads, int d, int64_t *scores,
                               uint64_t *err) {
    *err = 0;
    unsigned rows = emu_threads() / 32;
    emu_launch(((unsigned)n + rows - 1) / rows, [&] {
        k3q_k19_dsa_scores(q, w, keys, n, heads, d, (long long *)scores, (unsigned long long *)err);
    });
}
