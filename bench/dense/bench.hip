// Dense-projection microbenchmark for a decode step and a speculative verify (#186): today's GEMV against the
// 16-row WMMA GEMM, on the wide shapes of Qwen3.8-Flash-Next. Build and run: bench/dense/run.sh [t] [filter]
#include "../../src/kernels/quant.hip"
#include "../../src/kernels/wmma.hip"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>

#define CK(x)                                                               \
    do {                                                                    \
        hipError_t e = (x);                                                 \
        if (e != hipSuccess) {                                              \
            printf("%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); \
            exit(1);                                                        \
        }                                                                   \
    } while (0)

// The shapes the engine calls at 1..6 tokens, n and k as it sees them (out, in): the two hyper-connection mixers,
// the narrow projections, `o_proj`/`out_proj`, the DeltaNet qkv+z merged tensor (16384) and the merged attention
// tensor (q, k, v and the indexer, 13952). `merged = 1` times the baseline as the segmented `gemv_mls4_m*`.
struct Shape {
    const char* name;
    int n, k;
    int merged;
    /// 1: the LDS-staged variant (`gemm_mls4_d16s`) reading the repacked copy, for the shapes where it pays.
    int stage = 0;
};

// Slice count used by the benchmark: enough blocks to fill the CUs, never more partial traffic than ~12.5 % of the
// weights at six rows. The engine's fixed table is `Model::d16_slices`; the third argument overrides this for a
// one-off sweep (`bench/dense/run.sh 6 mix_down 12`).
static int g_force_slices = 0;
static int d16_slices(int n, int k) {
    if (g_force_slices) return g_force_slices;
    int s = 1;
    while ((n / 128) * s < 96 && s < 8 && (k / 768) > s) s++;
    return s;
}

int main(int argc, char** argv) {
    const int only_t = argc > 1 ? atoi(argv[1]) : 0;
    const char* only = argc > 2 ? argv[2] : nullptr;
    g_force_slices = argc > 3 ? atoi(argv[3]) : 0;
    Shape shapes[] = {
        {"mix_down", 384, 10240, 0},   {"mix_up", 10240, 384, 0},    {"kv", 512, 2560, 0},
        {"shared_gate", 640, 2560, 0}, {"o_proj", 2560, 6144, 0, 1}, {"merged_dn", 16384, 2560, 1},
        {"merged_attn", 13952, 2560, 1}, {"q_proj", 12288, 2560, 0}, {"shared_down", 2560, 640, 0},
    };
    const int NS = sizeof(shapes) / sizeof(shapes[0]);
    const int TMAX = 16;
    int maxk = 1, maxn = 1;
    for (auto& s : shapes) maxk = maxk > s.k ? maxk : s.k, maxn = maxn > s.n ? maxn : s.n;

    // 1.5 GB of weights, `copies` copies of every shape at its own offset: every launch reads DRAM.
    const int copies = 12;
    std::vector<size_t> off(NS, 0);
    size_t total = 0;
    for (int i = 0; i < NS; ++i) off[i] = total, total += (size_t)copies * shapes[i].n * shapes[i].k / 2;
    printf("weight buffer %.2f GB, %d copies of each shape\n", total / 1e9, copies);
    uint8_t* q;
    CK(hipMalloc(&q, total));
    CK(hipMemset(q, 0x35, total));
    // The 16-row GEMM reads the repacked copy of each matrix (`repack_mls4_d16`); the bench builds it once per
    // shape and copy, as the engine does at load.
    uint8_t* q16;
    CK(hipMalloc(&q16, total));
    size_t maxq = (size_t)maxn * maxk / 2;
    __half* sc;
    CK(hipMalloc(&sc, (maxq / 64 + 4096) * 2));
    {
        std::vector<__half> hs(maxq / 64 + 4096);
        for (size_t i = 0; i < hs.size(); ++i) hs[i] = __float2half(0.01f + 0.001f * (i % 7));
        CK(hipMemcpy(sc, hs.data(), hs.size() * 2, hipMemcpyHostToDevice));
    }
    float *x, *xr, *o, *oref, *opart;
    _Float16* xh;
    CK(hipMalloc(&x, (size_t)TMAX * maxk * 4));
    CK(hipMalloc(&xr, (size_t)TMAX * maxk * 4));
    CK(hipMalloc(&xh, (size_t)TMAX * maxk * 2));
    CK(hipMalloc(&o, (size_t)TMAX * maxn * 4));
    CK(hipMalloc(&oref, (size_t)TMAX * maxn * 4));
    CK(hipMalloc(&opart, (size_t)8 * TMAX * maxn * 4));
    {
        std::vector<float> hx((size_t)TMAX * maxk);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = ((float)(i * 7919 % 2003) - 1001.f) / 500.f;
        CK(hipMemcpy(x, hx.data(), hx.size() * 4, hipMemcpyHostToDevice));
    }
    int8_t* rs;
    CK(hipMalloc(&rs, 128));
    {
        std::vector<int8_t> h(128, 1);
        CK(hipMemcpy(rs, h.data(), 128, hipMemcpyHostToDevice));
    }
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));

    auto gemv = [&](const Shape& sh, int t, const uint8_t* qq) {
        const int g32 = (sh.n + 31) / 32;
        if (sh.merged) {
            // The engine runs the merged tensors through the segmented GEMV; half to `out`, half to `o1`.
            const int b1 = sh.n / 2, b2 = sh.n;
            if (t == 1)
                hipLaunchKernelGGL(gemv_mls4_m1, dim3(g32), dim3(256), 0, 0, o, o, o, o, b1, b2, b2, x, qq, sc, 1,
                                   sh.n, sh.k, rs);
            else if (t == 2)
                hipLaunchKernelGGL(gemv_mls4_m2, dim3(g32), dim3(256), 0, 0, o, o, o, o, b1, b2, b2, x, qq, sc, 2,
                                   sh.n, sh.k, rs);
            else if (t == 3)
                hipLaunchKernelGGL(gemv_mls4_m3, dim3(g32), dim3(256), 0, 0, o, o, o, o, b1, b2, b2, x, qq, sc, 3,
                                   sh.n, sh.k, rs);
            else if (t == 4)
                hipLaunchKernelGGL(gemv_mls4_m4, dim3(g32), dim3(256), 0, 0, o, o, o, o, b1, b2, b2, x, qq, sc, 4,
                                   sh.n, sh.k, rs);
            else if (t == 5)
                hipLaunchKernelGGL(gemv_mls4_m5, dim3(g32), dim3(256), 0, 0, o, o, o, o, b1, b2, b2, x, qq, sc, 5,
                                   sh.n, sh.k, rs);
            else
                hipLaunchKernelGGL(gemv_mls4_m6, dim3(g32), dim3(256), 0, 0, o, o, o, o, b1, b2, b2, x, qq, sc, 6,
                                   sh.n, sh.k, rs);
            return;
        }
        // t = 1 on a narrow shape: the engine rotates once and then runs the one-row-per-wave GEMV.
        if (t == 1 && sh.n <= 4096) {
            hipLaunchKernelGGL(hadamard128, dim3(t * sh.k / 128), dim3(128), 0, 0, xr, x, rs, sh.k);
            hipLaunchKernelGGL(gemv_mls4_r1, dim3((sh.n + 7) / 8), dim3(256), 0, 0, o, xr, qq, sc, 1, sh.n, sh.k, 0,
                               rs);
            return;
        }
        // Otherwise the fused-rotation GEMV of `t` rows.
        switch (t) {
            case 1:
                hipLaunchKernelGGL(gemv_mls4_l1, dim3(g32), dim3(256), 0, 0, o, x, qq, sc, 1, sh.n, sh.k, 0, rs);
                break;
            case 2:
                hipLaunchKernelGGL(gemv_mls4_l2, dim3(g32), dim3(256), 0, 0, o, x, qq, sc, 2, sh.n, sh.k, 0, rs);
                break;
            case 3:
                hipLaunchKernelGGL(gemv_mls4_l3, dim3(g32), dim3(256), 0, 0, o, x, qq, sc, 3, sh.n, sh.k, 0, rs);
                break;
            case 4:
                hipLaunchKernelGGL(gemv_mls4_l4, dim3(g32), dim3(256), 0, 0, o, x, qq, sc, 4, sh.n, sh.k, 0, rs);
                break;
            case 5:
                hipLaunchKernelGGL(gemv_mls4_l5, dim3(g32), dim3(256), 0, 0, o, x, qq, sc, 5, sh.n, sh.k, 0, rs);
                break;
            default:
                hipLaunchKernelGGL(gemv_mls4_l6, dim3(g32), dim3(256), 0, 0, o, x, qq, sc, 6, sh.n, sh.k, 0, rs);
                break;
        }
    };
    // The new path: rotate to fp16 (as the engine will), then the 16-row GEMM over `slices` K ranges.
    for (const Shape& sh : shapes) {
        const size_t bytes = (size_t)sh.n * sh.k / 2;
        for (int c = 0; c < copies; ++c)
            hipLaunchKernelGGL(repack_mls4_d16, dim3(1024), dim3(256), 0, 0, q16 + off[&sh - shapes] + c * bytes,
                               q + off[&sh - shapes] + c * bytes, sh.n, sh.k);
    }
    CK(hipGetLastError());
    CK(hipDeviceSynchronize());
    auto d16 = [&](const Shape& sh, int t, const uint8_t* qq, int slices, bool with_rot) {
        if (with_rot) hipLaunchKernelGGL(hadamard128_hp, dim3(t * sh.k / 128), dim3(128), 0, 0, xh, x, rs, sh.k);
        const int step = ((sh.k / slices + 127) / 128) * 128;
        const dim3 g((sh.n + 127) / 128, slices);
        const int b1 = sh.merged ? sh.n / 2 : 0, b2 = sh.merged ? sh.n : 0, b3 = b2;
        if (sh.stage)
            hipLaunchKernelGGL(gemm_mls4_d16s, g, dim3(256), 0, 0, o, sh.merged ? o : nullptr, nullptr, nullptr, b1,
                               b2, b3, xh, qq, sc, t, sh.n, sh.k, 0, step, slices > 1 ? opart : nullptr);
        else
            hipLaunchKernelGGL(gemm_mls4_d16, g, dim3(256), 0, 0, o, sh.merged ? o : nullptr, nullptr, nullptr, b1,
                               b2, b3, xh, qq, sc, t, sh.n, sh.k, 0, step, slices > 1 ? opart : nullptr);
        if (slices > 1)
            hipLaunchKernelGGL(gemm_mls4_d16_reduce, dim3((t * sh.n + 255) / 256), dim3(256), 0, 0, o,
                               sh.merged ? o : nullptr, nullptr, nullptr, b1, b2, b3, opart, t, sh.n, slices, 0);
    };

    // Correctness: the same row through the GEMV and through the new path, then t = 1 against a row inside t = 6.
    {
        const Shape sh = {"o_proj", 2560, 6144, 0, 1};
        const int t = 6;
        for (int a = 0; a < t; ++a)
            hipLaunchKernelGGL(hadamard128, dim3(sh.k / 128), dim3(128), 0, 0, xr + (size_t)a * sh.k,
                               x + (size_t)a * sh.k, rs, sh.k);
        hipLaunchKernelGGL(gemv_mls4_l6, dim3((sh.n + 31) / 32), dim3(256), 0, 0, oref, xr, q + off[4], sc, t, sh.n, sh.k, 0, (const int8_t*)nullptr);
        d16(sh, t, q16 + off[4], 1, true);
        CK(hipGetLastError());
        CK(hipDeviceSynchronize());
        std::vector<float> a((size_t)t * sh.n), b((size_t)t * sh.n);
        CK(hipMemcpy(a.data(), oref, a.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(b.data(), o, b.size() * 4, hipMemcpyDeviceToHost));
        double err = 0, nrm = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            err = std::isfinite(b[i]) ? fmax(err, fabs(b[i] - a[i])) : INFINITY;
            nrm = fmax(nrm, fabs(a[i]));
        }
        printf("d16 vs gemv l6 (o_proj, t=6): max abs err %.3g (max |ref| %.3g)\n", err, nrm);
    }
    {
        const Shape sh = {"o_proj", 2560, 6144, 0, 1};
        float *o1, *o6;
        CK(hipMalloc(&o1, (size_t)sh.n * 4));
        CK(hipMalloc(&o6, (size_t)6 * sh.n * 4));
        const int sl = d16_slices(sh.n, sh.k);
        const int step = ((sh.k / sl + 127) / 128) * 128;
        hipLaunchKernelGGL(hadamard128_hp, dim3(6 * sh.k / 128), dim3(128), 0, 0, xh, x, rs, sh.k);
        hipLaunchKernelGGL(gemm_mls4_d16, dim3((sh.n + 127) / 128, sl), dim3(256), 0, 0, o1, nullptr, nullptr,
                           nullptr, 0, 0, 0, xh, q16 + off[4], sc, 1, sh.n, sh.k, 0, step, sl > 1 ? opart : nullptr);
        if (sl > 1)
            hipLaunchKernelGGL(gemm_mls4_d16_reduce, dim3((sh.n + 255) / 256), dim3(256), 0, 0, o1, nullptr, nullptr,
                               nullptr, 0, 0, 0, opart, 1, sh.n, sl, 0);
        hipLaunchKernelGGL(gemm_mls4_d16, dim3((sh.n + 127) / 128, sl), dim3(256), 0, 0, o6, nullptr, nullptr,
                           nullptr, 0, 0, 0, xh, q16 + off[4], sc, 6, sh.n, sh.k, 0, step, sl > 1 ? opart : nullptr);
        if (sl > 1)
            hipLaunchKernelGGL(gemm_mls4_d16_reduce, dim3((6 * sh.n + 255) / 256), dim3(256), 0, 0, o6, nullptr,
                               nullptr, nullptr, 0, 0, 0, opart, 6, sh.n, sl, 0);
        CK(hipGetLastError());
        CK(hipDeviceSynchronize());
        // Row 0 at t = 1 and row 0 inside the t = 6 tile, with slices on: bit for bit.
        float r1[4], r6[4];
        CK(hipMemcpy(r1, o1, 4 * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(r6, o6, 4 * 4, hipMemcpyDeviceToHost));
        printf("bit identity t=1 vs t=6 (slices %d): %s  [%g %g ... vs %g %g ...]\n", sl,
               memcmp(r1, r6, 4 * 4) ? "DIFFER" : "identical", r1[0], r1[1], r6[0], r6[1]);
        (void)hipFree(o1);
        (void)hipFree(o6);
    }

    printf("%-12s N=%5d K=%5d wall |", "shape", 0, 0);
    for (int t = 1; t <= 6; ++t)
        if (!only_t || only_t == t) printf("   t%d gemv/d16", t);
    printf("\n");
    for (const Shape& sh : shapes) {
        if (only && !strstr(sh.name, only)) continue;
        const size_t bytes = (size_t)sh.n * sh.k / 2 + (size_t)sh.n * sh.k / 128 * 2;
        const double wall = bytes / 231.0e9 * 1e3;  // ms at the measured 231 GB/s
        printf("%-12s N=%5d K=%5d %5.1fus |", sh.name, sh.n, sh.k, wall * 1e3);
        const int sl = d16_slices(sh.n, sh.k);
        for (int t = 1; t <= 6; ++t) {
            if (only_t && only_t != t) continue;
            const int it = 20;
            double mg, md;
            {
                gemv(sh, t, q + off[&sh - shapes]);
                CK(hipGetLastError());
                CK(hipDeviceSynchronize());
                CK(hipEventRecord(e0));
                for (int i = 0; i < it; ++i) gemv(sh, t, q + off[&sh - shapes] + (size_t)(i % copies) * sh.n * sh.k / 2);
                CK(hipEventRecord(e1));
                CK(hipEventSynchronize(e1));
                float ms;
                CK(hipEventElapsedTime(&ms, e0, e1));
                mg = ms / it;
            }
            {
                d16(sh, t, q16 + off[&sh - shapes], sl, true);
                CK(hipGetLastError());
                CK(hipDeviceSynchronize());
                CK(hipEventRecord(e0));
                for (int i = 0; i < it; ++i)
                    d16(sh, t, q16 + off[&sh - shapes] + (size_t)(i % copies) * sh.n * sh.k / 2, sl, true);
                CK(hipEventRecord(e1));
                CK(hipEventSynchronize(e1));
                float ms;
                CK(hipEventElapsedTime(&ms, e0, e1));
                md = ms / it;
            }
            printf(" %6.1f/%5.1f", mg * 1e3, md * 1e3);
        }
        printf("  us (slices %d)\n", sl);
    }
    return 0;
}
