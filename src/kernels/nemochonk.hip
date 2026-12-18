// NemoChonk-Nano (Mistral 5): the pieces of its graph the other families do not have (#359). The first versions are
// written for correctness against scripts/nemochonk_ref.py; the speed work comes after the golden.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef uint16_t bf16_t;

__device__ __forceinline__ float bf2f(bf16_t v) { return __uint_as_float(((uint32_t)v) << 16); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + __expf(-x)); }

__device__ __forceinline__ float warp_sum32(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

template <int NT>
__device__ __forceinline__ float block_sum_nc(float v, float* sh) {
    v = warp_sum32(v);
    const int w = threadIdx.x / 32, l = threadIdx.x % 32;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < NT / 32; ++i) r += sh[i];
    return r;
}

template <int NT>
__device__ __forceinline__ float block_max_nc(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    const int w = threadIdx.x / 32, l = threadIdx.x % 32;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float r = -INFINITY;
    for (int i = 0; i < NT / 32; ++i) r = fmaxf(r, sh[i]);
    return r;
}

// ---- the wide residual: three streams [T, 3, H] ----

// out[t] = sum_s sigmoid(read[s]) * S[t, s], then RMSNorm with `w`: the input of a sublayer.
extern "C" __global__ void __launch_bounds__(256) nc_wide_read(float* out, const float* S, const bf16_t* read,
                                                               const bf16_t* w, int H, float eps) {
    __shared__ float sh[8];
    const int t = blockIdx.x;
    const float f0 = sigm(bf2f(read[0])), f1 = sigm(bf2f(read[1])), f2 = sigm(bf2f(read[2]));
    const float* s = S + (size_t)t * 3 * H;
    float* o = out + (size_t)t * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += 256) {
        const float m = f0 * s[i] + f1 * s[H + i] + f2 * s[2 * H + i];
        o[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(block_sum_nc<256>(ss, sh) / H + eps);
    for (int i = threadIdx.x; i < H; i += 256) o[i] = o[i] * inv * bf2f(w[i]);
}

// S[t, s] = S[t, s] * (1 - max_forget * sigmoid(-retention[s])) + 2 * sigmoid(write[s]) * u[t] (+ u2[t]).
extern "C" __global__ void __launch_bounds__(256) nc_wide_write(float* S, const float* u, const float* u2,
                                                                const bf16_t* write, const bf16_t* retention,
                                                                float max_forget, int T, int H) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)T * H) return;
    const size_t t = i / H, c = i % H;
    float up = u[i];
    if (u2) up += u2[i];
    for (int s = 0; s < 3; ++s) {
        const float keep = 1.f - max_forget * sigm(-bf2f(retention[s]));
        const float wr = 2.f * sigm(bf2f(write[s]));
        float* p = S + (t * 3 + s) * H + c;
        *p = *p * keep + wr * up;
    }
}

// The streams of a new row: three copies of its embedding.
extern "C" __global__ void __launch_bounds__(256) nc_streams_init(float* S, const float* x, int T, int H) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)T * H) return;
    const size_t t = i / H, c = i % H;
    const float v = x[i];
    for (int s = 0; s < 3; ++s) S[(t * 3 + s) * H + c] = v;
}

// ---- feed-forward pieces ----

// x = relu(clamp * tanh(x / clamp))^2, in place.
extern "C" __global__ void __launch_bounds__(256) nc_relu2(float* x, float clamp, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const float c = clamp * tanhf(x[i] / clamp);
    const float r = c > 0.f ? c : 0.f;
    x[i] = r * r;
}

// Plain RMSNorm of `rows` rows of `n` with an f32-or-bf16 weight (bf16 here): the latent norm of the routed experts.
extern "C" __global__ void __launch_bounds__(256) nc_rmsnorm(float* out, const float* x, const bf16_t* w, int n,
                                                             float eps) {
    __shared__ float sh[8];
    const float* xr = x + (size_t)blockIdx.x * n;
    float* yr = out + (size_t)blockIdx.x * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += 256) ss += xr[i] * xr[i];
    const float inv = rsqrtf(block_sum_nc<256>(ss, sh) / n + eps);
    for (int i = threadIdx.x; i < n; i += 256) yr[i] = xr[i] * inv * bf2f(w[i]);
}

// ---- MXFP4 routed experts ----

__device__ __forceinline__ float e2m1(uint32_t n) {
    const float mag[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float v = mag[n & 7];
    return (n & 8) ? -v : v;
}

// One expert's projection in MXFP4: `q` [N, K/2] e2m1 pairs (low nibble first), `s` [N, K/32] e8m0. Row r reads
// x[xrows ? xrows[r] : r] and writes row r of `out` (mode 0), the same with the clamped squared ReLU (mode 1), or adds
// `wts[r] * value` into out[orows[r]] (mode 2, the down projection's weighted combine). One warp per output.
extern "C" __global__ void __launch_bounds__(256) nc_mxfp4_gemv(float* out, const float* x, const int* xrows,
                                                                const int* orows, const float* wts,
                                                                const uint8_t* q, const uint8_t* s, int R, int N,
                                                                int K, int mode, float clamp) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int n = blockIdx.x * 8 + warp;
    const int r = blockIdx.y;
    if (n >= N || r >= R) return;
    const float* xr = x + (size_t)(xrows ? xrows[r] : r) * K;
    const uint8_t* qn = q + (size_t)n * (K / 2);
    const uint8_t* sn = s + (size_t)n * (K / 32);
    float acc = 0.f;
    for (int g = lane; g < K / 32; g += 32) {
        const float sc = __uint_as_float(((uint32_t)sn[g]) << 23);
        const uint8_t* qb = qn + g * 16;
        const float* xb = xr + g * 32;
        float part = 0.f;
        for (int j = 0; j < 16; ++j) {
            const uint32_t b = qb[j];
            part += e2m1(b & 15) * xb[2 * j] + e2m1(b >> 4) * xb[2 * j + 1];
        }
        acc += part * sc;
    }
    acc = warp_sum32(acc);
    if (lane) return;
    if (mode == 1) {
        const float c = clamp * tanhf(acc / clamp);
        const float v = c > 0.f ? c : 0.f;
        out[(size_t)r * N + n] = v * v;
    } else if (mode == 2) {
        atomicAdd(out + (size_t)orows[r] * N + n, wts[r] * acc);
    } else {
        out[(size_t)r * N + n] = acc;
    }
}

// ---- Gated DeltaProduct ----

// Causal depthwise convolution (kernel 4) with SiLU over `T` rows of `C` channels; `state` [C, 3] holds the three
// previous rows of each channel and is advanced. `x` and `y` may be the same buffer only for T == 1.
extern "C" __global__ void __launch_bounds__(256) nc_conv_silu(float* y, const float* x, float* state, const bf16_t* w,
                                                               int T, int C, int xstride, int ystride) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    float p0 = state[c * 3], p1 = state[c * 3 + 1], p2 = state[c * 3 + 2];
    const float w0 = bf2f(w[c * 4]), w1 = bf2f(w[c * 4 + 1]), w2 = bf2f(w[c * 4 + 2]), w3 = bf2f(w[c * 4 + 3]);
    for (int t = 0; t < T; ++t) {
        const float v = x[(size_t)t * xstride + c];
        const float o = w0 * p0 + w1 * p1 + w2 * p2 + w3 * v;
        y[(size_t)t * ystride + c] = silu_f(o);
        p0 = p1;
        p1 = p2;
        p2 = v;
    }
    state[c * 3] = p0;
    state[c * 3 + 1] = p1;
    state[c * 3 + 2] = p2;
}

// The recurrence of one layer over `T` tokens; one block per head, one thread per value row (Dv = 64), Dk = 128.
// Per token: the state decays by exp(-exp(A_log) * softplus(decay + dt_bias)), then takes `nh` delta-rule updates
// S += beta_j * (v_j - S k_j) k_j^T with k_j L2-normalised and beta_j = sigmoid(logit), then is read with the
// L2-normalised q scaled by Dk^-0.5. `qkv` rows are [q (H*Dk) | k (H*nh*Dk) | v (H*nh*Dv)], already convolved.
extern "C" __global__ void __launch_bounds__(64) nc_gdp(float* out, float* state, const float* qkv, int qkv_stride,
                                                        const float* decay, const float* beta,
                                                        const bf16_t* a_log, const bf16_t* dt_bias, int T, int H,
                                                        int nh) {
    constexpr int DK = 128, DV = 64;
    __shared__ float kq[DK];
    __shared__ float red[2];
    const int h = blockIdx.x, r = threadIdx.x;
    float S[DK];
    float* st = state + ((size_t)h * DV + r) * DK;
    for (int i = 0; i < DK; ++i) S[i] = st[i];
    const float A = __expf(bf2f(a_log[h]));
    const float dtb = bf2f(dt_bias[h]);
    const int qoff = 0, koff = H * DK, voff = H * DK + H * nh * DK;
    for (int t = 0; t < T; ++t) {
        const float* row = qkv + (size_t)t * qkv_stride;
        const float d = decay[(size_t)t * H + h] + dtb;
        const float sp = d > 20.f ? d : log1pf(__expf(d));
        const float g = __expf(-A * sp);
        for (int i = 0; i < DK; ++i) S[i] *= g;
        for (int j = 0; j < nh; ++j) {
            const float* kj = row + koff + (h * nh + j) * DK;
            // The L2 norm of k_j: two threads' worth of partial sums per lane, reduced in LDS.
            __syncthreads();
            kq[r] = kj[r];
            kq[r + DV] = kj[r + DV];
            __syncthreads();
            if (r == 0) {
                float ss = 0.f;
                for (int i = 0; i < DK; ++i) ss += kq[i] * kq[i];
                red[0] = rsqrtf(ss + 1e-6f);
            }
            __syncthreads();
            const float kn = red[0];
            float dot = 0.f;
            for (int i = 0; i < DK; ++i) dot += S[i] * kq[i] * kn;
            const float vj = row[voff + (h * nh + j) * DV + r];
            const float b = sigm(beta[((size_t)t * H + h) * nh + j]);
            const float e = b * (vj - dot);
            for (int i = 0; i < DK; ++i) S[i] += e * kq[i] * kn;
        }
        __syncthreads();
        kq[r] = row[qoff + h * DK + r];
        kq[r + DV] = row[qoff + h * DK + r + DV];
        __syncthreads();
        if (r == 0) {
            float ss = 0.f;
            for (int i = 0; i < DK; ++i) ss += kq[i] * kq[i];
            red[1] = rsqrtf(ss + 1e-6f) * rsqrtf((float)DK);
        }
        __syncthreads();
        const float qn = red[1];
        float o = 0.f;
        for (int i = 0; i < DK; ++i) o += S[i] * kq[i];
        out[((size_t)t * H + h) * DV + r] = o * qn;
    }
    for (int i = 0; i < DK; ++i) st[i] = S[i];
}

// out = RMSNorm_d(x * silu(z)) * w, per row of `d` (one head), the weight indexed by the head (row % H).
extern "C" __global__ void __launch_bounds__(64) nc_gated_norm(float* out, const float* x, const float* z,
                                                               int zstride, const bf16_t* w, int H, int d, float eps) {
    __shared__ float sh[2];
    const int row = blockIdx.x, i = threadIdx.x;
    const int t = row / H, h = row % H;
    const float y = x[(size_t)row * d + i] * silu_f(z[(size_t)t * zstride + h * d + i]);
    float ss = warp_sum32(y * y);
    if (i % 32 == 0) sh[i / 32] = ss;
    __syncthreads();
    const float inv = rsqrtf((sh[0] + sh[1]) / d + eps);
    out[(size_t)row * d + i] = y * inv * bf2f(w[h * d + i]);
}

// ---- sparse MQA ----

// Appends rows to a layer's cache: K and V [ctx, D] f32 from the step's k [T, D] and v [T, D] at `pos0`.
extern "C" __global__ void __launch_bounds__(256) nc_kv_append(float* K, float* V, const float* k, const float* v,
                                                               int T, int D, int pos0) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t)T * D) return;
    K[(size_t)pos0 * D + i] = k[i];
    V[(size_t)pos0 * D + i] = v[i];
}

// out[t, h] = softmax(q[t, h] . K[s] * scale) V over the keys of query t: positions 0..pos0 + t, or the `topk` the
// indexer picked (`sel` [T, topk], -1 for none). One block per (t, h), one thread per dimension (D = 256), keys in
// tiles of 256 with an online softmax.
extern "C" __global__ void __launch_bounds__(256) nc_mqa(float* out, const float* q, const float* K, const float* V,
                                                         int nq, int pos0, float scale, const int* sel, int topk) {
    constexpr int D = 256;
    __shared__ float qs[D];
    __shared__ float ps[256];
    __shared__ float sh[8];
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    qs[i] = q[((size_t)t * nq + h) * D + i];
    __syncthreads();
    const int n = sel ? topk : pos0 + t + 1;
    float m = -INFINITY, l = 0.f, acc = 0.f;
    for (int base = 0; base < n; base += 256) {
        const int j = base + i;
        int key = -1;
        if (j < n) key = sel ? sel[(size_t)t * topk + j] : j;
        float sc = -INFINITY;
        if (key >= 0) {
            const float* kr = K + (size_t)key * D;
            float d = 0.f;
            for (int c = 0; c < D; ++c) d += qs[c] * kr[c];
            sc = d * scale;
        }
        const float tm = block_max_nc<256>(sc, sh);
        const float nm = fmaxf(m, tm);
        if (nm == -INFINITY) continue;
        const float p = key >= 0 ? __expf(sc - nm) : 0.f;
        __syncthreads();
        ps[i] = p;
        const float ts = block_sum_nc<256>(p, sh);
        const float corr = __expf(m - nm);
        l = l * corr + ts;
        acc *= corr;
        __syncthreads();
        const int cnt = min(256, n - base);
        for (int jj = 0; jj < cnt; ++jj) {
            const int kk = sel ? sel[(size_t)t * topk + base + jj] : base + jj;
            if (kk >= 0) acc += ps[jj] * V[(size_t)kk * D + i];
        }
        m = nm;
    }
    out[((size_t)t * nq + h) * D + i] = l > 0.f ? acc / l : 0.f;
}
