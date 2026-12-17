// Looped overlays (#220): the entry and the cross-pass mixer of the `gated_workspace` scheme, on the bf16
// hyper-connection streams [T, C, H]. One 256-thread block per (token, stream); everything in fp32.

#include <hip/hip_runtime.h>
#include <stdint.h>

typedef uint16_t bf16_t;

__device__ __forceinline__ float bf2f(bf16_t v) { return __uint_as_float(((uint32_t)v) << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float block_sum256(float v, float* sh) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    const int w = threadIdx.x / 32, l = threadIdx.x % 32;
    __syncthreads();
    if (l == 0) sh[w] = v;
    __syncthreads();
    float s = 0.f;
    for (int i = 0; i < 8; ++i) s += sh[i];
    return s;
}

// Grouped norm of every stream, x * rsqrt(mean(x^2) + eps) * w (w already holds 1 + weight), written as fp32 into
// row t of `out` at column `off` of a row `ld` wide: the entry reads [norm_s | norm_a] as one 2CH-wide input.
extern "C" __global__ void __launch_bounds__(256) loop_gnorm(float* out, const bf16_t* x, const float* w, int C, int H,
                                                            int ld, int off, float eps) {
    __shared__ float sh[8];
    const size_t r = blockIdx.x;
    const int s = r % C;
    const size_t t = r / C;
    const bf16_t* xr = x + r * H;
    float ss = 0.f;
    for (int i = threadIdx.x; i < H; i += 256) ss += bf2f(xr[i]) * bf2f(xr[i]);
    const float inv = rsqrtf(block_sum256(ss, sh) / H + eps);
    float* o = out + t * ld + off + (size_t)s * H;
    for (int i = threadIdx.x; i < H; i += 256) o[i] = bf2f(xr[i]) * inv * w[s * H + i];
}

// Entry of an extra pass: from the anchor a (the core input) and ns (the normed previous core exit, column 0 of a
// 2CH-wide row), h = a + gs (rms_match(ns, a) - a) + gm rms_match(d, a), d the low-rank delta. rms_match(x, r)
// scales x to the RMS of r, both with eps inside the root.
extern "C" __global__ void __launch_bounds__(256) loop_entry(bf16_t* h, const bf16_t* a, const float* ns, int ldn,
                                                            const float* d, const float* gs, const float* gm, int C,
                                                            int H, float eps) {
    __shared__ float sh[8];
    const size_t r = blockIdx.x;
    const int s = r % C;
    const size_t t = r / C;
    const bf16_t* ar = a + r * H;
    const float* nr = ns + t * ldn + (size_t)s * H;
    const float* dr = d + r * H;
    float sa = 0.f, sn = 0.f, sd = 0.f;
    for (int i = threadIdx.x; i < H; i += 256) {
        const float av = bf2f(ar[i]);
        sa += av * av, sn += nr[i] * nr[i], sd += dr[i] * dr[i];
    }
    const float ra = sqrtf(block_sum256(sa, sh) / H + eps);
    const float rn = sqrtf(block_sum256(sn, sh) / H + eps);
    const float rd = sqrtf(block_sum256(sd, sh) / H + eps);
    const float kn = ra / rn, kd = ra / rd;
    bf16_t* hr = h + r * H;
    for (int i = threadIdx.x; i < H; i += 256) {
        const int j = s * H + i;
        const float av = bf2f(ar[i]);
        hr[i] = f2bf(av + gs[j] * (nr[i] * kn - av) + gm[j] * dr[i] * kd);
    }
}

// Cross-pass mixer before a core layer, in place on the streams x: x + dk x + g rms_match(d, x).
extern "C" __global__ void __launch_bounds__(256) loop_mix(bf16_t* x, const float* d, const float* g, const float* dk,
                                                          int C, int H, float eps) {
    __shared__ float sh[8];
    const size_t r = blockIdx.x;
    const int s = r % C;
    bf16_t* xr = x + r * H;
    const float* dr = d + r * H;
    float sx = 0.f, sd = 0.f;
    for (int i = threadIdx.x; i < H; i += 256) {
        const float xv = bf2f(xr[i]);
        sx += xv * xv, sd += dr[i] * dr[i];
    }
    const float rx = sqrtf(block_sum256(sx, sh) / H + eps);
    const float rd = sqrtf(block_sum256(sd, sh) / H + eps);
    const float kd = rx / rd;
    for (int i = threadIdx.x; i < H; i += 256) {
        const int j = s * H + i;
        const float xv = bf2f(xr[i]);
        xr[i] = f2bf(xv + dk[j] * xv + g[j] * dr[i] * kd);
    }
}
