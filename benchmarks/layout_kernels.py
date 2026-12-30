"""Kernels for the layout question in GPU session 1: the same attention-shaped read over two pool layouts.

    token-major   pool[k|v]: (page, token, layer * head, dim)       what PagedPool uses today
    slab          pool: (layer, page, k|v, head, token, dim)        what the plan proposes

Only ``ADDR`` differs. This is a measurement tool, not the Phase 2 decode kernel: it has no FMA contract, no generation
check and a plain ``exp``. Values are bf16, whose conversion to fp32 is a shift, so the source needs no CUDA headers.
"""

from __future__ import annotations

THREADS = 128

SOURCE = r"""
#define VEC (D / 8)             // 16-byte vectors per head row
#define LANES (THREADS / VEC)   // threads sharing one column of a value row

#if SLAB
#define ADDR(layer, page, kv, head, slot) \
    (((((((long long)(layer) * NP + (page)) * 2 + (kv)) * H + (head)) * P) + (slot)) * VEC)
#else
#define ADDR(layer, page, kv, head, slot) \
    ((((long long)(page) * P + (slot)) * NL * H + (layer) * H + (head)) * VEC)
#endif

__device__ inline float lo(unsigned int w) { return __uint_as_float(w << 16); }
__device__ inline float hi(unsigned int w) { return __uint_as_float(w & 0xffff0000u); }

__device__ inline void unpack(uint4 w, float* x) {
    x[0] = lo(w.x); x[1] = hi(w.x); x[2] = lo(w.y); x[3] = hi(w.y);
    x[4] = lo(w.z); x[5] = hi(w.z); x[6] = lo(w.w); x[7] = hi(w.w);
}

// One block per (sequence, KV head), serving the G query heads that share it.
extern "C" __global__ void decode_read(
    const uint4* __restrict__ pool_k, const uint4* __restrict__ pool_v,
    const int* __restrict__ tables, const int* __restrict__ lens,
    const float* __restrict__ q,    // (B, H, G, D)
    float* __restrict__ out,        // (B, H, G, D)
    const int table_stride, const int layer)
{
    __shared__ float qs[G * D];
    __shared__ float score[G * MAXL];
    __shared__ float best[G * THREADS];
    __shared__ float top[G];
    __shared__ float acc[LANES * G * D];
    __shared__ float total[LANES * G];

    const int tid = threadIdx.x;
    const int b = blockIdx.x / H, h = blockIdx.x % H;
    const int len = lens[b];
    const int* table = tables + (long long)b * table_stride;
    const float* qh = q + (long long)blockIdx.x * G * D;
    for (int i = tid; i < G * D; i += THREADS) qs[i] = qh[i];
    __syncthreads();

    float x[8], mx[G];
    for (int g = 0; g < G; g++) mx[g] = -3.0e38f;
    for (int t = tid; t < len; t += THREADS) {
        const uint4* row = pool_k + ADDR(layer, table[t / P], 0, h, t % P);
        float s[G];
        for (int g = 0; g < G; g++) s[g] = 0.0f;
        for (int c = 0; c < VEC; c++) {
            unpack(row[c], x);
            for (int g = 0; g < G; g++)
                for (int i = 0; i < 8; i++) s[g] += qs[g * D + c * 8 + i] * x[i];
        }
        for (int g = 0; g < G; g++) {
            const float v = s[g] * SCALE;
            score[g * MAXL + t] = v;
            if (v > mx[g]) mx[g] = v;
        }
    }
    for (int g = 0; g < G; g++) best[g * THREADS + tid] = mx[g];
    __syncthreads();
    if (tid < G) {
        float m = best[tid * THREADS];
        for (int i = 1; i < THREADS; i++) if (best[tid * THREADS + i] > m) m = best[tid * THREADS + i];
        top[tid] = m;
    }
    __syncthreads();

    const int c = tid % VEC, lane = tid / VEC;
    float a[G][8], sum[G];
    for (int g = 0; g < G; g++) { sum[g] = 0.0f; for (int i = 0; i < 8; i++) a[g][i] = 0.0f; }
    for (int t = lane; t < len; t += LANES) {
        unpack(pool_v[ADDR(layer, table[t / P], 1, h, t % P) + c], x);
        for (int g = 0; g < G; g++) {
            const float w = expf(score[g * MAXL + t] - top[g]);
            sum[g] += w;
            for (int i = 0; i < 8; i++) a[g][i] += w * x[i];
        }
    }
    for (int g = 0; g < G; g++) {
        if (c == 0) total[lane * G + g] = sum[g];
        for (int i = 0; i < 8; i++) acc[(lane * G + g) * D + c * 8 + i] = a[g][i];
    }
    __syncthreads();
    for (int j = tid; j < G * D; j += THREADS) {
        const int g = j / D, d = j % D;
        float num = 0.0f, den = 0.0f;
        for (int l = 0; l < LANES; l++) { num += acc[(l * G + g) * D + d]; den += total[l * G + g]; }
        out[(long long)blockIdx.x * G * D + j] = num / den;
    }
}

// Write one new token per sequence, at position lens[b] - 1, for one layer.
extern "C" __global__ void append_token(
    uint4* __restrict__ pool_k, uint4* __restrict__ pool_v,
    const int* __restrict__ tables, const int* __restrict__ lens,
    const uint4* __restrict__ src,  // (B, H, 2, VEC)
    const int table_stride, const int layer)
{
    if (threadIdx.x >= 2 * VEC) return;
    const int b = blockIdx.x / H, h = blockIdx.x % H, kv = threadIdx.x / VEC, c = threadIdx.x % VEC;
    const int t = lens[b] - 1;
    uint4* pool = kv ? pool_v : pool_k;
    pool[ADDR(layer, tables[(long long)b * table_stride + t / P], kv, h, t % P) + c]
        = src[(long long)blockIdx.x * 2 * VEC + threadIdx.x];
}
"""


def options(*, slab: bool, layers: int, heads: int, group: int, dim: int, page_size: int, pages: int, max_len: int):
    """Compiler defines for one layout, geometry and maximum length. ``max_len`` sizes the shared score buffer."""
    if dim % 8 or THREADS % (dim // 8):
        raise ValueError(f"head_dim {dim} does not split across {THREADS} threads")
    defines = {
        "SLAB": int(slab),
        "NL": layers,
        "H": heads,
        "G": group,
        "D": dim,
        "P": page_size,
        "NP": pages,
        "MAXL": max_len,
        "THREADS": THREADS,
        "SCALE": f"{dim**-0.5:.9g}f",
    }
    return tuple(f"-D{k}={v}" for k, v in defines.items())
