// PageForge 2.0 kernels. One source, compiled by NVRTC for the GPU and by a C++ compiler for the CPU (portable.h).
//
// Pool layout, 16-bit floats:   pool[layer][page][K|V][head][token][dim]
// A kernel gets the slab of one layer. Logical token t of a sequence is token t % P of its table entry t / P.
//
// Two builds compute attention. FAST=0, the exact build, keeps the numerics contract, which makes the bits of the CPU
// and the GPU equal:
//   * only correctly rounded operations: + - * / and explicit fmaf. No contraction (-fmad=false), no flush to zero;
//   * our own exp (expneg);
//   * reduction in logical token order: fixed chunks, fixed lanes within a chunk, lanes added in order;
//   * a NaN is stored as one fixed pattern.
// FAST=1 uses the tensor cores, the GPU's exp, and lets the compiler fuse. Its bits are its own, and differ between the
// CPU and the GPU. In both builds the output depends on the sequence and the query, and not on page placement, batch mix
// or sharing, and both check generations.
//
// Structure: a kernel is a list of PHASEs. Threads of one phase must not depend on each other's writes. On the GPU a
// phase ends with a barrier. On the CPU it is a loop over the threads, in any order the caller asks for.
//
// Compile-time: H KV heads, G query heads per KV head, D head_dim, P page size, NP pages, BF16, OUT32, FAST, THREADS.
// To price the generation check on a GPU, never for real use: TAGS=0 skips it.

#define CHUNK 512              // tokens per online-softmax chunk: part of the numerics contract
#define VEC (D / 8)            // 16-byte vectors in one row
#define WARPS (THREADS / 32)
#define SLICES (D / 16)
#define OCTETS ((G + 7) / 8)
#define NONE 0x7fffffff
// The buffer for the scores also takes the partial sums of the fast build. It is as large as both together where that
// leaves room below CUDA's limit of 48 KB. Then two blocks of TinyLlama fit on a processor and not three, which would
// wait for memory longer than they gain: a step of 32 x 2048 took 5% more time on the RTX 4070.
#if !FAST
#define SCRATCH CHUNK
#elif G * (CHUNK + WARPS * D) <= 8192
#define SCRATCH (CHUNK + WARPS * D)
#else
#define SCRATCH (WARPS * D > CHUNK ? WARPS * D : CHUNK)
#endif
#define LANES (THREADS / VEC)  // tokens that are accumulated side by side: part of the numerics contract

// -- numbers ---------------------------------------------------------------------------------------------------------

DEVICE unsigned short to_half(float x) {
#if BF16
    if (x != x) return 0x7fc0;
    const unsigned u = float_as_uint(x);
    return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);  // round to nearest, ties to even
#else
    if (x != x) return 0x7e00;
    return float_to_fp16(x);
#endif
}

DEVICE float from_half(unsigned short w) {
#if BF16
    return uint_as_float((unsigned)w << 16);
#else
    return fp16_to_float(w);
#endif
}

DEVICE void unpack(uint4 w, float* x) {
    x[0] = from_half((unsigned short)w.x); x[1] = from_half((unsigned short)(w.x >> 16));
    x[2] = from_half((unsigned short)w.y); x[3] = from_half((unsigned short)(w.y >> 16));
    x[4] = from_half((unsigned short)w.z); x[5] = from_half((unsigned short)(w.z >> 16));
    x[6] = from_half((unsigned short)w.w); x[7] = from_half((unsigned short)(w.w >> 16));
}

DEVICE unsigned word(uint4 w, int i) { return i == 0 ? w.x : i == 1 ? w.y : i == 2 ? w.z : w.w; }

#if OUT32
typedef float out_t;
DEVICE float to_out(float x) { return x != x ? uint_as_float(0x7fc00000u) : x; }
#else
typedef unsigned short out_t;
DEVICE unsigned short to_out(float x) { return to_half(x); }
#endif

// e^x for x <= 0. Zero below -87, exactly 1 at 0, NaN for NaN. The error is below 1.1 ulp (tests/test_paged.py).
DEVICE float expneg(float x) {
#if FAST
    return fast_exp(x);
#else
    if (x < -87.0f) return 0.0f;
    const float t = fmaf(x, 1.44269504f, 12582912.0f);  // 1.5 * 2^23: round(x / ln 2) lands in the low bits
    const float n = t - 12582912.0f;
    float r = fmaf(n, -0.693359375f, x);
    r = fmaf(n, 2.12194440e-4f, r);
    float p = 1.9875691500e-4f;
    p = fmaf(p, r, 1.3981999507e-3f);
    p = fmaf(p, r, 8.3334519073e-3f);
    p = fmaf(p, r, 4.1665795894e-2f);
    p = fmaf(p, r, 1.6666665459e-1f);
    p = fmaf(p, r, 5.0000001201e-1f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    return p * uint_as_float((float_as_uint(t) + 127u) << 23);
#endif
}

// -- pages -----------------------------------------------------------------------------------------------------------

DEVICE long long row_of(int page, int kv, int head, int slot) {
    return ((((long long)page * 2 + kv) * H + head) * P + slot) * VEC;
}

// Page behind a table entry, or -1 if the entry is out of range or its generation is not the page's current one.
DEVICE int checked_page(const int* entry, const int* gens) {
    const int page = entry[0];
#if TAGS
    return page >= 0 && page < NP && gens[page] == entry[1] ? page : -1;
#else
    return page;
#endif
}

// Leaves the smallest of what the threads of a block have seen in stale[0].
DEVICE void first_stale(int* stale) {
    int first = NONE;  // in a register: updating shared memory in the loop costs microseconds
    for (int i = 0; i < THREADS; i++) if (stale[i] < first) first = stale[i];
    stale[0] = first;
}

// -- decode ----------------------------------------------------------------------------------------------------------

// One decode step of one layer for a batch: store each sequence's new K and V, then attend over its whole history.
// One block per (row, KV head), serving the G query heads that share the KV head.
//
// A stale table entry makes every output of that row NaN and sets fault[row] to 1 + the entry's index. Nothing is
// written through a stale entry.
KERNEL(paged_decode)(ARGS
    const int* __restrict__ rows,    // (B): sequence slot of each batch row, or -1 for an empty row
    const int* __restrict__ lens,    // (slots): tokens stored before this step
    const int* __restrict__ tables,  // (slots, stride, 2): page, generation
    const int* __restrict__ gens,    // (NP): current generation of each page
    uint4* pool,                     // this layer's slab
    const uint4* __restrict__ q,     // (B, H * G, D)
    const uint4* __restrict__ kv_k,  // (B, H, D): the new token
    const uint4* __restrict__ kv_v,
    out_t* __restrict__ out,         // (B, H * G, D)
    int* __restrict__ fault,         // (B)
    const int stride, const float scale)
{
    const int b = BLOCK / H, h = BLOCK % H, seq = rows[b];
    out_t* o = out + (long long)BLOCK * G * D;
    if (seq < 0) {
        PHASE for (int i = tid; i < G * D; i += THREADS) o[i] = 0; END_PHASE
        return;
    }
    const int past = lens[seq], total = past + 1;
    const int* table = tables + (long long)seq * stride * 2;

    SHARED float score[SCRATCH * G], best[G * THREADS], top[G], decay[G];  // score: (token, query head)
    SHARED int page[CHUNK / P], stale[THREADS];
    int bad[LOCAL];  // 1 + index of the first stale entry that this thread saw
#if FAST
    // The tensor cores multiply 16 x 16 by 16 x 8. A warp takes 16 tokens, 8 query heads (an octet) and 16 of the D
    // dimensions (a slice) at a time. The order of the dimensions within a row does not matter, as long as K and the
    // query, or V and the output, agree. It is chosen such that a thread reads 16 consecutive bytes of a row.
    float* partial = score;  // (warp, query head, dim), when the scores are no longer needed
    unsigned query[LOCAL][OCTETS][SLICES][2], left[LOCAL][SLICES][4], coarse[LOCAL][OCTETS][2], fine[LOCAL][OCTETS][2];
    float product[LOCAL][OCTETS][4], out8[LOCAL][OCTETS][SLICES][4], sum[LOCAL][G];
#else
    SHARED float qs[G * D], acc[LANES * D], weight[LANES];
    float a[LOCAL][G][8], sum[LOCAL][G];
#endif
    // Arrays with LOCAL are private to a thread and kept between phases.

    PHASE
#if FAST
        const int row = tid % 32 / 4, col = tid % 4;
        const unsigned* words = (const unsigned*)(q + (long long)BLOCK * G * VEC);
        for (int e = 0; e < OCTETS; e++) for (int c = 0; c < SLICES; c++) {
            const int g = e * 8 + row;
            for (int i = 0; i < 2; i++) query[LID][e][c][i] = g < G ? words[g * D / 2 + (col + i * 4) * SLICES + c] : 0;
            for (int i = 0; i < 4; i++) out8[LID][e][c][i] = 0.0f;
        }
        for (int g = 0; g < G; g++) sum[LID][g] = 0.0f;
#else
        float x[8];
        for (int c = tid; c < G * VEC; c += THREADS) {
            unpack(q[(long long)BLOCK * G * VEC + c], x);
            for (int i = 0; i < 8; i++) qs[c * 8 + i] = x[i];
        }
        for (int g = 0; g < G; g++) { sum[LID][g] = 0.0f; for (int i = 0; i < 8; i++) a[LID][g][i] = 0.0f; }
#endif
        if (tid < G) top[tid] = -INFINITY_F;
        const int tail = checked_page(table + past / P * 2, gens);
        bad[LID] = NONE;  // a stale tail is found again below, with its chunk
        if (tail >= 0 && tid < VEC) {
            pool[row_of(tail, 0, h, past % P) + tid] = kv_k[(long long)BLOCK * VEC + tid];
            pool[row_of(tail, 1, h, past % P) + tid] = kv_v[(long long)BLOCK * VEC + tid];
        }
    END_PHASE

    for (int start = 0; start < total; start += CHUNK) {
        const int n = total - start < CHUNK ? total - start : CHUNK;
        PHASE
            for (int i = tid; i * P < n; i += THREADS) {
                const int found = checked_page(table + (start / P + i) * 2, gens), index = 1 + start / P + i;
                page[i] = found < 0 ? 0 : found;  // any valid page will do: the output is discarded
                if (found < 0 && index < bad[LID]) bad[LID] = index;
            }
        END_PHASE

        // Scores: K times the query.
#if FAST
        for (int part = 0; part < n; part += WARPS * 16) {
            STEP
                const int row = tid % 32 / 4, col = tid % 4, first = part + tid / 32 * 16;
                for (int i = 0; i < 4; i++) {
                    const int t = first + row + i % 2 * 8;
                    const uint4* k = pool + (t < n ? row_of(page[t / P], 0, h, t % P) : 0) + (col + i / 2 * 4) * (SLICES / 4);
                    for (int c = 0; c < SLICES; c++) left[LID][c][i] = t < n ? word(k[c / 4], c % 4) : 0;
                }
                for (int e = 0; e < OCTETS; e++) for (int i = 0; i < 4; i++) product[LID][e][i] = 0.0f;
            END_STEP
            UNROLL for (int e = 0; e < OCTETS; e++)
                UNROLL for (int c = 0; c < SLICES; c++) MATMUL(product[LID][e], left[LID][c], query[LID][e][c]);
            STEP
                const int row = tid % 32 / 4, col = tid % 4, first = part + tid / 32 * 16;
                for (int e = 0; e < OCTETS; e++) for (int i = 0; i < 4; i++) {
                    const int t = first + row + i / 2 * 8, g = e * 8 + col * 2 + i % 2;
                    if (t < n && g < G) score[t * G + g] = product[LID][e][i] * scale;
                }
            END_STEP
        }
        PHASE END_PHASE
        PHASE
            for (int g = 0; g < G; g++) {
                float m = -INFINITY_F;
                for (int t = tid; t < n; t += THREADS) if (score[t * G + g] > m) m = score[t * G + g];
                best[g * THREADS + tid] = m;
            }
        END_PHASE
#else
        PHASE
            float x[8], m[G];
            for (int g = 0; g < G; g++) m[g] = -INFINITY_F;
            for (int t = tid; t < n; t += THREADS) {
                const uint4* row = pool + row_of(page[t / P], 0, h, t % P);
                float s[G][8];
                for (int g = 0; g < G; g++) for (int i = 0; i < 8; i++) s[g][i] = 0.0f;
                UNROLL for (int c = 0; c < VEC; c++) {
                    unpack(row[c], x);
                    for (int g = 0; g < G; g++)
                        for (int i = 0; i < 8; i++) s[g][i] = fmaf(qs[g * D + c * 8 + i], x[i], s[g][i]);
                }
                for (int g = 0; g < G; g++) {
                    const float* y = s[g];
                    const float v = (((y[0] + y[1]) + (y[2] + y[3])) + ((y[4] + y[5]) + (y[6] + y[7]))) * scale;
                    score[t * G + g] = v;
                    if (v > m[g]) m[g] = v;
                }
            }
            for (int g = 0; g < G; g++) best[g * THREADS + tid] = m[g];
        END_PHASE
#endif

        // Weights: e^(score - running maximum). What is summed so far shrinks to match a new maximum.
        PHASE
            if (tid < G) {
                float m = top[tid];
                for (int i = 0; i < THREADS; i++) if (best[tid * THREADS + i] > m) m = best[tid * THREADS + i];
                decay[tid] = expneg(top[tid] - m);
                top[tid] = m;
            }
        END_PHASE
        PHASE
            for (int t = tid; t < n; t += THREADS)
                for (int g = 0; g < G; g++) score[t * G + g] = expneg(score[t * G + g] - top[g]);
        END_PHASE

        // Output: the weights times V.
#if FAST
        PHASE
            for (int e = 0; e < OCTETS; e++) for (int i = 0; i < 4; i++) {
                const int g = e * 8 + tid % 4 * 2 + i % 2;
                const float by = g < G ? decay[g] : 0.0f;
                for (int c = 0; c < SLICES; c++) out8[LID][e][c][i] *= by;
            }
            for (int g = 0; g < G; g++) {
                sum[LID][g] *= decay[g];
                for (int t = tid; t < n; t += THREADS) sum[LID][g] += score[t * G + g];
            }
        END_PHASE
        for (int part = 0; part < n; part += WARPS * 16) {
            STEP
                const int row = tid % 32 / 4, col = tid % 4, first = part + tid / 32 * 16;
                for (int i = 0; i < 2; i++) {  // tokens t and u share a word
                    const int t = first + col * 2 + i * 8, u = t + 1;
                    const uint4* v = pool + (t < n ? row_of(page[t / P], 1, h, t % P) : 0) + row * (SLICES / 4);
                    const uint4* w = pool + (u < n ? row_of(page[u / P], 1, h, u % P) : 0) + row * (SLICES / 4);
                    for (int c = 0; c < SLICES; c++) {
                        const unsigned x = t < n ? word(v[c / 4], c % 4) : 0, y = u < n ? word(w[c / 4], c % 4) : 0;
                        left[LID][c][i * 2] = (x & 0xffffu) | y << 16;
                        left[LID][c][i * 2 + 1] = x >> 16 | (y & 0xffff0000u);
                    }
                    for (int e = 0; e < OCTETS; e++) {  // a weight goes in as the sum of two 16-bit floats
                        const int g = e * 8 + row;
                        const float x = t < n && g < G ? score[t * G + g] : 0.0f;
                        const float y = u < n && g < G ? score[u * G + g] : 0.0f;
                        const unsigned short x0 = to_half(x), y0 = to_half(y);
                        coarse[LID][e][i] = x0 | (unsigned)y0 << 16;
                        fine[LID][e][i] = to_half(x - from_half(x0)) | (unsigned)to_half(y - from_half(y0)) << 16;
                    }
                }
            END_STEP
            UNROLL for (int e = 0; e < OCTETS; e++) UNROLL for (int c = 0; c < SLICES; c++) {
                MATMUL(out8[LID][e][c], left[LID][c], coarse[LID][e]);
                MATMUL(out8[LID][e][c], left[LID][c], fine[LID][e]);
            }
        }
        PHASE END_PHASE
#else
        PHASE
            const int c = tid % VEC;
            float x[8];
            for (int g = 0; g < G; g++) {
                sum[LID][g] *= decay[g];
                for (int i = 0; i < 8; i++) a[LID][g][i] *= decay[g];
            }
            for (int t = tid / VEC; t < n; t += LANES) {
                unpack(pool[row_of(page[t / P], 1, h, t % P) + c], x);
                for (int g = 0; g < G; g++) {
                    const float w = score[t * G + g];
                    sum[LID][g] += w;
                    for (int i = 0; i < 8; i++) a[LID][g][i] = fmaf(w, x[i], a[LID][g][i]);
                }
            }
        END_PHASE
#endif
    }

#if FAST
    PHASE
        for (int e = 0; e < OCTETS; e++) for (int c = 0; c < SLICES; c++) for (int i = 0; i < 4; i++) {
            const int g = e * 8 + tid % 4 * 2 + i % 2, d = (tid % 32 / 4 * SLICES + c) * 2 + i / 2;
            if (g < G) partial[(tid / 32 * G + g) * D + d] = out8[LID][e][c][i];
        }
        for (int g = 0; g < G; g++) best[g * THREADS + tid] = sum[LID][g];
        stale[tid] = bad[LID];
    END_PHASE
    PHASE
        if (tid == THREADS - 1) first_stale(stale);
        if (tid < G) {
            float den = 0.0f;
            for (int i = 0; i < THREADS; i++) den += best[tid * THREADS + i];
            top[tid] = den;
        }
    END_PHASE
    PHASE
        for (int i = tid; i < G * D; i += THREADS) {
            float num = 0.0f;
            for (int w = 0; w < WARPS; w++) num += partial[w * G * D + i];
            o[i] = to_out(stale[0] != NONE ? uint_as_float(0x7fc00000u) : num / top[i / D]);
        }
        if (tid == 0 && stale[0] != NONE) SET_FAULT(fault + b, stale[0]);
    END_PHASE
#else
    PHASE stale[tid] = bad[LID]; END_PHASE
    PHASE if (tid == 0) first_stale(stale); END_PHASE
    UNROLL for (int g = 0; g < G; g++) {  // one query head at a time, so the shared buffer does not grow with G
        PHASE
            const int c = tid % VEC, lane = tid / VEC;
            for (int i = 0; i < 8; i++) acc[lane * D + c * 8 + i] = a[LID][g][i];
            if (c == 0) weight[lane] = sum[LID][g];
        END_PHASE
        PHASE
            for (int d = tid; d < D; d += THREADS) {
                float num = 0.0f, den = 0.0f;
                for (int lane = 0; lane < LANES; lane++) { num += acc[lane * D + d]; den += weight[lane]; }
                o[g * D + d] = to_out(stale[0] != NONE ? uint_as_float(0x7fc00000u) : num / den);
            }
            if (tid == 0 && stale[0] != NONE) SET_FAULT(fault + b, stale[0]);
        END_PHASE
    }
#endif
}

// -- dense <-> pages, for prefill ------------------------------------------------------------------------------------

// Copy n tokens of one layer of one sequence, from logical position `start`, between pages and dense K and V tensors.
// Strides of the dense tensors are in 16-byte vectors. A stale entry reads as NaN, is never written through, and sets
// *fault.
KERNEL(paged_copy)(ARGS
    const int* __restrict__ tables, const int* __restrict__ gens, uint4* pool, uint4* dense_k, uint4* dense_v,
    int* __restrict__ fault, const int stride, const int seq, const int start, const int n,
    const int stride_h, const int stride_t, const int to_pool)
{
    PHASE
        for (long long i = (long long)BLOCK * THREADS + tid; i < 2LL * H * n; i += (long long)BLOCKS * THREADS) {
            const int t = (int)(i % n), h = (int)(i / n % H), kv = (int)(i / n / H), at = start + t;
            const int* entry = tables + ((long long)seq * stride + at / P) * 2;
            const int page = checked_page(entry, gens);
            if (page < 0) SET_FAULT(fault, 1 + at / P);
            uint4* dense = (kv ? dense_v : dense_k) + (long long)h * stride_h + (long long)t * stride_t;
            uint4* paged = pool + (page < 0 ? 0 : row_of(page, kv, h, at % P));
            const unsigned nan = BF16 ? 0x7fc07fc0u : 0x7e007e00u;
            for (int c = 0; c < VEC; c++) {
                if (!to_pool) dense[c] = page < 0 ? make_uint4(nan, nan, nan, nan) : paged[c];
                else if (page >= 0) paged[c] = dense[c];
            }
        }
    END_PHASE
}
