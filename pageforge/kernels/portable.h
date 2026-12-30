// What paged.cu needs from its compiler. PF_HOST is defined when a C++ compiler builds it for the CPU.
// THREADS per block is a compile-time parameter, a power of two.
#ifndef PF_HOST  // -- NVRTC ------------------------------------------------------------------------------------------

#define DEVICE __device__ __forceinline__
#define SHARED __shared__
#define KERNEL(name) extern "C" __global__ void name
#define ARGS
#define BLOCK ((int)blockIdx.x)
#define BLOCKS ((int)gridDim.x)
#define LOCAL 1
#define LID 0
#define PHASE { const int tid = (int)threadIdx.x;
#define END_PHASE } __syncthreads();
#define STEP { const int tid = (int)threadIdx.x;  // a phase without a barrier: only MATMUL waits, for one warp
#define END_STEP }
#define MATMUL(c, a, b) matmul(c, a, b)
#define INFINITY_F uint_as_float(0x7f800000u)
#define SET_FAULT(p, v) (*(p) = (v))
#define UNROLL _Pragma("unroll")  // keeps per-thread arrays in registers

DEVICE float uint_as_float(unsigned u) { return __uint_as_float(u); }
DEVICE unsigned float_as_uint(float f) { return __float_as_uint(f); }
DEVICE float fp16_to_float(unsigned short w) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(w)); return f; }
DEVICE float fast_exp(float x) { float y; asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x * 1.44269504f)); return y; }
DEVICE unsigned short float_to_fp16(float f) {
    unsigned short w; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(w) : "f"(f)); return w;
}

// One operation of the tensor cores, by the 32 threads of a warp: C (16 x 8, fp32) += A (16 x 16) * B (16 x 8), both
// 16-bit floats. The hardware fixes which elements a thread holds; Warp::load and Warp::add below say which.
DEVICE void matmul(float* c, const unsigned* a, const unsigned* b) {
#if BF16
#define OPERANDS "bf16.bf16"
#else
#define OPERANDS "f16.f16"
#endif
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32." OPERANDS ".f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

#else  // -- C++ ------------------------------------------------------------------------------------------------------

#include <atomic>
#include <cmath>
#include <cstring>
#include <numeric>
#include <thread>
#include <vector>

struct alignas(16) uint4 { unsigned x, y, z, w; };
static inline uint4 make_uint4(unsigned x, unsigned y, unsigned z, unsigned w) { return {x, y, z, w}; }

#define DEVICE static inline
#define SHARED
#define KERNEL(name) static void name
#define ARGS const int BLOCK, const int BLOCKS, Order& order,
#define LOCAL THREADS
#define LID tid
// Threads of a phase run one after another: in order, or shuffled by an odd multiplier that changes with every phase.
#define PHASE order.next(); for (int turn = 0; turn < THREADS; turn++) { const int tid = order(turn);
#define END_PHASE }
#define STEP PHASE
#define END_STEP END_PHASE
#define MATMUL(c, a, b) for (int first = 0; first < THREADS; first += 32) { \
    Warp warp; \
    for (int lane = 0; lane < 32; lane++) { const int tid = first + lane; warp.load(lane, a, b); } \
    for (int lane = 0; lane < 32; lane++) { const int tid = first + lane; warp.add(lane, c); } \
}
#define INFINITY_F INFINITY
#define SET_FAULT(p, v) __atomic_store_n(p, v, __ATOMIC_RELAXED)  // several blocks may report the same row
#define UNROLL

struct Order {
    unsigned long long state;  // 0: natural order
    unsigned a = 1, b = 0;
    void next() {
        if (!state) return;
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        a = (unsigned)(state >> 33) | 1u;
        b = (unsigned)(state >> 45);
    }
    int operator()(int turn) const { return (int)(((unsigned)turn * a + b) % THREADS); }
};

static inline float uint_as_float(unsigned u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline unsigned float_as_uint(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }
static inline float fast_exp(float x) { return std::exp(x); }
static inline float fp16_to_float(unsigned short w) { _Float16 h; std::memcpy(&h, &w, 2); return (float)h; }
static inline unsigned short float_to_fp16(float f) {
    const _Float16 h = (_Float16)f; unsigned short w; std::memcpy(&w, &h, 2); return w;
}

static inline float from_half(unsigned short w);

struct Warp {
    float left[16][16], right[16][8];
    void load(int lane, const unsigned* a, const unsigned* b) {
        const int row = lane / 4, col = lane % 4 * 2;
        for (int half = 0; half < 2; half++) {
            for (int i = 0; i < 4; i++)
                left[row + i % 2 * 8][col + i / 2 * 8 + half] = from_half((unsigned short)(a[i] >> 16 * half));
            for (int i = 0; i < 2; i++) right[col + i * 8 + half][row] = from_half((unsigned short)(b[i] >> 16 * half));
        }
    }
    void add(int lane, float* c) const {
        for (int i = 0; i < 4; i++)
            for (int k = 0; k < 16; k++) c[i] += left[lane / 4 + i / 2 * 8][k] * right[k][lane % 4 * 2 + i % 2];
    }
};

// Run the blocks on a few OS threads. With a seed, blocks also start in a shuffled order.
template <class F> static void run_blocks(int blocks, int workers, unsigned long long seed, F kernel) {
    unsigned step = 1;
    if (seed) for (step = (unsigned)(seed % blocks) | 1u; std::gcd(step, (unsigned)blocks) != 1; step += 2) {}
    std::atomic<int> next{0};
    auto work = [&] {
        for (int i; (i = next++) < blocks;) {
            const int block = (int)((unsigned long long)i * step % blocks);
            Order order{seed ? seed * 0x9E3779B97F4A7C15ull + block + 1 : 0};
            kernel(block, order);
        }
    };
    std::vector<std::thread> team;
    for (int i = 1; i < workers && i < blocks; i++) team.emplace_back(work);
    work();
    for (auto& t : team) t.join();
}

#endif
