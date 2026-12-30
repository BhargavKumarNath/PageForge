// Just enough CUDA to run a kernel on the CPU: one OS thread per CUDA thread, blocks one after another.
// Used by tests/host_kernels.py. THREADS must be defined and equal the block's thread count.
#pragma once
#include <barrier>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

struct uint4 { unsigned int x, y, z, w; };
struct dim3 { int x = 0, y = 0, z = 0; };

static thread_local dim3 threadIdx, blockIdx;
static std::barrier<>* block_barrier;

#define __global__
#define __device__
#define __shared__ static  // one block runs at a time, so a static is exactly one block's shared memory
#define __restrict__ __restrict
#define __syncthreads() block_barrier->arrive_and_wait()

inline float __uint_as_float(unsigned int w) { float f; std::memcpy(&f, &w, 4); return f; }

template <class F> void run_blocks(int blocks, F kernel) {
    std::barrier<> barrier(THREADS);
    block_barrier = &barrier;
    std::vector<std::thread> threads;
    for (int t = 0; t < THREADS; t++)
        threads.emplace_back([&, t] {
            threadIdx.x = t;
            for (int b = 0; b < blocks; b++) {
                blockIdx.x = b;
                kernel();
                barrier.arrive_and_wait();
            }
        });
    for (auto& t : threads) t.join();
}
