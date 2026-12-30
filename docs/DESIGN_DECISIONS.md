# Design decisions

What was decided, on what evidence, and what was rejected. [ARCHITECTURE.md](ARCHITECTURE.md) describes the result.

Labels: **[measured]** on an RTX 4070 Laptop GPU unless it says otherwise, **[modelled]** by arithmetic, **[source]** taken from a linked publication.

## Decisions

### One pool slab per layer
The first version kept all layers of a token in one row. Batched decode reads one layer at a time, so the engine uses `(layer, page, K/V, head, token, dim)`. It reads KV in 0.56x to 0.63x the time for batches of 8 and 32, and in 1.06x the time for a single sequence of 4,096 tokens [measured, [session 1](../benchmarks/GPU_SESSION_1_PROTOCOL.md#results)]. The loss is accepted because the engine is batched. `PagedKVCache` keeps the old layout, because it gathers all layers at once.

### Pages of 16 tokens
Internal waste is 2.6% at 16 tokens and 10.0% at 64, with lengths of 16 to 512 [measured]. FlashAttention only accepts page sizes divisible by 256 [source: `flash_api.cpp`, 2.8.3.post2].

### Transactional steps
In the first version a forward pass that failed between layers corrupted the cache for the retry, in one path without any error. Now lengths and tables change only at commit, and freed pages wait for the GPU. Building this showed that fences are not enough on their own: after an abort, late writes still land in the last page, which the retry writes too. So the steps of one sequence run in order.

### Our own decode kernel, on the tensor cores
The goal was at most 1.10x FlashAttention's time. The first kernel failed it: 1.97x to 2.62x on TinyLlama [measured, [session 2](../benchmarks/GPU_SESSION_2_PROTOCOL.md#results)]. The cause was the arithmetic of 8 query heads per KV head, not memory [measured, [session 3](../benchmarks/GPU_SESSION_3_PROTOCOL.md#results)]. A build for the tensor cores takes 0.96x to 1.01x in batches [measured, [session 4](../benchmarks/GPU_SESSION_4_PROTOCOL.md#results)].

The comparison is our kernel on 16-token pages against FlashAttention's on 256-token pages with the same tokens.

Each softmax weight enters the tensor cores as the sum of two 16-bit floats. One would round it to 8 bits in bf16.

### Equal bits on CPU and GPU are a mode, not the default
One kernel source, compiled for both, gives the same bits if it uses only correctly rounded operations in a fixed order. That lets a machine without a GPU test the real kernel. The limit for its cost was 5%. It costs 1% to 2% on Qwen3 but takes 1.77x to 2.23x the time on TinyLlama [measured, session 4]. **The goal failed,** so the exact build is used for tests, golden hashes and `exact=True`.

### Generation checks stay on in both builds
A stale mapping is a silent leak of one user's context to another. The check caught 165 of 165 injected faults on the GPU [measured, session 2] and costs at most 0.5% of the kernel's time in batches, against a limit of 1% [measured, session 4]. For a single sequence it is about 3%.

### CUDA graphs with all inputs in one buffer
Launching 100 kernels costs 1.5 ms of host time, and replaying them 0.02 ms [measured, session 1]. A graph freezes arguments passed by value, so everything that changes lives in one buffer at fixed addresses. With graphs, a step at batch 32 and 512 tokens reaches 0.88 of the bandwidth floor on Qwen3-0.6B, against a goal of 0.70 [step measured, floor modelled, session 4].

### Swap or recompute, by measured cost
The engine times both at start-up. On the test workload with half of the memory it wants, swapping took 3.78 s and computing again 3.84 s [measured, session 4]. That is a small advantage on one workload.

### CuPy and NVRTC instead of a PyTorch C++ extension
Kernels compile at run time, so no compiler has to match PyTorch's build. PyTorch does not track the memory that CuPy kernels use in a graph [10], so those buffers have to outlive it.

## Rejected

| Idea | Why not |
|---|---|
| Reading a shared prefix once per batch | The goal was 1.5x. A batch that reads only the bytes such a kernel must still read is 1.26x faster [measured, [session 5](../benchmarks/GPU_SESSION_5_PROTOCOL.md#results)]. The L2 cache already saves most repeated reads |
| FlashAttention's kernel | It has no generation check and no equal bits on the CPU, and needs 256-token pages |
| Virtual memory tricks (vAttention [3]) | They let unmodified kernels run, which our kernel makes unnecessary, and share only at 2 MB granularity |
| CUDA Tile kernels | They support this GPU [11], but cannot share their source with the CPU build |
| Defragmentation, buddy allocation | Pages in random order already read at full copy speed, 225 GB/s [measured] |
| Mixed page sizes | They could save at most the 2.6% that is wasted now |
| Quantising or dropping KV | Both change the output, and need a study of quality |
| Systolic execution | Decode does about 1 operation per byte read, and the GPU can do about 70 [modelled]. Memory is the limit |
| Speculative decoding, several GPUs, LoRA, an HTTP server | Out of scope |

## Known limits

- **One GPU model.** Everything was measured on one RTX 4070 Laptop GPU. The fast build needs tensor cores that multiply bf16.
- **Single sequences are slow.** At one sequence of 2,048 tokens the kernel takes 1.6x (Qwen3) and 3.5x (TinyLlama) FlashAttention's time [measured, session 4]. It starts one block per KV head and does not split a sequence.
- **Results depend on the load without `exact=True`.** Under memory pressure, 9 of 24 requests got other tokens than in the exact run [measured, session 4].
- **A generation proves less than it seems.** It shows that a page was not handed out again since the entry was written, not that the entry is the right one. In 600 simulated runs with 10% of the uploads lost, 21 wrong entries went unnoticed [measured, CPU]. Our uploads are ordered with the kernels on one stream, and an upload that raises aborts the step.
- **The fast build's bits cannot be checked on a CPU.** An fp64 comparison on the GPU stands in. Its error bound assumes that the tensor cores round as well as fp32, which NVIDIA does not document.
- **Not compared:** vLLM and nano-vLLM as engines, and `transformers` with FlashAttention. None of them ran on the test machine for this comparison (native Windows).

## Prior art

PageForge claims no new idea. The paged KV cache is from PagedAttention, and these are the closest relatives of the rest:

| Here | Already known from |
|---|---|
| Paged continuous batching with prefix sharing and graphs | `transformers` [1], nano-vLLM [2] |
| Generations checked when attention reads the KV | Fireworks [12], whose tags also identify prefix and position. KVGuard [7] and BlockJack [8] study such attacks and defences |
| The same bits on several devices | Fixed reduction orders across GPU generations [13], an integer-only model for CPU and GPU [14], vLLM's batch-invariant mode and its formal verification [6] |
| Packing the query heads that share a KV head | CUTLASS and Triton kernels [5] |
| Reading a shared prefix once | PAT and Hydragen [4] |
| Why state bugs in serving engines matter | A fuzzing study of vLLM and SGLang [9] |

A few searches are not a survey. If something here is credited wrongly, please open an issue.

## Sources

Numbers match the references above. Items marked * were read only as a search summary.

1. [Continuous batching architecture](https://huggingface.co/docs/transformers/continuous_batching_architecture) and [paged attention](https://huggingface.co/docs/transformers/main/en/paged_attention), Hugging Face
2. [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm)
3. [vAttention](https://apanwariisc.github.io/publications/asplos-2025-vattention/vattention-asplos25.pdf), ASPLOS '25
4. [PAT](https://arxiv.org/html/2511.22333v3) and [Hydragen](https://arxiv.org/abs/2402.05099)
5. [CUTLASS decode attention](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_blackwell_attention_decode.html)* and [Triton attention anatomy](https://arxiv.org/pdf/2511.11581)*
6. [vLLM batch invariance](https://docs.vllm.ai/en/latest/features/batch_invariance.html) and [Vosti](https://arxiv.org/pdf/2609.38981)
7. [KVGuard](https://arxiv.org/html/2611.06138)
8. [BlockJack](https://arxiv.org/pdf/2611.25945)
9. [GRIEF fuzzing study](https://arxiv.org/html/2605.11202)
10. [torch.cuda.graph](https://docs.pytorch.org/docs/stable/generated/torch.cuda.graph.html)
11. [CUDA Tile IR stability](https://docs.nvidia.com/cuda/tile-ir/latest/sections/stability.html)*
12. [Guarding against context corruption](https://fireworks.ai/research/privacy-by-design-fireworks-approach-to-the-dangers-of-context-corruption), Fireworks
13. [Bit-identical linear layers across GPU architectures](https://arxiv.org/html/2609.25624v1)*
14. [BitExact LLM](https://mynotwo.github.io/blog/bitexact-inference)*
