# Architecture

How PageForge works, from a request to the bytes on the GPU. Why it is built this way is in [DESIGN_DECISIONS.md](DESIGN_DECISIONS.md).

```
requests -> Scheduler (Rust) -> one step of work -> Backend -> commit, or abort and nothing changed
            pages, tables,       decode batch,      Cuda: NVRTC kernels, CUDA graphs
            prefix index         prompt chunk,      Host: the same kernel source, compiled for the CPU
                                 swap
```

## The parts

| Part | File | What it does |
|---|---|---|
| Page pool | `pageforge-rs/src/pool.rs` | Refcounts, a FIFO free list, quarantine behind fences |
| Core | `pageforge-rs/src/core.rs` | Sequences, block tables, transactional steps |
| Prefix index | `pageforge-rs/src/prefix.rs` | Finds pages that already hold the start of a prompt |
| Scheduler | `pageforge-rs/src/scheduler.rs` | Decides what runs next, and what gives way when memory is full |
| Bindings | `pageforge-rs/src/python.rs` | The Python module `_pageforge` |
| Engine | `pageforge/engine.py` | Runs the scheduler's work on a `transformers` model |
| Backend | `pageforge/backend.py` | KV memory, block tables on the device, kernel launches |
| Kernels | `pageforge/kernels/paged.cu`, `portable.h` | Attention over pages, one source for GPU and CPU |
| Verification | `pageforge/verify.py`, `kernels/golden.json` | Fixed cases, an fp64 reference, golden hashes |
| Simulator | `pageforge-rs/sim/` | The real core, scheduler and prefix index on a simulated device with faults |
| Drop-in cache | `pageforge/cache.py`, `pool.py`, `kernels/kv_cache.py` | `PagedKVCache`, one sequence at a time. It has its own pool layout and copy kernel |

The Rust crate has no dependencies and knows nothing about Python or CUDA. That is why the simulator can drive the same code that serves requests.

## Memory

A **page** holds 16 tokens by default. One page id covers those tokens in every layer, so a request needs one table, not one per layer.

The engine's pool is one tensor of 16-bit floats:

```
pool[layer][page][K or V][head][token][dim]
```

Token `t` of a request is token `t % 16` of the page in table entry `t // 16`. A layer touches only its own slab, and the tokens of a head are contiguous within a page.

A page takes `4 x layers x KV heads x head_dim x page size` bytes. For Qwen3-0.6B (28 layers, 8 KV heads, dim 128) that is 1.8 MB, so 1,024 pages take 1.9 GB.

### Life of a page

1. **Free.** Refcount 0, and the GPU is done with it.
2. **Held.** One or more requests, or the prefix index, use it. Its **generation** goes up by one each time it is handed out.
3. **Quarantined.** Nobody holds it, but queued work may still read or write it. It becomes free when the fence of that work has passed.

## Steps are transactions

```
reserve -> submit -> commit | abort
```

- `reserve` takes the pages for every request in the step, or for none.
- `submit` says that all work is queued, and returns a fence.
- `commit` advances lengths and tables. `abort` leaves them as they were before `reserve`.

So a step that dies half-way, for example because the GPU is out of memory, changes nothing. `Engine.step()` raises, and the next call tries again. Steps of one request must run in order: fences protect pages that change hands, not a page that a request keeps.

## Scheduling

- **Decode first.** Every request past its prompt gets one token. Between two such steps runs at most one chunk (512 tokens) of one prompt.
- **First come, first served.** Prompts start one at a time, so each can share what the one before it has computed.
- **A request starts only with room to spare:** pages for its whole prompt, plus a reserve for each running request.
- **When pages run out,** cached prefixes go first, least recently used. Then the newest request gives way. It is swapped to host memory or computed again later, whichever is cheaper by the costs that the engine measures at start-up. Swapping needs `swap_bytes`. The oldest request always keeps its place, so there is always progress.

### Prefix sharing

Full pages are indexed by a chain of hashes. A hash only finds a candidate. It counts as a hit if its tokens and its parent are equal too, so a collision cannot hand out another prompt's data. A request that has to write into a shared page gets its own copy first.

## A decode step

1. The scheduler returns the rows, their input tokens and the changed table entries.
2. The engine writes what the device does not know yet into `state`, with one upload. `state` holds lengths, tables, generations, input tokens and sampling parameters at fixed addresses.
3. The model runs. In each layer one kernel launch stores the new token and attends over all pages of each request, in place. There is no gather and no concatenation.
4. The next token is chosen on the GPU and read back, together with one fault word per row.
5. The step commits.

There is one CUDA graph per batch size (1, 2, 4 and so on up to `slots`). A replayed graph launches the whole step at once, and because `state` never moves it always sees current values.

Prompts take another path. They go through PyTorch's `scaled_dot_product_attention` in chunks, with dense scratch memory for one layer.

## Two builds of one kernel

| | Fast build (default) | Exact build (`exact=True`) |
|---|---|---|
| Arithmetic | The GPU's tensor cores | Correctly rounded fp32 operations in a fixed order |
| Same bits on CPU and GPU | no | yes, checked with 32 golden hashes |
| Checked against | An fp64 reference with an error bound | The same, and the hashes |
| Needs | `head_dim` a multiple of 64, otherwise the exact build runs | nothing |

In both, a row's result depends on its tokens and not on where its pages are, what else is in the batch, or what is shared.

`Engine(exact=True)` goes further. It also computes every request in the same pieces and at one batch size, because the model's own matrix products round differently otherwise. Then a request gets the same bits however busy the engine is.

## Stale entries

Each table entry carries the generation its page had when the entry was written. The kernel compares it with the page's current one. If they differ, the row returns NaN and sets its fault word, and that request ends with `failed=True`. It never answers from another request's memory, and never writes to it.

This does not catch an entry that names the wrong page while that page is still in use with a matching generation. See [known limits](DESIGN_DECISIONS.md#known-limits).

## The drop-in cache, `PagedKVCache`

```
Forward pass:      reserve(seq 0, 9 tokens)   → step 0 may write [page 3]
Work queued:       submit(step 0)             → fence 1
Pass succeeded:    commit(step 0)             → seq 0 has 9 tokens   (abort: nothing changed)
8 tokens later:    reserve(seq 0, 1 token)    → [page 3, page 7]
Sequence ends:     free_seq(0)                → pages 3, 7 in quarantine
GPU passes fence:  retire(fence)              → pages 3, 7 free again (reuse, FIFO)
```

```
transformers model
    │  past_key_values=PagedKVCache(pool)        pageforge/cache.py
    ▼
PagedKVCache (DynamicCache subclass, one per sequence)
    ├── layer 0 update: open a step, reserve pages, gather all layers' history (2 kernel calls)
    ├── each layer:     return cat(past, new)
    └── last layer:     scatter every layer's new tokens (1 kernel call), commit the step
    │
PagedPool                                         pageforge/pool.py
    ├── _pageforge.PageForge  (Rust, PyO3)        pageforge-rs/src/
    │     pool.rs:  refcounts, FIFO free list, quarantine behind fences
    │     core.rs:  sequences, block tables, reserve → submit → commit | abort
    └── pool_k, pool_v: (n_pages, page_size, n_layers × n_heads, head_dim)  fp16 / bf16
            │
            ▼
    paged_copy kernel (CuPy RawKernel, NVRTC)     pageforge/kernels/kv_cache.py
```

Decisions and why:

- **All layers in one pool row.** A token's K for every layer and head sits in one contiguous row, so a decode step gathers the whole history with 2 kernel calls instead of 2 × n_layers.
- **One kernel for every copy.** Gather, scatter, scatter-at-offset and per-layer scatter are all "copy rows between a dense tensor and paged rows, optionally into a column slice". One kernel handles both directions, using 16-byte vector loads when widths and offsets are multiples of 8 fp16 values and 2-byte loads otherwise. It copies raw 16-bit words, so fp16 and bf16 work alike.
- **CuPy RawKernel instead of a PyTorch C++ extension.** NVRTC compiles at runtime, so there is no host-compiler toolchain to match. Tensors cross over with DLPack (zero-copy), and kernels launch on torch's current stream, so no extra synchronisation is needed.
- **Every forward pass is a transaction.** Lengths and block tables change only at commit, so a pass that dies half-way leaves no trace. Running out of pages raises `MemoryError` and reserves nothing, so a scheduler can try to admit a request and back off cleanly.
- **Freed pages wait for the GPU.** A page that a queued kernel may still read is not reused until the fence of that work has passed. The fence is a CUDA event per forward pass. A full pool waits for the oldest event before it gives up.
- **The core is Rust with no dependencies, no Python and no CUDA.** That is what lets it run ten million steps in a simulator in seconds, and be model-checked. The PyO3 wrapper is a feature flag.
- **Exact parity as the correctness bar.** `update()` returns the same `cat(past, new)` tensors `DynamicCache` does, so attention sees identical inputs and the logits match to the bit. Tests assert `== 0.0`, not a tolerance.

Limits of `PagedKVCache`: one sequence per cache object (batch size 1), no `crop`, beam search or sliding-window layers, and attention runs on a gathered contiguous copy. The engine has none of these.

## How it is checked

| Layer | Method |
|---|---|
| Page rules | Kani proofs on a three-page pool, random call sequences against a reference model, mutation testing |
| Core, scheduler, prefix index | A simulator that records who wrote each slot, with aborts, late fences, failed swaps and forced hash collisions |
| Kernels | The CPU build: golden hashes, fp64 reference, random thread order, sanitizers |
| Engine | Tiny GPT-2, Llama and Qwen3 models on the CPU, with a failure injected at every point |
| GPU | The same kernels and engine on an RTX 4070, recorded with a hash of the code that ran |

The [README](../README.md#tests) lists the suites.
