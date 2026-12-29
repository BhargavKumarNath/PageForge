# PageForge 2.0: technical audit and implementation spec

**Thesis.** Turn PageForge from a paged *store* that attention cannot read into a small, transactional KV memory manager with zero-copy batched decode, whose kernels can be proven correct on a CPU and confirmed bit for bit on the 4070.

Evidence labels: **[measured]** = your recorded results or something I ran today; **[model]** = my arithmetic; **[source]** = linked at the end. GPU numbers come only from runs you made on the 4070. Floors assume the laptop 4070 in your results (8 GB, 225 GB/s measured copy). A desktop 4070 has different limits.

## 1. Current state

### What is worth keeping
- Rust allocator core: Python-free, all-or-nothing allocation, invariant checker, model-based random test. All 7 tests pass here [measured].
- One page id covering all layers, so tables stay small.
- Exact equality as the correctness bar, and protocols written before benchmark runs. Both are rare. Extend them.
- The gather kernel already matches raw copy speed (225 GB/s). It becomes the swap and prefill path, not the decode path.

### Architectural weaknesses, by impact
1. **No batching.** Each cache is batch 1, so N sequences stream the weights N times. For TinyLlama, 32 sequences at 1024 tokens have a floor of 12.5 ms per step batched and 297 ms round-robin: about 24x lost [model]. Nothing else in the repo matters as much.
2. **Attention never reads pages.** Every step copies the full history twice (gather, then `cat`). Benchmarks stop near 119 tokens, which hides this. At B=32, L=1024 on Qwen3-0.6B each copy costs about 33 ms against a 22 ms floor for the whole step [model].
   - **Corrected by session 1.** The copy arithmetic is GPU time, not step time. At batch 1 it predicts that the gap to `DynamicCache` grows by 3.1 ms from 1k to 4k tokens on Qwen3-0.6B. The measured gap is flat at about 8 ms. The likely reason is that the GPU idles for longer than it works at batch 1 (on TinyLlama 15 to 22 ms idle per profiled step, 10 to 12 ms busy), so extra copy time hides behind host launches. Qwen3 itself was not profiled. So copies are *not* what makes batch 1 slow today; launches are.
   - The batched figure still stands as arithmetic: 66 ms of copies cannot hide behind a host that needs about 33 ms. It is not measured, and the case for B does not rest on it alone: B also removes the launches and the scratch memory of weakness 3 (measured: 463 MB extra at one 4096-token sequence).
3. **Batching the current path would cancel the memory saving,** because the gather scratch is a second contiguous copy of the active KV. Reported "MB held" excludes that scratch.
4. **Kernel arguments such as `tok_offset` are passed by value,** so a captured CUDA graph would replay stale offsets. Confirmed in session 1.
5. **No scheduler, refcounts, sharing, preemption or fences.** Freed pages are reusable immediately, which is only safe while everything runs on one stream.

### Defects confirmed today (real allocator and cache code, CPU stand-ins for the kernels)
- **Silent KV aliasing.** `PagedKVCache(pool, seq_id=0)` followed by `PagedKVCache(pool)` gives both caches id 0 and the same page. Sequence A then reads B's keys.
- **Aborted forward corrupts state.** If a forward fails after layer 1 and is retried:
  - Default path: returns normally with a stale row in the later layers. No error.
  - Fused path: writes layer 0 and 1 data into the layer 2 and 3 columns, then raises.
  - On an 8 GB card, a mid-forward CUDA OOM is a realistic trigger.
- **Page leak.** Dropping a cache without `free()` leaks its pages permanently.
- **Quadratic free.** `free()` scans a `Vec` for duplicates: 0.46 ms at 4k pages, 6.2 ms at 16k, 98 ms at 64k. The code comment says O(1) per page.

### Credibility debt (found by reading)
- `record_tests.py` overwrites the recorded GPU results even when run without a GPU.
- `pageforge demo` prints "Leaks detected 0" and "Peak savings 8-32x" as string literals. `bench vram` demands a GPU, then only does arithmetic. `pool stress` labels sequence operations as pages/sec.
- `pageforge config set` has no effect: no command reads the config.
- `test_free_returns_pages_for_reuse` has an assertion that cannot fail (`<= held | set(range(8))` on an 8-page pool).
- The vLLM comparison uses a different prompt and wall clock, against CUDA event timing for PageForge. vLLM is not "the floor" either: the weight-streaming floor for GPT-2 is about 1.10 ms and vLLM measured 1.35 ms.
- The README leads with 8.5x capacity. Your own mixed-length sweep says 1.8x. Lead with 1.8x. It also still quotes 54 Python tests (now 91).
- **The fused path leaves a 0.70 ms gap on GPT-2 but 3.14 ms on TinyLlama.** Session 1 found that fused scatter had never run on TinyLlama: the kernel declined the tensors that rotary embeddings produce, and the cache silently used 44 per-layer launches. My first suspect, the page-table upload, was wrong. Fixed; the gap with the fused kernel running is still to be measured.
- Packaging: no lockfile, an unpublished `pageforge-rs` dependency, CUDA 13 torch mixed with CUDA 12 CuPy.

## 2. Research findings

**The baseline has moved.** Hugging Face transformers now ships paged continuous batching with prefix hashing, chunked prefill, CPU offload, CUDA graphs and in-place decode through a block table [1]. nano-vLLM does much of this in about 1,200 lines and reports 1,434 tok/s against vLLM's 1,362 on *this exact GPU* with Qwen3-0.6B [2]. A "mini vLLM" would add nothing.

**Raw throughput has little headroom.** I estimate roughly 1,700 tok/s as the ceiling for that nano-vLLM workload [model, assumes 5.5 GB of KV]. Large wins must come from reading fewer bytes, not from faster loops.

**Where fewer bytes are available.** With a 1024-token shared prefix, B=32 and 128-token suffixes, reading shared pages once per batch lowers the Qwen3-0.6B step floor from 24.1 to 7.9 ms [model].

### Ideas I expected to be novel, and are not
- One 2 MB virtual page spanning all layers, to fix VMM fragmentation: already in vAttention section 8.2 [3].
- Relying on L2 to deduplicate shared-prefix reads: measured by PAT, which beats it with explicit packing [4].
- Packing the query heads that share a KV head: standard in CUTLASS and Triton kernels [5].
- Schedule-invariant bits: vLLM has a mode, and Vosti verifies it formally [6].
- Budgeting admission by bytes read rather than tokens: close prior work exists [7].

### What looked new, and what a closer reading found (2026-12-29)
**Result: no novelty claims.** Both ideas stay as engineering.
- **N1. Always-on generation tags checked inside the attention kernel: not new.** Fireworks describes tags stored with the KV and validated on the GPU every time attention is about to read it, on in production for over half a year [14]. Theirs identify prefix, position and layer, so they also catch what ours miss (see F). KVGuard [8] can check inside the kernel too, at each access, for 4.8x to 10.6x the kernel time; it prefers one check before the kernel, for 1.12x to 1.21x [source]. We check once per page, inside the kernel. BlockJack [9] recommends comparing the table with a record on the host before use, and reports that vLLM has adopted that.
- **N2. CPU-golden attention kernels: every part is known.** Fixed reduction orders that give the same bits on Ampere, Ada and Hopper exist for matrix products [15], and an integer-only LLM aims at equal bits on CPU and GPU [16]. I did not find one fp32 paged attention kernel whose single source is checked by hash on both. A few searches are not a survey, so this is a description of what we do and not a claim.

## 3. Proposed architecture

```
requests -> Scheduler -> StepPlan (immutable) -> Backend -> commit / abort
            [Rust: pool, tables, prefix index]    |- Cuda : NVRTC kernels, graphs
                                                  |- Host : same kernel source, sanitizers
                                                  |- Sim  : provenance tags, fault injection
```

**Stays:** Rust/PyO3 split, CuPy with NVRTC, gather/scatter, `PagedKVCache` (fixed, kept as compatibility path and oracle), dashboard (frozen, reads new JSON).

**Changes:** pool layout moves from token-major rows to per-layer slabs `(layer, page, K/V, head, token, dim)`. Session 1 decided this: 0.56x to 0.63x the read time in the three batched cases, 1.06x for a single 4096-token sequence, which is accepted because the engine is batched. The same page id still works in every layer. Each head's tokens become contiguous and a layer touches only its own slab.

### A. Transactional steps and fenced reclamation (established)
- **Problem:** the abort corruption, aliasing and leak above, plus reuse races once execution is asynchronous.
- **Design:** `reserve -> submit -> commit | abort`. Lengths advance only at commit. Freed pages sit in quarantine until the GPU fence of their last reader passes. Ids come only from the core. One thread at a time uses the core.
- **Success:** all four defects become regression tests. Zero invariant violations in 10 million simulated steps with faults.
- **Cost:** medium, about 1,200 lines of Rust.
- **Status (Phase 1):** done. What building it changed:
  - **Fences do not cover a page the sequence keeps.** After an abort, late writes of the failed step still land in the tail page that the retry writes. The simulator corrupts KV if steps of one sequence can overtake each other. So the Phase 3 engine must run them in order: one compute stream, or a wait on the previous fence.
  - **`submit` means "all work is queued", not "queue it now".** `PagedKVCache` queues kernels as the model runs, so it calls `submit` and `commit` together at the end of the pass. The engine can submit first and commit later; the simulator covers both.
  - **The core's owner thread (`owner.rs`) was removed in Phase 3.** Every caller is Python, and the GIL already serialises those calls. Nothing used it.

### B. Direct paged decode kernel (established)
- **Problem:** two full-history copies per step.
- **Design:** one thread block per (sequence, KV head), serving all query heads in its group. Table, lengths and offsets live in fixed device buffers and receive small deltas. Prefill keeps PyTorch SDPA on a bounded scratch buffer: it is compute-bound and already well served.
- **Success:** within 10% of `flash_attn_with_kvcache` on the same pages. Zero gather and `cat` in decode.
- **Cost:** medium-high, about 700 lines. **If it misses, adopt FlashAttention's kernel** and keep ours as the reference oracle.
- **Status (Phase 2):** built, confirmed on the CPU only (`kernels/paged.cu`, `backend.py`). Decisions and corrections:
  - **"On the same pages" is not possible.** FlashAttention only accepts page sizes divisible by 256 (`flash_api.cpp`, version 2.8.3.post2) [source]. Ours are 16. So the gate compares our kernel on 16-token pages with FlashAttention's on 256-token pages holding the same tokens, which favours FlashAttention. The fallback has a price: 256-token pages waste far more memory (already 10% at 64 tokens, measured in Phase 4 of version 0.2).
  - **Softmax in chunks of 512 tokens** with a running maximum. Session 1's kernel kept every score in shared memory, which does not fit TinyLlama's 8 query heads per KV head past 1,500 tokens. Shared memory is now constant: 7 to 27 KB.
  - **The decode kernel also stores the new token,** so a layer is one launch, not two.

### C. CPU-golden numerics (N2)
- **Problem:** a custom kernel ends exact parity with `DynamicCache`, and the cloud has no GPU.
- **Design:** kernel bodies compile under both NVRTC and a host C++ compiler. Fp32 accumulation, explicit FMA, a shared polynomial `exp`, reduction in logical token order.
- **Success:** identical output hashes on CPU and 4070, and across page placement, batch mix, sharing and swap.
- **Cost:** medium. **Risk:** the fixed order may cost speed. Accept up to 5%, otherwise make it a verification mode.
- **Status (Phase 2):** 32 golden hashes (4 model shapes, 4 kinds of input, fp32 and 16-bit output) are in `kernels/golden.json`. g++ and clang++ agree on all of them. They hold across page placement, page size, batch mix, sharing and swap. NVRTC's PTX for sm_89 uses only correctly rounded operations with explicit rounding, which a test checks. **Confirmed on the RTX 4070 (session 2, run 1):** all 32 hashes are equal [measured]. **Unconfirmed on the GPU:** what the contract costs.

### D. Continuous batching with CUDA graphs (established)
- **Problem:** weakness 1, plus host launch cost.
- **Design:** decode-first scheduling, chunked prefill, admission with a free-page reserve, one graph per batch-size bucket. Models plug in through the transformers attention interface, so no model code is reimplemented.
- **Success:** bandwidth efficiency (floor / measured step time) of at least 0.70 at B=32, L=512. Today on GPT-2 at batch 1: vLLM 0.81, HF 0.32, fused 0.27, default 0.17, with the timing caveat above.
- **Cost:** high, about 1,500 lines.
- **Status (Phase 3):** built (`scheduler.rs`, `engine.py`), confirmed on the CPU only. Decisions and corrections:
  - **Work per decode step is exact and tested:** one launch per layer, one upload, no gather and no copy.
  - **One decode step alternates with at most one prompt chunk** (512 tokens). A prompt starts only when all its pages and a reserve for the running requests are free.
  - **Graphs read everything from one buffer at fixed addresses** (lengths, tables, tokens, sampling). The tests capture and replay them on the CPU through a stand-in for `torch.cuda.graph`: whatever a graph would freeze, they catch.
  - **Steps are not queued ahead yet.** The engine reads each token back before the next step. If gate D fails by about the length of that round trip, queueing ahead is the first remedy; the core and the simulator already support it.
  - **Tensors reach the kernels as plain addresses, not through DLPack.** DLPack synchronises streams, which CUDA forbids during a graph capture. That stopped the engine at its first graph in session 2, run 1. Fixed, and now covered on the CPU.
  - **Unconfirmed on the GPU:** that the engine works there at all, the efficiency, and that replayed graphs give the bits of eager execution.

### E. Refcounted sharing, copy-on-write, prefix-packed decode (established)
- **Problem:** duplicated prompt memory and repeated reads of the same bytes.
- **Design:** hash chain over full pages, with tokens compared on every hit so a collision cannot leak data. Copy-on-write on a shared tail. Packs are derived from equal physical page ids in the table, so forks and parallel samples benefit without a prefix tree.
- **Success:** at least 1.5x decode throughput over sharing without packing on the workload above. Below that, ship sharing and drop packing.
- **Cost:** sharing medium, packing high.
- **Status (Phase 3):** sharing and copy-on-write done. The simulator cuts prefix hashes to 4 bits so that they collide all the time, and no request ever got another's pages. **Packing is not started.** It is worth building only if attention is a large part of the step: reading each shared page once saves at most 86% of the kernel's time on this workload [model], so 1.5x needs the kernel to take at least 39% of the step. GPU session 2 measures that share (gate E).

### F. Generation-tagged pages (N1)
- **Problem:** stale mappings silently leak one request's context into another. A fuzzing study found seven state-corruption or isolation bugs across vLLM and SGLang [10].
- **Design:** table entries carry a 32-bit generation. The kernel compares it with the page's current one. A mismatch returns NaN and sets a fault word that is read back with the sampled token, so the request fails instead of answering wrongly.
- **Limits:** it does not catch wrong prefix matches (E's token check does) or corrupted KV values.
- **Success:** 100% of injected stale-mapping faults caught, at most 1% step-time cost. **Cost:** low once B exists.
- **Status (Phase 2):** 275 of 275 injected faults caught on the CPU (5 kinds, every table entry of three sequences), and other rows keep their bits. A stale tail entry is also never *written* through, which the design had not mentioned: without that check, the step that detects the fault would already have corrupted the page's new owner. Modelled extra reads: 12 bytes per 8 KB page and KV head, 0.15%. **Confirmed on the RTX 4070 (session 2, run 1):** 165 of 165 injected faults caught [measured]. **Unconfirmed on the GPU:** the step-time cost.
- **A limit found in Phase 3:** a tag proves that the page has not been handed out again since the entry was written. It does not prove that the entry is the right one. If the upload of a table change is lost, the old entry may name a page that is still live, with a matching tag. In 600 simulated runs with 10% of the uploads lost, 21 such errors went unnoticed [measured, CPU]. Tags that name the prefix and position, as in [14], would catch them, at the price of storing a tag per block. Not built: our uploads are ordered with the kernels on one stream, and an upload that raises aborts the step.

### G. Swap or recompute by measured cost (established)
- **Problem:** pool exhaustion currently just raises.
- **Design:** evict cached pages first, then preempt the newest request. Swapping 1,024 Qwen3-0.6B tokens takes about 10 ms each way at 12 GB/s [model], so I expect swap to beat recompute here. Calibrate at startup.
- **Success:** at 2x oversubscription every request completes with bits identical to an uncontended run. **Cost:** medium.
- **Status (Phase 4):** built, and the criterion holds on the CPU for GPT-2, Llama and Qwen3 shapes, for swap and for recompute. Every logit is compared, not only the tokens. What it took:
  - **It holds in `exact` mode only.** The model's own matrix products round differently when the batch or the chunks change. `exact=True` computes every request in the same pieces and at one batch size, and replays generated tokens one at a time after a preemption. That costs speed at small batches and prefix sharing below a chunk.
  - **Without it**, all tokens were equal in the same tests, but 1 to 34 of 258 rows of logits were not [measured, CPU, tiny models].
  - **A swap that fails, or that cannot get pages back in time, becomes a recompute.** The host copy is dropped, and no request is lost.
  - **Unconfirmed on the GPU:** the same bits there, and that swap beats recompute.

## 4. Roadmap

Times are rough estimates of my own working time, including test iterations. Your GPU sessions are extra.

Work does not stop at a GPU session unless the next step depends on its result. Waiting GPU work is combined into as few runs as possible, and anything the GPU has not confirmed is listed as unconfirmed.

- **Phase 0. Honest baseline (20-30 min).** Fix the defects and credibility debt. uv workspace with lockfile and separate `cpu` / `cu13` extras. Merge, trim and correct the CLI. *Accept:* each defect has a test that failed first.
  - **GPU session 1 (done, 2026-12-29):** [results](../benchmarks/GPU_SESSION_1_PROTOCOL.md#results). Slabs win. CuPy kernels replay inside `torch.cuda.graph`. The TinyLlama gap is open by the protocol's rule, but a defect behind it was found and fixed. The gap does not grow from 1k to 4k tokens.
- **Phase 1. Core and simulator (60-90 min, CPU only).** A, plus the Sim backend. *Accept:* A's criteria; mutation testing leaves no unexplained survivor in the allocator.
- **Phase 2. Kernels (60-90 min, CPU; needs session 1's layout result).** B, C and F on the Host backend. NVRTC compiles for sm_89 in CI, which needs no GPU [11]. *Accept:* sanitizer-clean, error bounds met, golden hashes stored.
  - **Done on the CPU.** GPU session 2 confirms it or not, and decides B.
- **Phase 3. Engine (60-90 min; needs 1 and 2).** D, plus sharing and copy-on-write from E. *Accept:* simulated traces pass, with the real scheduler and prefix index in place of the simulator's stand-ins.
  - **Done.** 10 million simulated steps with the real scheduler and prefix index, every fault kind and no violation: 2.4 million requests, 2.5 million hash collisions, 207 million KV slots checked, in 50 s.
  - **A later CI run found a deadlock** (every run uses a new seed): with overlapping steps and no free page, a newer decoding request and an older one still in its prompt waited for each other. Fixed, with a regression test, and 60 million steps on another seed are clean. GPU session 2 is not affected: the engine runs one step at a time, and 60 million such steps on the old code found nothing.
- **Phase 4. Pressure (30-45 min; needs 3).** G. *Accept:* the oversubscription criterion.
  - **Done on the CPU.**
  - **GPU session 2 (run 1 stopped by a bug, to be run again):** [protocol and results](../benchmarks/GPU_SESSION_2_PROTOCOL.md). Run 1 confirmed the golden hashes and the stale-entry check, and measured no gate. It combines what this plan first called sessions 2 and 3: golden hashes, gates B, C, D, F and G, the packing gate E, the open TinyLlama gap, and transformers as a baseline. About 23 minutes [model].
- **Phase 5. Prefix packing (45-60 min; needs 3).** Second half of E, only if gate E in session 2 is met: an upper bound of at least 1.5x (see E).
- **Phase 6. Write-up (20-30 min).** README, results, negative results, prior-art comparison. The comparison is done (section 2). The rest needs session 2.

Phases 0 to 3 already make a credible release. Stop there if later gates fail.

## 5. Testing strategy

- **Status is three-valued:** passed, failed, **not run**. GPU results are stored in an attestation holding the commit, device, driver and a hash of all GPU-relevant files. If that hash changes, CI reports "GPU unverified" and release is blocked. CPU runs can never overwrite it.
- **Deterministic simulation:** the real allocator, scheduler and prefix index run from one seed. Only the device is simulated. Each simulated KV slot stores its provenance (request, position, layer), so any wrong read is caught exactly.
- **Injected faults:** abort at any layer, OOM, cancellation, delayed fences, failed swap, and forced collisions by truncating hashes to 4 bits.
- **Properties:** proptest state machines for sequences of operations. Kani proofs of refcount and free-list invariants on very small pools. The proofs cover the page pool (three pages, any valid state, one operation). Block tables and steps are left to the state machine and the simulator: Kani already runs out of memory on a three-page pool unless the pool shape is enumerated.
- **Kernels on CPU:** address and undefined-behaviour sanitizers, plus thread-order shuffling to expose order dependence.
- **Numerics:** compare against an fp64 oracle with a stated error bound. Include large-magnitude logits, near-ties, fp16 extremes, length 1 and page boundaries.
- **Metamorphic, on GPU:** same request, different placement, neighbours, sharing or preemption must give the same attention bits. Full-model bits are *measured*, not promised, since library matmuls can vary with batch shape.
- **Debug mode:** freed pages are filled with NaN, so any stale read is loud.
- **Regression:** CPU tests gate on exact work counts (launches, bytes, uploads), never on shared-runner timings.

## 6. Benchmark strategy

- **Baselines:** transformers continuous batching, nano-vLLM, vLLM (default and batch-invariant), PageForge 0.2, and PAT if it builds. Same model, dtype, prompts, KV byte budget and clock.
  - **What runs on the 4070 machine** (native Windows, no WSL), checked on 2026-12-29:
    - **FlashAttention:** no official Windows wheel, and the prebuilt kernels in `kernels-community/flash-attn2` stop at torch 2.10 on Windows. Third-party wheels are unreviewed binaries, so they are not used. Instead, `benchmarks/flash/` holds its decode kernels, compiled on Linux from the official source, which CuPy loads. That compares kernels (gate B), not engines.
    - **transformers continuous batching:** runs with its SDPA path only. Its faster decode path needs FlashAttention. It is the engine baseline of session 2.
    - **nano-vLLM needs FlashAttention, and vLLM needs Linux:** open, no claim. PAT was not tried.
- **Models:** Qwen3-0.6B primary (public numbers on this GPU), TinyLlama, and GPT-2 for continuity.
- **Workloads:** the nano-vLLM random-length set, shared prefix, parallel sampling, Poisson arrivals, 2x oversubscription, and an adversarial mix of long prompts with short decodes.
- **Metrics:** output tok/s, TTFT and inter-token P50/P99, goodput under a latency target, **peak device memory including scratch**, bytes read per token, bandwidth efficiency.
- **Method:** protocol committed first, rotated order, confidence intervals over trials rather than steps, clocks, power and temperature logged, thermally throttled runs discarded by a preset rule.
- **Expectation:** parity with nano-vLLM within 10% on random traffic, clear wins only on shared-prefix traffic. Losses get published.

## 7. Risks and rejections

### Main risks
- CuPy launches capture and replay correctly in torch graphs (session 1). PyTorch does not track their memory [12], so every buffer they use must outlive the graph.
- Our decode kernel may lose to FlashAttention. The fallback is stated in B.
- Scope creep into a general engine. Limits: one GPU, greedy and basic sampling, two model families, no HTTP server.
- N1 turned out not to be new (section 2). It is still worth having as engineering.

### Rejected
- **Systolic execution:** decode does about 1 FLOP per byte read, while this GPU can do roughly 70. Rearranging compute does not reduce DRAM reads. Tiling matters for prefill, where SDPA already does it.
- **CUDA Tile kernels for now:** Ada is supported [13], but they cannot share source with the CPU build. Revisit for packing.
- **VMM-backed KV (vAttention style):** its gain is unmodified kernels, which B makes unnecessary. It also shares only at 2 MB granularity and cannot be tested without a GPU.
- **Buddy or extent allocation, defragmentation:** random page order already reads at full copy speed, so contiguity buys nothing.
- **Mixed page sizes:** internal waste is 2.6% at page size 16.
- **KV quantisation or token eviction:** they change outputs and need a quality study. Different project.
- **Speculative decoding, multi-GPU, disaggregation, LoRA, a PyTorch C++ extension.**

## Working assumptions

Defaults chosen so work can start. Edit this section to change them.

1. Validation machine: the 8 GB laptop RTX 4070 recorded in `benchmarks/results/`. A desktop card changes the floors and targets.
2. Primary model: Qwen3-0.6B, with TinyLlama and GPT-2 secondary.
3. Phase 0 may change the public API: callers can no longer choose `seq_id`, and fused scatter becomes the default. Both go in the changelog.

## Sources
1. [HF continuous batching architecture](https://huggingface.co/docs/transformers/continuous_batching_architecture), [HF paged attention](https://huggingface.co/docs/transformers/main/en/paged_attention)
2. [nano-vLLM](https://github.com/GeeeekExplorer/nano-vllm), a single published run
3. [vAttention, ASPLOS '25](https://apanwariisc.github.io/publications/asplos-2025-vattention/vattention-asplos25.pdf)
4. [PAT](https://arxiv.org/html/2511.22333v3), also [Hydragen](https://arxiv.org/abs/2402.05099)
5. [CUTLASS decode attention](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_blackwell_attention_decode.html), [Triton attention anatomy](https://arxiv.org/pdf/2511.11581) (search summaries only)
6. [vLLM batch invariance](https://docs.vllm.ai/en/latest/features/batch_invariance.html), [Vosti](https://arxiv.org/pdf/2609.38981)
7. [2508.01002](https://arxiv.org/pdf/2508.01002), [2612.12029](https://arxiv.org/pdf/2612.12029) (search summaries only)
8. [KVGuard](https://arxiv.org/html/2611.06138) (design and evaluation read)
9. [BlockJack](https://arxiv.org/pdf/2611.25945) (defences read)
10. [GRIEF fuzzing study](https://arxiv.org/html/2605.11202)
11. [NVRTC documentation](https://docs.nvidia.com/cuda/archive/13.0.3/nvrtc/index.html)
12. [torch.cuda.graph](https://docs.pytorch.org/docs/stable/generated/torch.cuda.graph.html)
13. [CUDA Tile IR stability](https://docs.nvidia.com/cuda/tile-ir/latest/sections/stability.html) (search summary only)
14. [Fireworks: guarding against context corruption](https://fireworks.ai/research/privacy-by-design-fireworks-approach-to-the-dangers-of-context-corruption)
15. [Bit-identical linear layers across GPU architectures](https://arxiv.org/html/2609.25624v1) (search summary only)
16. [BitExact LLM](https://mynotwo.github.io/blog/bitexact-inference) (search summary only)
