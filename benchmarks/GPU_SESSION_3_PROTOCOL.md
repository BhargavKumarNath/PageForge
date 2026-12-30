# GPU session 3 protocol: what limits the decode kernel on TinyLlama?

Written before the session is run. Deviations and results go at the bottom. Script: `benchmarks/gpu_session_3.py`.

```bash
uv run --locked --extra cu13 python benchmarks/gpu_session_3.py
```

[Session 2](GPU_SESSION_2_PROTOCOL.md#results) measured our kernel at 2.0x to 2.6x FlashAttention's time on TinyLlama's shape (4 KV heads, 8 query heads each, dim 64) and at the same time on Qwen3's. This session looks for the cause. It decides no gate of the plan. It decides what to change in the kernel.

**The kernel under test is the one of session 2, unchanged.** The code is not committed. `files_sha256` of `gpu_attestation.json` names it, and the result file holds the same value.

## Method

- Same bench as `attention` in session 2: one decode step per layer, 4 layers, bf16, pages in random order, one graph with 10 passes per round, CUDA events, 20 rounds after one that is not counted, and variants back to back in rotated order. All cases of one question run in the same rounds.
- Decisions as in session 2: a value per round, the median, and a 95% bootstrap interval. "Yes" needs the whole interval on the right side of the limit, "no" the whole interval on the other side, and "not shown" is anything else.
- Outputs of real variants must match fp64 to 1% per query head, otherwise the question is void. Ablations compute wrong outputs on purpose, and are for timing only.

## Questions

1. **Is it the arithmetic per thread block?** 32 x 2048, 4 KV heads, dim 64, and 1, 2, 4 or 8 query heads per KV head. The bytes read and the number of blocks are the same in all four. Only the arithmetic grows.
   - *Yes* if 8 query heads take at least 1.5x the time of 1.
   - Reported: the same for FlashAttention, and `paged` / `flash` at each size.
2. **Is it too few thread blocks at small batches?** 1 query head per KV head, so that arithmetic is out of the way. 65,536 tokens in all: 32 x 2048, 16 x 4096 and 8 x 8192. Bytes and arithmetic are the same in all three. Only the number of blocks falls: 128, 64, 32, on 36 processors.
   - *Yes* if 8 x 8192 takes at least 1.25x the time of 32 x 2048.
   - Reported: FlashAttention, which splits a sequence over several blocks when there are few.
3. **Which arithmetic?** TinyLlama's shape, 32 x 2048. `one_score` computes the scores of one query head and leaves the others at zero. `one_sum` weighs and adds the values for one query head only. `one_both` does both. `fast` drops the bit contract.
   - Reported as shares of `paged`. No decision.

## Rules

- Before the run: mains power, no other program on the GPU, and at most 50 °C. The script checks all three.
- Clocks, temperature, power and throttle reasons are recorded, and a section with more than 5% thermally throttled samples is repeated once, as in session 2.
- The first run that completes counts.

## Runs

| Run | Code (`files_sha256`) | File in `benchmarks/results/gpu_session_3/` |
|---|---|---|
| 1 | `cdbae1659bab1a9c15b031847a2585c5ffd0dec06b1c477a88e7e96205503ce3` | `20261230T055016Z-cdbae1659.json` |

No deviations. The run took 11 seconds, on mains power, without thermal throttling.

**Changed after the run:** the exact kernel now computes the weights in a phase of its own, with the same bits. So `one_sum` leaves out two pieces of text instead of one. And `fast` is a different kernel now, for the tensor cores. In this session it was the same kernel as `paged`, with freedom for the compiler. Running the script again measures the new code.

## Results

Measured on the RTX 4070 Laptop. Brackets hold the 95% interval. All three questions are valid: the largest error against fp64 is 0.34%.

**1. Is it the arithmetic per thread block? Yes.** 8 query heads take 1.99x [1.985, 1.990] the time of 1, with the same bytes and blocks. FlashAttention takes 1.01x.

| Query heads per KV head | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| `paged`, ms per layer | 0.274 | 0.278 | 0.302 | 0.545 |
| `flash`, ms per layer | 0.279 | 0.280 | 0.280 | 0.282 |
| `paged` / `flash` | 0.98 | 1.00 | 1.08 | 1.94 |

**2. Is it too few thread blocks at small batches? No.** 8 x 8192 takes 1.02x [1.020, 1.022] the time of 32 x 2048. This covers 32 blocks and more on 36 processors. A single sequence starts 4 blocks on TinyLlama, which this question does not cover.

**3. Which arithmetic? Mostly the scores.** Shares of the time of `paged` at 8 query heads:

| `fast` | Sums for one query head (`one_sum`) | Scores for one query head (`one_score`) | Both (`one_both`) | `flash` |
|---|---|---|---|---|
| 0.95 | 0.80 | 0.56 | 0.51 | 0.51 |

Without the arithmetic of 7 of the 8 query heads, our kernel is as fast as FlashAttention. Dropping the bit contract alone gains 5%, so freedom for the compiler is not enough. The arithmetic itself has to get cheaper, and the hardware for that is the tensor cores. They cannot keep the bit contract, because NVIDIA does not document how they round.
