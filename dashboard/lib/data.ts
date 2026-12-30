/**
 * Everything the page says in numbers.
 *
 * Measured values come from ./measured/*.json, which only the scripts in benchmarks/ write (see README.md). Nothing
 * measured is typed in here. Values that are calculated instead say so where they are shown.
 */

import profile from "./measured/profile.json";
import results from "./measured/results.json";
import sessions from "./measured/sessions.json";
import tests from "./measured/tests.json";

export const REPO = "https://github.com/BhargavKumarNath/PageForge";
export const PAPER = "https://arxiv.org/abs/2309.06180";

const fixed = (x: number, digits = 1) => Number(x.toFixed(digits)).toLocaleString("en-US");
const whole = (x: number) => Math.round(x).toLocaleString("en-US");
const span = (xs: number[]) => `${Math.min(...xs).toFixed(2)} to ${Math.max(...xs).toFixed(2)}`;
const day = (iso: string) =>
  new Date(`${iso.slice(0, 10)}T00:00:00Z`).toLocaleDateString("en-GB", {
    day: "numeric", month: "long", year: "numeric", timeZone: "UTC",
  });

const { mixed_lengths: mixed, cache, traffic, packing, pressure, gates, launch } = sessions;
const { memory, capacity, latency, parity, env } = results;
const TINYLLAMA = "TinyLlama/TinyLlama-1.1B-Chat-v1.0";
const batches = sessions.kernel.filter(k => k.decides);
const single = sessions.kernel.filter(k => !k.decides);
const qwen32 = sessions.steps.find(s => s.batch === 32 && s.model.startsWith("Qwen"))!;
const overhead = (c: { gap_ms: number; dynamic_ms: number }) => `${Math.round((c.gap_ms / c.dynamic_ms) * 100)}%`;

export const about = {
  version: sessions.version,
  gpu: env.gpu.replace("NVIDIA GeForce ", ""),
  engineDay: day(sessions.measured_on),
  cacheDay: day(results.measured_at),
  testDay: day(tests.measured_at),
  driver: sessions.driver,
  ratio: fixed(mixed.ratio),
  requests: fixed(mixed.sequences),
  staticRequests: mixed.static,
  shortest: mixed.tokens[0],
  longest: mixed.tokens[1],
  budgetMB: Math.round(capacity.kv_budget_mb),
  toFlash: span(batches.map(k => k.to_flash)),
};

// ---------------------------------------------------------------------------
// Calculator: sizes of the models' key and value vectors, from their configs
// ---------------------------------------------------------------------------

export interface Model {
  name: string;
  layers: number;
  heads: number; // key and value heads
  dim: number;
  longest: number; // tokens the model can handle
}

export const models: Model[] = [
  { name: "GPT-2", layers: 12, heads: 12, dim: 64, longest: 1024 },
  { name: "TinyLlama 1.1B", layers: 22, heads: 4, dim: 64, longest: 2048 },
  { name: "Qwen3 0.6B", layers: 28, heads: 8, dim: 128, longest: 2048 },
];

/** A key and a value, 2 bytes per number. */
export const bytesPerToken = (m: Model) => 2 * m.layers * m.heads * m.dim * 2;

// ---------------------------------------------------------------------------
// Charts
// ---------------------------------------------------------------------------

/** "ours" is PageForge now, "before" is PageForge earlier, "other" is what it is compared with. */
export type Tone = "ours" | "before" | "other";

export interface Row {
  name: string;
  values: { name: string; tone: Tone; value: number; text: string }[];
  /** A mark on this row's scale that is not a bar. */
  mark?: { name: string; value: number; text: string };
  detail: string;
}

export interface Chart {
  id: string;
  tab: string;
  question: string;
  answer: string;
  axis: string;
  source: string;
  note?: string;
  form: "bars" | "dots";
  /** Alternatives the reader can choose from. Each has its own scale. */
  views: { name: string; max: number; ticks: number[]; rows: Row[] }[];
  lines?: { name: string; value: number; goal?: boolean }[];
}

const short = (name: string) => name.replace("Qwen/", "").replace(TINYLLAMA, "TinyLlama");

function kernelRow(k: (typeof sessions.kernel)[number]): Row {
  const [model, shape] = short(k.case).split(" ");
  const [batch, tokens] = shape.split("x").map(Number);
  return {
    name: `${model}, ${batch} × ${tokens.toLocaleString("en-US")} tokens`,
    values: [
      { name: "First kernel", tone: "before", value: k.before, text: `${k.before.toFixed(2)}×` },
      { name: "Kernel in 0.3", tone: "ours", value: k.to_flash, text: `${k.to_flash.toFixed(2)}×` },
    ],
    detail: `Per layer: PageForge ${k.ms.toFixed(3)} ms, FlashAttention ${k.flash_ms.toFixed(3)} ms`,
  };
}

const ms = (x: number, digits = 1) => `${x.toFixed(digits)} ms`;
const software = "GPT-2 in fp16";

export const charts: Chart[] = [
  {
    id: "capacity",
    tab: "Requests that fit",
    question: "How many more requests fit?",
    answer: `${about.ratio} times as many when lengths vary. Up to ${fixed(capacity.ratio)} times when every request is short.`,
    axis: `Requests in ${about.budgetMB} MB of KV memory`,
    source: `Measured. Mixed lengths: the real allocator, 20 random arrival orders. Best case: real GPT-2 requests, admitted until the pool was full. 16-token pages, against 512 reserved tokens per request.`,
    note: "The gain depends on the lengths. It shrinks as requests approach the length that a static cache reserves.",
    form: "bars",
    views: [{
      name: "",
      max: 140,
      ticks: [0, 35, 70, 105, 140],
      rows: [
        {
          name: `Mixed lengths, ${about.shortest} to ${about.longest} tokens`,
          values: [
            { name: "Reserved up front", tone: "other", value: mixed.static, text: `${mixed.static}` },
            { name: "PageForge", tone: "ours", value: mixed.sequences, text: about.requests },
          ],
          detail: "Average of 20 random arrival orders",
        },
        {
          name: "Best case, all stop at 59 tokens",
          values: [
            { name: "Reserved up front", tone: "other", value: capacity.static_sequences, text: `${capacity.static_sequences}` },
            { name: "PageForge", tone: "ours", value: capacity.paged_sequences, text: `${capacity.paged_sequences}` },
          ],
          detail: "Real requests, admitted until the pool was full",
        },
      ],
    }],
  },
  {
    id: "memory",
    tab: "Memory held",
    question: "How much memory do 32 requests hold?",
    answer: `${fixed(memory.static_vs_paged_ratio)} times less than a static cache, and slightly more than a cache that grows freely.`,
    axis: "MB held by 32 requests of 59 tokens",
    source: `Measured on ${about.cacheDay}. ${software}.`,
    note: "Hugging Face's DynamicCache grows with each request, but nothing limits the total. PageForge has a fixed pool, so a server knows what fits before it starts a request.",
    form: "bars",
    views: [{
      name: "",
      max: 640,
      ticks: [0, 160, 320, 480, 640],
      rows: [
        ["Static cache", "other", memory.static_prealloc_max512_mb, "Reserves 512 tokens for each request"],
        ["Hugging Face DynamicCache", "other", memory.dynamic_cache_mb, "Grows by one token per step, without a limit"],
        ["PageForge", "ours", memory.paged_pages_in_use_mb, "4 pages of 16 tokens for each request"],
      ].map(([name, tone, value, detail]) => ({
        name: name as string,
        values: [{ name: tone === "ours" ? "PageForge" : "Other caches", tone: tone as Tone, value: value as number, text: `${fixed(value as number)} MB` }],
        detail: detail as string,
      })),
    }],
  },
  {
    id: "kernel",
    tab: "Kernel speed",
    question: "Does scattering the memory slow attention down?",
    answer: `Not in batches: ${about.toFlash} times FlashAttention's time. A single request is slower, ${span(single.map(k => k.to_flash))} times.`,
    axis: "Time relative to FlashAttention's decode kernel. Lower is better.",
    source: `Measured on ${about.engineDay}, medians per layer. The first kernel was measured the day before.`,
    note: "FlashAttention needs pages of 256 tokens. PageForge uses 16, which wastes less. The new kernel runs on the GPU's tensor cores, which fixed the slow TinyLlama cases.",
    form: "dots",
    views: [
      { name: "Batches of 8 and 32", max: 3, ticks: [0, 1, 2, 3], rows: batches.map(kernelRow) },
      { name: "Single request", max: 16, ticks: [0, 4, 8, 12, 16], rows: single.map(kernelRow) },
    ],
    lines: [{ name: "FlashAttention", value: 1 }, { name: "Goal, 1.10", value: 1.1, goal: true }],
  },
  {
    id: "step",
    tab: "Step time",
    question: "How long does one token take?",
    answer: `${ms(qwen32.now.step_ms)} for 32 requests at once on Qwen3 0.6B. Reading the memory alone would take ${ms(qwen32.now.step_ms * qwen32.now.of_floor)}.`,
    axis: "Milliseconds per decode step, 512 tokens per request",
    source: `Step times measured on ${about.engineDay} and the day before. The reading time is modelled: weights and KV read once at ${Math.round(results.kernels.gather_gb_s)} GB/s.`,
    form: "bars",
    views: [{
      name: "",
      max: 20,
      ticks: [0, 5, 10, 15, 20],
      rows: sessions.steps.map(s => ({
        name: `${short(s.model)}, ${s.batch === 1 ? "1 request" : `${s.batch} requests`}`,
        values: [
          { name: "First kernel", tone: "before" as Tone, value: s.before.step_ms, text: ms(s.before.step_ms) },
          { name: "Kernel in 0.3", tone: "ours" as Tone, value: s.now.step_ms, text: ms(s.now.step_ms) },
        ],
        mark: { name: "Reading time (modelled)", value: s.now.step_ms * s.now.of_floor, text: ms(s.now.step_ms * s.now.of_floor) },
        detail: `${Math.round(s.now.of_floor * 100)}% of the step is the time to read the memory once`,
      })),
    }],
  },
  {
    id: "throughput",
    tab: "Throughput",
    question: "How does it compare with transformers?",
    answer: `${traffic.random.speedup.toFixed(1)} times the throughput on random lengths, ${traffic.shared.speedup.toFixed(1)} times when prompts share a long beginning.`,
    axis: "Output tokens per second, Qwen3 0.6B, up to 32 requests at a time",
    source: `Measured on ${day(traffic.measured_on)}, with the first kernel. Not measured again with the new one.`,
    note: "Two limits. The transformers engine ran without FlashAttention, which its fast path needs and which this machine cannot install. And the GPU was hot and slowed itself down during much of the run, for both engines.",
    form: "bars",
    views: [{
      name: "",
      max: 1400,
      ticks: [0, 350, 700, 1050, 1400],
      rows: ([["Random lengths", traffic.random], ["Shared start of 1,024 tokens", traffic.shared]] as const).map(([name, t]) => ({
        name,
        values: [
          { name: "transformers, continuous batching", tone: "other" as Tone, value: t.transformers, text: whole(t.transformers) },
          { name: "PageForge", tone: "ours" as Tone, value: t.pageforge, text: whole(t.pageforge) },
        ],
        detail: `${t.speedup.toFixed(2)} times the throughput`,
      })),
    }],
  },
  {
    id: "drop-in",
    tab: "Drop-in cache",
    question: "What does the drop-in cache cost?",
    answer: `PagedKVCache adds ${overhead(cache.gpt2)} to a decode step on GPT-2 and ${overhead(cache[TINYLLAMA])} on TinyLlama. The outputs are the same to the bit.`,
    axis: "Milliseconds per decode step, one request, median",
    source: `Measured on ${day(traffic.measured_on)}. Largest difference between the outputs: ${parity.max_abs_logit_diff}, over ${parity.prompts} prompts of ${parity.steps} steps.`,
    note: `This cache copies the pages together before each step, so the model needs no change. The time goes to the CPU, not the GPU. An older version that stored each layer separately cost ${Math.round(latency.p50_overhead_pct)}%, with ${profile.paged.cache_update_host_ms.toFixed(1)} ms of CPU work per step.`,
    form: "bars",
    views: [{
      name: "",
      max: 20,
      ticks: [0, 5, 10, 15, 20],
      rows: ([["GPT-2", cache.gpt2], ["TinyLlama 1.1B", cache[TINYLLAMA]]] as const).map(([name, c]) => ({
        name,
        values: [
          { name: "Hugging Face DynamicCache", tone: "other" as Tone, value: c.dynamic_ms, text: ms(c.dynamic_ms, 2) },
          { name: "PagedKVCache", tone: "ours" as Tone, value: c.paged_ms, text: ms(c.paged_ms, 2) },
        ],
        detail: `${ms(c.gap_ms, 2)} more per step, median of paired trials`,
      })),
    }],
  },
];

// ---------------------------------------------------------------------------
// Goals. The plan fixed them before the runs.
// ---------------------------------------------------------------------------

export interface Goal {
  goal: string;
  target: string;
  result: string;
  verdict: "met" | "failed" | "dropped";
  why: string;
}

const verdict = (gate: keyof typeof gates) => (gates[gate] === "met" ? "met" : "failed");

export const goals: Goal[] = [
  {
    goal: "Read scattered pages as fast as FlashAttention",
    target: "at most 1.10×",
    result: `${about.toFlash}×`,
    verdict: verdict("B"),
    why: "Time of the decode kernel for batches of 8 and 32 requests on Qwen3 0.6B and TinyLlama, relative to FlashAttention's kernel for paged memory. The first kernel failed this on TinyLlama. The one in 0.3 uses the GPU's tensor cores.",
  },
  {
    goal: "Come close to the limit of the memory bandwidth",
    target: "at least 0.70",
    result: qwen32.now.of_floor.toFixed(2),
    verdict: verdict("D"),
    why: "How much of a step with 32 requests is spent on the one thing that cannot be avoided: reading the weights and the KV memory once. The reading time is modelled from the measured bandwidth, the step is measured.",
  },
  {
    goal: "Check every page for stale entries",
    target: "at most 1% slower",
    result: `${((Math.max(...batches.map(k => k.check)) - 1) * 100).toFixed(1)}%`,
    verdict: verdict("F"),
    why: "Upper end of the 95% interval, in batches. The kernel compares each entry of the block table with the page's own counter.",
  },
  {
    goal: "Same results when memory is short",
    target: "0 rows differ",
    result: `${pressure.different} of ${whole(pressure.logit_rows)}`,
    verdict: verdict("G"),
    why: `${pressure.requests} requests on half of the memory they want, compared with a run without pressure. Each row holds the model's scores for one token. This holds in exact mode. Without it, ${pressure.other_tokens_if_not_exact} of the ${pressure.requests} requests got other tokens.`,
  },
  {
    goal: "Same bits on the CPU and the GPU at almost no cost",
    target: "at most 1.05×",
    result: `${span(batches.map(k => k.exact_to_fast))}×`,
    verdict: verdict("C"),
    why: "The bits are the same, but on TinyLlama the exact kernel takes about twice as long. So it is an option, Engine(exact=True), and not the default.",
  },
  {
    goal: "Read a shared prompt start once per batch",
    target: `at least ${packing.goal}× faster`,
    result: `${packing.at_most.toFixed(2)}×`,
    verdict: "dropped",
    why: `The calculation promised ${packing.by_formula.toFixed(2)}×. A batch that reads only the bytes such a kernel would still need was ${packing.at_most.toFixed(2)}× faster, and a real kernel cannot beat that. The GPU's cache already saves most of the repeated reads, so this was not built.`,
  },
];

// ---------------------------------------------------------------------------
// Question cards
// ---------------------------------------------------------------------------

export interface Card {
  picture: "share" | "full" | "stale" | "same" | "replay" | "once";
  question: string;
  answer: string;
  proof: string;
}

export const cards: Card[] = [
  {
    picture: "share",
    question: "Two prompts start the same. Is the start stored twice?",
    answer: "No. Both requests point to the same pages. A page that a request wants to write to is copied first, if someone else holds it too.",
    proof: `With a shared start of 1,024 tokens: ${whole(traffic.shared.pageforge)} tokens per second, against ${whole(traffic.shared.transformers)} for transformers. Its limits are under Throughput.`,
  },
  {
    picture: "full",
    question: "What happens when the memory is full?",
    answer: "Cached prompt starts go first. Then the newest request moves to the computer's main memory, or is computed again later, whichever costs less. The oldest request always continues.",
    proof: `${pressure.requests} requests on half of the memory they wanted: all of them finished.`,
  },
  {
    picture: "stale",
    question: "Can a request read memory that now belongs to another?",
    answer: "Every page counts how often it was handed out. The kernel compares that count with the one in the request's table. If they differ, the request fails instead of answering from someone else's memory.",
    proof: "One gap remains: a wrong entry that names a page still in use, with the right count, passes the check.",
  },
  {
    picture: "same",
    question: "Does the answer depend on who else is using the GPU?",
    answer: "In exact mode it does not. Every request is computed in the same pieces, whatever else is running, down to the last bit.",
    proof: `${pressure.different} of ${whole(pressure.logit_rows)} rows differ under pressure. In the default mode, ${pressure.other_tokens_if_not_exact} of ${pressure.requests} requests got other tokens.`,
  },
  {
    picture: "replay",
    question: "Does Python slow the GPU down?",
    answer: "Python launches a step once and the GPU records it as a graph. After that, a single call replays the whole step.",
    proof: `Launching ${launch.kernels} kernels costs ${launch.eager_host_ms.toFixed(1)} ms of CPU time one by one, and ${launch.replay_host_ms.toFixed(2)} ms as a graph. Measured.`,
  },
  {
    picture: "once",
    question: "Could a batch read its shared start just once?",
    answer: "It could, but it is not worth it. The GPU's own cache already avoids most of the repeated reads. This idea was measured and dropped.",
    proof: `At most ${packing.at_most.toFixed(2)}× faster. The goal was ${packing.goal}×.`,
  },
];

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const file = tests.python.by_file;
const areas = [
  { name: "Rust core and scheduler", count: tests.rust.passed + tests.rust.failed, about: "Page rules, prefix sharing and scheduling, checked against a simple reference model with random calls." },
  { name: "Decode kernel", count: file.test_paged + file.test_paged_gpu, about: "Both builds against 64-bit arithmetic, fixed hashes, stale entries and any order of threads." },
  { name: "Engine", count: file.test_engine + file.test_engine_gpu, about: "Sharing, failures at every point, twice more memory wanted than there is, and replayed graphs." },
  { name: "PagedKVCache", count: file.test_cache + file.test_cache_cpu + file.test_fused_scatter + file.test_kernels, about: "Outputs identical to Hugging Face's cache, retries, and no leaks." },
  { name: "Allocator and pool from Python", count: file.test_allocator + file.test_pool, about: "The bindings, and pages that wait for the GPU." },
];
const counted = areas.reduce((sum, a) => sum + a.count, 0);

export const testing = {
  total: tests.total,
  passed: tests.total_passed,
  failed: tests.rust.failed + tests.python.failed,
  notRun: tests.rust.not_run + tests.python.not_run,
  areas: [...areas, { name: "Benchmarks and command line", count: tests.total - counted, about: "Rehearsals of the GPU sessions, and guards that keep other runs from overwriting GPU results." }],
  /** The tests that did not run are in tests/test_paged.py: two need the address sanitizer, one needs clang++. */
  notRunArea: "Decode kernel",
};

export const singleSlower = span(single.map(k => k.to_flash));
export const exactSlower = Math.max(...batches.map(k => k.exact_to_fast)).toFixed(1);
