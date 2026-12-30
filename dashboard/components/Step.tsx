"use client";

import { useEffect, useState } from "react";
import { REPO } from "@/lib/data";
import Icon from "./Icon";

const parts = [
  {
    name: "Engine", made: "Python", file: "pageforge/engine.py",
    what: "Takes requests, runs one step at a time and returns the finished answers. It works with Llama, Qwen3 and GPT-2 models from Hugging Face as they are.",
    now: "Asks the scheduler what to do next.",
  },
  {
    name: "Scheduler", made: "Rust", file: "pageforge-rs/src/scheduler.rs",
    what: "Decides which requests run and owns every page and block table. It knows nothing about Python or the GPU. That makes it possible to test it in a simulator, over millions of steps with failures injected.",
    now: "Picks one token for every running request, reserves the pages they need, and lists the table entries that changed.",
  },
  {
    name: "Backend", made: "Python, CuPy", file: "pageforge/backend.py",
    what: "The only part that talks to the GPU. The same interface also has a version for the CPU, so most tests need no GPU.",
    now: "Sends the changed entries in one upload, then replays the recorded graph of the step with a single call.",
  },
  {
    name: "Model", made: "PyTorch", file: "pageforge/engine.py",
    what: "The language model itself, unchanged. PageForge takes the place of its attention function.",
    now: "Computes a query, a key and a value for each new token, layer by layer, and hands them to the kernel.",
  },
  {
    name: "Decode kernel", made: "CUDA", file: "pageforge/kernels/paged.cu",
    what: "Attention that follows the block table. The same source also compiles for the CPU, which is how its results are checked bit for bit.",
    now: "In one launch per layer: stores the new key and value, checks each page's counter, and reads all pages where they lie.",
  },
  {
    name: "Pool", made: "GPU memory", file: "pageforge-rs/src/pool.rs",
    what: "One block of memory per layer, cut into pages of 16 tokens. Its size is fixed when the engine starts.",
    now: "Holds the new tokens. The chosen tokens go back to the engine, the scheduler commits the step, and the next one begins.",
  },
];

export default function Step() {
  const [at, setAt] = useState(0);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    if (!running) return;
    const timer = setTimeout(() => (at === parts.length - 1 ? setRunning(false) : setAt(at + 1)), 2600);
    return () => clearTimeout(timer);
  }, [running, at]);

  const part = parts[at];
  return (
    <div className="step">
      <div className="chain" role="group" aria-label="Parts of PageForge" style={{ "--at": at } as React.CSSProperties}>
        <span className="runner" aria-hidden="true" />
        {parts.map((p, i) => (
          <button key={p.name} type="button" aria-pressed={i === at} onClick={() => { setRunning(false); setAt(i); }}>
            <b>{p.name}</b>
            <small>{p.made}</small>
          </button>
        ))}
      </div>
      <div className="part" aria-live="polite">
        <div>
          <h3>In a decode step</h3>
          <p className="now">{part.now}</p>
        </div>
        <div>
          <h3>What it is</h3>
          <p>{part.what}</p>
          <p className="fine"><a href={`${REPO}/blob/main/${part.file}`}>Read {part.file}</a></p>
        </div>
      </div>
      <button type="button" className="button" onClick={() => { if (!running) setAt(0); setRunning(!running); }}>
        <Icon name={running ? "pause" : "play"} />{running ? "Stop" : "Run one decode step"}
      </button>
    </div>
  );
}
