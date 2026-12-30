"use client";

import { useState } from "react";
import Choice from "./Choice";

const samples = {
  "Many requests": {
    about: "The engine runs many requests at once, shares prompt starts and handles full memory. Use it to serve or to process batches.",
    code: `import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pageforge.engine import Engine

name = "Qwen/Qwen3-0.6B"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda()

# 1,024 pages of 16 tokens: 1.9 GB
engine = Engine(model, pages=1024, slots=32, swap_bytes=2 * 10**9)
prompts = [tok(p).input_ids for p in ("The quick brown fox", "Paging works because")]
for done in engine.generate(prompts, 64, stop=[tok.eos_token_id]):
    print(tok.decode(done.tokens))`,
  },
  "One request": {
    about: "A cache that takes the place of the one in transformers. The rest of your code stays the same.",
    code: `import torch
from transformers import AutoTokenizer, GPT2LMHeadModel
from pageforge.cache import PagedKVCache

model = GPT2LMHeadModel.from_pretrained("gpt2").cuda().half().eval()
tok = AutoTokenizer.from_pretrained("gpt2")
ids = tok("The quick brown fox", return_tensors="pt").input_ids.cuda()

cache = PagedKVCache(n_pages=512, page_size=16, config=model.config)
with torch.no_grad():
    out = model(ids, past_key_values=cache, use_cache=True)

cache.free()  # the pages go back to the pool`,
  },
  "Without a GPU": {
    about: "The allocator, the simulator and most tests run on any computer.",
    code: `uv sync --extra cpu
uv run pageforge demo                   # watch the allocator work
uv run pageforge pool status --seqs 32  # memory by length
uv run pageforge pool stress            # speed, and a check for leaks
uv run pytest`,
  },
};
type Name = keyof typeof samples;

export default function Code() {
  const [name, setName] = useState<Name>("Many requests");
  const [copied, setCopied] = useState("");
  const { about, code } = samples[name];

  async function copy() {
    try {
      await navigator.clipboard.writeText(code);
      setCopied("Copied");
    } catch {
      setCopied("Copying is blocked here. Select the text instead.");
    }
    setTimeout(() => setCopied(""), 2500);
  }

  return (
    <div className="code">
      <Choice label="Example" options={Object.keys(samples) as Name[]} value={name} onChange={setName} />
      <p>{about}</p>
      <pre tabIndex={0}><code>{code.split(/(#.*)/).map((s, i) => (i % 2 ? <span key={i}>{s}</span> : s))}</code></pre>
      <button type="button" className="button" onClick={copy}>Copy</button>
      <span className="copied" role="status">{copied}</span>
    </div>
  );
}
