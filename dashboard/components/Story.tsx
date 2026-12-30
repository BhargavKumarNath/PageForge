"use client";

import { useEffect, useLayoutEffect, useRef, useState } from "react";
import Icon from "./Icon";

type Owner = "A" | "B" | "C" | "other";
interface Page {
  owner?: Owner;
  tokens?: number;
  /** open: reserved by an unfinished step. cached: kept for later prompts. waiting: the GPU may still read it. */
  state?: "open" | "cached" | "waiting" | "shared";
  label?: string;
}
interface Entry { page: number; use: number; tone?: "open" | "refused" }
interface Table { request: Exclude<Owner, "other">; text: string; entries: Entry[] }
interface Scene {
  title: string;
  text: string;
  by: string;
  pages: Record<number, Page>;
  uses: Record<number, number>;
  tables: Table[];
  queue: number[];
}

const others: Record<number, Page> = Object.fromEntries([0, 1, 4, 5, 8].map(p => [p, { owner: "other", tokens: 16 }]));
const uses = { 0: 2, 1: 1, 2: 1, 3: 2, 4: 3, 5: 1, 6: 1, 7: 3, 8: 2, 9: 0, 10: 4, 11: 0 };
const started = { ...uses, 7: 4, 2: 2 };
const grown = { ...started, 10: 5 };
const shared = { ...grown, 3: 3 };
const A = (tokens: number, extra: Partial<Page> = {}): Page => ({ owner: "A", tokens, ...extra });

const scenes: Scene[] = [
  {
    title: "A request arrives",
    text: "Request A brings a prompt of 20 tokens. It owns no memory yet. The pages it could get are scattered, and that is fine.",
    by: "Engine, in Python",
    pages: others, uses, queue: [7, 2, 10, 3, 11, 6, 9],
    tables: [{ request: "A", text: "20 tokens to read", entries: [] }],
  },
  {
    title: "The scheduler reserves pages",
    text: "20 tokens need two pages, so the first two in the queue are set aside: page 7 and page 2. This is only a plan. If there were too few pages, nothing would be taken.",
    by: "Scheduler, in Rust",
    pages: { ...others, 7: A(0, { state: "open" }), 2: A(0, { state: "open" }) }, uses: started, queue: [10, 3, 11, 6, 9],
    tables: [{ request: "A", text: "20 tokens to read", entries: [{ page: 7, use: 4, tone: "open" }, { page: 2, use: 2, tone: "open" }] }],
  },
  {
    title: "The GPU fills them",
    text: "The model reads the prompt and stores a key and a value for every token. Page 7 is full, page 2 holds the last four tokens. The step still counts as open. What if it fails now?",
    by: "GPU",
    pages: { ...others, 7: A(16, { state: "open" }), 2: A(4, { state: "open" }) }, uses: started, queue: [10, 3, 11, 6, 9],
    tables: [{ request: "A", text: "20 tokens being read", entries: [{ page: 7, use: 4, tone: "open" }, { page: 2, use: 2, tone: "open" }] }],
  },
  {
    title: "The step is committed",
    text: "Only now do the pages belong to A. Its block table says where its tokens are: first page 7, then page 2. The table also notes how often each page has been handed out.",
    by: "Core, in Rust",
    pages: { ...others, 7: A(16), 2: A(4) }, uses: started, queue: [10, 3, 11, 6, 9],
    tables: [{ request: "A", text: "20 tokens", entries: [{ page: 7, use: 4 }, { page: 2, use: 2 }] }],
  },
  {
    title: "The answer grows, one page at a time",
    text: "Each new token goes into the last page. The 33rd token needs a third page. The GPU reads all three where they lie. Nothing is moved or copied together.",
    by: "Decode kernel, in CUDA",
    pages: { ...others, 7: A(16), 2: A(16), 10: A(1) }, uses: grown, queue: [3, 11, 6, 9],
    tables: [{ request: "A", text: "33 tokens", entries: [{ page: 7, use: 4 }, { page: 2, use: 2 }, { page: 10, use: 5 }] }],
  },
  {
    title: "B starts with the same words",
    text: "The first 16 tokens of B's prompt are the same as A's. The tokens are compared, not only a hash. B then points to page 7 as well and needs just one page of its own.",
    by: "Prefix index, in Rust",
    pages: { ...others, 7: A(16, { state: "shared", label: "A and B" }), 2: A(16), 10: A(3), 3: { owner: "B", tokens: 8 } }, uses: shared, queue: [11, 6, 9],
    tables: [
      { request: "A", text: "35 tokens", entries: [{ page: 7, use: 4 }, { page: 2, use: 2 }, { page: 10, use: 5 }] },
      { request: "B", text: "24 tokens", entries: [{ page: 7, use: 4 }, { page: 3, use: 3 }] },
    ],
  },
  {
    title: "A is finished",
    text: "Page 7 stays, because B uses it. Page 2 is full, so it is kept in case another prompt starts the same way. Page 10 is not full. It is let go, but it must wait: the GPU may still be reading it.",
    by: "Core, in Rust",
    pages: { ...others, 7: { owner: "B", tokens: 16 }, 2: A(16, { state: "cached", label: "kept" }), 10: A(4, { state: "waiting", label: "waits" }), 3: { owner: "B", tokens: 9 } },
    uses: shared, queue: [11, 6, 9],
    tables: [{ request: "B", text: "25 tokens", entries: [{ page: 7, use: 4 }, { page: 3, use: 3 }] }],
  },
  {
    title: "The GPU has caught up",
    text: "The GPU reports that all work which could touch page 10 is done. The page joins the end of the queue. If memory runs short, kept pages like page 2 are the first to go.",
    by: "Core, in Rust",
    pages: { ...others, 7: { owner: "B", tokens: 16 }, 2: A(16, { state: "cached", label: "kept" }), 3: { owner: "B", tokens: 10 } },
    uses: shared, queue: [11, 6, 9, 10],
    tables: [{ request: "B", text: "26 tokens", entries: [{ page: 7, use: 4 }, { page: 3, use: 3 }] }],
  },
  {
    title: "Page 10 gets a new owner",
    text: "Later, page 10 goes to request C, for its sixth use. Suppose an old entry of A were still around. It says fifth use, the page says sixth, so the kernel refuses it. A cannot read what C wrote.",
    by: "Decode kernel, in CUDA",
    pages: { ...others, 11: { owner: "other", tokens: 16 }, 6: { owner: "other", tokens: 16 }, 9: { owner: "other", tokens: 5 }, 7: { owner: "B", tokens: 16 }, 2: A(16, { state: "cached", label: "kept" }), 3: { owner: "B", tokens: 14 }, 10: { owner: "C", tokens: 9 } },
    uses: { ...shared, 11: 1, 6: 2, 9: 1, 10: 6 }, queue: [],
    tables: [
      { request: "C", text: "9 tokens", entries: [{ page: 10, use: 6 }] },
      { request: "A", text: "old entry", entries: [{ page: 10, use: 5, tone: "refused" }] },
    ],
  },
];

const FAIL_AT = 2;
const failure: Scene = {
  title: "The step fails, and nothing has changed",
  text: "The block table and the length of A are as they were before the step. The two pages wait until the GPU is done with them, then they are free again. A can simply try once more.",
  by: "Core, in Rust",
  pages: { ...others, 7: A(16, { state: "waiting", label: "waits" }), 2: A(4, { state: "waiting", label: "waits" }) },
  uses: started, queue: [10, 3, 11, 6, 9],
  tables: [{ request: "A", text: "20 tokens to read", entries: [] }],
};

const useBrowserLayout = typeof window === "undefined" ? useEffect : useLayoutEffect;

export default function Story() {
  const [at, setAt] = useState(0);
  const [failed, setFailed] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [wires, setWires] = useState<{ id: string; d: string; tone: string }[]>([]);
  const stage = useRef<HTMLDivElement>(null);
  const scene = failed ? failure : scenes[at];
  const last = at === scenes.length - 1;

  function go(to: number) {
    setAt(to);
    setFailed(false);
  }

  useEffect(() => {
    if (!playing) return;
    if (last) return setPlaying(false);
    const timer = setTimeout(() => go(at + 1), 5200);
    return () => clearTimeout(timer);
  }, [playing, at, last]);

  // Draw a line from every table entry to its page. To a lower row it goes through the gap between two columns.
  useBrowserLayout(() => {
    const box = stage.current!;
    const draw = () => {
      const zero = box.getBoundingClientRect();
      const [first, second] = Array.from(box.querySelectorAll("[data-page]"), p => p.getBoundingClientRect());
      const [top, gap] = [first.top - zero.top, second.left - first.right];
      setWires(Array.from(box.querySelectorAll<HTMLElement>("[data-entry]"), entry => {
        const from = entry.getBoundingClientRect();
        const to = box.querySelector(`[data-page="${entry.dataset.entry}"]`)!.getBoundingClientRect();
        const [x1, y1] = [from.left + from.width / 2 - zero.left, from.bottom - zero.top];
        const [x2, y2] = [to.left + to.width / 2 - zero.left, to.top - zero.top];
        const tone = entry.dataset.tone!;
        const lower = y2 > top + 1;
        const x = !lower ? x2 : tone === "A" || tone === "refused" ? to.left - zero.left - gap / 2 : to.right - zero.left + gap / 2;
        const bend = (top - y1) / 2;
        const down = `M${x1} ${y1}C${x1} ${y1 + bend} ${x} ${top - bend} ${x} ${top - 3}`;
        return { id: entry.dataset.wire!, d: lower ? `${down}V${y2 - 22}C${x} ${y2 - 8} ${x2} ${y2 - 20} ${x2} ${y2 - 3}` : down, tone };
      }));
    };
    draw();
    const sized = new ResizeObserver(draw);
    sized.observe(box);
    return () => sized.disconnect();
  }, [scene]);

  return (
    <div className="story">
      <div className="telling">
        <ol className="steps" aria-label="Steps">
          {scenes.map((s, i) => (
            <li key={s.title}>
              <button type="button" aria-current={i === at ? "step" : undefined} data-done={i < at || undefined} aria-label={`Step ${i + 1}: ${s.title}`} onClick={() => { setPlaying(false); go(i); }} />
            </li>
          ))}
        </ol>
        <div className="words" aria-live="polite">
          <h3>{scene.title}</h3>
          <p>{scene.text}</p>
          <p className="fine">Done by: {scene.by}</p>
        </div>
        <div className="buttons">
          <button type="button" className="button" onClick={() => { setPlaying(false); go(last ? 0 : at + 1); }}>
            {last ? "Back to the start" : failed ? "Try again, and continue" : "Next"}
          </button>
          <button type="button" className="button quiet" onClick={() => { if (last) go(0); setPlaying(!playing); }}>
            <Icon name={playing ? "pause" : "play"} />{playing ? "Pause" : "Play all"}
          </button>
          {at === FAIL_AT && !failed && (
            <button type="button" className="button bad" onClick={() => { setPlaying(false); setFailed(true); }}>Make this step fail</button>
          )}
        </div>
      </div>

      <div className="stage" ref={stage}>
        <div className="tables">
          {scene.tables.map(table => (
            <div key={`${table.request}${table.text === "old entry"}`} className={`table owner-${table.request}`}>
              <h4><b>{table.request}</b> {table.text}</h4>
              <div className="entries">
                {table.entries.length === 0 && <span className="none">Block table is empty</span>}
                {table.entries.map((e, i) => (
                  <span
                    key={`${i}-${e.page}`} className={`entry ${e.tone ?? ""}`}
                    data-entry={e.page} data-wire={`${table.request}-${i}-${e.page}-${e.use}`} data-tone={e.tone === "refused" ? "refused" : table.request}
                  >
                    page {e.page}<small>{e.tone === "refused" ? `use ${e.use}, refused` : `use ${e.use}`}</small>
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
        <div className="pages">
          {Array.from({ length: 12 }, (_, id) => {
            const page = scene.pages[id] ?? {};
            return (
              <div key={id} data-page={id} className={`page owner-${page.owner ?? "none"} ${page.state ?? ""}`}>
                <div className="tokens" aria-hidden="true">
                  {Array.from({ length: 16 }, (_, t) => <i key={t} className={t < (page.tokens ?? 0) ? "on" : ""} style={{ transitionDelay: `${t * 22}ms` }} />)}
                </div>
                <p><b>{id}</b> <small>{page.label ?? (scene.uses[id] ? `use ${scene.uses[id]}` : "new")}</small></p>
              </div>
            );
          })}
        </div>
        <p className="queue">{scene.queue.length ? <>Next free pages: {scene.queue.join(", ")}</> : "No free pages"}</p>
        <svg className="wires" aria-hidden="true">
          {wires.map(w => <path key={w.id} d={w.d} className={`owner-${w.tone}`} pathLength={1} />)}
        </svg>
      </div>
    </div>
  );
}
