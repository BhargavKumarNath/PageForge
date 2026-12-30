"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { COLUMNS, LIMIT, PAGES, PAGE_TOKENS, Pool, requests } from "@/lib/pool";
import Icon from "./Icon";

const ROWS = PAGES / COLUMNS;
const LAYOUTS = ["Reserved up front", "Page by page"] as const;
const APPEAR = 0.38; // seconds

const start = (seed: number) => {
  const list = requests(seed);
  return { list, pools: [new Pool(false, list), new Pool(true, list)] };
};

/** Out quickly, slightly past the end, and back. */
const ease = (t: number) => 1 + 2.2 * (t - 1) ** 3 + 1.2 * (t - 1) ** 2;

export default function Race() {
  const canvases = useRef<(HTMLCanvasElement | null)[]>([]);
  const world = useRef({ seed: 11, now: 0, ...start(11) });
  const redraw = useRef(true);
  const [playing, setPlaying] = useState(true);
  const [picked, setPicked] = useState<number | null>(null);
  const [facts, setFacts] = useState([{ running: 0, empty: 0 }, { running: 0, empty: 0 }]);

  const report = useCallback(() => {
    setFacts(world.current.pools.map(p => ({ running: p.running.size, empty: p.empty() })));
  }, []);

  const advance = useCallback((seconds: number) => {
    const w = world.current;
    for (const end = w.now + seconds; w.now < end;) {
      w.now += 1 / 60;
      w.pools.forEach(p => p.tick(w.now));
    }
    redraw.current = true;
  }, []);

  // With reduced motion, begin with full pools that stand still.
  useEffect(() => {
    if (!matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    advance(5);
    report();
    setPlaying(false);
  }, [advance, report]);

  useEffect(() => {
    let frame = 0;
    let visible = true;
    let last = performance.now();
    let reported = 0;
    let colours = { ink: "", free: "" };
    const hatch: (CanvasPattern | null)[] = [];

    const readColours = () => {
      const style = getComputedStyle(canvases.current[0]!);
      colours = { ink: style.getPropertyValue("--on-field"), free: style.getPropertyValue("--field-free") };
      const scale = devicePixelRatio || 1;
      const tile = document.createElement("canvas");
      const n = (tile.width = tile.height = Math.round(4 * scale));
      const c = tile.getContext("2d")!;
      c.strokeStyle = colours.ink;
      c.lineWidth = scale * 0.9;
      c.beginPath();
      for (const x of [-n, 0, n]) {
        c.moveTo(x - 1, n + 1);
        c.lineTo(x + n + 1, -1);
      }
      c.stroke();
      canvases.current.forEach((canvas, i) => {
        hatch[i] = canvas!.getContext("2d")!.createPattern(tile, "repeat");
      });
      redraw.current = true;
    };

    const resize = () => {
      canvases.current.forEach(canvas => {
        const pitch = canvas!.clientWidth / COLUMNS;
        canvas!.width = Math.round(canvas!.clientWidth * devicePixelRatio);
        canvas!.height = Math.round(pitch * ROWS * devicePixelRatio);
      });
      readColours();
    };

    const draw = () => {
      const { now, pools } = world.current;
      pools.forEach((pool, which) => {
        const canvas = canvases.current[which]!;
        const c = canvas.getContext("2d")!;
        const pitch = canvas.width / COLUMNS;
        const size = pitch - Math.max(1, pitch * 0.14);
        c.clearRect(0, 0, canvas.width, canvas.height);
        pool.cells.forEach((cell, i) => {
          const x = (i % COLUMNS) * pitch;
          const y = Math.floor(i / COLUMNS) * pitch;
          c.globalAlpha = 1;
          c.fillStyle = colours.free;
          c.fillRect(x, y, size, size);
          const age = Math.min(1, Math.max(0, (now - cell.since) / APPEAR));
          const held = cell.request !== null;
          const scale = held ? ease(age) : 1 - age;
          if (scale <= 0 || (!held && age >= 1)) return;
          c.globalAlpha = picked !== null && cell.request !== picked ? 0.18 : 1;
          const side = size * scale;
          const left = x + (size - side) / 2;
          const top = y + (size - side) / 2;
          const written = (side * cell.tokens) / PAGE_TOKENS;
          if (written < side) {
            c.fillStyle = hatch[which] ?? colours.free;
            c.fillRect(left, top, side, side);
          }
          c.fillStyle = colours.ink;
          c.fillRect(left, top, written, side);
        });
      });
    };

    const loop = (time: number) => {
      frame = requestAnimationFrame(loop);
      const passed = Math.min(0.05, (time - last) / 1000);
      last = time;
      if (!visible) return;
      if (playing) advance(passed);
      if (time - reported > 200 && playing) {
        reported = time;
        report();
      }
      if (redraw.current) {
        redraw.current = false;
        draw();
      }
    };

    const sized = new ResizeObserver(resize);
    canvases.current.forEach(c => sized.observe(c!));
    const seen = new IntersectionObserver(([e]) => (visible = e.isIntersecting));
    seen.observe(canvases.current[0]!.closest(".race")!);
    const themed = new MutationObserver(readColours);
    themed.observe(document.documentElement, { attributeFilter: ["data-theme"] });
    resize();
    frame = requestAnimationFrame(loop);
    return () => {
      cancelAnimationFrame(frame);
      sized.disconnect();
      seen.disconnect();
      themed.disconnect();
    };
  }, [playing, picked, advance, report]);

  function pick(event: React.PointerEvent<HTMLCanvasElement>, which: number) {
    const box = event.currentTarget.getBoundingClientRect();
    const pitch = box.width / COLUMNS;
    const column = Math.min(COLUMNS - 1, Math.max(0, Math.floor((event.clientX - box.left) / pitch)));
    const row = Math.min(ROWS - 1, Math.max(0, Math.floor((event.clientY - box.top) / pitch)));
    setPicked(world.current.pools[which].cells[row * COLUMNS + column].request);
  }

  function restart() {
    const seed = world.current.seed + 1;
    world.current = { seed, now: 0, ...start(seed) };
    setPicked(null);
    if (!playing) advance(5);
    report();
    redraw.current = true;
  }

  const request = picked === null ? null : world.current.list(picked);
  const pages = request && Math.ceil(request.tokens / PAGE_TOKENS);

  return (
    <div className="race">
      <div className="boards">
        {LAYOUTS.map((name, which) => (
          <figure key={name}>
            <figcaption>
              <h2>{name}</h2>
              <p><strong>{facts[which].running}</strong> requests running</p>
              <p><strong>{Math.round(facts[which].empty * 100)}%</strong> of their memory is empty</p>
            </figcaption>
            <canvas
              ref={c => { canvases.current[which] = c; }}
              role="img"
              aria-label={`Simulated pool of ${PAGES} memory pages, ${name.toLowerCase()}`}
              onPointerMove={e => pick(e, which)}
              onPointerDown={e => pick(e, which)}
              onPointerLeave={() => setPicked(null)}
            />
          </figure>
        ))}
      </div>
      <div className="race-foot">
        <div className="buttons">
          <button type="button" className="button" onClick={() => setPlaying(!playing)}>
            <Icon name={playing ? "pause" : "play"} />{playing ? "Pause" : "Play"}
          </button>
          <button type="button" className="button quiet" onClick={restart}>
            <Icon name="again" />Start over with new requests
          </button>
        </div>
        <ul className="key">
          <li><i className="tile written" />Written</li>
          <li><i className="tile empty" />Reserved, but empty</li>
          <li><i className="tile" />Free</li>
        </ul>
        <p className="race-note">
          {request
            ? `This request has ${request.tokens} tokens. It needs ${pages} ${pages === 1 ? "page" : "pages"}. Reserved up front, it takes ${COLUMNS}.`
            : `Simulation. Both pools have ${PAGES} pages of ${PAGE_TOKENS} tokens and get the same requests, of ${PAGE_TOKENS} to ${LIMIT} tokens. Point at a request to follow it.`}
        </p>
      </div>
    </div>
  );
}
