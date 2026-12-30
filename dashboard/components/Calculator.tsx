"use client";

import { useEffect, useRef, useState } from "react";
import { bytesPerToken, models } from "@/lib/data";
import Choice from "./Choice";

const PAGE = 16;
const BUDGET = 2e9;
const HEIGHT = 300;
const EDGE = { left: 52, right: 12, top: 34, bottom: 44 };

const megabytes = (bytes: number) => {
  const mb = bytes / 1e6;
  return `${mb < 10 ? mb.toFixed(1) : Math.round(mb)} MB`;
};

/** A round step that gives three to five lines below `top`. */
function gridStep(top: number) {
  const size = 10 ** Math.floor(Math.log10(top / 3));
  return [1, 2, 5, 10].map(f => f * size).find(step => top / step <= 5)!;
}

export default function Calculator() {
  const [model, setModel] = useState(models[0]);
  const [limit, setLimit] = useState(512);
  const [tokens, setTokens] = useState(187);
  const [width, setWidth] = useState(640);
  const plot = useRef<SVGSVGElement>(null);

  useEffect(() => {
    const sized = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    sized.observe(plot.current!);
    return () => sized.disconnect();
  }, []);

  const perToken = bytesPerToken(model);
  const pages = Math.ceil(tokens / PAGE);
  const held = pages * PAGE * perToken;
  const reserved = limit * perToken;
  const limits = [512, 1024, 2048].filter(n => n <= model.longest);

  function chooseLimit(n: number) {
    setTokens(t => Math.max(1, Math.round((t / limit) * n)));
    setLimit(n);
  }

  function chooseModel(name: string) {
    const next = models.find(m => m.name === name)!;
    setModel(next);
    if (limit > next.longest) chooseLimit(next.longest);
  }

  const top = reserved * 1.12;
  const x = (t: number) => EDGE.left + (t / limit) * (width - EDGE.left - EDGE.right);
  const y = (bytes: number) => HEIGHT - EDGE.bottom - (bytes / top) * (HEIGHT - EDGE.top - EDGE.bottom);
  const stairs = Array.from({ length: limit / PAGE }, (_, i) => `V${y((i + 1) * PAGE * perToken)}H${x((i + 1) * PAGE)}`).join("");
  const step = gridStep(top / 1e6) * 1e6;
  const grid = Array.from({ length: Math.floor(top / step) + 1 }, (_, i) => i * step);

  function drag(event: React.PointerEvent<SVGSVGElement>) {
    if (event.type === "pointermove" && event.pointerType !== "mouse" && !event.buttons) return;
    const left = event.clientX - event.currentTarget.getBoundingClientRect().left - EDGE.left;
    setTokens(Math.min(limit, Math.max(1, Math.round((left / (width - EDGE.left - EDGE.right)) * limit))));
  }

  const fits = (bytes: number) => Math.floor(BUDGET / bytes).toLocaleString("en-US");

  return (
    <div className="calculator">
      <div className="controls">
        <div>
          <h3>Model</h3>
          <Choice label="Model" options={models.map(m => m.name)} value={model.name} onChange={chooseModel} />
          <p className="fine">
            {model.layers} layers × {model.heads} heads × {model.dim} numbers, for a key and a value, at 2 bytes each:{" "}
            {(perToken / 1000).toFixed(1)} KB per token
          </p>
        </div>
        <div>
          <h3>Longest request the server allows</h3>
          <Choice label="Longest request" options={limits} value={limit} onChange={chooseLimit} format={n => `${n.toLocaleString("en-US")} tokens`} />
        </div>
        <div>
          <h3><label htmlFor="tokens">Length of this request: {tokens.toLocaleString("en-US")} tokens</label></h3>
          <input id="tokens" type="range" min={1} max={limit} value={tokens} onChange={e => setTokens(+e.target.value)} style={{ "--at": `${((tokens - 1) / (limit - 1)) * 100}%` } as React.CSSProperties} />
        </div>
        <dl className="readout">
          <div><dt>Reserved up front</dt><dd>{megabytes(reserved)}</dd><dd className="fine">{fits(reserved)} such requests in 2 GB</dd></div>
          <div className="ours"><dt>PageForge</dt><dd>{megabytes(held)}</dd><dd className="fine">{fits(held)} such requests in 2 GB</dd></div>
        </dl>
      </div>

      <div className="plot">
        <ul className="key">
          <li><i className="line other" />Reserved up front</li>
          <li><i className="line ours" />PageForge, {PAGE} tokens at a time</li>
        </ul>
        <svg
          ref={plot} width="100%" height={HEIGHT} role="img" onPointerMove={drag} onPointerDown={drag}
          aria-label={`At ${tokens} tokens, a static cache holds ${megabytes(reserved)} and PageForge ${megabytes(held)}`}
        >
          {grid.map(b => (
            <g key={b}>
              <line className="grid" x1={EDGE.left} x2={width - EDGE.right} y1={y(b)} y2={y(b)} />
              <text x={EDGE.left - 10} y={y(b) + 4} textAnchor="end">{b / 1e6}</text>
            </g>
          ))}
          <text x={0} y={14}>MB</text>
          {[0, 0.25, 0.5, 0.75, 1].map(f => (
            <text key={f} x={x(f * limit)} y={HEIGHT - 22} textAnchor={f === 1 ? "end" : f ? "middle" : "start"}>{(f * limit).toLocaleString("en-US")}</text>
          ))}
          <text x={x(limit / 2)} y={HEIGHT - 3} textAnchor="middle">Tokens in the request</text>
          <path className="wash" d={`M${x(0)} ${y(0)}${stairs}V${y(0)}Z`} />
          <path className="static" d={`M${x(0)} ${y(reserved)}H${x(limit)}`} />
          <path className="paged" d={`M${x(0)} ${y(0)}${stairs}`} />
          <line className="cross" x1={x(tokens)} x2={x(tokens)} y1={y(0)} y2={EDGE.top - 12} />
          <circle className="static" cx={x(tokens)} cy={y(reserved)} r={5} />
          <circle className="paged" cx={x(tokens)} cy={y(held)} r={5} />
        </svg>
        <div className="strip" aria-hidden="true">
          {Array.from({ length: limit / PAGE }, (_, i) => {
            const share = Math.min(1, Math.max(0, tokens / PAGE - i));
            return <i key={i} className="tile empty" style={{ "--full": `${share * 100}%` } as React.CSSProperties} />;
          })}
        </div>
        <p className="fine">
          The {limit / PAGE} pages that a static cache reserves for this request. It uses {pages}.
          {" "}Calculated from the model&apos;s size, not measured.
        </p>
      </div>
    </div>
  );
}
