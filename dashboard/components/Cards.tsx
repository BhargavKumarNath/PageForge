"use client";

import { useState } from "react";
import { cards, type Card } from "@/lib/data";

const T = 14; // side of a tile in the pictures
const Tile = ({ x, y, className = "", ...rest }: { x: number; y: number; className?: string } & React.SVGProps<SVGRectElement>) => (
  <rect x={x * (T + 3)} y={y * (T + 3)} width={T} height={T} className={className} {...rest} />
);
const row = (n: number) => Array.from({ length: n }, (_, i) => i);

/** Small drawings in tiles. Each moves once when the card is pointed at. */
const pictures: Record<Card["picture"], React.ReactNode> = {
  share: (
    <>
      {row(9).map(i => <Tile key={i} x={i} y={1} className={i < 6 ? "" : "soft"} />)}
      <g className="slide-up">{row(6).map(i => <Tile key={i} x={i} y={4} className="outline" />)}</g>
      {row(3).map(i => <Tile key={i} x={i + 6} y={4} />)}
    </>
  ),
  full: (
    <>
      {row(24).map(i => <Tile key={i} x={i % 6} y={Math.floor(i / 6) + 1} className={i > 17 ? "outline faint" : ""} />)}
      <g className="slide-right">{row(6).map(i => <Tile key={i} x={i} y={4} />)}</g>
      {row(12).map(i => <Tile key={i} x={8 + (i % 3)} y={Math.floor(i / 3) + 1} className="outline" />)}
    </>
  ),
  stale: (
    <>
      {row(5).map(i => <Tile key={i} x={i * 2} y={1} className={i === 3 ? "bad" : ""} />)}
      {row(5).map(i => <Tile key={i} x={i * 2} y={4} className={i === 3 ? "outline" : ""} />)}
      {row(5).map(i => <path key={i} d={`M${i * 34 + 7} 34V${i === 3 ? 48 : 65}`} className={i === 3 ? "wire bad" : "wire"} />)}
      <path d="M103 45l12 12M115 45l-12 12" className="wire bad cross-mark" />
    </>
  ),
  same: (
    <>
      {[0, 1].map(half => (
        <g key={half} className={half ? "slide-over" : ""}>
          {row(16).map(i => <Tile key={i} x={(i % 4) + half * 6} y={Math.floor(i / 4) + 1} className={(i * 7) % 5 < 2 ? "soft" : ""} />)}
        </g>
      ))}
    </>
  ),
  replay: (
    <>
      {row(10).map(i => <Tile key={i} x={i} y={1 + (i % 2)} className="soft drop" style={{ transitionDelay: `${i * 45}ms` }} />)}
      <rect x={0} y={4 * (T + 3)} width={167} height={T} className="sweep" />
    </>
  ),
  once: (
    <>
      {row(4).map(r => row(8).map(i => <Tile key={`${r}${i}`} x={i} y={r + 1} className={i < 5 ? (r ? "outline fade" : "") : "soft"} />))}
    </>
  ),
};

export default function Cards() {
  const [open, setOpen] = useState<boolean[]>(cards.map(() => false));
  const all = open.every(Boolean);

  return (
    <>
      <div className="deck">
        {cards.map((card, i) => (
          <button
            key={card.picture} type="button" className="card" aria-expanded={open[i]}
            onClick={() => setOpen(open.map((o, j) => (j === i ? !o : o)))}
          >
            <span className="face front" aria-hidden={open[i]}>
              <svg viewBox="0 0 187 102" aria-hidden="true" className={card.picture}>{pictures[card.picture]}</svg>
              <span className="question">{card.question}</span>
              <span className="hint">Turn over</span>
            </span>
            <span className="face back" aria-hidden={!open[i]}>
              <span className="asked">{card.question}</span>
              <span className="answer">{card.answer}</span>
              <span className="proof">{card.proof}</span>
            </span>
          </button>
        ))}
      </div>
      <button type="button" className="button quiet" onClick={() => setOpen(cards.map(() => !all))}>
        {all ? "Turn all cards back" : "Turn all cards over"}
      </button>
    </>
  );
}
