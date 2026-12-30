/**
 * The simulation behind the two pools at the top of the page. It is not a measurement: it uses the pool size and the
 * range of lengths of the measured run (512 pages of 16 tokens, 16 to 512 tokens per request).
 */

export const PAGES = 512;
export const PAGE_TOKENS = 16;
export const LIMIT = 512; // tokens a static cache reserves per request
export const COLUMNS = LIMIT / PAGE_TOKENS; // so one static reservation is one row

export interface Request {
  id: number;
  tokens: number;
  seconds: number;
}

/** The same endless list of requests for everybody who asks with the same seed. */
export function requests(seed: number): (i: number) => Request {
  let s = seed;
  const random = () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
  };
  const made: Request[] = [];
  return i => {
    while (made.length <= i) {
      const tokens = PAGE_TOKENS + Math.floor(random() * (LIMIT - PAGE_TOKENS + 1));
      made.push({ id: made.length, tokens, seconds: 6 + random() * 8 });
    }
    return made[i];
  };
}

export interface Cell {
  request: number | null;
  /** Tokens written to this page. */
  tokens: number;
  /** When it was handed out or given back, in seconds. */
  since: number;
}

const BETWEEN_STARTS = 0.11;

export class Pool {
  readonly cells: Cell[] = Array.from({ length: PAGES }, () => ({ request: null, tokens: 0, since: -9 }));
  readonly running = new Map<number, { request: Request; pages: number[]; until: number }>();
  private free = Array.from({ length: PAGES }, (_, i) => i);
  private next = 0;
  private lastStart = 0;

  constructor(private readonly paged: boolean, private readonly list: (i: number) => Request) {}

  /** Requests start in order of arrival. One that does not fit waits, and so does everyone behind it. */
  tick(now: number) {
    this.running.forEach(({ pages, until }, id) => {
      if (until > now) return;
      this.running.delete(id);
      this.free.push(...pages);
      for (const p of pages) this.cells[p] = { request: null, tokens: this.cells[p].tokens, since: now };
    });
    if (now - this.lastStart < BETWEEN_STARTS) return;
    const request = this.list(this.next);
    const need = this.paged ? Math.ceil(request.tokens / PAGE_TOKENS) : COLUMNS;
    if (need > this.free.length) return;
    const pages = this.free.splice(0, need);
    pages.forEach((p, i) => {
      const tokens = Math.min(PAGE_TOKENS, Math.max(0, request.tokens - i * PAGE_TOKENS));
      this.cells[p] = { request: request.id, tokens, since: now + i * 0.012 };
    });
    this.running.set(request.id, { request, pages, until: now + request.seconds });
    this.next += 1;
    this.lastStart = now;
  }

  /** Share of the reserved memory that holds nothing. */
  empty(): number {
    let reserved = 0;
    let written = 0;
    this.running.forEach(({ request, pages }) => {
      reserved += pages.length * PAGE_TOKENS;
      written += request.tokens;
    });
    return reserved ? 1 - written / reserved : 0;
  }
}
