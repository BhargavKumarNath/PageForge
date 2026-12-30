# PageForge dashboard

One static Next.js page. Live at [page-forge-five.vercel.app](https://page-forge-five.vercel.app/).

```bash
npm ci
npm run dev      # http://localhost:3000
npm run build    # what CI runs
```

Needs Node.js 20.

## Where the numbers come from

`lib/data.ts` reads the files in `lib/measured/`. Only the benchmark scripts write them. Never edit them by hand.

| File | Written by |
|---|---|
| `sessions.json` | `benchmarks/export_dashboard.py`, from the raw results of the GPU sessions and `phase4.json` |
| `tests.json` | `benchmarks/record_tests.py` |
| `results.json` | `benchmarks/run_benchmarks.py` |
| `profile.json` | `benchmarks/profile_decode.py` |

Run `export_dashboard.py` after a GPU session. `tests/test_export_dashboard.py` fails if `sessions.json` is older than the results.

`lib/data.ts` turns them into charts, goals and cards. Two parts of the page are not measurements and say so: the pools at the top are a simulation (`lib/pool.ts`), and the calculator uses the sizes of the models.

## Design

One tile is one page of memory. Solid is written, striped is reserved but empty, pale is free. PageForge is always `--mark`, and grey is what it is compared with. All colours are at the top of `app/globals.css`, once for light and once for dark. The typeface is Geist, and Geist Mono for code. Both come from the `geist` package, so a build downloads no fonts.

Things move when the reader does something. Only the pools at the top move on their own; they have a pause button and stand still if the system asks for reduced motion.
