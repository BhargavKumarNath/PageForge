"use client";

import { useState } from "react";
import { charts, type Chart, type Row } from "@/lib/data";
import Choice from "./Choice";

const at = (value: number, max: number) => `${(value / max) * 100}%`;
const vars = (v: Record<string, string>) => v as React.CSSProperties;

function Bars({ row, max }: { row: Row; max: number }) {
  return (
    <div className="bars">
      {row.values.map(v => (
        <div key={v.name} className="bar-line">
          <i className={`bar ${v.tone}`} style={{ width: at(v.value, max) }} />
          <span>{v.text}</span>
        </div>
      ))}
      {row.mark && <i className="floor" style={{ left: at(row.mark.value, max) }} />}
    </div>
  );
}

function Dots({ row, max }: { row: Row; max: number }) {
  const [before, now] = row.values;
  const [low, high] = [Math.min(before.value, now.value), Math.max(before.value, now.value)];
  return (
    <div className="dots">
      <i className="joint" style={{ left: at(low, max), width: at(high - low, max) }} />
      <i className="dot before" style={{ left: at(before.value, max) }} />
      <i className="dot ours" style={vars({ "--from": at(before.value, max), "--to": at(now.value, max) })} />
    </div>
  );
}

function Plot({ chart, view }: { chart: Chart; view: Chart["views"][number] }) {
  const mark = view.rows.find(r => r.mark)?.mark;
  const series = view.rows.flatMap(r => r.values).filter((v, i, all) => all.findIndex(o => o.name === v.name) === i);
  return (
    <div className="chart">
      <ul className="key">
        {series.map(s => <li key={s.name}><i className={chart.form === "dots" ? `dot ${s.tone}` : `swatch ${s.tone}`} />{s.name}</li>)}
        {mark && <li><i className="floor" />{mark.name}</li>}
        {chart.lines?.map(l => <li key={l.name}><i className={`rule ${l.goal ? "goal" : ""}`} />{l.name}</li>)}
      </ul>
      <div className="rows">
        <div className="scale" aria-hidden="true">
          {view.ticks.map(t => <i key={t} style={{ left: at(t, view.max) }}><span>{t.toLocaleString("en-US")}</span></i>)}
          {chart.lines?.map(l => <i key={l.name} className={`rule ${l.goal ? "goal" : ""}`} style={{ left: at(l.value, view.max) }} />)}
        </div>
        {view.rows.map(row => (
          <div key={row.name} className="row" tabIndex={0} aria-label={`${row.name}. ${row.values.map(v => `${v.name}: ${v.text}`).join(", ")}. ${row.detail}`}>
            <span className="row-name">{row.name}</span>
            {chart.form === "dots" ? <Dots row={row} max={view.max} /> : <Bars row={row} max={view.max} />}
            <div className="tip" aria-hidden="true">
              {[...row.values, ...(row.mark ? [row.mark] : [])].map(v => <p key={v.name}><b>{v.text}</b> {v.name}</p>)}
              <p>{row.detail}</p>
            </div>
          </div>
        ))}
      </div>
      <p className="axis">{chart.axis}</p>
    </div>
  );
}

function Numbers({ chart }: { chart: Chart }) {
  return (
    <div className="numbers">
      <table>
        <caption>{chart.axis}</caption>
        <tbody>
          {chart.views.flatMap(v => v.rows).map(row => (
            <tr key={row.name}>
              <th scope="row">{row.name}</th>
              {[...row.values, ...(row.mark ? [row.mark] : [])].map(v => <td key={v.name}><b>{v.text}</b><small>{v.name}</small></td>)}
              <td><small>{row.detail}</small></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function Results() {
  const [id, setId] = useState(charts[0].id);
  const [view, setView] = useState(0);
  const [table, setTable] = useState(false);
  const chart = charts.find(c => c.id === id)!;
  const shown = chart.views[view] ?? chart.views[0];

  return (
    <div className="results">
      <Choice label="Measurement" options={charts.map(c => c.id)} value={id} onChange={next => { setId(next); setView(0); }} format={next => charts.find(c => c.id === next)!.tab} />
      <div className="result" key={id}>
        <div className="finding" aria-live="polite">
          <h3>{chart.question}</h3>
          <p className="answer">{chart.answer}</p>
          {chart.note && <p>{chart.note}</p>}
          <p className="fine">{chart.source}</p>
        </div>
        <div className="figure">
          <div className="figure-tools">
            {chart.views.length > 1 && !table && (
              <Choice label="Which cases" options={chart.views.map(v => v.name)} value={shown.name} onChange={name => setView(chart.views.findIndex(v => v.name === name))} />
            )}
            <button type="button" className="text-button" aria-pressed={table} onClick={() => setTable(!table)}>
              {table ? "Show the chart" : "Show the numbers"}
            </button>
          </div>
          {table ? <Numbers chart={chart} /> : <Plot key={shown.name} chart={chart} view={shown} />}
        </div>
      </div>
    </div>
  );
}
