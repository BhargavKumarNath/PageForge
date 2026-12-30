"use client";

import { useState } from "react";
import { testing } from "@/lib/data";

export default function Tests() {
  const [area, setArea] = useState<string | null>(null);
  const chosen = testing.areas.find(a => a.name === area);

  return (
    <div className="tests">
      <div className="test-field" aria-hidden="true">
        {testing.areas.map(a => {
          const notRun = a.name === testing.notRunArea ? testing.notRun : 0;
          return (
            <div key={a.name} className={area && area !== a.name ? "dim" : ""} onPointerEnter={() => setArea(a.name)} onPointerLeave={() => setArea(null)}>
              {Array.from({ length: a.count }, (_, i) => <i key={i} className={`tile ${i < a.count - notRun ? "written" : "empty"}`} />)}
            </div>
          );
        })}
      </div>
      <ul className="areas">
        {testing.areas.map(a => (
          <li key={a.name}>
            <button type="button" aria-pressed={area === a.name} onClick={() => setArea(area === a.name ? null : a.name)} onPointerEnter={() => setArea(a.name)} onPointerLeave={() => setArea(null)}>
              <b>{a.count}</b> {a.name}
            </button>
          </li>
        ))}
      </ul>
      <p className="area-about">{chosen ? chosen.about : "Choose an area to see what its tests check. A striped tile is a test that did not run."}</p>
    </div>
  );
}
