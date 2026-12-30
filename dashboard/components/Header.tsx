"use client";

import { useEffect, useState } from "react";
import { REPO } from "@/lib/data";
import Icon from "./Icon";

const sections = [
  ["memory", "Memory"],
  ["page", "Life of a page"],
  ["step", "One step"],
  ["questions", "Questions"],
  ["results", "Results"],
  ["limits", "Limits"],
  ["use", "Use it"],
];

export default function Header() {
  const [current, setCurrent] = useState("");

  useEffect(() => {
    const seen = new IntersectionObserver(
      entries => entries.forEach(e => e.isIntersecting && setCurrent(e.target.id)),
      { rootMargin: "-30% 0px -65% 0px" },
    );
    document.querySelectorAll("main > section[id]").forEach(s => seen.observe(s));
    return () => seen.disconnect();
  }, []);

  useEffect(() => {
    const nav = document.querySelector<HTMLElement>(".header nav");
    const link = nav?.querySelector<HTMLElement>("[aria-current]");
    if (nav && link) nav.scrollTo({ left: link.offsetLeft - nav.offsetWidth / 2 + link.offsetWidth / 2, behavior: "smooth" });
  }, [current]);

  function switchTheme() {
    const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("theme", theme);
    } catch {
      // Private windows may refuse. The choice then lasts until the page closes.
    }
  }

  return (
    <header className="header">
      <div className="wrap">
        <a className="brand" href="#top">PageForge</a>
        <nav aria-label="Sections">
          {sections.map(([id, name]) => (
            <a key={id} href={`#${id}`} aria-current={current === id ? "true" : undefined}>{name}</a>
          ))}
        </nav>
        <a className="repo" href={REPO}>GitHub</a>
        <button type="button" className="round" onClick={switchTheme} aria-label="Switch between light and dark">
          <Icon name="theme" />
        </button>
      </div>
    </header>
  );
}
