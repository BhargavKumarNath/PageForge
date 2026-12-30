import { Analytics } from "@vercel/analytics/next";
import { GeistMono } from "geist/font/mono";
import { GeistSans } from "geist/font/sans";
import type { Metadata } from "next";
import { about } from "@/lib/data";
import "./globals.css";

const title = "PageForge: paged memory for language models";
const description = `PageForge hands out a language model's KV cache in small pages. The same GPU memory holds ${about.ratio} times the requests of a cache that reserves room up front. Built in Rust, CUDA and PyTorch, and measured on one laptop.`;

export const metadata: Metadata = {
  title,
  description,
  keywords: ["LLM inference", "KV cache", "PagedAttention", "CUDA", "Rust"],
  openGraph: { title, description, type: "website" },
};

// Runs before the first paint, so that a saved theme does not flash.
const theme = `try{var t=localStorage.getItem("theme")}catch(e){}
document.documentElement.dataset.theme=t||(matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light")`;

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${GeistSans.variable} ${GeistMono.variable}`} suppressHydrationWarning>
      <head>
        <script dangerouslySetInnerHTML={{ __html: theme }} />
      </head>
      <body>
        {children}
        {process.env.NODE_ENV === "production" && <Analytics />}
      </body>
    </html>
  );
}
