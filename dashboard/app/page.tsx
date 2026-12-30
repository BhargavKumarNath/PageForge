import Calculator from "@/components/Calculator";
import Cards from "@/components/Cards";
import Code from "@/components/Code";
import Goals from "@/components/Goals";
import Header from "@/components/Header";
import Race from "@/components/Race";
import Results from "@/components/Results";
import Step from "@/components/Step";
import Story from "@/components/Story";
import Tests from "@/components/Tests";
import { about, exactSlower, goals, PAPER, REPO, singleSlower, testing } from "@/lib/data";

const words = ["No", "One", "Two", "Three", "Four", "Five", "Six"];
const count = (verdict: string) => words[goals.filter(g => g.verdict === verdict).length];

const limits = [
  ["One GPU.", `Every number comes from one laptop with an ${about.gpu}. Other GPUs were not measured.`],
  ["No comparison with vLLM.", "vLLM and nano-vLLM need software that does not run on this Windows laptop, so this page claims nothing about them."],
  ["Slower for a single request.", `Its attention kernel takes ${singleSlower} times as long as FlashAttention's. The gain comes with batches.`],
  ["Exact mode has a price.", `Results that never depend on the load cost up to ${exactSlower} times the kernel's time on TinyLlama.`],
  ["A library, not a server.", "It runs on one GPU, picks the best token or samples from the top k, and has no HTTP interface."],
];

export default function Page() {
  return (
    <div id="top">
      <Header />
      <main>
        <div className="hero">
          <div className="wrap">
            <div className="opening">
              <h1>The same GPU memory, {about.ratio} times the requests</h1>
              <div>
                <p>
                  A language model keeps notes on every token it has read. This is its KV cache, and it fills the GPU&apos;s memory.
                  The simple way is to reserve room for the longest possible request. PageForge hands the room out in small pages, as each request grows.
                </p>
                <p className="fine">
                  Measured: {about.requests} requests on average instead of {about.staticRequests}, in {about.budgetMB} MB,
                  with lengths from {about.shortest} to {about.longest} tokens.
                </p>
              </div>
            </div>
            <Race />
          </div>
        </div>

        <section id="memory">
          <div className="wrap">
            <header>
              <h2>How much memory does one request need?</h2>
              <p>Every token leaves a key and a value in each layer of the model. Change the length and compare what is used with what is set aside.</p>
            </header>
            <Calculator />
          </div>
        </section>

        <section id="page" className="band">
          <div className="wrap">
            <header>
              <h2>The life of a page</h2>
              <p>Three requests share a pool of twelve pages. Each page has room for 16 tokens, drawn as 16 dots. Go through it step by step, and try the failure in step 3.</p>
            </header>
            <Story />
          </div>
        </section>

        <section id="step">
          <div className="wrap">
            <header>
              <h2>What happens for each new token</h2>
              <p>Six parts take turns to produce one token for every running request. Choose a part, or watch a step go through all of them.</p>
            </header>
            <Step />
          </div>
        </section>

        <section id="questions" className="band">
          <div className="wrap">
            <header>
              <h2>Six questions the design had to answer</h2>
              <p>Handing out pages is the easy part. Think of an answer first, then turn the card over.</p>
            </header>
            <Cards />
          </div>
        </section>

        <section id="results">
          <div className="wrap">
            <header>
              <h2>What the measurements say</h2>
              <p>All runs used the same laptop with an {about.gpu}. Grey is always what PageForge is compared with.</p>
            </header>
            <Results />
            <div className="split">
              <header>
                <h2>{count("met")} goals met, {count("failed").toLowerCase()} failed</h2>
                <p>The goals were written down before the runs, together with what would count as a failure. Open a line for the details. {count("dropped")} further idea was measured first and then not built.</p>
              </header>
              <Goals />
            </div>
          </div>
        </section>

        <section id="tests" className="band">
          <div className="wrap">
            <header>
              <h2>{testing.passed} tests passed, {testing.failed || "none"} failed, {testing.notRun} did not run</h2>
              <p>One tile for each test, from the complete run on {about.testDay}. The {testing.notRun} that did not run need tools which this laptop does not have.</p>
            </header>
            <Tests />
          </div>
        </section>

        <section id="limits">
          <div className="wrap split">
            <header>
              <h2>What PageForge does not do</h2>
              <p>Good to know before you rely on it.</p>
            </header>
            <ul className="limits">
              {limits.map(([name, text]) => <li key={name}><strong>{name}</strong> {text}</li>)}
            </ul>
          </div>
        </section>

        <section id="use" className="band">
          <div className="wrap split">
            <header>
              <h2>Run it yourself</h2>
              <p>
                You need Python 3.12, uv and Rust. For the GPU examples also an NVIDIA GPU with driver 580 or newer.
                The <a href={`${REPO}#setup`}>setup guide</a> has the details.
              </p>
            </header>
            <Code />
          </div>
        </section>
      </main>

      <footer>
        <div className="wrap">
          <p>PageForge {about.version}. Engine measured on {about.engineDay}, memory use on {about.cacheDay}, driver {about.driver}.</p>
          <p>The idea of paging the KV cache comes from <a href={PAPER}>PagedAttention, Kwon et al., 2023</a>. All raw results and protocols are in the <a href={`${REPO}/tree/main/benchmarks`}>repository</a>.</p>
        </div>
      </footer>
    </div>
  );
}
