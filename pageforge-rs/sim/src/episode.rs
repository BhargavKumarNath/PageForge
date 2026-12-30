//! One simulated run: random requests, steps, faults and device timing, all from one seed.
//!
//! The scheduler, the prefix index and the core are the real ones. This file plays everybody else: the clients, the
//! model, the host loop that queues steps layer by layer, and the clock.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use _pageforge::scheduler::{Action, Config, Cost, Kind, RequestId, Row, Scheduler, Token, Work};
use _pageforge::{Fence, PageId, StepId};

use crate::device::{Device, HostCopy, Item, Op, Origin, Table};
use crate::rng::{mix, Rng};
use crate::{Sabotage, Stats};

/// Ends a request early.
const STOP: Token = 4;

#[derive(Debug, Clone)]
struct World {
    layers: usize,
    streams: usize,
    max_requests: usize,
    /// Percent of steps that fail.
    fault_rate: usize,
    /// Relative speed of the device; low values mean long-delayed fences.
    device_speed: usize,
}

struct Client {
    /// The prompt and everything the model will ever generate after it.
    tokens: Vec<Token>,
    /// `contexts[i]` hashes tokens `0..=i`.
    contexts: Vec<u64>,
    prompt: usize,
    /// Tokens in the end, including an early stop.
    total: usize,
    /// Its KV while it is swapped out, and who wrote it.
    swapped: Option<(HostCopy, Vec<Origin>)>,
}

/// One sequence's share of an open step.
struct Part {
    table: Table,
    op: Vec<Op>,
}

struct OpenStep {
    id: StepId,
    kind: Kind,
    rows: Vec<Row>,
    stream: usize,
    tags: Table,
    after: Fence,
    parts: Vec<Part>,
    /// Layers queued so far.
    queued: usize,
    /// The step dies after queueing this many layers. All of them means it dies in the final norm or `lm_head`.
    fails_after: Option<usize>,
    fence: Option<Fence>,
}

pub struct Episode {
    rng: Rng,
    config: Config,
    world: World,
    sabotage: Sabotage,
    scheduler: Scheduler,
    device: Device,
    clients: BTreeMap<RequestId, Client>,
    open: Vec<OpenStep>,
    /// The device's block tables, by slot. Built from the changes the scheduler sends, and from nothing else.
    tables: Vec<Vec<(PageId, u32)>>,
    /// Who wrote each token slot of the pool last, in the order the host queued the writes.
    authors: Vec<Option<Origin>>,
    /// Last fence the host has seen pass.
    known: Fence,
    pub stats: Stats,
    /// Event log, kept only on replay.
    pub trace: Option<Vec<String>>,
}

macro_rules! note {
    ($self:ident, $($arg:tt)*) => {
        if let Some(trace) = &mut $self.trace {
            trace.push(format!($($arg)*));
        }
    };
}

fn text(e: impl std::fmt::Display) -> String {
    format!("unexpected error: {e}")
}

fn ensure(ok: bool, message: impl FnOnce() -> String) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(message())
    }
}

impl Episode {
    pub fn new(seed: u64, sabotage: Sabotage, trace: bool) -> Result<Self, String> {
        let mut rng = Rng::new(seed);
        let page_size = rng.range(1, 5);
        let config = Config {
            pages: rng.range(2, 40),
            page_size,
            slots: rng.range(1, 6),
            max_tokens: rng.range(4, 60),
            chunk: page_size * rng.range(1, 4),
            reserve: rng.range(0, 2),
            exact: rng.percent(40),
            swap_pages: [0, 10, 200][rng.below(3)],
            cost: Cost { page_copy: rng.range(0, 3) as u64, prefill_token: 3, decode_token: 5 },
        };
        let world = World {
            layers: rng.range(1, 4),
            streams: rng.range(1, 3),
            max_requests: rng.range(1, 8),
            fault_rate: [0, 5, 30][rng.below(3)],
            device_speed: [5, 30, 60][rng.below(3)],
        };
        let mut scheduler = Scheduler::new(config.clone()).map_err(text)?;
        let hash_mask = [0xF, 0xFF, u64::MAX][rng.below(3)];
        scheduler.sabotage_index(hash_mask, sabotage == Sabotage::TrustPrefixHash);
        let mut this = Self {
            scheduler,
            device: Device::new(world.layers, config.pages, page_size, world.streams),
            rng,
            sabotage,
            clients: BTreeMap::new(),
            open: Vec::new(),
            tables: vec![Vec::new(); config.slots],
            authors: vec![None; config.pages * page_size],
            known: 0,
            stats: Stats::default(),
            trace: trace.then(Vec::new),
            config,
            world,
        };
        note!(this, "{:?} {:?} {hash_mask:#x}", this.config, this.world);
        Ok(this)
    }

    /// Run `events` random events, then let every request finish and check for leaks.
    pub fn run(&mut self, events: usize) -> Result<(), String> {
        for _ in 0..events {
            self.event()?;
            self.scheduler.check_invariants()?;
        }
        self.shut_down()
    }

    fn event(&mut self) -> Result<(), String> {
        if self.rng.percent(self.world.device_speed) {
            for _ in 0..self.rng.range(1, 12) {
                self.device.advance(&mut self.rng)?;
            }
        }
        match self.rng.below(100) {
            0..=9 => self.arrive(),
            10..=39 => self.start_step().map(drop),
            40..=88 => self.continue_step(),
            89..=98 => self.see_fences(),
            _ => self.cancel(),
        }
    }

    // -- clients --------------------------------------------------------------------------------------------------

    fn arrive(&mut self) -> Result<(), String> {
        if self.clients.len() >= self.world.max_requests {
            return Ok(());
        }
        // Three system prompts and a small alphabet, so that shared prefixes are common.
        let family = self.rng.below(3) as Token;
        let most = self.config.max_tokens.min(self.config.pages * self.config.page_size);
        let len = self.rng.range(2, most.max(2));
        let common = self.rng.range(0, len);
        let tokens: Vec<Token> = (0..len)
            .map(|i| match i < common {
                true => family,
                false => 3 + Token::from(self.rng.percent(20)),
            })
            .collect();
        let prompt = self.rng.range(1, len - 1);
        let added = self.scheduler.add(&tokens[..prompt], len - prompt, &[STOP]);
        if len > most {
            return ensure(added.is_err(), || "a request that can never fit was accepted".into());
        }
        let id = added.map_err(text)?;
        let stop = tokens[prompt..].iter().position(|&t| t == STOP);
        let total = stop.map_or(len, |i| prompt + i + 1);
        let mut hash = 0;
        let context = |&token: &Token| {
            hash = mix(hash ^ u64::from(token + 1));
            hash
        };
        let contexts = tokens.iter().map(context).collect();
        note!(self, "request {id} arrives: {prompt} prompt tokens of family {family} ({common}), {total} in the end");
        self.clients.insert(id, Client { tokens, contexts, prompt, total, swapped: None });
        Ok(())
    }

    /// The client goes away, whatever the request is doing.
    fn cancel(&mut self) -> Result<(), String> {
        if self.clients.is_empty() {
            return Ok(());
        }
        let nth = self.rng.below(self.clients.len());
        let Some(&id) = self.clients.keys().nth(nth) else { return Ok(()) };
        let mid_step = self.open.iter().any(|s| s.rows.iter().any(|row| row.request == id));
        *if mid_step { &mut self.stats.cancelled_mid_step } else { &mut self.stats.cancelled_idle } += 1;
        note!(self, "request {id} is cancelled");
        self.clients.remove(&id);
        ensure(self.scheduler.cancel(id), || format!("request {id} was forgotten"))
    }

    // -- steps ----------------------------------------------------------------------------------------------------

    /// Ask the scheduler for work. False if it has none.
    fn start_step(&mut self) -> Result<bool, String> {
        let work = match self.scheduler.next() {
            Action::Run(work) => work,
            Action::Wait => {
                let core = self.scheduler.core();
                ensure(!self.open.is_empty() || core.quarantined_pages() > 0, || {
                    "deadlock: waiting for nothing".into()
                })?;
                self.stats.waits += 1;
                note!(self, "the scheduler waits");
                return Ok(false);
            }
            Action::Idle => {
                return ensure(self.clients.is_empty(), || "the scheduler lost a request".into()).map(|()| false);
            }
        };
        let Work { kind, rows, tokens, entries, plan } = work;
        note!(self, "step {} {kind:?} {rows:?} copies {:?} tables {entries:?}", plan.step, plan.copies);
        ensure(rows.len() == plan.seqs.len() && rows.len() <= self.config.slots, || "bad rows".into())?;

        let tags: Table = entries.iter().map(|&(.., page, generation)| (page, generation)).collect();
        let lost = self.sabotage == Sabotage::StaleTable && self.rng.percent(10);
        for (slot, i, page, generation) in entries {
            let table = &mut self.tables[slot];
            if !lost {
                table.resize(table.len().max(i + 1), (0, 0));
                table[i] = (page, generation);
            }
        }
        let tags = if lost { [].into() } else { tags };

        let mut after = 0;
        let mut parts = Vec::new();
        let generation = |page| (page, self.scheduler.core().generation(page));
        for &(from, to) in &plan.copies {
            let size = self.config.page_size;
            self.authors.copy_within(from as usize * size..(from as usize + 1) * size, to as usize * size);
            if self.sabotage != Sabotage::SkipPageCopy {
                parts.push(Part { table: [generation(from), generation(to)].into(), op: vec![Op::CopyPage] });
            }
            self.stats.copied_pages += 1;
        }
        let mut input = tokens.iter();
        for (row, planned) in rows.iter().zip(&plan.seqs) {
            let client = self.clients.get_mut(&row.request).ok_or("work for an unknown request")?;
            after = after.max(planned.after);
            let end = row.start + row.n;
            let forward = matches!(kind, Kind::Decode | Kind::Prefill);
            if forward {
                let fed: Vec<Token> = input.by_ref().take(row.n).copied().collect();
                ensure(fed == client.tokens[row.start..end], || format!("wrong input tokens for {row:?}"))?;
                ensure(row.n > 0 && end <= client.total && (kind == Kind::Prefill || row.n == 1), || {
                    format!("bad step {row:?}")
                })?;
            }
            let table = &self.tables[row.slot];
            let pages = &planned.pages;
            if self.sabotage != Sabotage::StaleTable {
                let known = table.iter().take(pages.len()).copied();
                ensure(known.eq(pages.iter().map(|&p| generation(p))), || {
                    format!("the table of {row:?} is not {pages:?}")
                })?;
            }
            let table: Table = table[..pages.len().min(table.len())].into();
            let size = self.config.page_size;
            let at = |i: usize| pages[i / size] as usize * size + i % size;
            let written = |authors: &[Option<Origin>]| -> Result<Vec<Origin>, String> {
                // Whoever wrote it, it must be the KV of *this* request's tokens.
                let origin = |i| authors[at(i)].map(|o| Origin { context: client.contexts[i], ..o });
                (0..row.start).map(|i| origin(i).ok_or(format!("token {i} of {row:?} was never written"))).collect()
            };
            let op = match kind {
                Kind::Decode | Kind::Prefill => {
                    let origin = |&context| Origin { request: row.request as u32, step: plan.step, context };
                    let past = written(&self.authors)?;
                    let new: Rc<[Origin]> = client.contexts[row.start..end].iter().map(origin).collect();
                    for (i, &o) in (row.start..).zip(new.iter()) {
                        self.authors[at(i)] = Some(o);
                    }
                    vec![Op::Read { expect: past.into() }, Op::Write { start: row.start, origins: new }]
                }
                Kind::SwapOut => {
                    let copy = Rc::new(RefCell::new(vec![Vec::new(); self.world.layers]));
                    client.swapped = Some((copy.clone(), written(&self.authors)?));
                    vec![Op::CopyOut { len: row.start, to: copy }]
                }
                Kind::SwapIn => {
                    let (copy, origins) = client.swapped.as_ref().ok_or("nothing was swapped out")?;
                    ensure(origins.len() == row.n, || format!("{} tokens in host memory for {row:?}", origins.len()))?;
                    for (i, &o) in origins.iter().enumerate() {
                        self.authors[at(i)] = Some(o);
                    }
                    vec![Op::CopyIn { len: row.n, from: copy.clone() }]
                }
            };
            parts.push(Part { table, op });
        }
        let fails = self.rng.percent(self.world.fault_rate);
        let fails_after = fails.then(|| self.rng.range(0, self.world.layers));
        let stream = self.rng.below(self.world.streams);
        note!(self, "  on stream {stream} after fence {after}, fails after {fails_after:?}");
        let id = plan.step;
        self.open.push(OpenStep { id, kind, rows, stream, tags, after, parts, queued: 0, fails_after, fence: None });
        Ok(true)
    }

    /// Move one open step forward: queue its next layer, submit it, or close it.
    fn continue_step(&mut self) -> Result<(), String> {
        if self.open.is_empty() {
            return Ok(());
        }
        let i = self.rng.below(self.open.len());
        let step = &mut self.open[i];
        let failed = step.fails_after == Some(step.queued);
        if step.fence.is_none() && !failed && step.queued < self.world.layers {
            let layer = step.queued;
            step.queued += 1;
            if layer == 0 {
                if step.after > 0 && self.sabotage != Sabotage::UnorderedSteps {
                    self.device.enqueue(step.stream, Item::Wait(step.after));
                }
                self.device.enqueue(step.stream, Item::Tags(step.tags.clone()));
            }
            for part in &step.parts {
                for op in &part.op {
                    let item = Item::Run { layer, table: part.table.clone(), op: op.clone() };
                    self.device.enqueue(step.stream, item);
                }
            }
            return Ok(());
        }
        let Some(fence) = step.fence else {
            if step.queued == 0 {
                // Failed before anything reached the device.
                return self.close(i, false);
            }
            let fence = self.scheduler.submit(step.id).map_err(text)?;
            step.fence = Some(fence);
            self.device.enqueue(step.stream, Item::Signal(fence));
            note!(self, "step {} submitted, fence {fence}", self.open[i].id);
            if self.sabotage == Sabotage::RetireAtSubmit {
                self.scheduler.retire(fence).map_err(text)?;
            }
            return Ok(());
        };
        // The host can commit a forward pass before the device has run it. It learns whether a copy worked only
        // when the copy is done.
        if matches!(step.kind, Kind::Decode | Kind::Prefill) || fence <= self.known {
            self.close(i, true)?;
        }
        Ok(())
    }

    fn close(&mut self, i: usize, submitted: bool) -> Result<(), String> {
        let step = self.open.swap_remove(i);
        let failed = step.fails_after.is_some();
        let forward = matches!(step.kind, Kind::Decode | Kind::Prefill);
        let blind = if forward { Sabotage::CommitFailedStep } else { Sabotage::IgnoreFailedCopy };
        let aborts = failed && !(submitted && self.sabotage == blind);
        note!(self, "step {} {}", step.id, if aborts { "aborts" } else { "commits" });
        self.stats.steps += 1;
        match (forward, failed) {
            (true, false) => self.stats.committed += 1,
            (true, true) => self.stats.aborted_after_layer[step.queued] += 1,
            (false, true) => self.stats.failed_swaps += 1,
            (false, false) => {} // the scheduler counts them
        }
        if aborts {
            return self.scheduler.abort(step.id).map_err(text);
        }
        let next = |row: &Row| match self.clients.get(&row.request) {
            Some(c) if row.sample => c.tokens[row.start + row.n],
            _ => Token::MAX, // must be ignored
        };
        let sampled: Vec<Token> = step.rows.iter().map(next).collect();
        for end in self.scheduler.commit(step.id, &sampled, &[]).map_err(text)? {
            let c = self.clients.remove(&end.request).ok_or("a request finished twice")?;
            ensure(!end.failed && end.output == c.tokens[c.prompt..c.total], || format!("wrong output: {end:?}"))?;
            note!(self, "request {} is complete", end.request);
            self.stats.completed += 1;
        }
        Ok(())
    }

    /// The host polls the device, and may see fences late.
    fn see_fences(&mut self) -> Result<(), String> {
        let behind = self.scheduler.core().issued_fence() - self.known;
        self.stats.longest_fence_delay = self.stats.longest_fence_delay.max(behind);
        self.known = self.rng.range(self.known as usize, self.device.passed() as usize) as Fence;
        self.scheduler.retire(self.known).map_err(text)
    }

    /// No new requests, cancellations or faults: everything must finish, and every page must come back.
    fn shut_down(&mut self) -> Result<(), String> {
        note!(self, "shutting down");
        self.world.fault_rate = 0;
        // Every request needs at most one step per token, as often as it is preempted, plus the swaps.
        for _ in 0..100_000 {
            while self.device.advance(&mut self.rng)? {}
            self.known = self.device.passed();
            self.scheduler.retire(self.known).map_err(text)?;
            if self.open.is_empty() && !self.start_step()? && self.clients.is_empty() {
                break;
            }
            self.continue_step()?;
            self.scheduler.check_invariants()?;
        }
        ensure(self.clients.is_empty(), || format!("{} requests never finish", self.clients.len()))?;
        self.scheduler.drop_cache();
        self.scheduler.check_invariants()?;

        let counters = self.scheduler.counters();
        self.stats.shared_tokens = counters.shared_tokens;
        self.stats.hash_collisions = counters.hash_collisions;
        self.stats.evicted_pages = counters.evicted_pages;
        self.stats.swapped_out = counters.swapped_out;
        self.stats.swapped_in = counters.swapped_in;
        self.stats.recomputed = counters.recomputed;
        self.stats.slots_checked = self.device.slots_checked;
        let core = self.scheduler.core();
        let left = (core.free_pages(), core.quarantined_pages(), core.num_sequences());
        ensure(left == (self.config.pages, 0, 0), || format!("leak: (free, quarantined, sequences) = {left:?}"))
    }
}
