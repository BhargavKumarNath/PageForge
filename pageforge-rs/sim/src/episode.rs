//! One simulated run: random requests, steps, faults and device timing, all from one seed.
//!
//! The core is the real one. Three parts stand in for engine code that later phases bring: the driver itself (the
//! scheduler, Phase 3), the prefix index (Phase 3) and swapping (Phase 4). They are small on purpose: they exist to push
//! the core through the states a real engine will.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use _pageforge::{Core, CoreError, Fence, PageId, SeqId, StepId};

use crate::device::{Device, HostCopy, Item, Op, Origin};
use crate::rng::{mix, Rng};
use crate::{Sabotage, Stats};

/// Prefix hashes are cut to 4 bits, so unrelated prefixes collide all the time.
const HASH_KEYS: usize = 16;

#[derive(Debug, Clone)]
struct Config {
    pages: usize,
    page_size: usize,
    layers: usize,
    max_requests: usize,
    max_len: usize,
    /// Percent of steps that fail.
    fault_rate: usize,
    /// Relative speed of the device; low values mean long-delayed fences.
    device_speed: usize,
}

#[derive(Debug, Clone)]
enum State {
    Idle(SeqId),
    /// In an open step. The step's result decides the next state.
    Busy(SeqId),
    Swapped(HostCopy),
    /// Its new sequence holds nothing until the step commits.
    SwappingIn(SeqId),
}

struct Request {
    /// `contexts[i]` hashes tokens `0..=i`: the prompt and everything it will generate.
    contexts: Vec<u64>,
    /// Who wrote each committed token.
    origins: Vec<Origin>,
    state: State,
    /// Its next step must wait for this fence, because an earlier one may still be writing its pages.
    after: Fence,
}

#[derive(Clone)]
enum Kind {
    Forward,
    SwapOut(HostCopy),
    SwapIn(HostCopy),
}

/// One sequence's share of an open step.
struct Part {
    request: u32,
    seq: SeqId,
    pages: Rc<[PageId]>,
    past: Rc<[Origin]>,
    new: Rc<[Origin]>,
    /// Fence to put in front of its first operation.
    after: Fence,
}

struct OpenStep {
    id: StepId,
    kind: Kind,
    stream: usize,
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
    sabotage: Sabotage,
    core: Core,
    device: Device,
    requests: BTreeMap<u32, Request>,
    next_request: u32,
    open: Vec<OpenStep>,
    /// By 4-bit prefix hash: a request that has committed that prefix, and its length in tokens.
    index: [Option<(u32, usize)>; HASH_KEYS],
    /// Last fence the host has seen pass.
    known: Fence,
    last_table: Option<Rc<[PageId]>>,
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

fn text(e: CoreError) -> String {
    format!("unexpected core error: {e}")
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
        let config = Config {
            pages: rng.range(2, 40),
            page_size: rng.range(1, 5),
            layers: rng.range(1, 4),
            max_requests: rng.range(1, 8),
            max_len: rng.range(4, 60),
            fault_rate: [0, 5, 30][rng.below(3)],
            device_speed: [5, 30, 60][rng.below(3)],
        };
        let mut this = Self {
            core: Core::new(config.pages, config.page_size).map_err(text)?,
            device: Device::new(config.layers, config.pages, config.page_size, rng.range(1, 3)),
            rng,
            sabotage,
            requests: BTreeMap::new(),
            next_request: 0,
            open: Vec::new(),
            index: [None; HASH_KEYS],
            known: 0,
            last_table: None,
            stats: Stats::default(),
            trace: trace.then(Vec::new),
            config,
        };
        note!(this, "{:?}", this.config);
        Ok(this)
    }

    /// Run `events` random events, then shut down and check for leaks.
    pub fn run(&mut self, events: usize) -> Result<(), String> {
        for _ in 0..events {
            self.event()?;
            self.core.check_invariants()?;
        }
        self.shut_down()
    }

    fn event(&mut self) -> Result<(), String> {
        if self.rng.percent(self.config.device_speed) {
            for _ in 0..self.rng.range(1, 12) {
                self.device.advance(&mut self.rng)?;
            }
        }
        match self.rng.below(100) {
            0..=9 => self.arrive(),
            10..=36 => self.start_forward(),
            37..=82 => self.continue_step(),
            83..=91 => self.see_fences(),
            92..=93 => self.start_swap_out(),
            94..=98 => self.start_swap_in(),
            _ => self.cancel(),
        }
    }

    // -- requests -------------------------------------------------------------------------------------------------

    fn arrive(&mut self) -> Result<(), String> {
        if self.requests.len() >= self.config.max_requests {
            return Ok(());
        }
        // Three system prompts and a two-token alphabet, so that shared prefixes are common.
        let family = self.rng.below(3) as u64;
        let len = self.rng.range(1, self.config.max_len);
        let common = self.rng.range(0, len);
        let mut hash = 0;
        let contexts: Vec<u64> = (0..len)
            .map(|i| {
                let token = if i < common { family } else { 3 + self.rng.below(2) as u64 };
                hash = mix(hash ^ (token + 1));
                hash
            })
            .collect();

        let id = self.next_request;
        self.next_request += 1;
        let (seq, origins, after) = match self.find_prefix(&contexts) {
            Some((parent, tokens)) => {
                let source = &self.requests[&parent];
                let (State::Idle(from) | State::Busy(from)) = source.state else {
                    return Err("the prefix index returned a request without pages".into());
                };
                let seq = self.core.fork_prefix(from, tokens).map_err(text)?;
                self.stats.prefix_hits += 1;
                note!(self, "request {id} shares {tokens} tokens of request {parent}");
                // Written by the parent, but it must be the KV of *this* request's tokens.
                let shared = source.origins[..tokens].iter().zip(&contexts);
                (seq, shared.map(|(o, &context)| Origin { context, ..*o }).collect(), source.after)
            }
            None => (self.core.create_seq(), Vec::new(), 0),
        };
        note!(self, "request {id} arrives with {len} tokens as sequence {seq}");
        self.requests.insert(id, Request { contexts, origins, state: State::Idle(seq), after });
        Ok(())
    }

    /// Longest indexed prefix of whole pages, leaving at least one token to compute.
    fn find_prefix(&mut self, contexts: &[u64]) -> Option<(u32, usize)> {
        let ps = self.config.page_size;
        for tokens in (1..=(contexts.len() - 1) / ps).rev().map(|n| n * ps) {
            let Some((parent, len)) = self.index[contexts[tokens - 1] as usize % HASH_KEYS] else { continue };
            let Some(source) = self.requests.get(&parent) else { continue };
            if len != tokens
                || source.origins.len() < tokens
                || matches!(source.state, State::Swapped(_) | State::SwappingIn(_))
            {
                continue;
            }
            // Contexts hash every token before them, so comparing them compares the tokens.
            if source.contexts[..tokens] == contexts[..tokens] {
                return Some((parent, tokens));
            }
            self.stats.hash_collisions += 1;
            if self.sabotage == Sabotage::TrustPrefixHash {
                return Some((parent, tokens));
            }
        }
        None
    }

    fn pick(&mut self, accept: impl Fn(&Request) -> bool) -> Option<u32> {
        let ids: Vec<u32> = self.requests.iter().filter(|(_, r)| accept(r)).map(|(&id, _)| id).collect();
        (!ids.is_empty()).then(|| ids[self.rng.below(ids.len())])
    }

    /// The client goes away, whatever the request is doing.
    fn cancel(&mut self) -> Result<(), String> {
        let Some(id) = self.pick(|_| true) else { return Ok(()) };
        match self.requests[&id].state {
            State::Busy(_) | State::SwappingIn(_) => self.stats.cancelled_mid_step += 1,
            _ => self.stats.cancelled_idle += 1,
        }
        note!(self, "request {id} is cancelled");
        self.drop_request(id)
    }

    fn drop_request(&mut self, id: u32) -> Result<(), String> {
        match self.requests.remove(&id).map(|r| r.state) {
            Some(State::Idle(seq) | State::Busy(seq) | State::SwappingIn(seq)) => {
                self.core.free_seq(seq).map(drop).map_err(text)
            }
            Some(State::Swapped(_)) | None => Ok(()),
        }
    }

    // -- steps ----------------------------------------------------------------------------------------------------

    fn start_forward(&mut self) -> Result<(), String> {
        let mut batch = Vec::new();
        for id in self.requests.keys().copied().collect::<Vec<_>>() {
            let r = &self.requests[&id];
            let State::Idle(seq) = r.state else { continue };
            let left = r.contexts.len() - r.origins.len();
            if left == 0 {
                note!(self, "request {id} is complete");
                self.stats.completed += 1;
                self.drop_request(id)?;
            } else if self.rng.percent(60) {
                // Mostly decode, sometimes a chunk of prefill.
                batch.push((id, seq, if self.rng.percent(60) { 1 } else { self.rng.range(1, left) }));
            }
        }
        if batch.is_empty() {
            return Ok(());
        }
        self.start(Kind::Forward, &batch).map(drop)
    }

    fn start_swap_out(&mut self) -> Result<(), String> {
        let Some(id) = self.pick(|r| matches!(r.state, State::Idle(_)) && !r.origins.is_empty()) else { return Ok(()) };
        let State::Idle(seq) = self.requests[&id].state else { return Ok(()) };
        let copy = Rc::new(RefCell::new(vec![Vec::new(); self.config.layers]));
        // Zero new tokens: a step that only reads, and so keeps the pages where they are.
        self.start(Kind::SwapOut(copy), &[(id, seq, 0)]).map(drop)
    }

    fn start_swap_in(&mut self) -> Result<(), String> {
        let Some(id) = self.pick(|r| matches!(r.state, State::Swapped(_))) else { return Ok(()) };
        let r = &self.requests[&id];
        let State::Swapped(copy) = r.state.clone() else { return Ok(()) };
        let (seq, len) = (self.core.create_seq(), r.origins.len());
        if !self.start(Kind::SwapIn(copy), &[(id, seq, len)])? {
            self.core.free_seq(seq).map_err(text)?; // no room yet; the host copy stays
        }
        Ok(())
    }

    /// Reserve a step for `(request, sequence, new tokens)`. False if the pool is full.
    fn start(&mut self, kind: Kind, batch: &[(u32, SeqId, usize)]) -> Result<bool, String> {
        let (free, quarantined) = (self.core.free_pages(), self.core.quarantined_pages());
        let pages_for = |tokens: usize| tokens.div_ceil(self.config.page_size);
        // Tokens each sequence has in the pool. A swapped-out request starts over with an empty sequence.
        let held = batch.iter().map(|(id, ..)| match self.requests[id].state {
            State::Swapped(_) => 0,
            _ => self.requests[id].origins.len(),
        });
        let held: Vec<usize> = held.collect();
        let requested: usize = batch.iter().zip(&held).map(|((.., n), h)| pages_for(h + n) - pages_for(*h)).sum();

        let work: Vec<(SeqId, usize)> = batch.iter().map(|&(_, seq, n)| (seq, n)).collect();
        let plan = match self.core.reserve(&work) {
            Ok(plan) => plan,
            Err(e) => {
                ensure(requested > free && e == CoreError::OutOfPages { requested, free, quarantined }, || text(e))?;
                ensure((self.core.free_pages(), self.core.quarantined_pages()) == (free, quarantined), || {
                    "a refused reservation changed the pool".into()
                })?;
                self.stats.out_of_pages += 1;
                note!(self, "out of pages: {requested} requested, {free} free, {quarantined} quarantined");
                return Ok(false);
            }
        };
        ensure(self.core.free_pages() + requested == free, || format!("step {} took the wrong pages", plan.step))?;

        let mut parts = Vec::new();
        for ((planned, &(id, seq, n_new)), past_len) in plan.seqs.iter().zip(batch).zip(held) {
            ensure((planned.seq, planned.past_len, planned.n_new) == (seq, past_len, n_new), || {
                format!("the plan {planned:?} does not match request {id} at {past_len}")
            })?;
            let mut pages: Rc<[PageId]> = planned.pages.as_slice().into();
            if self.sabotage == Sabotage::StaleTable {
                // The device still has the table of an earlier step in its buffer.
                if let Some(old) = self.last_table.replace(pages.clone()).filter(|t| t.len() >= pages.len()) {
                    pages = old;
                }
            }
            let r = self.requests.get_mut(&id).ok_or("the batch names an unknown request")?;
            let (past, new): (Rc<[Origin]>, Rc<[Origin]>) = match kind {
                Kind::Forward => {
                    let new = r.contexts[past_len..past_len + n_new].iter();
                    let new = new.map(|&context| Origin { request: id, step: plan.step, context }).collect();
                    (r.origins.as_slice().into(), new)
                }
                Kind::SwapOut(_) | Kind::SwapIn(_) => (r.origins.as_slice().into(), [].into()),
            };
            r.state = match kind {
                Kind::SwapIn(_) => State::SwappingIn(seq),
                _ => State::Busy(seq),
            };
            parts.push(Part { request: id, seq, pages, past, new, after: r.after });
        }
        let fails = self.rng.percent(self.config.fault_rate);
        let fails_after = fails.then(|| self.rng.range(0, self.config.layers));
        let stream = self.rng.below(self.device.streams());
        let what = match kind {
            Kind::Forward => "forward",
            Kind::SwapOut(_) => "swap-out",
            Kind::SwapIn(_) => "swap-in",
        };
        note!(self, "step {} ({what}, stream {stream}) for {batch:?}, fails after {fails_after:?}", plan.step);
        self.open.push(OpenStep { id: plan.step, kind, stream, parts, queued: 0, fails_after, fence: None });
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
        if step.fence.is_none() && !failed && step.queued < self.config.layers {
            let layer = step.queued;
            step.queued += 1;
            for part in &step.parts {
                if layer == 0 && part.after > 0 && self.sabotage != Sabotage::UnorderedSteps {
                    self.device.enqueue(step.stream, Item::Wait(part.after));
                }
                let len = part.past.len();
                let ops = match &step.kind {
                    Kind::Forward => vec![
                        Op::Read { expect: part.past.clone() },
                        Op::Write { start: len, origins: part.new.clone() },
                    ],
                    Kind::SwapOut(to) => vec![Op::CopyOut { len, to: to.clone() }],
                    Kind::SwapIn(from) => vec![Op::CopyIn { len, from: from.clone() }],
                };
                for op in ops {
                    self.device.enqueue(step.stream, Item::Run { layer, pages: part.pages.clone(), op });
                }
            }
            return Ok(());
        }
        let Some(fence) = step.fence else {
            if step.queued == 0 {
                // Failed before anything reached the device.
                return self.close(i, 0);
            }
            let fence = self.core.submit(step.id).map_err(text)?;
            step.fence = Some(fence);
            self.device.enqueue(step.stream, Item::Signal(fence));
            note!(self, "step {} submitted, fence {fence}", self.open[i].id);
            if self.sabotage == Sabotage::RetireAtSubmit {
                self.core.retire(fence).map_err(text)?;
            }
            return Ok(());
        };
        // The host can commit a forward pass before the device has run it. It learns whether a copy worked only
        // when the copy is done.
        if matches!(step.kind, Kind::Forward) || fence <= self.known {
            self.close(i, fence)?;
        }
        Ok(())
    }

    fn close(&mut self, i: usize, fence: Fence) -> Result<(), String> {
        let step = self.open.swap_remove(i);
        let failed = step.fails_after.is_some();
        let believed_failed = failed
            && match step.kind {
                Kind::Forward => self.sabotage != Sabotage::CommitFailedStep || fence == 0,
                _ => self.sabotage != Sabotage::IgnoreFailedCopy || fence == 0,
            };
        note!(self, "step {} {}", step.id, if believed_failed { "aborts" } else { "commits" });
        if believed_failed {
            self.core.abort(step.id).map_err(text)?;
        } else {
            self.core.commit(step.id).map_err(text)?;
        }
        self.stats.steps += 1;
        *match (&step.kind, failed) {
            (Kind::Forward, false) => &mut self.stats.committed,
            (Kind::Forward, true) => &mut self.stats.aborted_after_layer[step.queued],
            (Kind::SwapOut(_), false) => &mut self.stats.swapped_out,
            (Kind::SwapIn(_), false) => &mut self.stats.swapped_in,
            (_, true) => &mut self.stats.failed_swaps,
        } += 1;

        for Part { request: id, seq, new, .. } in step.parts {
            // Cancelled requests are gone; the core releases their pages.
            let Some(r) = self.requests.get_mut(&id) else { continue };
            // Also after an abort: its writes may still be on their way to slots that the retry writes.
            r.after = r.after.max(fence);
            r.state = match (&step.kind, believed_failed) {
                (Kind::SwapOut(copy), false) => {
                    self.core.free_seq(seq).map_err(text)?;
                    State::Swapped(copy.clone())
                }
                (Kind::SwapIn(copy), true) => {
                    self.core.free_seq(seq).map_err(text)?;
                    State::Swapped(copy.clone())
                }
                _ => State::Idle(seq),
            };
            if !believed_failed {
                r.origins.extend(new.iter());
                for tokens in (1..=r.origins.len() / self.config.page_size).map(|n| n * self.config.page_size) {
                    self.index[r.contexts[tokens - 1] as usize % HASH_KEYS] = Some((id, tokens));
                }
            }
            if let State::Idle(seq) = r.state {
                ensure(self.core.seq_len(seq) == Some(r.origins.len()), || {
                    format!("request {id} has the wrong length")
                })?;
            }
        }
        Ok(())
    }

    /// The host polls the device, and may see fences late.
    fn see_fences(&mut self) -> Result<(), String> {
        let behind = (self.core.issued_fence() - self.known) as usize;
        self.stats.longest_fence_delay = self.stats.longest_fence_delay.max(behind as u64);
        self.known = self.rng.range(self.known as usize, self.device.passed() as usize) as Fence;
        self.core.retire(self.known).map_err(text)
    }

    fn shut_down(&mut self) -> Result<(), String> {
        note!(self, "shutting down");
        while !self.open.is_empty() {
            while self.device.advance(&mut self.rng)? {}
            self.known = self.device.passed();
            self.core.retire(self.known).map_err(text)?;
            self.continue_step()?;
            self.core.check_invariants()?;
        }
        for id in self.requests.keys().copied().collect::<Vec<_>>() {
            self.drop_request(id)?;
        }
        while self.device.advance(&mut self.rng)? {}
        self.core.retire(self.device.passed()).map_err(text)?;
        self.core.check_invariants()?;
        self.stats.slots_checked = self.device.slots_checked;
        let left = (self.core.free_pages(), self.core.quarantined_pages(), self.core.num_sequences());
        ensure(left == (self.config.pages, 0, 0), || format!("leak: (free, quarantined, sequences) = {left:?}"))
    }
}
