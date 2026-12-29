//! Deterministic simulator for the PageForge core.
//!
//! It drives the real scheduler, prefix index and core against a device that records provenance ([`device`]), under random timing and injected
//! faults ([`episode`]). One episode is one 64-bit seed: same seed, same events, same result.

pub mod device;
pub mod episode;
pub mod rng;

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::{fmt, thread};

use episode::Episode;
use rng::mix;

const EVENTS_PER_EPISODE: usize = 2_000;

/// Deliberate bugs in the engine side. The simulator must catch each of them, or its silence means nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Sabotage {
    #[default]
    None,
    /// Report a fence as passed when it is issued.
    RetireAtSubmit,
    /// Accept a prefix whose hash matches without comparing tokens.
    TrustPrefixHash,
    /// Commit a forward pass that died part-way.
    CommitFailedStep,
    /// Now and then, lose the changes to the block tables on their way to the device.
    StaleTable,
    /// Write a shared page without copying it first.
    SkipPageCopy,
    /// Treat a swap copy that failed as good.
    IgnoreFailedCopy,
    /// Let steps of one sequence overtake each other on different streams.
    UnorderedSteps,
}

impl Sabotage {
    pub const ALL: [Self; 7] = [
        Self::RetireAtSubmit,
        Self::TrustPrefixHash,
        Self::CommitFailedStep,
        Self::StaleTable,
        Self::SkipPageCopy,
        Self::IgnoreFailedCopy,
        Self::UnorderedSteps,
    ];
}

/// What happened, and how often. A fault that never fired was not tested.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Stats {
    /// Reservations that ended in a commit or an abort. The unit of `--steps`.
    pub steps: u64,
    pub committed: u64,
    /// Forward passes that failed, by the number of layers already queued.
    pub aborted_after_layer: [u64; 5],
    /// Times the scheduler had to wait for a fence or an open step.
    pub waits: u64,
    pub cancelled_idle: u64,
    pub cancelled_mid_step: u64,
    pub swapped_out: u64,
    pub swapped_in: u64,
    pub failed_swaps: u64,
    /// Preempted requests that started again from their tokens.
    pub recomputed: u64,
    pub evicted_pages: u64,
    pub shared_tokens: u64,
    pub copied_pages: u64,
    pub hash_collisions: u64,
    pub completed: u64,
    /// Most fences the host was ever behind the last one issued.
    pub longest_fence_delay: u64,
    pub slots_checked: u64,
}

impl Stats {
    fn rows(&self) -> [(&'static str, u64); 21] {
        let a = self.aborted_after_layer;
        [
            ("steps", self.steps),
            ("forward passes committed", self.committed),
            ("aborted before any work", a[0]),
            ("aborted after 1 layer", a[1]),
            ("aborted after 2 layers", a[2]),
            ("aborted after 3 layers", a[3]),
            ("aborted after 4 layers", a[4]),
            ("waits", self.waits),
            ("cancelled between steps", self.cancelled_idle),
            ("cancelled during a step", self.cancelled_mid_step),
            ("swapped out", self.swapped_out),
            ("swapped in", self.swapped_in),
            ("failed swaps", self.failed_swaps),
            ("recomputed", self.recomputed),
            ("evicted pages", self.evicted_pages),
            ("shared tokens", self.shared_tokens),
            ("pages copied on write", self.copied_pages),
            ("hash collisions", self.hash_collisions),
            ("requests completed", self.completed),
            ("longest fence delay", self.longest_fence_delay),
            ("slots checked on read", self.slots_checked),
        ]
    }

    /// Things the simulator should do that never happened.
    pub fn never_happened(&self) -> Vec<&'static str> {
        self.rows().into_iter().filter(|(_, n)| *n == 0).map(|(name, _)| name).collect()
    }

    fn add(&mut self, other: &Self) {
        self.steps += other.steps;
        self.committed += other.committed;
        for (a, b) in self.aborted_after_layer.iter_mut().zip(other.aborted_after_layer) {
            *a += b;
        }
        self.waits += other.waits;
        self.cancelled_idle += other.cancelled_idle;
        self.cancelled_mid_step += other.cancelled_mid_step;
        self.swapped_out += other.swapped_out;
        self.swapped_in += other.swapped_in;
        self.failed_swaps += other.failed_swaps;
        self.recomputed += other.recomputed;
        self.evicted_pages += other.evicted_pages;
        self.shared_tokens += other.shared_tokens;
        self.copied_pages += other.copied_pages;
        self.hash_collisions += other.hash_collisions;
        self.completed += other.completed;
        self.longest_fence_delay = self.longest_fence_delay.max(other.longest_fence_delay);
        self.slots_checked += other.slots_checked;
    }
}

impl fmt::Display for Stats {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (name, n) in self.rows() {
            writeln!(f, "{name:>26}  {n}")?;
        }
        Ok(())
    }
}

/// A violation, with the seed that reproduces it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Failure {
    pub seed: u64,
    pub message: String,
}

/// Run the episode of `seed`. A panic in the core counts as a failure. The log is empty unless `trace` is set.
pub fn run_episode(seed: u64, sabotage: Sabotage, trace: bool) -> (Result<Stats, Failure>, Vec<String>) {
    let fail = |message| Failure { seed, message };
    let mut episode = match Episode::new(seed, sabotage, trace) {
        Ok(episode) => episode,
        Err(message) => return (Err(fail(message)), Vec::new()),
    };
    let result = match catch_unwind(AssertUnwindSafe(|| episode.run(EVENTS_PER_EPISODE))) {
        Ok(result) => result,
        Err(panic) => Err(match (panic.downcast_ref::<String>(), panic.downcast_ref::<&str>()) {
            (Some(s), _) => format!("panic: {s}"),
            (_, Some(s)) => format!("panic: {s}"),
            _ => "panic".into(),
        }),
    };
    (result.map(|()| episode.stats.clone()).map_err(fail), episode.trace.take().unwrap_or_default())
}

/// Run at least `steps` steps on `shards` threads. Every episode has its own seed, derived from `seed`, so the shards
/// share nothing and a failure does not depend on the other episodes. Stops at the first failure.
pub fn run(seed: u64, steps: u64, shards: u64, sabotage: Sabotage) -> Result<Stats, Failure> {
    let stop = AtomicBool::new(false);
    let shard = |shard: u64| {
        let mut stats = Stats::default();
        for episode in 0.. {
            if stats.steps >= steps.div_ceil(shards) || stop.load(Ordering::Relaxed) {
                break;
            }
            match run_episode(mix(mix(seed ^ mix(shard)) ^ episode), sabotage, false).0 {
                Ok(s) => stats.add(&s),
                Err(failure) => {
                    stop.store(true, Ordering::Relaxed);
                    return Err(failure);
                }
            }
        }
        Ok(stats)
    };
    let results: Vec<_> = thread::scope(|scope| {
        let shard = &shard;
        let threads: Vec<_> = (0..shards).map(|i| scope.spawn(move || shard(i))).collect();
        threads.into_iter().map(|t| t.join().expect("episodes catch their panics")).collect()
    });
    let mut total = Stats::default();
    for result in results {
        total.add(&result?);
    }
    Ok(total)
}
