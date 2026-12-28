//! One thread owns the `Core`; everyone else sends it work through a channel.
//!
//! There is no lock to take in the wrong order or to hold across a device call. Jobs run one at a time in arrival
//! order, so each one sees a consistent core and a sequence of calls in one job is atomic.

use std::fmt;
use std::sync::mpsc;
use std::thread;

use crate::core::Core;

type Job = Box<dyn FnOnce(&mut Core) + Send>;

/// The owning thread has stopped because a job panicked. The core is gone, so no caller can see its broken state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OwnerGone;

impl fmt::Display for OwnerGone {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("the thread that owns the core has stopped")
    }
}

impl std::error::Error for OwnerGone {}

/// Handle to a `Core` on its own thread. Clones share it. The thread stops when the last handle is dropped.
#[derive(Clone)]
pub struct CoreHandle {
    jobs: mpsc::Sender<Job>,
}

impl CoreHandle {
    pub fn spawn(mut core: Core) -> Self {
        let (jobs, inbox) = mpsc::channel::<Job>();
        thread::spawn(move || {
            for job in inbox {
                job(&mut core);
            }
        });
        Self { jobs }
    }

    /// Run `f` on the owning thread and wait for its result.
    pub fn call<R: Send + 'static>(&self, f: impl FnOnce(&mut Core) -> R + Send + 'static) -> Result<R, OwnerGone> {
        let (reply, result) = mpsc::sync_channel(1);
        let job: Job = Box::new(move |core| drop(reply.send(f(core))));
        self.jobs.send(job).map_err(|_| OwnerGone)?;
        result.recv().map_err(|_| OwnerGone)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_threads_share_one_core() {
        let core = CoreHandle::spawn(Core::new(64, 4).unwrap());
        let workers: Vec<_> = (0..8)
            .map(|_| {
                let core = core.clone();
                thread::spawn(move || {
                    for _ in 0..200 {
                        let seq = core.call(Core::create_seq).unwrap();
                        let plan = core.call(move |c| c.reserve(&[(seq, 20)])).unwrap().unwrap();
                        let fence = core.call(move |c| c.submit(plan.step)).unwrap().unwrap();
                        core.call(move |c| c.commit(plan.step)).unwrap().unwrap();
                        assert_eq!(core.call(move |c| c.free_seq(seq)).unwrap().unwrap().len(), 5);
                        // Fences pass in order, so retiring the latest is only right once its work is done: here, at once.
                        core.call(move |c| c.retire(fence)).unwrap().unwrap();
                        core.call(|c| c.check_invariants()).unwrap().unwrap();
                    }
                })
            })
            .collect();
        for w in workers {
            w.join().unwrap();
        }
        let left = core.call(|c| (c.free_pages(), c.num_sequences(), c.issued_fence())).unwrap();
        assert_eq!(left, (64, 0, 1600));
    }

    #[test]
    fn a_panicking_job_stops_the_owner_instead_of_exposing_a_broken_core() {
        let core = CoreHandle::spawn(Core::new(4, 4).unwrap());
        assert_eq!(core.call(|_| -> usize { panic!("job failed") }), Err(OwnerGone));
        assert_eq!(core.call(|c| c.free_pages()), Err(OwnerGone));
        assert!(!OwnerGone.to_string().is_empty());
    }
}
