//! The simulator must be quiet on the real core, loud on every planted bug, and exactly repeatable.

use pageforge_sim::{run, run_episode, Sabotage};

#[test]
fn the_core_survives_and_every_fault_fires() {
    let stats = run(1, 100_000, 4, Sabotage::None).unwrap_or_else(|f| panic!("{f:?}"));
    assert!(stats.steps >= 100_000);
    assert_eq!(stats.never_happened(), [""; 0]);
}

#[test]
fn every_planted_bug_is_caught_and_its_seed_replays_it() {
    for sabotage in Sabotage::ALL {
        let failure = run(1, 200_000, 4, sabotage).expect_err(&format!("{sabotage:?} went unnoticed"));
        let (again, log) = run_episode(failure.seed, sabotage, true);
        assert_eq!(again.unwrap_err(), failure, "{sabotage:?}");
        assert_eq!(run_episode(failure.seed, sabotage, true).1, log, "{sabotage:?}");
        assert!(!log.is_empty());
        // The same seed without the bug is clean, so it is the bug that was caught.
        run_episode(failure.seed, Sabotage::None, false).0.unwrap();
    }
}

#[test]
fn planted_bugs_are_caught_as_what_they_are() {
    // Reading another request's KV shows up as a wrong read, not as a crash somewhere else.
    for sabotage in [Sabotage::RetireAtSubmit, Sabotage::TrustPrefixHash, Sabotage::SkipPageCopy] {
        let failure = run(2, 200_000, 4, sabotage).unwrap_err();
        let caught = ["wrong read on page", "stale table", "token"].iter().any(|m| failure.message.starts_with(m));
        assert!(caught, "{sabotage:?}: {}", failure.message);
    }
}

#[test]
fn an_episode_depends_only_on_its_seed() {
    let (a, b) = (run_episode(7, Sabotage::None, true), run_episode(7, Sabotage::None, true));
    assert_eq!(a, b);
    assert_ne!(a.1, run_episode(8, Sabotage::None, true).1);
    assert_eq!(run_episode(7, Sabotage::None, false).0, a.0, "tracing must not change the run");
}
