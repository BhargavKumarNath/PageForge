use super::*;
use crate::pool::PAGE_VISITS;

const P: usize = 4;

fn core(pages: usize) -> Core {
    Core::new(pages, P).unwrap()
}

/// reserve, submit, commit. Returns the fence.
fn step(c: &mut Core, work: &[(SeqId, usize)]) -> Fence {
    let plan = c.reserve(work).unwrap();
    let fence = c.submit(plan.step).unwrap();
    c.commit(plan.step).unwrap();
    c.check_invariants().unwrap();
    fence
}

/// (free, quarantined, used)
fn pages(c: &Core) -> (usize, usize, usize) {
    c.check_invariants().unwrap();
    (c.free_pages(), c.quarantined_pages(), c.used_pages())
}

#[test]
fn a_committed_step_advances_length_and_table() {
    let mut c = core(8);
    let s = c.create_seq();
    let plan = c.reserve(&[(s, 6)]).unwrap();
    assert_eq!(plan.seqs, [PlannedSeq { seq: s, past_len: 0, n_new: 6, pages: vec![0, 1], after: 0 }]);
    assert_eq!(plan.copies, []);
    assert_eq!((c.seq_len(s), c.pages_for(s)), (Some(0), Some(&[][..])), "nothing visible before commit");
    assert_eq!(pages(&c), (6, 0, 2));
    c.submit(plan.step).unwrap();
    c.commit(plan.step).unwrap();
    assert_eq!((c.seq_len(s), c.pages_for(s)), (Some(6), Some(&[0, 1][..])));

    // Two free slots in the tail page, so 2 tokens need no page and a third does.
    let plan = c.reserve(&[(s, 2)]).unwrap();
    assert_eq!((plan.seqs[0].past_len, &plan.seqs[0].pages), (6, &vec![0, 1]));
    c.abort(plan.step).unwrap();
    assert_eq!(c.reserve(&[(s, 3)]).unwrap().seqs[0].pages, [0, 1, 2]);
}

#[test]
fn pages_needed_rounds_up() {
    let c = core(8);
    assert_eq!([0, 1, 4, 5, 8, 9].map(|n| c.pages_needed(n)), [0, 1, 1, 2, 2, 3]);
    assert_eq!((c.page_size(), c.total_pages()), (4, 8));
}

#[test]
fn configuration_is_validated() {
    assert_eq!(Core::new(4, 0).unwrap_err(), CoreError::InvalidConfig("page_size must be > 0"));
    assert_eq!(Core::new(0, 4).unwrap_err(), CoreError::InvalidConfig("n_pages must be > 0"));
}

// -- the four audited defects ----------------------------------------------------------------------------------------

/// Defect 1: a caller-chosen id could collide with an issued one. Ids now come only from here and are never reused.
#[test]
fn sequence_ids_are_never_reused() {
    let mut c = core(4);
    let a = c.create_seq();
    c.free_seq(a).unwrap();
    let b = c.create_seq();
    let f = c.fork_prefix(b, 0).unwrap();
    assert!(a != b && b != f && a != f);
    assert_eq!(c.reserve(&[(a, 1)]), Err(CoreError::UnknownSequence(a)));
}

/// Defect 2: a forward pass that failed part-way left some layers one token ahead.
#[test]
fn an_aborted_step_leaves_no_trace() {
    for submitted in [false, true] {
        let mut c = core(8);
        let s = c.create_seq();
        step(&mut c, &[(s, 6)]);
        let before = (c.seq_len(s), c.pages_for(s).unwrap().to_vec());
        let plan = c.reserve(&[(s, 7)]).unwrap();
        if submitted {
            c.submit(plan.step).unwrap();
        }
        c.abort(plan.step).unwrap();
        assert_eq!((c.seq_len(s), c.pages_for(s).unwrap().to_vec()), before);
        // The device may still be writing pages of a submitted step, so they wait for its fence.
        assert_eq!(pages(&c), if submitted { (4, 2, 2) } else { (6, 0, 2) });
        c.retire(c.issued_fence()).unwrap();
        assert_eq!(pages(&c), (6, 0, 2));
        assert_eq!(c.reserve(&[(s, 1)]).unwrap().seqs[0].past_len, 6, "the retry starts where the last commit ended");
    }
}

/// Defect 3: pages leaked. Whatever is open when sequences are freed, every page comes back.
#[test]
fn every_page_comes_back() {
    let mut c = core(16);
    let seqs: Vec<SeqId> = (0..3).map(|_| c.create_seq()).collect();
    step(&mut c, &[(seqs[0], 9), (seqs[1], 4)]);
    let fork = c.fork_prefix(seqs[0], 8).unwrap();
    let open = c.reserve(&[(seqs[0], 5), (seqs[2], 5)]).unwrap();
    for s in [seqs[0], seqs[1], seqs[2], fork] {
        c.free_seq(s).unwrap();
        c.check_invariants().unwrap();
    }
    c.abort(open.step).unwrap();
    c.retire(c.issued_fence()).unwrap();
    assert_eq!(pages(&c), (16, 0, 0));
    assert_eq!(c.num_sequences(), 0);
}

/// Defect 4: freeing n pages compared each with all others. Now each is visited once.
#[test]
fn free_does_linear_work() {
    for n in [1_000, 4_000] {
        let mut c = core(n);
        let s = c.create_seq();
        step(&mut c, &[(s, n * P)]);
        PAGE_VISITS.with(|v| v.set(0));
        c.free_seq(s).unwrap();
        assert_eq!(PAGE_VISITS.with(|v| v.get()), n);
    }
}

// -- reservation -----------------------------------------------------------------------------------------------------

#[test]
fn reserve_is_all_or_nothing_across_the_batch() {
    let mut c = core(4);
    let (a, b) = (c.create_seq(), c.create_seq());
    let err = c.reserve(&[(a, 8), (b, 12)]).unwrap_err();
    assert_eq!(err, CoreError::OutOfPages { requested: 5, free: 4, quarantined: 0 });
    assert_eq!(pages(&c), (4, 0, 0));
    assert_eq!(c.reserve(&[(a, 8), (b, 8)]).unwrap().step, 0, "the failed reservation used no step id");
}

#[test]
fn out_of_pages_reports_what_is_waiting_for_a_fence() {
    let mut c = core(4);
    let a = c.create_seq();
    let fence = step(&mut c, &[(a, 12)]);
    c.free_seq(a).unwrap();
    let b = c.create_seq();
    let want = CoreError::OutOfPages { requested: 2, free: 1, quarantined: 3 };
    assert_eq!(c.reserve(&[(b, 8)]), Err(want));
    c.retire(fence).unwrap();
    assert!(c.reserve(&[(b, 8)]).is_ok());
}

#[test]
fn absurd_requests_do_not_overflow() {
    let mut c = core(4);
    let (a, b, d) = (c.create_seq(), c.create_seq(), c.create_seq());
    step(&mut c, &[(a, 5)]);
    assert!(matches!(c.reserve(&[(a, usize::MAX)]), Err(CoreError::OutOfPages { .. })));
    let mut tiny = Core::new(4, 1).unwrap();
    let ids = [tiny.create_seq(), tiny.create_seq()];
    let err = tiny.reserve(&[(ids[0], usize::MAX), (ids[1], usize::MAX)]).unwrap_err();
    assert!(matches!(err, CoreError::OutOfPages { requested: usize::MAX, .. }));
    assert_eq!(pages(&c), (2, 0, 2));
    assert!(c.reserve(&[(b, 0), (d, 0)]).is_ok());
}

#[test]
fn a_sequence_is_in_at_most_one_open_step() {
    let mut c = core(8);
    let (a, b) = (c.create_seq(), c.create_seq());
    assert_eq!(c.reserve(&[(a, 1), (a, 1)]), Err(CoreError::SequenceBusy(a)));
    let plan = c.reserve(&[(a, 1)]).unwrap();
    assert_eq!(c.reserve(&[(b, 1), (a, 1)]), Err(CoreError::SequenceBusy(a)));
    assert!(c.reserve(&[(b, 1)]).is_ok(), "other sequences may run in a step of their own");
    c.abort(plan.step).unwrap();
    assert!(c.reserve(&[(a, 1)]).is_ok());
}

#[test]
fn steps_close_once_and_only_commit_after_submit() {
    let mut c = core(4);
    let a = c.create_seq();
    let id = c.reserve(&[(a, 1)]).unwrap().step;
    assert_eq!(c.commit(id), Err(CoreError::NotSubmitted(id)));
    assert_eq!(c.submit(id), Ok(1));
    assert_eq!(c.submit(id), Err(CoreError::AlreadySubmitted(id)));
    c.commit(id).unwrap();
    for result in [c.commit(id), c.abort(id), c.submit(id).map(drop)] {
        assert_eq!(result, Err(CoreError::UnknownStep(id)));
    }
}

// -- fences ----------------------------------------------------------------------------------------------------------

#[test]
fn pages_of_a_freed_sequence_wait_for_its_last_step_even_if_read_only() {
    let mut c = core(4);
    let a = c.create_seq();
    let write = step(&mut c, &[(a, 8)]);
    let read = step(&mut c, &[(a, 0)]);
    c.free_seq(a).unwrap();
    c.retire(write).unwrap();
    assert_eq!(pages(&c), (2, 2, 0));
    c.retire(read).unwrap();
    assert_eq!(pages(&c), (4, 0, 0));
}

#[test]
fn an_aborted_step_still_delays_reuse_of_what_it_read() {
    let mut c = core(4);
    let a = c.create_seq();
    let first = step(&mut c, &[(a, 4)]);
    let plan = c.reserve(&[(a, 1)]).unwrap();
    c.submit(plan.step).unwrap();
    c.abort(plan.step).unwrap();
    c.free_seq(a).unwrap();
    c.retire(first).unwrap();
    assert_eq!(pages(&c), (2, 2, 0));
}

#[test]
fn only_issued_fences_can_be_retired() {
    let mut c = core(4);
    let a = c.create_seq();
    assert_eq!(c.retire(1), Err(CoreError::UnknownFence(1)));
    assert_eq!(c.retire(0), Ok(()));
    let fence = step(&mut c, &[(a, 1)]);
    assert_eq!(c.issued_fence(), fence);
    assert_eq!(c.retire(fence), Ok(()));
}

// -- cancellation ----------------------------------------------------------------------------------------------------

#[test]
fn freeing_a_sequence_inside_a_step_waits_for_the_step() {
    for commit in [false, true] {
        let mut c = core(8);
        let (a, b) = (c.create_seq(), c.create_seq());
        step(&mut c, &[(a, 4), (b, 4)]);
        let plan = c.reserve(&[(a, 1), (b, 1)]).unwrap();
        assert_eq!(c.free_seq(a).unwrap(), [0]);
        assert_eq!(pages(&c), (4, 0, 4), "the open step still uses a's pages");
        assert_eq!((c.num_sequences(), c.seq_len(a), c.pages_for(a)), (1, None, None));
        assert_eq!(c.free_seq(a), Err(CoreError::UnknownSequence(a)));
        assert_eq!(c.fork_prefix(a, 0), Err(CoreError::UnknownSequence(a)));
        c.submit(plan.step).unwrap();
        if commit { c.commit(plan.step) } else { c.abort(plan.step) }.unwrap();
        assert_eq!(pages(&c), if commit { (4, 2, 2) } else { (4, 3, 1) });
        assert_eq!(c.seq_len(b), Some(if commit { 5 } else { 4 }));
    }
}

// -- sharing ---------------------------------------------------------------------------------------------------------

#[test]
fn a_shared_page_is_reused_only_after_every_holder_is_gone() {
    let mut c = core(4);
    let parent = c.create_seq();
    step(&mut c, &[(parent, 10)]);
    let child = c.fork_prefix(parent, 8).unwrap();
    assert_eq!((c.seq_len(child), c.pages_for(child)), (Some(8), Some(&[0, 1][..])));
    assert_eq!(pages(&c), (1, 0, 3), "sharing takes no pages");
    let last = step(&mut c, &[(child, 1)]);
    assert_eq!(c.pages_for(child), Some(&[0, 1, 3][..]), "the child writes to its own page");
    c.free_seq(child).unwrap();
    assert_eq!(pages(&c), (0, 1, 3));
    c.free_seq(parent).unwrap();
    // The parent's own last step was earlier, but the child read the shared pages under `last`.
    c.retire(last - 1).unwrap();
    assert_eq!(pages(&c), (1, 3, 0));
    c.retire(last).unwrap();
    assert_eq!(pages(&c), (4, 0, 0));
}

#[test]
fn only_committed_tokens_can_be_shared() {
    let mut c = core(8);
    let s = c.create_seq();
    step(&mut c, &[(s, 10)]);
    assert_eq!(c.fork_prefix(s, 11), Err(CoreError::InvalidPrefix { tokens: 11, committed: 10 }));
    let plan = c.reserve(&[(s, 6)]).unwrap();
    assert_eq!(c.fork_prefix(s, 12), Err(CoreError::InvalidPrefix { tokens: 12, committed: 10 }));
    assert_eq!(c.fork_prefix(s, 10), Err(CoreError::SequenceBusy(s)), "the step is writing that page");
    assert!(c.fork_prefix(s, 8).is_ok(), "nobody writes full pages");
    c.submit(plan.step).unwrap();
    c.commit(plan.step).unwrap();
    assert!(c.fork_prefix(s, 15).is_ok());
    c.check_invariants().unwrap();
}

#[test]
fn a_shared_tail_is_copied_before_it_is_written() {
    let mut c = core(6);
    let parent = c.create_seq();
    let written = step(&mut c, &[(parent, 6)]);
    let child = c.fork_prefix(parent, 6).unwrap();

    // Reading is free, and so is a page the child does not grow into.
    let plan = c.reserve(&[(child, 0)]).unwrap();
    assert_eq!((plan.copies, &plan.seqs[0].pages, plan.seqs[0].after), (vec![], &vec![0, 1], written));
    c.check_invariants().unwrap();
    c.abort(plan.step).unwrap();

    // Two tokens fit in the tail, the third needs a page of its own. The copy counts as a page too.
    let plan = c.reserve(&[(child, 3)]).unwrap();
    assert_eq!((&plan.copies, &plan.seqs[0].pages, plan.seqs[0].after), (&vec![(1, 2)], &vec![0, 2, 3], written));
    assert_eq!(pages(&c), (2, 0, 4));
    c.submit(plan.step).unwrap();
    c.abort(plan.step).unwrap();
    assert_eq!((c.pages_for(child), pages(&c)), (Some(&[0, 1][..]), (2, 2, 2)), "an abort keeps the shared page");

    let last = step(&mut c, &[(child, 1)]);
    assert_eq!((c.pages_for(child), c.pages_for(parent)), (Some(&[0, 4][..]), Some(&[0, 1][..])));
    assert_eq!((c.holders(0), c.holders(1)), (2, 1));

    // The parent is alone with its tail again, but the child's copy may still be reading it.
    let plan = c.reserve(&[(parent, 1)]).unwrap();
    assert_eq!((plan.copies, &plan.seqs[0].pages, plan.seqs[0].after), (vec![], &vec![0, 1], last));
}

#[test]
fn everyone_who_shares_a_tail_copies_it_and_then_it_is_free() {
    let mut c = core(5);
    let a = c.create_seq();
    step(&mut c, &[(a, 1)]);
    let b = c.fork_prefix(a, 1).unwrap();
    assert_eq!(
        c.reserve(&[(a, 4), (b, 8)]),
        Err(CoreError::OutOfPages { requested: 5, free: 4, quarantined: 0 }),
        "two copies and three new pages"
    );
    let last = step(&mut c, &[(a, 1), (b, 1)]);
    assert_eq!((c.pages_for(a), c.pages_for(b)), (Some(&[1][..]), Some(&[2][..])));
    assert_eq!(pages(&c), (2, 1, 2));
    c.retire(last).unwrap();
    assert_eq!(pages(&c), (3, 0, 2));
}

#[test]
fn a_page_taken_over_from_a_former_holder_waits_for_it() {
    let mut c = core(4);
    let parent = c.create_seq();
    step(&mut c, &[(parent, 2)]);
    let child = c.fork_prefix(parent, 1).unwrap();
    let last = {
        let plan = c.reserve(&[(parent, 0)]).unwrap(); // reads its second token
        let fence = c.submit(plan.step).unwrap();
        c.commit(plan.step).unwrap();
        fence
    };
    c.free_seq(parent).unwrap();
    // The child now overwrites that token in place.
    let plan = c.reserve(&[(child, 1)]).unwrap();
    assert_eq!((plan.copies, &plan.seqs[0].pages, plan.seqs[0].after), (vec![], &vec![0], last));
}

#[test]
fn pinned_pages_outlive_their_sequence_and_can_be_adopted() {
    let mut c = core(4);
    let s = c.create_seq();
    let written = step(&mut c, &[(s, 9)]);
    assert_eq!(c.pin(s, 2), Err(CoreError::InvalidPrefix { tokens: 12, committed: 9 }), "not full");
    assert_eq!(c.pin(s, usize::MAX).unwrap_err(), CoreError::InvalidPrefix { tokens: usize::MAX, committed: 9 });
    assert_eq!(c.pin(9, 0), Err(CoreError::UnknownSequence(9)));
    assert_eq!((c.pin(s, 0), c.pin(s, 1), c.pin(s, 1)), (Ok(true), Ok(true), Ok(false)));
    assert_eq!(c.holders(1), 2);
    c.free_seq(s).unwrap();
    assert_eq!(pages(&c), (1, 1, 2));

    assert_eq!(c.adopt(&[0, 2]), None);
    let heir = c.adopt(&[0, 1]).unwrap();
    assert_eq!((c.seq_len(heir), c.pages_for(heir), c.holders(1)), (Some(8), Some(&[0, 1][..]), 2));
    let plan = c.reserve(&[(heir, 1)]).unwrap();
    assert_eq!((plan.seqs[0].after, plan.copies), (written, vec![]));
    c.abort(plan.step).unwrap();

    assert!(c.unpin(0) && !c.unpin(0));
    c.free_seq(heir).unwrap();
    assert_eq!(pages(&c), (1, 2, 1));
    assert!(c.unpin(1));
    c.retire(written).unwrap();
    assert_eq!(pages(&c), (4, 0, 0));
}

#[test]
fn adopted_pages_wait_for_the_last_of_their_writers() {
    let mut c = core(8);
    let (a, b) = (c.create_seq(), c.create_seq());
    step(&mut c, &[(b, 8)]);
    let later = step(&mut c, &[(a, 4)]);
    c.pin(a, 0).unwrap();
    c.pin(b, 1).unwrap();
    let pages = [c.pages_for(a).unwrap()[0], c.pages_for(b).unwrap()[1]];
    let heir = c.adopt(&pages).unwrap();
    assert_eq!(c.reserve(&[(heir, 1)]).unwrap().seqs[0].after, later);
}

#[test]
fn table_entries_of_a_former_owner_carry_an_old_generation() {
    let mut c = core(1);
    let a = c.create_seq();
    step(&mut c, &[(a, 1)]);
    let old = c.generation(0);
    let last = c.issued_fence();
    c.free_seq(a).unwrap();
    c.retire(last).unwrap();
    let b = c.create_seq();
    step(&mut c, &[(b, 1)]);
    assert_eq!((c.pages_for(b), old, c.generation(0)), (Some(&[0][..]), 1, 2));
}

// -- reporting -------------------------------------------------------------------------------------------------------

#[test]
fn errors_name_what_went_wrong() {
    let cases = [
        (CoreError::OutOfPages { requested: 5, free: 1, quarantined: 2 }, "5, 1 free, 2 waiting"),
        (CoreError::UnknownSequence(7), "unknown sequence 7"),
        (CoreError::SequenceBusy(7), "sequence 7 is already"),
        (CoreError::UnknownStep(7), "unknown step 7"),
        (CoreError::NotSubmitted(7), "step 7 was not submitted"),
        (CoreError::AlreadySubmitted(7), "step 7 was already submitted"),
        (CoreError::UnknownFence(7), "fence 7"),
        (CoreError::InvalidPrefix { tokens: 3, committed: 9 }, "3 tokens: only 9 are"),
        (CoreError::InvalidConfig("why"), "why"),
    ];
    for (error, text) in cases {
        assert!(error.to_string().contains(text), "{error}");
    }
}

/// `check_invariants` guards the simulator and the property tests, so each of its complaints is provoked once.
#[test]
fn check_invariants_catches_each_kind_of_corruption() {
    type Corrupt = fn(&mut Core);
    let cases: [(&str, Corrupt); 10] = [
        ("has refcount", |c| c.seqs.get_mut(&0).unwrap().pages[0] = 7),
        ("pages for 9 tokens", |c| c.seqs.get_mut(&0).unwrap().len = 9),
        ("lists a page twice", |c| {
            c.pool.share(&[0], 0);
            c.pool.release(&[1], 0);
            c.seqs.get_mut(&0).unwrap().pages[1] = 0;
        }),
        ("writes a page that sequence 0 shares", |c| {
            c.reserve(&[(0, 1)]).unwrap();
            c.pool.share(&[1], 0);
            c.insert(Sequence { pages: vec![1], len: 1, ..Sequence::default() });
        }),
        ("has refcount", |c| assert!(c.pins.insert(0))),
        ("not released", |c| c.seqs.get_mut(&0).unwrap().closing = true),
        ("appears 0 times", |c| c.seqs.get_mut(&0).unwrap().step = Some(99)),
        ("appears 0 times", |c| c.seqs.get_mut(&0).unwrap().step = c.seqs[&1].step),
        ("not in it", |c| c.seqs.get_mut(&1).unwrap().step = None),
        ("not in it", |c| {
            let gone = Reservation { seq: 55, n_new: 1, replaces: None, new_pages: vec![] };
            c.steps.values_mut().next().unwrap().work.push(gone);
        }),
    ];
    for (complaint, corrupt) in cases {
        let mut c = core(8);
        let (a, b) = (c.create_seq(), c.create_seq());
        step(&mut c, &[(a, 6)]);
        c.reserve(&[(b, 1)]).unwrap();
        c.check_invariants().unwrap();
        corrupt(&mut c);
        let error = c.check_invariants().unwrap_err();
        assert!(error.contains(complaint), "wanted {complaint:?}, got {error:?}");
    }
}
