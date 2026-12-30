use super::*;

fn config() -> Config {
    Config {
        pages: 32,
        page_size: 2,
        slots: 4,
        max_tokens: 40,
        chunk: 4,
        reserve: 0,
        exact: false,
        swap_pages: 0,
        cost: Cost { page_copy: 1, prefill_token: 1, decode_token: 1 },
    }
}

fn scheduler(config: Config) -> Scheduler {
    Scheduler::new(config).unwrap()
}

fn work(s: &mut Scheduler) -> Work {
    let action = s.next();
    s.check_invariants().unwrap();
    match action {
        Action::Run(work) => work,
        other => panic!("expected work, got {other:?}"),
    }
}

/// The model of these tests: the token after `n` tokens is `100 + n`.
fn finish(s: &mut Scheduler, work: &Work) -> Vec<Finished> {
    let fence = s.submit(work.plan.step).unwrap();
    let sampled: Vec<Token> = work.rows.iter().map(|r| 100 + (r.start + r.n) as Token).collect();
    let finished = s.commit(work.plan.step, &sampled, &[]).unwrap();
    s.retire(fence).unwrap();
    s.check_invariants().unwrap();
    finished
}

/// `(kind, [(request, start, n, sample)])`
type Brief = (Kind, Vec<(RequestId, usize, usize, bool)>);

fn brief(work: &Work) -> Brief {
    (work.kind, work.rows.iter().map(|r| (r.request, r.start, r.n, r.sample)).collect())
}

fn step(s: &mut Scheduler) -> Brief {
    let work = work(s);
    finish(s, &work);
    brief(&work)
}

/// Run until nothing is left.
fn drain(s: &mut Scheduler) -> (Vec<Brief>, Vec<Finished>) {
    let (mut steps, mut done) = (Vec::new(), Vec::new());
    while s.next_is_not_idle() {
        let work = work(s);
        done.extend(finish(s, &work));
        steps.push(brief(&work));
        assert!(steps.len() < 1000, "no end in sight");
    }
    (steps, done)
}

impl Scheduler {
    fn next_is_not_idle(&self) -> bool {
        !self.requests.is_empty()
    }
}

use Kind::{Decode, Prefill, SwapIn, SwapOut};

// -- the order of things ---------------------------------------------------------------------------------------------

#[test]
fn prompts_go_in_chunks_with_decode_steps_in_between() {
    let mut s = scheduler(config());
    assert_eq!(s.next(), Action::Idle);
    assert_eq!(s.add(&[1; 6], 3, &[]), Ok(0));
    assert_eq!(s.add(&[2; 9], 2, &[]), Ok(1));
    let first = work(&mut s);
    assert_eq!(brief(&first), (Prefill, vec![(0, 0, 4, false)]));
    assert_eq!((&first.tokens, &first.entries), (&vec![1; 4], &vec![(0, 0, 0, 1), (0, 1, 1, 1)]));
    assert_eq!(finish(&mut s, &first), []);
    assert_eq!(s.queue(), (1, 1));

    let (steps, done) = drain(&mut s);
    assert_eq!(
        steps,
        [
            (Prefill, vec![(0, 4, 2, true)]),
            (Decode, vec![(0, 6, 1, true)]),
            (Prefill, vec![(1, 0, 4, false)]),
            (Decode, vec![(0, 7, 1, true)]),
            (Prefill, vec![(1, 4, 4, false)]),
            // The ninth token of the prompt is alone, so a decode step can take it.
            (Decode, vec![(1, 8, 1, true)]),
            (Decode, vec![(1, 9, 1, true)]),
        ]
    );
    let output = |request, output| Finished { request, output, failed: false };
    assert_eq!(done, [output(0, vec![106, 107, 108]), output(1, vec![109, 110])]);
    assert_eq!((s.next(), s.queue(), s.core().num_sequences()), (Action::Idle, (0, 0), 0));
}

#[test]
fn everyone_past_the_prompt_decodes_together() {
    let mut s = scheduler(config());
    for i in 0..3 {
        s.add(&[i, 9], 9, &[]).unwrap();
    }
    let mut steps: Vec<Brief> = (0..5).map(|_| step(&mut s)).collect();
    let (rows, prefills): (Vec<_>, Vec<_>) = steps.drain(..).partition(|(kind, _)| *kind == Decode);
    assert_eq!(prefills.len(), 3);
    assert_eq!(rows.last().unwrap().1.len(), 2);
    let all = work(&mut s);
    assert_eq!(all.rows.iter().map(|r| (r.request, r.slot)).collect::<Vec<_>>(), [(0, 0), (1, 1), (2, 2)]);
    assert_eq!(all.tokens, [104, 103, 102]);
}

#[test]
fn a_stop_token_ends_a_request_and_is_part_of_its_output() {
    let mut s = scheduler(config());
    s.add(&[1, 2], 9, &[104, 7]).unwrap();
    // A stop token in the prompt means nothing.
    s.add(&[7, 7], 1, &[7]).unwrap();
    let (_, done) = drain(&mut s);
    let outputs: Vec<_> = done.into_iter().map(|f| (f.request, f.output)).collect();
    assert_eq!(outputs, [(1, vec![102]), (0, vec![102, 103, 104])]);
}

#[test]
fn one_prompt_at_a_time() {
    let mut s = scheduler(config());
    s.add(&[1; 6], 1, &[]).unwrap();
    s.add(&[2; 6], 1, &[]).unwrap();
    let first = work(&mut s);
    assert_eq!((s.next(), s.queue()), (Action::Wait, (1, 1)));
    finish(&mut s, &first);
    assert_eq!(step(&mut s), (Prefill, vec![(0, 4, 2, true)]));
}

#[test]
fn slots_limit_how_many_run() {
    let mut s = scheduler(Config { slots: 2, ..config() });
    for i in 0..3 {
        s.add(&[i, i], 3, &[]).unwrap();
    }
    for _ in 0..3 {
        step(&mut s);
    }
    assert_eq!(s.queue(), (2, 1));
    let (_, done) = drain(&mut s);
    assert_eq!(done.iter().map(|f| f.request).collect::<Vec<_>>(), [0, 1, 2]);
}

#[test]
fn requests_that_can_never_run_are_refused() {
    let mut s = scheduler(Config { pages: 4, max_tokens: 9, ..config() });
    assert_eq!(s.add(&[], 1, &[]), Err(RequestError::EmptyPrompt));
    assert_eq!(s.add(&[1], 0, &[]), Err(RequestError::NothingToGenerate));
    assert_eq!(s.add(&[1; 5], 4, &[]), Err(RequestError::TooLong { tokens: 9, limit: 8 }));
    assert_eq!(s.add(&[1; 5], usize::MAX, &[]), Err(RequestError::TooLong { tokens: usize::MAX, limit: 8 }));
    assert_eq!(s.add(&[1; 5], 3, &[]), Ok(0));
    let mut s = scheduler(Config { max_tokens: 6, ..config() });
    assert_eq!(s.add(&[1; 5], 2, &[]), Err(RequestError::TooLong { tokens: 7, limit: 6 }));
    let texts =
        [RequestError::EmptyPrompt, RequestError::NothingToGenerate, RequestError::TooLong { tokens: 7, limit: 6 }];
    for (error, text) in texts.iter().zip(["prompt is empty", "max_new", "need 7 tokens, the limit is 6"]) {
        assert!(error.to_string().contains(text), "{error}");
    }
}

#[test]
fn configuration_is_validated() {
    let bad = [
        (Config { pages: 0, ..config() }, "n_pages"),
        (Config { page_size: 0, ..config() }, "page_size"),
        (Config { slots: 0, ..config() }, "slots"),
        (Config { max_tokens: 0, ..config() }, "max_tokens"),
        (Config { chunk: 0, ..config() }, "multiple"),
        (Config { chunk: 3, ..config() }, "multiple"),
    ];
    for (config, text) in bad {
        let error = Scheduler::new(config).unwrap_err().to_string();
        assert!(error.contains(text), "{error}");
    }
    assert_eq!(scheduler(config()).config(), &config());
}

// -- sharing ---------------------------------------------------------------------------------------------------------

#[test]
fn a_cached_prefix_is_used_after_its_request_is_gone() {
    let mut s = scheduler(config());
    s.add(&[1, 2, 3, 4, 5], 1, &[]).unwrap();
    drain(&mut s);
    s.add(&[1, 2, 3, 4, 5, 6, 7], 1, &[]).unwrap();
    let next = work(&mut s);
    // Tokens 0..4 are in pages 0 and 1. The device gets the whole table of the slot again.
    assert_eq!(brief(&next), (Prefill, vec![(1, 4, 3, true)]));
    assert_eq!(next.entries.iter().map(|e| (e.1, e.2)).collect::<Vec<_>>(), [(0, 0), (1, 1), (2, 3), (3, 4)]);
    assert_eq!(s.counters().shared_tokens, 4);
    finish(&mut s, &next);
    assert_eq!(s.drop_cache(), 3);
    assert_eq!(s.core().free_pages(), 32);
}

#[test]
fn equal_prompts_share_the_page_they_end_in() {
    let mut s = scheduler(config());
    for _ in 0..2 {
        s.add(&[1, 2, 3], 4, &[]).unwrap();
    }
    assert_eq!(step(&mut s), (Prefill, vec![(0, 0, 3, true)]));
    // The second one has only its last token left. It joins the next decode step, or the one after it.
    assert_eq!(step(&mut s), (Decode, vec![(0, 3, 1, true)]));
    let both = work(&mut s);
    assert_eq!(brief(&both), (Decode, vec![(0, 4, 1, true), (1, 2, 1, true)]));
    assert_eq!((both.tokens.as_slice(), s.counters().shared_tokens), (&[104, 3][..], 2));
    finish(&mut s, &both);

    // Sharing inside a page: the first request holds [1, 2, 3, 103], so [1, 2, 3, 9] can use three tokens of it.
    s.add(&[1, 2, 3, 9], 1, &[]).unwrap();
    let mut next = work(&mut s);
    while next.rows.len() < 3 {
        finish(&mut s, &next);
        next = work(&mut s);
    }
    let page = s.core().pages_for(0).unwrap()[1];
    assert_eq!((next.rows[2].start, next.plan.copies.iter().map(|c| c.0).collect::<Vec<_>>()), (3, vec![page]));
}

#[test]
fn a_page_that_is_being_written_is_not_shared() {
    let mut s = scheduler(config());
    s.add(&[1, 2, 3], 4, &[]).unwrap();
    step(&mut s);
    s.add(&[1, 2, 3], 4, &[]).unwrap();
    let first = work(&mut s); // writes token 3, next to token 2 in page 1
    assert_eq!(brief(&first), (Decode, vec![(0, 3, 1, true)]));
    let second = work(&mut s);
    assert_eq!(brief(&second), (Decode, vec![(1, 2, 1, true)]));
    assert_eq!((second.plan.copies, second.plan.seqs[0].pages[0]), (vec![], 0));
}

#[test]
fn exact_requests_share_only_whole_chunks_of_prompt() {
    let mut s = scheduler(Config { exact: true, ..config() });
    s.add(&[1, 1, 1, 1, 1, 1, 1], 2, &[]).unwrap();
    assert_eq!(step(&mut s), (Prefill, vec![(0, 0, 4, false)]));
    s.add(&[1, 1, 1, 1, 1, 1, 1], 2, &[]).unwrap();
    assert_eq!(step(&mut s), (Prefill, vec![(0, 4, 3, true)]));
    assert_eq!(step(&mut s), (Decode, vec![(0, 7, 1, true)]));
    // Three pages could be shared, but only two make a chunk. A last token alone is still a prefill step.
    assert_eq!(step(&mut s), (Prefill, vec![(1, 4, 3, true)]));
    assert_eq!(s.counters().shared_tokens, 4);
    s.add(&[1, 1, 1, 1, 9], 1, &[]).unwrap();
    s.add(&[1, 1, 1, 1], 1, &[]).unwrap();
    let (steps, _) = drain(&mut s);
    assert_eq!(steps[1..], [(Prefill, vec![(2, 4, 1, true)]), (Prefill, vec![(3, 0, 4, true)])]);
    // Generated tokens, and the prompt tokens of an unfinished chunk, are not in the cache.
    assert_eq!(s.drop_cache(), 2);
}

#[test]
fn exact_requests_publish_every_whole_chunk() {
    let mut s = scheduler(Config { exact: true, ..config() });
    s.add(&[1; 13], 1, &[]).unwrap();
    drain(&mut s);
    assert_eq!(s.drop_cache(), 6);
}

#[test]
fn a_prefix_is_hashed_again_only_when_a_page_fills_up() {
    use crate::prefix::HASHED_TOKENS;
    let mut s = scheduler(config());
    s.add(&[1; 5], 20, &[]).unwrap();
    let mut hashed = Vec::new();
    for _ in 0..6 {
        HASHED_TOKENS.set(0);
        step(&mut s);
        hashed.push(HASHED_TOKENS.get());
    }
    // Two prefill steps up to 4 and 5 tokens, then one token at a time. The first step also looks for a prefix.
    assert_eq!(hashed, [2 + 4, 0, 6, 0, 8, 0]);
}

#[test]
fn sharing_stops_at_the_last_whole_unit() {
    // Seven of the eight tokens can be shared: three pages, but only one chunk.
    for (exact, start) in [(false, 6), (true, 4)] {
        let mut s = scheduler(Config { exact, ..config() });
        s.add(&[1; 8], 1, &[]).unwrap();
        drain(&mut s);
        s.add(&[1; 8], 1, &[]).unwrap();
        let next = work(&mut s);
        assert_eq!((next.kind, next.rows[0].start, next.rows[0].n), (Prefill, start, 8 - start));
        assert_eq!(next.plan.seqs[0].pages.len(), 4);
        assert_eq!(s.counters().shared_tokens, start as u64);
    }
    // Request 0 holds five tokens and is writing its third page.
    let mut s = scheduler(config());
    s.sabotage_index(0, false); // no help from the index
    s.add(&[1, 1, 1, 1, 1], 3, &[]).unwrap();
    s.add(&[1, 1, 1, 1, 1, 2, 2], 1, &[]).unwrap();
    while s.core().seq_len(0) != Some(5) {
        step(&mut s);
    }
    assert_eq!(s.queue(), (1, 1));
    s.decoded_last = false;
    assert_eq!(brief(&work(&mut s)), (Decode, vec![(0, 5, 1, true)]));
    assert_eq!(brief(&work(&mut s)), (Prefill, vec![(1, 4, 3, true)]));
}

#[test]
fn a_replaced_table_entry_is_sent_once() {
    let mut s = scheduler(Config { page_size: 8, chunk: 8, ..config() });
    for _ in 0..2 {
        s.add(&[1, 2, 3], 20, &[]).unwrap();
    }
    let mut sent = Vec::new();
    while s.next_is_not_idle() {
        let next = work(&mut s);
        sent.extend(next.entries.iter().copied());
        finish(&mut s, &next);
    }
    // Slot 1 starts with its own copy of the shared page, then grows by one page at a time. Slot 0 has to copy that page
    // too, after the device knew about it.
    let indices = |slot| sent.iter().filter(|e| e.0 == slot).map(|e| e.1).collect::<Vec<_>>();
    assert_eq!((indices(0), indices(1)), (vec![0, 0, 1, 2], vec![0, 1, 2]));
}

#[test]
fn collisions_are_counted() {
    let mut s = scheduler(config());
    s.sabotage_index(0, false);
    s.add(&[1, 1], 1, &[]).unwrap();
    s.add(&[2, 2, 2], 1, &[]).unwrap();
    drain(&mut s);
    assert!(s.counters().hash_collisions > 0);
    assert_eq!(s.counters().shared_tokens, 0);
}

// -- room ------------------------------------------------------------------------------------------------------------

#[test]
fn a_request_starts_only_with_room_to_spare() {
    // Request 0 has 3 of the 8 pages after its first decode step. A prompt needs room for one more token.
    for (reserve, prompt, starts) in
        [(0, 9, true), (0, 10, false), (1, 7, true), (1, 8, false), (4, 1, true), (5, 1, false)]
    {
        let mut s = scheduler(Config { pages: 8, reserve, ..config() });
        s.add(&[1; 4], 5, &[]).unwrap();
        s.add(&vec![2; prompt], 1, &[]).unwrap();
        step(&mut s);
        step(&mut s);
        assert_eq!(s.core().free_pages(), 5);
        s.next();
        assert_eq!(s.queue(), if starts { (2, 0) } else { (1, 1) }, "{reserve} {prompt}");
        s.check_invariants().unwrap();
    }
    // The reserve is for each of those running.
    for (reserve, starts) in [(1, true), (2, false)] {
        let mut s = scheduler(Config { pages: 9, reserve, ..config() });
        for i in 0..2 {
            s.add(&[i; 4], 5, &[]).unwrap();
        }
        while s.queue().0 < 2 || s.idle()[1].2 > 0 {
            step(&mut s);
        }
        assert_eq!(s.core().free_pages(), 4);
        s.add(&[2], 1, &[]).unwrap();
        s.decoded_last = true;
        s.next();
        assert_eq!(s.queue().0 == 3, starts, "{reserve}");
    }
    // Nobody else to spare pages for.
    let mut s = scheduler(Config { pages: 4, reserve: 9, ..config() });
    s.add(&[1; 7], 1, &[]).unwrap();
    assert_eq!(drain(&mut s).1.len(), 1);
}

#[test]
fn pages_that_will_be_free_count_as_room() {
    for (hold_fence, prompt, starts) in [(false, 9, true), (false, 10, false), (true, 9, true), (true, 10, false)] {
        let mut s = scheduler(Config { pages: 7, ..config() });
        s.add(&[1; 6], 1, &[]).unwrap();
        s.add(&[2; 3], 4, &[]).unwrap();
        s.add(&vec![3; prompt], 1, &[]).unwrap();
        // Request 0 leaves 3 cached pages, request 1 holds 2, and 2 are free. That is room for 5 pages.
        step(&mut s);
        step(&mut s);
        step(&mut s);
        assert_eq!((s.core().free_pages(), s.index.evictable(&s.core)), (2, 3));
        if hold_fence {
            // Now the 3 pages are neither free nor cached, but behind a fence.
            let read = s.core.adopt(&s.index.clone().lookup(2, &[1; 6])).unwrap();
            let plan = s.core.reserve(&[(read, 0)]).unwrap();
            s.core.submit(plan.step).unwrap();
            s.core.commit(plan.step).unwrap();
            s.core.free_seq(read).unwrap();
            s.drop_cache();
            assert_eq!((s.core().free_pages(), s.core().quarantined_pages()), (2, 3));
        }
        s.decoded_last = true;
        s.next();
        assert_eq!(s.queue(), if starts { (2, 0) } else { (1, 1) }, "{hold_fence} {prompt}");
    }
}

#[test]
fn evicts_no_more_than_it_needs() {
    let mut s = scheduler(Config { pages: 6, chunk: 8, ..config() });
    s.add(&[1; 8], 1, &[]).unwrap();
    drain(&mut s);
    s.add(&[2; 6], 1, &[]).unwrap();
    let next = work(&mut s);
    assert_eq!((next.plan.seqs[0].pages.len(), s.counters().evicted_pages), (3, 1));
}

#[test]
fn a_shared_tail_needs_room_for_its_copy() {
    // Request 1 shares 5 tokens and needs 4 pages for 8, of which it can only keep the first two.
    for (pages, starts) in [(4, false), (5, true)] {
        let mut s = scheduler(Config { pages, ..config() });
        s.add(&[1, 2, 3, 4, 5], 3, &[]).unwrap();
        s.add(&[1, 2, 3, 4, 5, 6, 7], 1, &[]).unwrap();
        step(&mut s);
        step(&mut s);
        assert_eq!(s.core().used_pages(), 3);
        s.next();
        assert_eq!(s.queue().0 == 2, starts, "{pages} pages");
    }
}

#[test]
fn cached_pages_go_before_requests_do() {
    let mut s = scheduler(Config { pages: 4, ..config() });
    s.add(&[1; 4], 1, &[]).unwrap();
    drain(&mut s);
    assert_eq!(s.core().free_pages(), 2);
    s.add(&[2; 5], 3, &[]).unwrap();
    let (_, done) = drain(&mut s);
    assert_eq!((done[0].output.len(), s.counters().evicted_pages, s.counters().recomputed), (3, 2, 0));
}

/// Two requests that fill the pool of 6 pages: 0 has 6 tokens in it, 1 has 5, and 0 needs another page now.
fn crowded(config: Config) -> Scheduler {
    let mut s = scheduler(Config { pages: 6, ..config });
    s.add(&[1; 4], 6, &[]).unwrap();
    s.add(&[2; 4], 6, &[]).unwrap();
    assert_eq!(step(&mut s), (Prefill, vec![(0, 0, 4, true)]));
    assert_eq!(step(&mut s), (Decode, vec![(0, 4, 1, true)]));
    assert_eq!(step(&mut s), (Prefill, vec![(1, 0, 4, true)]));
    assert_eq!(step(&mut s), (Decode, vec![(0, 5, 1, true), (1, 4, 1, true)]));
    assert_eq!((s.core().free_pages(), s.queue()), (0, (2, 0)));
    s
}

#[test]
fn the_newest_request_makes_room_and_is_computed_again() {
    let mut s = crowded(config());
    // Request 1 is the newest, so it goes. Its full pages stay cached until they are needed.
    assert_eq!(step(&mut s), (Decode, vec![(0, 6, 1, true)]));
    assert_eq!((s.counters().recomputed, s.queue()), (1, (1, 1)));
    let (steps, done) = drain(&mut s);
    // It comes back when there is room, with its prompt and the two tokens it had. One page of it is still there.
    let back = steps.iter().position(|(_, rows)| rows[0].0 == 1).unwrap();
    assert!(steps[..back].iter().all(|(_, rows)| rows.len() == 1));
    assert_eq!(steps[back], (Prefill, vec![(1, 2, 2, false)]));
    assert_eq!(done.iter().map(|f| f.output.len()).collect::<Vec<_>>(), [6, 6]);
}

#[test]
fn an_exact_request_replays_its_output_token_by_token() {
    let mut s = scheduler(Config { exact: true, pages: 7, ..config() });
    s.add(&[1; 2], 12, &[]).unwrap();
    s.add(&[2; 5], 6, &[]).unwrap();
    let (steps, done) = drain(&mut s);
    assert_eq!(s.counters().recomputed, 1);
    let mine: Vec<_> =
        steps.iter().filter_map(|(kind, rows)| Some((*kind, *rows.iter().find(|r| r.0 == 1)?))).collect();
    let again = mine.iter().rposition(|(kind, r)| *kind == Prefill && r.1 == 0).unwrap();
    assert!(again > 0);
    let replay: Vec<_> = mine[again..].iter().map(|&(kind, (_, start, n, sample))| (kind, start, n, sample)).collect();
    // The last chunk of the prompt gives a token that is already known, and so do the first decode steps.
    let known = 5 + mine[..again].iter().filter(|(_, r)| r.3).count();
    assert_eq!(replay[..2], [(Prefill, 0, 4, false), (Prefill, 4, 1, known == 5)]);
    for (i, &(kind, start, n, sample)) in replay[2..].iter().enumerate() {
        assert_eq!((kind, start, n, sample), (Decode, 5 + i, 1, 6 + i >= known));
    }
    assert!(known > 6, "nothing was replayed");
    let outputs: Vec<_> = done.iter().map(|f| f.output.clone()).collect();
    assert_eq!(outputs, [(102..114).collect::<Vec<_>>(), (105..111).collect()]);
}

#[test]
fn swaps_when_that_is_cheaper() {
    // Request 1 holds 5 tokens in 3 pages: 6 page copies against 5 prefill tokens.
    let cases = [
        (4, 5, 3, true),
        (5, 6, 3, false), // no gain
        (4, 5, 2, false), // no room in host memory
    ];
    for (page_copy, prefill_token, swap_pages, swaps) in cases {
        let cost = Cost { page_copy, prefill_token, decode_token: 0 };
        let mut s = crowded(Config { swap_pages, cost, ..config() });
        let first = work(&mut s);
        if !swaps {
            assert_eq!((first.kind, s.counters().recomputed, s.swapped_pages()), (Decode, 1, 0));
            continue;
        }
        assert_eq!((brief(&first), first.tokens.len()), ((SwapOut, vec![(1, 5, 0, false)]), 0));
        assert_eq!(s.swapped_pages(), 3);
        assert_eq!(s.next(), Action::Wait, "its pages are on their way, so nobody else has to leave");
        finish(&mut s, &first);
        assert_eq!((s.queue(), s.swapped_pages()), ((1, 1), 3));
        assert_eq!(step(&mut s), (Decode, vec![(0, 6, 1, true)]), "whoever needed the pages goes first");
        let (steps, done) = drain(&mut s);
        let back = steps.iter().position(|(kind, _)| *kind == SwapIn).unwrap();
        assert_eq!(steps[back].1, [(1, 0, 5, false)]);
        assert_eq!(steps[back + 1], (Decode, vec![(1, 5, 1, true)]));
        assert_eq!(done.iter().map(|f| f.output.len()).collect::<Vec<_>>(), [6, 6]);
        let c = s.counters();
        assert_eq!((c.swapped_out, c.swapped_in, c.recomputed, s.swapped_pages()), (1, 1, 0, 0));
    }
}

#[test]
fn the_cost_of_computing_again_depends_on_what_stays() {
    let cost = Cost { page_copy: 9, prefill_token: 11, decode_token: 3 };
    let mut s = scheduler(Config { swap_pages: 99, cost, ..config() });
    s.add(&[1; 6], 4, &[]).unwrap();
    s.add(&[1, 1, 1, 1, 2, 2, 2, 2], 4, &[]).unwrap();
    while s.queue().1 > 0 || s.idle().len() < 2 || s.idle()[1].2 > 0 {
        step(&mut s);
    }
    // Request 1 holds 8 tokens in 4 pages and shares the first 2 with request 0. A swap costs 72, the rest of its
    // tokens 44, and all of them 88.
    let mut t = s.clone();
    assert!(matches!(t.preempt(1, 8), Room::Retry));
    let mut t = s.clone();
    t.set_cost(Cost { prefill_token: 21, ..cost });
    assert!(matches!(t.preempt(1, 8), Room::Run(_)));
    t = s.clone();
    t.cancel(0);
    assert!(matches!(t.preempt(1, 8), Room::Run(_)), "cached pages may be evicted");

    // With `exact`, generated tokens are replayed at the decode price.
    let mut s = scheduler(Config { swap_pages: 99, exact: true, cost, ..config() });
    s.add(&[1; 4], 9, &[]).unwrap();
    for _ in 0..5 {
        step(&mut s);
    }
    // 4 pages: 72 for a swap, 4 * 11 + 4 * 3 = 56 to compute again.
    assert!(matches!(s.clone().preempt(0, 8), Room::Retry));
    s.set_cost(Cost { decode_token: 10, ..cost });
    assert!(matches!(s.clone().preempt(0, 8), Room::Run(_)));
}

#[test]
fn a_failed_swap_is_not_repeated() {
    let cost = Cost { page_copy: 0, prefill_token: 5, decode_token: 5 };
    // Out: the request keeps its place, and is computed again instead.
    let mut s = crowded(Config { swap_pages: 9, cost, ..config() });
    let out = work(&mut s);
    assert_eq!(out.kind, SwapOut);
    s.abort(out.plan.step).unwrap();
    assert_eq!((s.queue(), s.swapped_pages()), ((2, 0), 0));
    assert_eq!(step(&mut s).0, Decode);
    assert_eq!((s.counters().recomputed, s.counters().swapped_out), (1, 0));

    // In: the copy is given up.
    let mut s = crowded(Config { swap_pages: 9, cost, ..config() });
    let back = loop {
        let next = work(&mut s);
        if next.kind == SwapIn {
            break next;
        }
        finish(&mut s, &next);
    };
    assert_eq!(s.swapped_pages(), 3);
    s.abort(back.plan.step).unwrap();
    assert_eq!((s.queue(), s.swapped_pages(), s.counters().recomputed), ((0, 1), 0, 1));
    let (steps, done) = drain(&mut s);
    assert_eq!((&steps[0], done[0].output.len()), (&(Prefill, vec![(1, 0, 4, false)]), 6));
    assert_eq!(s.counters().swapped_in, 0);
}

// -- when things go wrong --------------------------------------------------------------------------------------------

#[test]
fn an_aborted_step_is_run_again_and_its_table_is_sent_again() {
    let mut s = scheduler(config());
    s.add(&[1; 3], 3, &[]).unwrap();
    let first = work(&mut s);
    s.abort(first.plan.step).unwrap();
    s.check_invariants().unwrap();
    let again = work(&mut s);
    assert_eq!(brief(&first), brief(&again));
    assert_eq!(again.entries.iter().map(|e| e.1).collect::<Vec<_>>(), [0, 1]);
    finish(&mut s, &again);
    let next = work(&mut s);
    assert_eq!(next.entries, []);
    s.abort(next.plan.step).unwrap();
    assert_eq!(work(&mut s).entries, again.entries);
}

#[test]
fn a_fault_ends_only_its_own_request() {
    let mut s = scheduler(config());
    for i in 0..2 {
        s.add(&[i; 2], 5, &[]).unwrap();
    }
    while s.idle().len() < 2 {
        step(&mut s);
    }
    let both = work(&mut s);
    assert_eq!(both.rows.len(), 2);
    s.submit(both.plan.step).unwrap();
    let done = s.commit(both.plan.step, &[55, 66], &[0]).unwrap();
    assert_eq!((done.len(), done[0].request, done[0].failed), (1, 0, true));
    assert!(!done[0].output.contains(&55), "a token from a broken table is worth nothing");
    s.check_invariants().unwrap();
    let (_, done) = drain(&mut s);
    assert_eq!((done[0].request, done[0].output.len(), done[0].output[1]), (1, 5, 66));
}

#[test]
fn requests_can_be_cancelled_at_any_time() {
    let mut s = crowded(Config { swap_pages: 9, cost: Cost { prefill_token: 9, ..Cost::default() }, ..config() });
    assert!(!s.cancel(7));
    let waiting = s.add(&[3; 2], 2, &[]).unwrap();
    assert!(s.cancel(waiting) && !s.cancel(waiting));
    let out = work(&mut s);
    assert_eq!((out.kind, s.swapped_pages()), (SwapOut, 3));
    assert!(s.cancel(1));
    s.check_invariants().unwrap();
    assert_eq!(s.swapped_pages(), 3, "the copy is still being written");
    finish(&mut s, &out);
    assert_eq!((s.swapped_pages(), s.counters().swapped_out), (0, 0));

    let decode = work(&mut s);
    assert!(s.cancel(0));
    assert_eq!((s.next(), s.core().num_sequences()), (Action::Idle, 0));
    assert_eq!(finish(&mut s, &decode), []);
    s.drop_cache();
    assert_eq!(s.core().free_pages(), 6);
}

#[test]
fn steps_close_once() {
    let mut s = scheduler(config());
    s.add(&[1; 3], 3, &[]).unwrap();
    let first = work(&mut s);
    let id = first.plan.step;
    assert_eq!(s.commit(id, &[], &[]), Err(CoreError::InvalidConfig("commit needs one token per row")));
    assert_eq!(s.commit(id, &[5], &[]), Err(CoreError::NotSubmitted(id)));
    assert_eq!(s.next(), Action::Wait, "its only request is busy");
    finish(&mut s, &first);
    assert_eq!(s.commit(id, &[5], &[]), Err(CoreError::UnknownStep(id)));
    assert_eq!((s.abort(id), s.submit(id)), (Err(CoreError::UnknownStep(id)), Err(CoreError::UnknownStep(id))));
    assert_eq!(s.retire(9), Err(CoreError::UnknownFence(9)));
}

#[test]
fn pages_behind_a_fence_are_waited_for_and_nobody_is_preempted() {
    let mut s = crowded(config());
    let gone = s.add(&[3; 2], 2, &[]).unwrap();
    s.cancel(gone);
    // Make request 1 leave a page behind a fence that has not passed.
    let next = work(&mut s);
    s.submit(next.plan.step).unwrap();
    s.commit(next.plan.step, &[0], &[]).unwrap();
    let before = s.counters();
    s.cancel(0);
    s.drop_cache();
    assert_eq!((s.core().free_pages(), s.core().quarantined_pages()), (2, 4));
    s.add(&[4; 9], 2, &[]).unwrap();
    // Request 1 starts, and finds too few free pages after two chunks.
    let mut waited = false;
    for _ in 0..9 {
        match s.next() {
            Action::Run(work) => {
                let fence = s.submit(work.plan.step).unwrap();
                s.commit(work.plan.step, &vec![0; work.rows.len()], &[]).unwrap();
                assert!(fence > 0);
            }
            Action::Wait => waited = true,
            Action::Idle => break,
        }
    }
    assert!(waited);
    assert_eq!(s.counters().recomputed, before.recomputed);
    let fence = s.core().issued_fence();
    s.retire(fence).unwrap();
    assert!(matches!(s.next(), Action::Run(_)));
}

/// Three requests of two pages each, in a pool of six. Each needs a third page for its next token.
fn three_abreast(config: Config) -> Scheduler {
    let mut s = scheduler(Config { pages: 6, ..config });
    for i in 0..3 {
        let id = s.add(&[i; 4], 3, &[]).unwrap();
        let seq = s.core.create_seq();
        let plan = s.core.reserve(&[(seq, 4)]).unwrap();
        let fence = s.core.submit(plan.step).unwrap();
        s.core.commit(plan.step).unwrap();
        s.core.retire(fence).unwrap();
        s.requests.get_mut(&id).unwrap().tokens.push(9);
        s.set_state(id, State::Running { seq, slot: id as usize, busy: false });
    }
    s.check_invariants().unwrap();
    s
}

#[test]
fn one_request_leaves_at_a_time() {
    let cost = Cost { page_copy: 0, ..config().cost };
    let mut s = three_abreast(Config { swap_pages: 9, cost, ..config() });
    let out = work(&mut s);
    assert_eq!(brief(&out), (SwapOut, vec![(2, 4, 0, false)]));
    assert_eq!((s.next(), s.queue()), (Action::Wait, (3, 0)));
    // Its two pages are behind a fence now. That is enough for the other two.
    s.submit(out.plan.step).unwrap();
    s.commit(out.plan.step, &[], &[]).unwrap();
    assert_eq!((s.next(), s.queue()), (Action::Wait, (2, 1)));
    s.retire(1 + 3).unwrap();
    assert_eq!(brief(&work(&mut s)), (Decode, vec![(0, 4, 1, true), (1, 4, 1, true)]));
}

#[test]
fn nobody_starts_while_the_oldest_waits_for_a_fence() {
    let cost = Cost { page_copy: 0, ..config().cost };
    let mut s = three_abreast(Config { swap_pages: 9, cost, ..config() });
    let out = work(&mut s);
    s.submit(out.plan.step).unwrap();
    s.commit(out.plan.step, &[], &[]).unwrap();
    assert!(s.cancel(2));
    // The two pages behind the fence would do for this one, but requests 0 and 1 need both.
    s.add(&[7, 7], 1, &[]).unwrap();
    assert_eq!((s.next(), s.queue()), (Action::Wait, (2, 1)));
}

#[test]
fn a_request_does_not_make_room_for_itself() {
    let mut s = three_abreast(config());
    // Requests 1 and 2 are busy. Request 0 has to wait for them, and it keeps its pages.
    for id in 1..3 {
        let seq = s.running(id).unwrap().0;
        let plan = s.core.reserve(&[(seq, 0)]).unwrap();
        s.run(SwapIn, &[(id, 4, 0)], plan);
    }
    assert_eq!((s.next(), s.queue()), (Action::Wait, (3, 0)));
    assert_eq!(s.counters().recomputed, 0);
}

/// `check_invariants` guards the simulator, so each of its own complaints is provoked once.
/// Found by the simulator (replay 12527612639102971270). An older request can come back behind a newer one: it lost its
/// place while the newer one was in an open step. Then neither had a page to go on, and each waited for the other.
#[test]
fn a_newer_request_out_of_pages_does_not_hold_up_an_older_prompt() {
    let mut s = scheduler(Config { pages: 6, ..config() });
    for (id, held) in [(0, 4), (1, 8)] {
        assert_eq!(s.add(&[id; 8], 3, &[]), Ok(RequestId::from(id)));
        let seq = s.core.create_seq();
        let plan = s.core.reserve(&[(seq, held)]).unwrap();
        let fence = s.core.submit(plan.step).unwrap();
        s.core.commit(plan.step).unwrap();
        s.core.retire(fence).unwrap();
        s.set_state(RequestId::from(id), State::Running { seq, slot: id as usize, busy: false });
    }
    s.requests.get_mut(&1).unwrap().tokens.push(9);
    s.check_invariants().unwrap();
    assert_eq!(step(&mut s), (Prefill, vec![(0, 4, 4, true)]));
    let (_, done) = drain(&mut s);
    assert_eq!(done.iter().map(|f| (f.request, f.output.len())).collect::<Vec<_>>(), [(0, 3), (1, 3)]);
}

#[test]
fn check_invariants_catches_each_kind_of_corruption() {
    type Corrupt = fn(&mut Scheduler);
    let cases: [(&str, Corrupt); 7] = [
        ("in 0 open steps", |s| s.open.clear()),
        ("nothing left to compute", |s| s.requests.get_mut(&1).unwrap().tokens.truncate(1)),
        ("share a slot", |s| {
            let State::Running { slot, .. } = &mut s.requests.get_mut(&1).unwrap().state else { panic!() };
            *slot = 0;
        }),
        ("without a request", |s| assert_eq!(s.core.create_seq(), 2)),
        ("more in host memory", |s| s.requests.get_mut(&2).unwrap().state = State::Swapped { len: 3 }),
        ("pinned pages", |s| s.index = PrefixIndex::new()),
        ("pinned pages", |s| assert!(s.core.unpin(0))),
    ];
    for (complaint, corrupt) in cases {
        let mut s = scheduler(config());
        for i in 0..3 {
            s.add(&[i; 2], 5, &[]).unwrap();
        }
        for _ in 0..3 {
            step(&mut s);
        }
        let busy = work(&mut s);
        assert_eq!(busy.rows.len(), 2);
        assert_eq!(s.queue(), (2, 1));
        corrupt(&mut s);
        let error = s.check_invariants().unwrap_err();
        assert!(error.contains(complaint), "wanted {complaint:?}, got {error:?}");
    }
}
