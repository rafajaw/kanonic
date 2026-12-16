//! **Claim, dispute and verify through `kanonic-api` ALONE**. Every step is a `kanonic_api` path: the
//! models are loaded by it, the claims are made by its operator ([`operator::run_token_claim`]), the posts are admitted
//! by its checks, the game is played by its parties and ruled by a model holding only what the game names, and the
//! transcript is verified out of the game. The one other call is the test's INPUT: the fixture is prepared on disk.
//! [`the_test_names_no_other_crate`] holds the file to that.

use kanonic_api::game::{Game, Outcome, Phase, Target};
use kanonic_api::layout::{Node, TrenchDigests};
use kanonic_api::operator::{run_token_claim, run_token_claim_with, ClaimEvent, Drafter, Seed, TokenClaim};
use kanonic_api::play::{challenger_move, defender_reveal, evidence, target_of, trench_from, Held, Move};
use kanonic_api::posts::{replay_posts_kept, verify_request, PostStream};
use kanonic_api::{decode_post, decode_request, load_model, load_verifier_model, moves, spec_hash, transcript, AuthorizedStartRoots, Model, Needs, Start, VerifierPaths};

/// The embedder's pinned model root (the request binds whatever root the operator names; admission checks it).
const TRUSTED: [u8; 32] = [0x42; 32];
/// Six teacher-forced passes at K = 2: three trenches.
const PROMPT: [usize; 6] = [11, 220, 3071, 47, 905, 6];
const K: u64 = 2;

fn paths() -> VerifierPaths {
    // The test's input (the one call outside `kanonic_api`): the fixture, prepared on disk.
    let root = kanonic_dispute::honest::repo_root(); kanonic_dispute::honest::ensure_fixture(); // INPUT
    VerifierPaths { checkpoint: root.join("out/fixture-v4-1-packed") }
}

/// A claim made by the library's operator: its posts as published bytes (post 0 the request), and its kept trenches.
fn claim(model: &Model, seed: Option<Seed>) -> (Vec<u8>, Vec<Vec<u8>>, Vec<TrenchDigests>) {
    let c = TokenClaim {
        model_root: TRUSTED,
        prompt: PROMPT.to_vec(),
        generate: 0,
        max_output_tokens: 0,
        temperature_q12: 0,
        top_p_q16: 65536,
        client_nonce: [7; 32],
        state_commit_interval: K,
        check_every: 1,
        chunked_prefill: true,
        keep_trenches: true,
        snapshot_every: None,
        on_device: false,
        seed,
        draft: 0,
        trace_worker: true,
    };
    let (mut post0, mut posts, mut kept) = (Vec::new(), Vec::new(), Vec::new());
    let run = run_token_claim(model, model.new_state(), &c, &mut |e| match e {
        ClaimEvent::Request { bytes, .. } => post0 = bytes.to_vec(),
        ClaimEvent::Trench { bytes, kept: k, .. } => {
            posts.push(bytes.to_vec());
            kept.push(k.expect("kept").clone());
        }
        _ => {}
    })
    .expect("the claim runs");
    assert_eq!((run.posts.len(), run.tokens.len()), (3, PROMPT.len()), "the premise: three trenches over the prompt");
    (post0, posts, kept)
}

/// The posts admitted as an embedder admits them: post 0 by the request's check (the spec root, the pinned model root,
/// the empty start), each trench's post by the stream's.
fn admit(model: &Model, post0: &[u8], posts: &[Vec<u8>]) -> PostStream {
    let request = decode_request(post0).expect("post 0 parses");
    let empty = Start::empty(spec_hash(), TRUSTED, &model.cfg).state_root;
    verify_request(&request, &spec_hash(), &TRUSTED, &empty, &AuthorizedStartRoots::new(), model.cfg.vocab_size as u64).expect("post 0 is admitted");
    let mut stream = PostStream::new(request, model.cfg.eos_token_id, model.cfg.vocab_size as u64).expect("an admitted cadence");
    for bytes in posts {
        stream.accept(decode_post(bytes).expect("a post parses")).expect("a post is accepted");
    }
    assert!(stream.is_complete(), "the reply has ended");
    stream
}

/// A false claim (layer 1's mid digest forged in the pass behind position 3, kept as committed: a consistent cheater)
/// is convicted at that layer, by a referee holding one piece; the transcript replays to the same ruling. The honest
/// claim, challenged at the same trench, is refuted.
#[test]
fn claim_dispute_and_verify_through_the_api_alone() {
    let model = load_model(&paths()).expect("the whole model");
    let none = AuthorizedStartRoots::new();
    let start = model.new_state();
    let (h0, hposts, hkept) = claim(&model, None);
    let honest = admit(&model, &h0, &hposts);
    assert!(matches!(replay_posts_kept(&model, honest.request(), honest.posts(), &start), Ok(None)), "an honest claim is not disputed");

    let (f0, fposts, fkept) = claim(&model, Some(Seed::Mid(3)));
    let stream = admit(&model, &f0, &fposts);
    let own = replay_posts_kept(&model, stream.request(), stream.posts(), &start).expect("a replay").expect("the lie moves a root");
    let target = target_of(&own.divergence);
    assert_eq!(target, Target::Trench(2), "position 3 is trench 2's first pass");
    let mut g = Game::open(&stream, &TRUSTED, &model.cfg, &none, target).expect("the challenge opens");
    let mut record = transcript::encode_target(target).to_vec();
    let mut referee: Option<(Needs, Model)> = None;
    let outcome = loop {
        match g.phase() {
            Phase::AwaitReveal { node } => {
                let reveal = defender_reveal(&g, &fkept[1]).unwrap_or_else(|| panic!("the cheater's reveal of {node:?}"));
                let bytes = moves::encode_reveal(&reveal);
                g.reveal_bytes(&bytes).expect("the cheater's own digests recompute its root");
                record.extend_from_slice(&bytes);
            }
            Phase::Ruled(o) => break o,
            _ => match challenger_move(&g, &model, &own).expect("the challenger's move") {
                Move::Point(i) => {
                    g.point(i).expect("a point");
                    record.extend_from_slice(&transcript::encode_point(i));
                }
                Move::PointToken(p) => {
                    g.point_token(p).expect("a token finish");
                    record.extend_from_slice(&transcript::encode_token_finish(p));
                }
                Move::Evidence(e) => {
                    let bytes = moves::encode_evidence(g.cfg(), &e).expect("a party's own evidence is canonical");
                    let needs = Needs::from(g.needs().expect("evidence is awaited"));
                    let held = load_verifier_model(&paths(), &needs).expect("the referee's model");
                    g.submit_bytes(&held, &bytes).expect("the referee does not fail").expect("the evidence authenticates");
                    record.extend_from_slice(&bytes);
                    referee = Some((needs, held));
                }
            },
        }
    };
    let (needs, piece) = referee.expect("the game ended at evidence");
    assert_eq!(needs.layers, vec![1], "the rule is the forged layer's: {needs:?}");
    assert!(
        matches!(outcome, Outcome::Fraud { trench: 2, at: kanonic_api::game::At::Node(Node::Mid(_, 1)), .. }),
        "the false claim is convicted at layer 1's mid digest: {outcome:?}"
    );
    assert_eq!(transcript::verify(&stream, &TRUSTED, &model.cfg, &none, &piece, &record), Ok(Ok(outcome)), "the transcript replays to the game's ruling");
    assert!(matches!(transcript::verify(&stream, &TRUSTED, &model.cfg, &none, &piece, &record[..record.len() - 1]), Ok(Err(_))), "one byte short is void");

    // The honest claim at the same trench: its defender answers from its kept trench, and is refuted by nothing.
    let (at_start, digests) = trench_from(&model, &honest, 0, &start, 2).expect("the defender's replay");
    assert!(digests == hkept[1], "the operator's kept trench is the replay's");
    let prev = hkept[0].clone();
    let mut g = Game::open(&honest, &TRUSTED, &model.cfg, &none, Target::Trench(2)).expect("the challenge opens");
    let outcome = loop {
        match g.phase() {
            Phase::AwaitReveal { node } => {
                let reveal = defender_reveal(&g, &hkept[1]).unwrap_or_else(|| panic!("the defender's reveal of {node:?}"));
                g.reveal_bytes(&moves::encode_reveal(&reveal)).expect("a kept reveal recomputes the posted root");
            }
            Phase::AwaitPoint { .. } => g.point(0).expect("the first branch"),
            Phase::AwaitEvidence { at } => {
                let ev = evidence(&g, &model, &Held { start: &at_start, prev: &prev, digests: &digests }).unwrap_or_else(|| panic!("the defender's evidence at {at:?}"));
                let bytes = moves::encode_evidence(g.cfg(), &ev).expect("a party's own evidence is canonical");
                let held = load_verifier_model(&paths(), &Needs::from(g.needs().expect("evidence is awaited"))).expect("the referee's model");
                g.submit_bytes(&held, &bytes).expect("the referee does not fail").expect("the evidence authenticates");
            }
            Phase::Ruled(o) => break o,
        }
    };
    assert!(matches!(outcome, Outcome::Refuted { trench: 2, .. }), "the honest claim: {outcome:?}");
}

/// The file names no crate but `kanonic_api`, except on the one line marked as the test's INPUT (the fixture).
#[test]
fn the_test_names_no_other_crate() {
    let src = include_str!("operator.rs");
    let mut found = Vec::new();
    for (n, line) in src.lines().enumerate() {
        if line.trim_start().starts_with("//") || line.ends_with("// INPUT") {
            continue;
        }
        for (at, _) in line.match_indices("kanonic_") {
            let name: String = line[at..].chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
            if name != "kanonic_api" && line[at + name.len()..].starts_with("::") {
                found.push(format!("{}: {}", n + 1, line.trim()));
            }
        }
    }
    assert!(src.contains("use kanonic_api::operator::"), "the premise: the scan reads this file");
    assert!(found.is_empty(), "a path outside kanonic_api:\n{}", found.join("\n"));
}

/// **The per-pass trace hashed on a worker thread gives the posts and the kept trenches of the
/// in-step hashing**, over a decoded reply (its passes run one by one), with the prompt chunked and pass by pass. At
/// `K` = 4 over a 6-token prompt, the second trench holds two prompt passes and two decoded ones: the worker's digests
/// are taken back after the prefill's, in pass order.
#[test]
fn the_trace_on_a_worker_gives_the_same_posts() {
    let model = load_model(&paths()).expect("the whole model");
    let run = |worker: bool, chunked: bool| -> (Vec<u8>, Vec<Vec<u8>>, Vec<TrenchDigests>) {
        let c = TokenClaim {
            model_root: TRUSTED,
            prompt: PROMPT.to_vec(),
            generate: 6,
            max_output_tokens: 6,
            temperature_q12: 3277,
            top_p_q16: 58982,
            client_nonce: [9; 32],
            state_commit_interval: 4,
            check_every: 1,
            chunked_prefill: chunked,
            keep_trenches: true,
            snapshot_every: None,
            on_device: false,
            seed: None,
            draft: 0,
            trace_worker: worker,
        };
        let (mut post0, mut posts, mut kept) = (Vec::new(), Vec::new(), Vec::new());
        run_token_claim(&model, model.new_state(), &c, &mut |e| match e {
            ClaimEvent::Request { bytes, .. } => post0 = bytes.to_vec(),
            ClaimEvent::Trench { bytes, kept: k, .. } => {
                posts.push(bytes.to_vec());
                kept.push(k.expect("kept").clone());
            }
            _ => {}
        })
        .expect("the claim runs");
        (post0, posts, kept)
    };
    for chunked in [true, false] {
        let (on, off) = (run(true, chunked), run(false, chunked));
        assert!(off.1.len() >= 3, "the premise: three trenches or more ({})", off.1.len());
        assert!(on == off, "the posts and kept trenches are the in-step hashing's (the prompt chunked: {chunked})");
    }
}

/// A drafter that proposes a fixed reply (the one a plain run drew): every proposal right, as far as it goes.
struct Oracle(Vec<usize>);
impl Drafter for Oracle {
    fn propose(&mut self, tokens: &[usize], n: usize) -> Vec<usize> {
        self.0.iter().skip(tokens.len()).take(n).copied().collect()
    }
}

/// A drafter that proposes the oracle's tokens with one changed in each proposal (at a place that moves): a rejection
/// at every chunk, after a prefix that grows and shrinks.
struct Spoiled(Vec<usize>, usize);
impl Drafter for Spoiled {
    fn propose(&mut self, tokens: &[usize], n: usize) -> Vec<usize> {
        let mut v: Vec<usize> = self.0.iter().skip(tokens.len()).take(n).copied().collect();
        self.1 += 1;
        if !v.is_empty() {
            let at = self.1 % v.len();
            v[at] = (v[at] + 1) % 1000;
        }
        v
    }
}

/// A drafter with nothing in common with the reply (a counter's tokens).
struct Noise(usize);
impl Drafter for Noise {
    fn propose(&mut self, _tokens: &[usize], n: usize) -> Vec<usize> {
        (0..n).map(|_| {
            self.0 = (self.0 * 1103515245 + 12345) % 2147483648;
            self.0 % 900
        })
        .collect()
    }
}

/// **A drafted claim is the plain claim, byte for byte, whatever the drafter proposes.** The
/// plain run's posts, kept trenches, snapshots, reply and Sites against the same claim drafted by an oracle (every proposal kept), a
/// spoiled oracle (a rejection in every chunk) and noise (nothing kept), at K 1, 3 and 4, the prompt chunked and not,
/// with snapshots and without, decoding with the sampler.
#[test]
fn a_drafted_claim_is_the_plain_claim_whatever_the_drafter() {
    let model = load_model(&paths()).expect("the whole model");
    type Out = ((Vec<Vec<u8>>, Vec<TrenchDigests>, Vec<(usize, Vec<u8>)>, Vec<usize>, String), (usize, usize, usize));
    let run = |k: u64, chunked: bool, snaps: Option<u64>, draft: usize, drafter: Option<&mut dyn Drafter>| -> Out {
        let c = TokenClaim {
            model_root: TRUSTED,
            prompt: PROMPT.to_vec(),
            generate: 9,
            max_output_tokens: 9,
            temperature_q12: 3277,
            top_p_q16: 58982,
            client_nonce: [11; 32],
            state_commit_interval: k,
            check_every: 1,
            chunked_prefill: chunked,
            keep_trenches: true,
            snapshot_every: snaps,
            on_device: false,
            seed: None,
            draft,
            trace_worker: true,
        };
        let (mut posts, mut kept, mut snapshots) = (Vec::new(), Vec::new(), Vec::new());
        let r = run_token_claim_with(&model, model.new_state(), &c, drafter, &mut |e| match e {
            ClaimEvent::Request { bytes, .. } => posts.push(bytes.to_vec()),
            ClaimEvent::Trench { bytes, kept: kd, .. } => {
                posts.push(bytes.to_vec());
                kept.push(kd.expect("kept").clone());
            }
            ClaimEvent::Snapshot { position, state } => snapshots.push((position, state.serialize())),
            _ => {}
        })
        .expect("the claim runs");
        ((posts, kept, snapshots, r.tokens, format!("{:?}", r.sites)), (r.drafts_proposed, r.drafts_kept, r.draft_chunks))
    };
    let mut drafted_passes = 0usize;
    // Per drafter: (proposed, kept, chunks) over every case.
    let mut totals = [(0usize, 0usize, 0usize); 3];
    for k in [1u64, 3, 4] {
        for chunked in [true, false] {
            for snaps in [None, Some(2u64)] {
                let (plain, none) = run(k, chunked, snaps, 0, None);
                assert_eq!(none, (0, 0, 0), "the premise: no drafter, no draft");
                assert!(plain.3.len() > PROMPT.len() + 3, "the premise: a decoded reply ({} tokens)", plain.3.len());
                let reply = plain.3.clone();
                let mut drafters: Vec<(&str, Box<dyn Drafter>)> =
                    vec![("an oracle", Box::new(Oracle(reply.clone()))), ("a spoiled oracle", Box::new(Spoiled(reply.clone(), 0))), ("noise", Box::new(Noise(7)))];
                for (n, (what, d)) in drafters.iter_mut().enumerate() {
                    let (got, counts) = run(k, chunked, snaps, 5, Some(d.as_mut()));
                    assert!(got == plain, "K {k}, the prompt chunked {chunked}, snapshots {snaps:?}: the claim drafted by {what} is the plain claim");
                    totals[n] = (totals[n].0 + counts.0, totals[n].1 + counts.1, totals[n].2 + counts.2);
                    drafted_passes += 1;
                }
            }
        }
    }
    assert_eq!(drafted_passes, 36, "the premise: every case ran");
    // The drafting was TAKEN: the oracle's proposals all kept, the spoiled oracle's not, noise's almost never.
    let [(op, ok, oc), (sp, sk, sc), (np, nk, nc)] = totals;
    assert!(oc > 0 && op > 0 && ok == op, "the oracle: every proposal kept ({ok} of {op}, {oc} chunks)");
    assert!(sc > 0 && sk < sp, "the spoiled oracle: rejections ({sk} of {sp} kept, {sc} chunks)");
    assert!(nc > 0 && nk * 4 < np, "noise: almost nothing kept ({nk} of {np}, {nc} chunks)");
    eprintln!("P8 drafts: oracle {ok} of {op} kept in {oc} chunks; spoiled {sk} of {sp} in {sc}; noise {nk} of {np} in {nc}");
}
