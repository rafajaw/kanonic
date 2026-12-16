//! The facade alone admits the posts and rules on a game; the referee's model is loaded from the game's own answer;
//! the ruling path's source reads no file and opens no socket.
//!
//! The POSTS are made with the operator's own code (`kanonic_dispute::trace`): making them is its job. Every CHECK,
//! every MOVE and every RULING below goes through `kanonic_api` only.

use kanonic_api::game::{At, Game, Outcome, Phase, Target};
use kanonic_api::layout::{Node, TrenchDigests};
use kanonic_api::play::{challenger_move, defender_reveal, evidence, target_of, trench_from, Held, Move};
use kanonic_api::posts::{ops_root, replay_posts_kept, verify_request, PostError, PostStream, TrenchPost};
use kanonic_api::Refusal;
use kanonic_api::{
    decode_post, decode_request, encode_post, encode_request, load_verifier_model, moves, transcript, AuthorizedStartRoots, InferenceRequest,
    LayerHalf, Model, Needs, RequestError, Start, VerifierPaths,
};
use kanonic_dispute::honest::{ensure_fixture, load_model_rooted, repo_root, tokens_rooted};
use kanonic_dispute::state_tree::commit_state;
use kanonic_dispute::trace::step_traced_values;
use kanonic_machine::model::WeightFault;
use kanonic_machine::sites::Sites;
use kanonic_machine::state::State;

const TRUSTED: [u8; 32] = [0x42; 32];
/// The passes of every run, and its cadence: trenches of 2, 2 and 1 passes.
const N: usize = 5;
const K: u64 = 2;

/// An operator's run: its request, its posts as bytes, and the digests it keeps for each trench.
struct Posted {
    request: Vec<u8>,
    posts: Vec<Vec<u8>>,
    kept: Vec<TrenchDigests>,
}

/// The operator of `model`, teacher-forced over the first `N` fixture tokens (the whole stream is the input).
fn operate(model: &Model) -> Posted {
    let tokens = tokens_rooted()[..N].to_vec();
    let mut st = model.new_state();
    let request = InferenceRequest {
        start: Start { spec_root: kanonic_machine::spec::spec_hash(), model_root: TRUSTED, state_root: commit_state(&st).root },
        input_tokens: tokens.clone(),
        max_output_tokens: 0,
        temperature_q12: 0,
        top_p_q16: 65536,
        client_nonce: [7u8; 32],
        state_commit_interval: K,
    };
    let mut sites = Sites::new();
    let (mut posts, mut kept, mut traces) = (Vec::new(), Vec::new(), Vec::new());
    for (i, &tok) in tokens.iter().enumerate() {
        let (_, values) = step_traced_values(model, &mut st, tok, &mut sites);
        traces.push(values.digests());
        if (i as u64 + 1) % K == 0 || i + 1 == N {
            let roots: Vec<_> = traces.iter().map(|t| t.root()).collect();
            let post = TrenchPost { index: posts.len() as u64 + 1, tokens: Vec::new(), ops_root: ops_root(&roots, &commit_state(&st).root) };
            posts.push(encode_post(&post).expect("a post encodes"));
            let mut d = TrenchDigests::of_state(&st);
            d.traces = std::mem::take(&mut traces);
            kept.push(d);
        }
    }
    Posted { request: encode_request(&request).expect("a request encodes"), posts, kept }
}

/// The posts admitted as an embedder admits them: post 0 by the request's check, each trench's post by the stream's.
fn admit(model: &Model, posted: &Posted) -> PostStream {
    let request = decode_request(&posted.request).expect("post 0 parses");
    let empty = commit_state(&model.new_state()).root;
    verify_request(&request, &kanonic_machine::spec::spec_hash(), &TRUSTED, &empty, &AuthorizedStartRoots::new(), model.cfg.vocab_size as u64).expect("post 0 is admitted");
    let mut stream = PostStream::new(request, model.cfg.eos_token_id, model.cfg.vocab_size as u64).expect("an admitted cadence");
    for bytes in &posted.posts {
        stream.accept(decode_post(bytes).expect("a post parses")).expect("a post is accepted");
    }
    assert!(stream.is_complete(), "the reply has ended");
    stream
}

fn paths() -> VerifierPaths {
    ensure_fixture();
    VerifierPaths { checkpoint: repo_root().join(kanonic_machine::fixture::DIR) }
}

/// The operator whose layer 2 has one faulted attention weight.
fn faulted_operator(model: &Model) -> Posted {
    *model.fault.borrow_mut() = Some(WeightFault { tensor: "model.layers.2.self_attn.q_proj.weight".into(), row: 3, col: 5, delta: 900 });
    model.reset_fault_effect();
    let posted = operate(model);
    assert!(model.fault_effect().is_effective(), "the seed changed a value");
    *model.fault.borrow_mut() = None;
    posted
}

/// The posts' checks through the facade. An honest stream is admitted; other weights, another start, a post out of
/// order and a post after the end are refused, each with a hint naming a rule that failed; a truncated post does not
/// parse.
#[test]
fn the_facade_admits_the_posts() {
    let model = load_model_rooted();
    let honest = operate(&model);
    let stream = admit(&model, &honest);
    assert_eq!(stream.posts().len(), 3, "trenches of 2, 2 and 1 passes");
    let request = decode_request(&honest.request).expect("post 0 parses");
    let (spec, empty, vocab) = (kanonic_machine::spec::spec_hash(), commit_state(&model.new_state()).root, model.cfg.vocab_size as u64);
    let none = AuthorizedStartRoots::new();
    assert_eq!(verify_request(&request, &spec, &[0x43; 32], &empty, &none, vocab), Err(RequestError::ModelRoot.into()), "other weights");
    assert_eq!(verify_request(&request, &[0; 32], &TRUSTED, &empty, &none, vocab), Err(RequestError::SpecRoot.into()), "other rules");
    assert_eq!(
        verify_request(&request, &spec, &TRUSTED, &[0; 4], &none, vocab),
        Err(RequestError::StartRoot.into()),
        "a start that is neither the embedder's empty state nor an authorized one is refused"
    );
    // The same start, authorized: admitted.
    let mut set = AuthorizedStartRoots::new();
    set.add(request.start.root(), 0);
    assert_eq!(verify_request(&request, &spec, &TRUSTED, &[0; 4], &set, vocab), Ok(()));
    // The stream's order.
    let mut s = PostStream::new(request.clone(), model.cfg.eos_token_id, vocab).expect("an admitted cadence");
    let second = decode_post(&honest.posts[1]).expect("a post parses");
    // Post 2 first: the wrong index, and (judged as trench 1) perhaps the wrong count too: the hint names one of them.
    let r = s.accept(second);
    assert!(matches!(r, Err(Refusal { hint: PostError::Index { want: 1, got: 2 } | PostError::Count { index: 1, .. } })), "a post out of order: {r:?}");
    let mut s = admit(&model, &honest);
    let extra = TrenchPost { index: 4, tokens: Vec::new(), ops_root: [0; 32] };
    assert_eq!(s.accept(extra), Err(PostError::AfterEnd { index: 4 }.into()), "a post after the end");
    assert!(decode_post(&honest.posts[0][..honest.posts[0].len() - 1]).is_err(), "a truncated post");
    assert!(decode_request(&honest.request[..honest.request.len() - 1]).is_err(), "a truncated request");
}

/// A game through the facade alone. On an honest claim the library challenger disputes nothing, and a defender
/// that replays the posts (a SECOND model instance) refutes a forced challenge of the trench the faulted claim is
/// convicted in. On the weight-faulted claim the library challenger's own play ends at the faulted layer's attention,
/// and the ruling is made by a model holding ONLY what the game names. The game's transcript replays to the same
/// ruling under that model, and one byte short it rules nothing.
#[test]
fn a_game_through_the_facade() {
    let model = load_model_rooted();
    let defender = load_model_rooted();
    let start = model.new_state();
    let none = AuthorizedStartRoots::new();
    let honest = operate(&model);
    let honest_stream = admit(&model, &honest);
    assert!(matches!(replay_posts_kept(&model, honest_stream.request(), honest_stream.posts(), &start), Ok(None)), "an honest claim is not disputed");

    // The faulted claim, played by the library's challenger against the cheater's own kept digests.
    let faulted = faulted_operator(&model);
    let stream = admit(&model, &faulted);
    let own = replay_posts_kept(&model, stream.request(), stream.posts(), &start).expect("a replay").expect("the fault moves a root");
    let target = target_of(&own.divergence);
    let Target::Trench(j) = target else { panic!("a weight fault moves a root: {target:?}") };
    let mut g = Game::open(&stream, &TRUSTED, &model.cfg, &none, target).expect("the challenge opens");
    let mut record = transcript::encode_target(target).to_vec();
    let mut referee: Option<(Needs, Model)> = None;
    let outcome = loop {
        match g.phase() {
            Phase::AwaitReveal { node } => {
                let reveal = defender_reveal(&g, &faulted.kept[(j - 1) as usize]).unwrap_or_else(|| panic!("the cheater's reveal of {node:?}"));
                let bytes = moves::encode_reveal(&reveal);
                assert_eq!(Some(bytes.len()), g.reveal_len(), "a reveal's length is the game's derivation");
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
                    assert_eq!(Some(bytes.len() as u64), g.evidence_len(), "the evidence's length is the game's derivation");
                    // The referee: a model holding exactly what the game names.
                    let needs = Needs::from(g.needs().expect("evidence is awaited"));
                    let held = load_verifier_model(&paths(), &needs).expect("the referee's model");
                    g.submit_bytes(&held, &bytes).expect("the referee does not fail").expect("the evidence authenticates");
                    record.extend_from_slice(&bytes);
                    referee = Some((needs, held));
                }
            },
        }
    };
    let (needs, one_half) = referee.expect("the game ended at evidence");
    assert_eq!(needs, Needs { layers: vec![2], globals: kanonic_api::Globals::None, half: Some(LayerHalf::Attn) }, "the rule is the faulted layer's attention");
    assert!(!one_half.weights.tensors.contains_key("model.layers.2.post_attention_layernorm.weight"), "the attention half only");
    assert!(matches!(outcome, Outcome::Fraud { trench, at: At::Node(Node::Mid(_, 2)), what: "output" } if trench == j), "the false claim: {outcome:?}");

    // The game as one artifact, ruled by the same one-half model.
    assert_eq!(transcript::needs(&stream, &TRUSTED, &model.cfg, &none, &record).map(|r| r.map(Needs::from)), Ok(Ok(needs.clone())), "the transcript names the same piece");
    assert_eq!(transcript::verify(&stream, &TRUSTED, &model.cfg, &none, &one_half, &record), Ok(Ok(outcome)), "the transcript replays to the game's ruling");
    assert!(matches!(transcript::verify(&stream, &TRUSTED, &model.cfg, &none, &one_half, &record[..record.len() - 1]), Ok(Err(_))), "one byte short is void");
    assert!(matches!(transcript::verify(&honest_stream, &TRUSTED, &model.cfg, &none, &one_half, &record), Ok(Err(_))), "against other posts it is void");

    // The honest claim, challenged at the same trench by a challenger that takes the first branch of every node, and
    // defended by replay alone.
    let replayed = |t: u64| -> (State, TrenchDigests) { trench_from(&defender, &honest_stream, 0, &start, t).expect("the defender's replay") };
    let (at_start, digests) = replayed(j);
    let prev = if j == 1 { TrenchDigests::of_state(&at_start) } else { replayed(j - 1).1 };
    let mut g = Game::open(&honest_stream, &TRUSTED, &model.cfg, &none, Target::Trench(j)).expect("the challenge opens");
    let outcome = loop {
        match g.phase() {
            Phase::AwaitReveal { node } => {
                let reveal = defender_reveal(&g, &digests).unwrap_or_else(|| panic!("the defender's reveal of {node:?}"));
                g.reveal_bytes(&moves::encode_reveal(&reveal)).expect("a replayed reveal recomputes the posted root");
            }
            Phase::AwaitPoint { .. } => g.point(0).expect("the first branch"),
            Phase::AwaitEvidence { at } => {
                let ev = evidence(&g, &defender, &Held { start: &at_start, prev: &prev, digests: &digests }).unwrap_or_else(|| panic!("the defender's evidence at {at:?}"));
                let bytes = moves::encode_evidence(g.cfg(), &ev).expect("a party's own evidence is canonical");
                let held = load_verifier_model(&paths(), &Needs::from(g.needs().expect("evidence is awaited"))).expect("the referee's model");
                g.submit_bytes(&held, &bytes).expect("the referee does not fail").expect("the evidence authenticates");
            }
            Phase::Ruled(o) => break o,
        }
    };
    assert!(matches!(outcome, Outcome::Refuted { trench, .. } if trench == j), "the honest claim: {outcome:?}");
}

/// The ruling path's source (each module up to its test section) reads no file and opens no socket.
#[test]
fn the_ruling_path_reads_no_file_and_opens_no_socket() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../kanonic-dispute/src");
    let forbidden = ["std::fs", "File::", "std::net", "TcpStream", "read_to_string"];
    let mut scanned = 0usize;
    for m in ["request", "wire", "posts", "layout", "descent", "stage", "adjudicate", "game", "moves", "transcript", "play", "trace", "state_tree", "operator"] {
        let src = std::fs::read_to_string(dir.join(format!("{m}.rs"))).unwrap_or_else(|e| panic!("{m}.rs: {e}"));
        // The test section is the `mod` behind `#[cfg(test)]`. An item-level `#[cfg(test)]` before it (a test-only
        // helper) does not end the body: splitting at the first `#[cfg(test)]` scanned 100 lines of layout.rs (its
        // test-only thread-local) and, with the production-dead items gated, 27 of request.rs.
        let body = src.split("\n#[cfg(test)]\nmod ").next().expect("a body");
        assert!(body.lines().count() > 50, "{m}.rs: the scanned body is too short to mean anything");
        for (i, line) in body.lines().enumerate() {
            for f in forbidden {
                // A pattern counts as its own path segment (`File::open`, `fs::File::create`), never as the tail of a
                // longer name.
                let hit = line.match_indices(f).any(|(at, _)| !line[..at].ends_with(|c: char| c.is_alphanumeric() || c == '_'));
                assert!(!hit, "{m}.rs:{}: `{f}` on the ruling path: {line}", i + 1);
            }
        }
        scanned += body.lines().count();
    }
    eprintln!("{scanned} lines of the ruling path scanned, no file or socket access");
}

/// **The decision claim is the facade's too** (its request, admission and wire): the round trip and one admission
/// refusal, through the re-exports alone.
#[test]
fn the_decision_claims_surface_is_re_exported() {
    use kanonic_api::{decode_decision_request, encode_decision_request, verify_decision_request, AuthorizedStartRoots, DecisionRequest, Start};
    let start = Start { spec_root: [1; 32], model_root: [2; 32], state_root: [0u64; 4] };
    let r = DecisionRequest {
        start,
        input_tokens: vec![5],
        options: vec![7, 11],
        temperature_q12: 4096,
        client_nonce: [3; 32],
        state_commit_interval: 4,
    };
    let bytes = encode_decision_request(&r).expect("the decision request encodes");
    assert_eq!(decode_decision_request(&bytes), Ok(r.clone()), "and decodes to its fields");
    let none = AuthorizedStartRoots::new();
    assert_eq!(verify_decision_request(&r, &[1; 32], &[2; 32], &[0u64; 4], &none, 163_840), Ok(()), "the base request is admitted");
    let mut bad = r.clone();
    bad.options = vec![7, 7];
    assert!(verify_decision_request(&bad, &[1; 32], &[2; 32], &[0u64; 4], &none, 163_840).is_err(), "a repeated option is refused by name");
}
