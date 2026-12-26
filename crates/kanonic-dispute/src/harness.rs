//! **The tests' shared run**: the machine stepped over a prompt and then over its own draws, kept whole, and the
//! posts an operator of that run publishes. A test forges a run through its hooks (forced tokens, a perturbed state,
//! the machine's seed hooks) and then plays the library against it.

use crate::request::{InferenceRequest, Start};
use crate::honest::{repo_root, tokens_rooted};
use crate::posts::{ops_root, trench_passes, TrenchPost};
use crate::state_tree::commit_state;
use crate::trace::{step_traced_values, TraceDigests, TraceValues};
use kanonic_load::config::K3Config;
use kanonic_load::weights::{load_weights_with, LayerHalf, LoadOptions};
use kanonic_machine::lut::Luts;
use kanonic_machine::model::Model;
use kanonic_machine::sampler::sample;
use kanonic_machine::sites::Sites;
use kanonic_machine::state::State;

/// The model root the fixture runs are made and refereed under.
pub(crate) const TRUSTED: [u8; 32] = [0x42; 32];
/// The default prompt: two input tokens.
pub(crate) const PROMPT: usize = 2;
/// Every run's pass count.
pub(crate) const N: usize = 6;

/// One run of the machine: `N` passes over a prompt and the tokens drawn after it.
pub(crate) struct Run {
    pub(crate) request: InferenceRequest,
    /// Every consumed token: the input, then the drawn ids.
    pub(crate) tokens: Vec<usize>,
    /// One post per trench, as the operator of this run publishes them.
    pub(crate) posts: Vec<TrenchPost>,
    /// `states[t]`: the state after `t` passes (`states[0]` is the start).
    pub(crate) states: Vec<State>,
    /// `values[p]`: pass `p`'s trace values.
    pub(crate) values: Vec<TraceValues>,
    /// `leaves[p + 1]`: pass `p`'s trace digests (`leaves[0]` is empty).
    pub(crate) leaves: Vec<TraceDigests>,
}

/// The run from `start` at cadence `k`, with a prompt of `prompt` input tokens. `forced` replaces the draws by its own
/// tokens (an operator that posts them and computes on). `perturb(t, state)` changes the state after `t` passes before
/// anything commits it: a forged state, which the later passes run from.
pub(crate) fn run(model: &Model, start: State, forced: Option<&[usize]>, k: u64, prompt: usize, perturb: &dyn Fn(usize, &mut State)) -> Run {
    let toks = tokens_rooted();
    let request = InferenceRequest {
        start: Start { spec_root: kanonic_machine::spec::spec_hash(), model_root: TRUSTED, state_root: commit_state(&start).root },
        input_tokens: toks[..prompt].to_vec(),
        max_output_tokens: (N - prompt) as u64,
        temperature_q12: 4096,
        top_p_q16: 58982,
        client_nonce: [9u8; 32],
        state_commit_interval: k,
    };
    let (params, seed) = (request.sampler_params().expect("the sampler's fields"), request.sampler_seed());
    let mut tokens = request.input_tokens.clone();
    let mut st = start;
    let mut sites = Sites::new();
    let mut states = vec![st.clone()];
    let mut values = Vec::new();
    let mut leaves: Vec<TraceDigests> = vec![TraceDigests::default()];
    for i in 0..N {
        let (logits, vs) = step_traced_values(model, &mut st, tokens[i], &mut sites);
        perturb(i + 1, &mut st);
        if i + 1 < N && i + 1 >= prompt {
            // The request-local pass index is the sampler's counter (spec §7.2).
            tokens.push(match forced {
                Some(f) => f[i + 1],
                None => sample(&logits, &params, &seed, i as u64, &model.luts, &mut sites).expect("a harness pass is below 2^32").token,
            });
        }
        states.push(st.clone());
        leaves.push(vs.digests());
        values.push(vs);
    }
    let n = N as u64;
    let posts = (1..=n.div_ceil(k))
        .map(|j| {
            let passes = trench_passes(j, k, n);
            let roots: Vec<_> = passes.clone().map(|p| leaves[p as usize + 1].root()).collect();
            let ids = passes.clone().filter(|&p| p + 1 >= prompt as u64 && p + 1 < n).map(|p| tokens[p as usize + 1]).collect();
            TrenchPost { index: j, tokens: ids, ops_root: ops_root(&roots, &commit_state(&states[passes.end as usize]).root) }
        })
        .collect();
    Run { request, tokens, posts, states, values, leaves }
}

/// One piece of the model a referee may hold alone (the globals split by the rule that reads them).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Piece {
    /// The head: `lm_head`, `model.norm` and the final AttnRes pair, no embedding (a posted token, a score).
    Head,
    /// Row `t` of the embedding table and nothing else (the embedding rule of a pass that consumes token `t`).
    EmbedRow(usize),
    /// Layer `l`'s attention half.
    Attn(usize),
    /// Layer `l`'s FFN half.
    Ffn(usize),
}

/// Every piece of the model but the embedding rows: the head, then each layer's two halves.
pub(crate) fn pieces(model: &Model) -> Vec<Piece> {
    std::iter::once(Piece::Head).chain((0..model.cfg.num_hidden_layers).flat_map(|l| [Piece::Attn(l), Piece::Ffn(l)])).collect()
}

/// The fixture model holding exactly `piece`.
pub(crate) fn holding(piece: Piece) -> Model {
    use kanonic_load::weights::Globals;
    let (layers, globals, half) = match piece {
        Piece::Head => (Vec::new(), Globals::Head, None),
        Piece::EmbedRow(t) => (Vec::new(), Globals::EmbedRows([t].into()), None),
        Piece::Attn(l) => (vec![l], Globals::None, Some(LayerHalf::Attn)),
        Piece::Ffn(l) => (vec![l], Globals::None, Some(LayerHalf::Ffn)),
    };
    crate::honest::ensure_fixture();
    let ckpt = repo_root().join(kanonic_machine::fixture::DIR);
    let cfg = K3Config::from_file(&ckpt.join("config.json")).expect("the fixture's config");
    let opts = LoadOptions { layers: Some(layers.into_iter().collect()), globals, half, ..Default::default() };
    let weights = load_weights_with(&ckpt, &cfg, &opts).expect("a partial load");
    Model::new(cfg, weights, Luts::from_spec()).expect("a partial model")
}

/// What a party with the fixture on its disk and `cfg` as its config loads for a layer-by-layer replay.
pub(crate) fn piece_loader(cfg: &K3Config) -> impl Fn(&crate::by_layer::Piece) -> Result<Model, String> + '_ {
    crate::honest::ensure_fixture();
    let ckpt = repo_root().join(kanonic_machine::fixture::DIR);
    move |piece| Model::new(cfg.clone(), load_weights_with(&ckpt, cfg, &piece.options())?, Luts::from_spec())
}

/// A new empty directory, removed when dropped.
pub(crate) struct ScratchDir(pub(crate) std::path::PathBuf);

impl ScratchDir {
    pub(crate) fn new() -> ScratchDir {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("kanonic-by-layer-test-{}-{n}", std::process::id()));
        std::fs::create_dir(&dir).expect("a new directory");
        ScratchDir(dir)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
