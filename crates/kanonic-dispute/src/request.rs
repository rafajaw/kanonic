//! **The request and the start** (spec §8.4): what a claim answers, committable by the client BEFORE the inference.
//!
//! ```text
//! start   = record(START, [spec_root, model_root, state_root(start state)])
//! request = record(INFERENCE_REQUEST, [start, tokens(input), max_output_tokens, temperature_q12 (τ × 4096, 0 =
//!           greedy), top_p_q16, client_nonce, state_commit_interval])
//! ```
//!
//! The request is post 0 of a claim (`crate::posts`). Its root binds the rules (the spec root), the weights (the model
//! root) and the state the run starts from, and the sampler's seed is derived from it: never carried, never chosen by
//! the operator.

pub use kanonic_machine::sampler::SamplerParams;
use kanonic_tree::merkle::DIGEST;
use kanonic_tree::rules::{self, from_words, Digest as Bytes32};

/// A 32-byte digest as four u64 words, little-endian.
pub(crate) fn bytes32_to_words(b: &[u8; 32]) -> [u64; DIGEST] {
    let mut out = [0u64; DIGEST];
    for (i, w) in out.iter_mut().enumerate() {
        *w = u64::from_le_bytes(b[i * 8..(i + 1) * 8].try_into().unwrap());
    }
    out
}

/// The inverse of [`bytes32_to_words`]: a digest as the 32 bytes the wire writes, the form a digest is printed in
/// (spec §8.4).
#[cfg(test)]
pub(crate) fn digest_bytes(d: &[u64; DIGEST]) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (i, w) in d.iter().enumerate() {
        out[i * 8..(i + 1) * 8].copy_from_slice(&w.to_le_bytes());
    }
    out
}

/// The tokenizer's four MEDIA tokens, refused in a request's input. Anchored to K3.1's own `tokenizer_config.json`
/// (rev `d9e99b0`, BLAKE3 `1ffbbbb6…`; the opt-in test `tests/control_tokens.rs` reads it): 163602 `<|media_begin|>`,
/// 163603 `<|media_content|>`, 163604 `<|media_end|>`, 163605 `<|media_pad|>` (`config.json` `media_placeholder_token_id`).
/// The fixture shares the vocabulary (163,840). The four are [`K31_CONTROL_TOKENS`]' `Media` entries.
pub const MEDIA_TOKENS: [usize; 4] = [163_602, 163_603, 163_604, 163_605];

/// The 256 control-token slots of K3.1's vocabulary, `163_584 .. 163_840`: the ids after the 163,584 base (BPE) tokens,
/// named by `tokenizer_config.json` (`added_tokens_decoder`) or, unnamed, `<|reserved_token_N|>`.
pub const K31_CONTROL_RANGE: std::ops::Range<u64> = 163_584..163_840;

/// What a control token is, by the model's OFFICIAL sources (Kimi K3.1 Pro's `tokenizer_config.json`, `config.json`,
/// `generation_config.json`, `encoding_k3.py` and `kimi_k3_vision_processing.py`, at revision `d9e99b0`; unchanged at
/// `80aff65` but for the encoder's merging of plain-text parts).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ControlKind {
    /// The model's stop token (`config.json` `eos_token_id`): the chat template ends every message with it, and a reply
    /// ends at the first one drawn (spec §7.3). In a prompt it ends nothing.
    Stop,
    /// The chat template's markup (`encoding_k3.py`): `<|open|>tag attributes<|sep|>` opens a tag and
    /// `<|close|>tag<|sep|>` closes it (`message`, `think`, `response`, `tools`, `call`, `argument`, `json`).
    Markup,
    /// An image: `<|media_begin|>image {W}x{H}<|media_content|><|media_pad|><|media_end|>`
    /// (`kimi_k3_vision_processing.py`). Refused in a request's input: K3-Q has no media path (spec §7.4).
    Media,
    /// Declared by `tokenizer_config.json` and used by NO official code that builds a prompt.
    Declared,
}

/// One named control token of K3.1.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ControlToken {
    pub id: u64,
    pub name: &'static str,
    pub kind: ControlKind,
}

/// **K3.1's 16 named control tokens** (`tokenizer_config.json`'s `added_tokens_decoder`; the other 240 slots of
/// [`K31_CONTROL_RANGE`] are unnamed). The core gives one a meaning, the stop token (a reply's end), and refuses one
/// kind in a request's input, the media tokens; every other is an ordinary id to it. Whether a token may appear in a
/// prompt is the requester's choice, and a consumer that builds requests from people's text gates it with
/// [`get_first_control_token`] (SECURITY_CONSIDERATIONS.md §5, duty 16).
pub const K31_CONTROL_TOKENS: [ControlToken; 16] = [
    ControlToken { id: 163_584, name: "[BOS]", kind: ControlKind::Declared },
    ControlToken { id: 163_585, name: "[EOS]", kind: ControlKind::Declared },
    ControlToken { id: 163_586, name: "<|end_of_msg|>", kind: ControlKind::Stop },
    ControlToken { id: 163_587, name: "<|open|>", kind: ControlKind::Markup },
    ControlToken { id: 163_588, name: "<|close|>", kind: ControlKind::Markup },
    ControlToken { id: 163_589, name: "<|sep|>", kind: ControlKind::Markup },
    ControlToken { id: 163_590, name: "[start_header_id]", kind: ControlKind::Declared },
    ControlToken { id: 163_591, name: "[end_header_id]", kind: ControlKind::Declared },
    ControlToken { id: 163_593, name: "[EOT]", kind: ControlKind::Declared },
    ControlToken { id: 163_602, name: "<|media_begin|>", kind: ControlKind::Media },
    ControlToken { id: 163_603, name: "<|media_content|>", kind: ControlKind::Media },
    ControlToken { id: 163_604, name: "<|media_end|>", kind: ControlKind::Media },
    ControlToken { id: 163_605, name: "<|media_pad|>", kind: ControlKind::Media },
    ControlToken { id: 163_649, name: "<osagent_mode>", kind: ControlKind::Declared },
    ControlToken { id: 163_838, name: "[UNK]", kind: ControlKind::Declared },
    ControlToken { id: 163_839, name: "[PAD]", kind: ControlKind::Declared },
];

/// The ids the chat template itself emits around messages (`encoding_k3.py`): the stop token and the three markup
/// tokens. For a consumer whose request is a template rendered segment by segment by trusted code, the allowlist that
/// admits the template and nothing else (no media, no declared or reserved token).
pub const K31_TEMPLATE_TOKENS: [u64; 4] = [163_586, 163_587, 163_588, 163_589];

/// Whether `id` is one of K3.1's 256 control-token slots ([`K31_CONTROL_RANGE`]), named or reserved.
pub fn is_control_token<T: Copy + TryInto<u64>>(id: T) -> bool {
    id.try_into().is_ok_and(|v| K31_CONTROL_RANGE.contains(&v))
}

/// **The gate, an ALLOWLIST**: the first id of `ids` that is a control token ([`is_control_token`]) and is not in
/// `allowed`, with its position; `None` when there is none. Default deny: every control token the caller did not list
/// is caught, the 240 unnamed ones and any a later revision names included. `allowed = &[]` for text a person, a tool
/// or a document wrote; [`K31_TEMPLATE_TOKENS`] for a template rendered by trusted code. A helper, not an admission
/// rule: the core admits every control token but the media ones (the requester's choice).
pub fn get_first_control_token<T: Copy + PartialEq + TryInto<u64>>(ids: &[T], allowed: &[T]) -> Option<(usize, T)> {
    ids.iter().enumerate().find(|&(_, &t)| is_control_token(t) && !allowed.contains(&t)).map(|(i, &t)| (i, t))
}

/// [`get_first_control_token`] as a yes/no: whether `ids` holds any control token outside `allowed`.
pub fn has_control_tokens<T: Copy + PartialEq + TryInto<u64>>(ids: &[T], allowed: &[T]) -> bool {
    get_first_control_token(ids, allowed).is_some()
}

/// The largest cadence K a request may name (spec §8.4, rule 3). Any K from 1 to it is valid, a power of two or not. A
/// dispute's attention rule replays up to K passes of one layer half.
pub const MAX_STATE_COMMIT_INTERVAL: u64 = 1024;

/// A failing rule of a request's admission (`crate::posts::verify_request`, [`verify_decision_request`]): a refusal's
/// HINT (`crate::refusal::Refusal`; spec §8.4, §8.8).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RequestError {
    /// The request's spec root is not the rules the verifier holds.
    SpecRoot,
    /// The request's model root is not the checkpoint the verifier holds.
    ModelRoot,
    /// The request's start is neither the empty state nor one of the verifier's authorized start roots: a run begun
    /// from another state, for example a hidden prompt carried in the recurrent state.
    StartRoot,
    /// The cadence K is outside `1 ..= MAX_STATE_COMMIT_INTERVAL`.
    Cadence,
    /// The sampler parameters are outside their ranges (`SamplerParams::from_request`).
    Sampler,
    /// No input token: no pass would produce the first output token.
    EmptyInput,
    /// More input tokens than the wire's bound (`crate::wire::MAX_CLAIM_POSITIONS`, 2^24): a request no post can carry,
    /// refused by typed admission too, so the library and the wire admit the same requests (spec §8.4, rule 6).
    InputTooLong { got: u64 },
    /// A media token in the input (`MEDIA_TOKENS`): the first such position and its id.
    MediaToken { position: u64, id: u64 },
    /// An input token at or past the vocabulary of the verifier's model (`vocab_size`): the first such position and
    /// its id.
    TokenOutOfVocab { position: u64, id: u64 },
    /// A decision's options: fewer than 2 or more than 8 (spec §8.8).
    OptionsCount { got: u64 },
    /// Two options name the same token: the second option's index and its id.
    OptionRepeat { index: u64, id: u64 },
    /// An option at or past the verifier's vocabulary: its option index and id.
    OptionOutOfVocab { index: u64, id: u64 },
}

/// THE START: which rules, which weights, which state. The empty start is computable by anyone; an authorized start is
/// one the verifier's own set holds (`crate::start_roots`), bound to the spec and weights it was run under.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Start {
    pub spec_root: Bytes32,
    pub model_root: Bytes32,
    pub state_root: [u64; DIGEST],
}

impl Start {
    /// `record(START, [spec_root, model_root, state_root])`.
    pub fn root(&self) -> Bytes32 {
        rules::record_root(kanonic_tags::START, &[self.spec_root, self.model_root, from_words(&self.state_root)])
    }

    /// The start with the EMPTY state, computable from the config alone.
    pub fn empty(spec_root: Bytes32, model_root: Bytes32, cfg: &kanonic_load::config::K3Config) -> Start {
        let st = kanonic_machine::state::State::empty_for(cfg);
        Start { spec_root, model_root, state_root: crate::state_tree::commit_state(&st).root }
    }
}

/// **The empty state's root for a (spec root, model root)**, a function the game's openers call. It must be computed
/// once per process: the empty state hashes every KDA head and convolution window (452 MB of hash input at 69 KDA
/// layers), and rebuilding it per opening is a griefing cost.
pub fn empty_state_root(spec_root: Bytes32, model_root: Bytes32, cfg: &kanonic_load::config::K3Config) -> [u64; DIGEST] {
    // The key is (spec root, model root): the model root binds the checkpoint's `config.json` (a committed file), which
    // gives every dimension the empty state's shape depends on, so a same-key call has the same shape.
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<(Bytes32, Bytes32), [u64; DIGEST]>>> =
        std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let key = (spec_root, model_root);
    if let Some(root) = cache.lock().expect("the empty-state cache").get(&key).copied() {
        return root;
    }
    #[cfg(test)]
    record_empty_build(spec_root, model_root);
    let root = Start::empty(spec_root, model_root, cfg).state_root;
    cache.lock().expect("the empty-state cache").insert(key, root);
    root
}

/// The number of times the empty-state root has been COMPUTED for this pair (test-only: the cache's evidence).
#[cfg(test)]
pub(crate) fn empty_builds(spec_root: Bytes32, model_root: Bytes32) -> usize {
    empty_build_counts().lock().expect("the empty-build counter").get(&(spec_root, model_root)).copied().unwrap_or(0)
}

#[cfg(test)]
fn record_empty_build(spec_root: Bytes32, model_root: Bytes32) {
    *empty_build_counts().lock().expect("the empty-build counter").entry((spec_root, model_root)).or_insert(0) += 1;
}

#[cfg(test)]
fn empty_build_counts() -> &'static std::sync::Mutex<std::collections::HashMap<(Bytes32, Bytes32), usize>> {
    static COUNTS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<(Bytes32, Bytes32), usize>>> =
        std::sync::OnceLock::new();
    COUNTS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// `list(TOKENS, the ids as u64 leaves)`.
pub(crate) fn tokens_root(ids: &[usize]) -> Bytes32 {
    rules::list_root(kanonic_tags::TOKENS, &ids.iter().map(|&t| rules::u64_leaf(t as u64)).collect::<Vec<_>>())
}

/// THE REQUEST: everything the client asks for, committable by the client BEFORE the inference.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct InferenceRequest {
    pub start: Start,
    pub input_tokens: Vec<usize>,
    pub max_output_tokens: u64,
    /// τ × 4096 (Q12), **0 = greedy**; the machine's inverse is derived (`SamplerParams::from_request`).
    pub temperature_q12: u64,
    /// p × 65536 (Q16), valid `1 ..= 65536`.
    pub top_p_q16: u64,
    /// The client's 32 bytes (zeros for reproducible output).
    pub client_nonce: Bytes32,
    /// The client's cadence K: the passes of a trench (spec §8.5).
    pub state_commit_interval: u64,
}

impl InferenceRequest {
    /// `record(INFERENCE_REQUEST, [start, tokens(input), max_output_tokens, temperature_q12, top_p_q16, client_nonce,
    /// state_commit_interval])`.
    pub fn root(&self) -> Bytes32 {
        rules::record_root(
            kanonic_tags::INFERENCE_REQUEST,
            &[
                self.start.root(),
                tokens_root(&self.input_tokens),
                rules::u64_leaf(self.max_output_tokens),
                rules::u64_leaf(self.temperature_q12),
                rules::u64_leaf(self.top_p_q16),
                rules::value_leaf(&self.client_nonce),
                rules::u64_leaf(self.state_commit_interval),
            ],
        )
    }

    /// The sampler's seed: DERIVED from the whole request, never carried, never chosen by the operator.
    pub fn sampler_seed(&self) -> Bytes32 {
        let mut h = blake3::Hasher::new();
        h.update(kanonic_tags::SAMPLER_SEED);
        h.update(&self.root());
        *h.finalize().as_bytes()
    }

    /// The machine's sampler parameters, or why the request's are invalid.
    pub fn sampler_params(&self) -> Result<SamplerParams, &'static str> {
        SamplerParams::from_request(self.temperature_q12, self.top_p_q16)
    }
}

impl InferenceRequest {
    /// The client's record as JSON: `{"input_tokens": [ids], "client_nonce": "<64 hex>", "temperature_q12":
    /// n, "top_p_q16": n, "max_output_tokens": n, "state_commit_interval": k}`, and the start as `"spec_root"`,
    /// `"model_root"`, `"start_state_root"` (64 hex each, all three or none). Without them the start is
    /// `default_start` (the verifier's own rules, weights and empty state: "the model I asked for"). Every field is
    /// required; no other field is read.
    pub fn from_json(v: &serde_json::Value, default_start: Start) -> Result<InferenceRequest, String> {
        let u = |k: &str| v[k].as_u64().ok_or_else(|| format!("request: `{k}` must be an unsigned integer"));
        let hex = |k: &str| -> Result<[u8; 32], String> {
            crate::honest::parse_hex32(v[k].as_str().ok_or_else(|| format!("request: `{k}` must be 64 hex characters"))?)
                .ok_or_else(|| format!("request: `{k}` must be 64 hex characters"))
        };
        let input_tokens = v["input_tokens"]
            .as_array()
            .ok_or("request: `input_tokens` must be an array of token ids")?
            .iter()
            .map(|x| x.as_u64().and_then(|t| usize::try_from(t).ok()).ok_or("request: an input id is not a token id on this host"))
            .collect::<Result<Vec<_>, _>>()?;
        let start = match (v.get("spec_root"), v.get("model_root"), v.get("start_state_root")) {
            (None, None, None) => default_start,
            (Some(_), Some(_), Some(_)) => Start {
                spec_root: hex("spec_root")?,
                model_root: hex("model_root")?,
                state_root: bytes32_to_words(&hex("start_state_root")?),
            },
            _ => return Err("request: `spec_root`, `model_root` and `start_state_root` go together, or none of them".into()),
        };
        Ok(InferenceRequest {
            start,
            input_tokens,
            max_output_tokens: u("max_output_tokens")?,
            temperature_q12: u("temperature_q12")?,
            top_p_q16: u("top_p_q16")?,
            client_nonce: hex("client_nonce")?,
            state_commit_interval: u("state_commit_interval")?,
        })
    }

    /// The first field in which `other` differs from this request, by name (`None` when equal): what a client is told
    /// when post 0 is another request. The ROOTS are what decide; this names the difference.
    pub fn first_difference(&self, other: &InferenceRequest) -> Option<&'static str> {
        [
            ("start", self.start != other.start),
            ("input_tokens", self.input_tokens != other.input_tokens),
            ("max_output_tokens", self.max_output_tokens != other.max_output_tokens),
            ("temperature_q12", self.temperature_q12 != other.temperature_q12),
            ("top_p_q16", self.top_p_q16 != other.top_p_q16),
            ("client_nonce", self.client_nonce != other.client_nonce),
            ("state_commit_interval", self.state_commit_interval != other.state_commit_interval),
        ]
        .into_iter()
        .find(|(_, differs)| *differs)
        .map(|(name, _)| name)
    }
}

/// **THE DECISION REQUEST** (spec §8.8): a bounded choice over 2..=8 single-token options, scored at the pass that
/// produces the next token's logits. It is its OWN record, under its own tag, so the token request's bytes, root and
/// derived sampler seed never move with it.
///
/// ```text
/// options  = list(DECISION_OPTIONS, the option ids as u64 leaves)
/// decision = record(DECISION_REQUEST, [start, tokens(input), options, temperature_q12, client_nonce,
///                   state_commit_interval])
/// ```
///
/// The claim it asks for is PROMPT-ONLY: `n = |input|` passes, no drawn id, and the score is published with the last
/// post (`crate::posts`). `temperature_q12` is the score's τ (0 = greedy, the one-hot limit); top-p plays no part in a
/// score, so the request carries none.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DecisionRequest {
    pub start: Start,
    pub input_tokens: Vec<usize>,
    /// The option ids, in the request's order: the score's order and the tie-break's (spec §8.8).
    pub options: Vec<u32>,
    /// τ × 4096 (Q12), **0 = greedy**; the score's τ.
    pub temperature_q12: u64,
    /// The client's 32 bytes (zeros for reproducible output).
    pub client_nonce: Bytes32,
    /// The client's cadence K: the passes of a trench (spec §8.5).
    pub state_commit_interval: u64,
}

impl DecisionRequest {
    /// `list(DECISION_OPTIONS, the ids as u64 leaves)`.
    pub fn options_root(&self) -> Bytes32 {
        rules::list_root(
            kanonic_tags::DECISION_OPTIONS,
            &self.options.iter().map(|&o| rules::u64_leaf(o as u64)).collect::<Vec<_>>(),
        )
    }

    /// `record(DECISION_REQUEST, [start, tokens(input), options, temperature_q12, client_nonce,
    /// state_commit_interval])`.
    pub fn root(&self) -> Bytes32 {
        rules::record_root(
            kanonic_tags::DECISION_REQUEST,
            &[
                self.start.root(),
                tokens_root(&self.input_tokens),
                self.options_root(),
                rules::u64_leaf(self.temperature_q12),
                rules::value_leaf(&self.client_nonce),
                rules::u64_leaf(self.state_commit_interval),
            ],
        )
    }

    /// The score's sampler parameters: τ, and "keep everything" (top-p is not read by a score).
    pub fn sampler_params(&self) -> Result<SamplerParams, &'static str> {
        SamplerParams::from_request(self.temperature_q12, 65_536)
    }

    /// The client's record as JSON, the decision kind: the fields of the token request's record that a decision uses,
    /// plus `options` (2..=8 ids, in the answer space's order). The start is read exactly as `InferenceRequest` reads
    /// it. Every field is required; no other field is read.
    pub fn from_json(v: &serde_json::Value, default_start: Start) -> Result<DecisionRequest, String> {
        let u = |k: &str| v[k].as_u64().ok_or_else(|| format!("request: `{k}` must be an unsigned integer"));
        let hex = |k: &str| -> Result<[u8; 32], String> {
            crate::honest::parse_hex32(v[k].as_str().ok_or_else(|| format!("request: `{k}` must be 64 hex characters"))?)
                .ok_or_else(|| format!("request: `{k}` must be 64 hex characters"))
        };
        let input_tokens = v["input_tokens"]
            .as_array()
            .ok_or("request: `input_tokens` must be an array of token ids")?
            .iter()
            .map(|x| x.as_u64().and_then(|t| usize::try_from(t).ok()).ok_or("request: an input id is not a token id on this host"))
            .collect::<Result<Vec<_>, _>>()?;
        let options = v["options"]
            .as_array()
            .ok_or("request: a decision's `options` must be an array of token ids")?
            .iter()
            .map(|x| x.as_u64().and_then(|o| u32::try_from(o).ok()).ok_or("request: an option is not a token id"))
            .collect::<Result<Vec<_>, _>>()?;
        let start = match (v.get("spec_root"), v.get("model_root"), v.get("start_state_root")) {
            (None, None, None) => default_start,
            (Some(_), Some(_), Some(_)) => Start {
                spec_root: hex("spec_root")?,
                model_root: hex("model_root")?,
                state_root: bytes32_to_words(&hex("start_state_root")?),
            },
            _ => return Err("request: `spec_root`, `model_root` and `start_state_root` go together, or none of them".into()),
        };
        Ok(DecisionRequest {
            start,
            input_tokens,
            options,
            temperature_q12: u("temperature_q12")?,
            client_nonce: hex("client_nonce")?,
            state_commit_interval: u("state_commit_interval")?,
        })
    }

    /// The first field in which `other` differs from this request, by name (`None` when equal).
    pub fn first_difference(&self, other: &DecisionRequest) -> Option<&'static str> {
        [
            ("start", self.start != other.start),
            ("input_tokens", self.input_tokens != other.input_tokens),
            ("options", self.options != other.options),
            ("temperature_q12", self.temperature_q12 != other.temperature_q12),
            ("client_nonce", self.client_nonce != other.client_nonce),
            ("state_commit_interval", self.state_commit_interval != other.state_commit_interval),
        ]
        .into_iter()
        .find(|(_, differs)| *differs)
        .map(|(name, _)| name)
    }
}

/// A decision request's admission (spec §8.8): the token request's rules and the options'. Admitted exactly when every
/// rule holds; otherwise a refusal whose hint names one failing rule (which one, when several fail, is not specified).
/// `vocab_size`, the roots and the empty state's root are the verifier's own.
pub fn verify_decision_request(
    r: &DecisionRequest,
    my_spec_root: &Bytes32,
    my_model_root: &Bytes32,
    empty_state_root: &[u64; DIGEST],
    authorized_start_roots: &crate::start_roots::AuthorizedStartRoots,
    vocab_size: u64,
) -> Result<(), crate::refusal::Refusal<RequestError>> {
    if &r.start.spec_root != my_spec_root {
        return Err(RequestError::SpecRoot.into());
    }
    if &r.start.model_root != my_model_root {
        return Err(RequestError::ModelRoot.into());
    }
    if &r.start.state_root != empty_state_root && !authorized_start_roots.contains(&r.start.root()) {
        return Err(RequestError::StartRoot.into());
    }
    let k = r.state_commit_interval;
    if k == 0 || k > MAX_STATE_COMMIT_INTERVAL {
        return Err(RequestError::Cadence.into());
    }
    if r.sampler_params().is_err() {
        return Err(RequestError::Sampler.into());
    }
    if r.input_tokens.is_empty() {
        return Err(RequestError::EmptyInput.into());
    }
    if r.input_tokens.len() > crate::wire::MAX_CLAIM_POSITIONS {
        return Err(RequestError::InputTooLong { got: r.input_tokens.len() as u64 }.into());
    }
    if let Some(position) = r.input_tokens.iter().position(|t| MEDIA_TOKENS.contains(t)) {
        return Err(RequestError::MediaToken { position: position as u64, id: r.input_tokens[position] as u64 }.into());
    }
    if let Some((position, &id)) = r.input_tokens.iter().enumerate().find(|&(_, &t)| t as u64 >= vocab_size) {
        return Err(RequestError::TokenOutOfVocab { position: position as u64, id: id as u64 }.into());
    }
    if !(2..=kanonic_machine::decision::MAX_OPTIONS).contains(&r.options.len()) {
        return Err(RequestError::OptionsCount { got: r.options.len() as u64 }.into());
    }
    for (index, &id) in r.options.iter().enumerate() {
        if r.options[..index].contains(&id) {
            return Err(RequestError::OptionRepeat { index: index as u64, id: id as u64 }.into());
        }
    }
    if let Some((index, &id)) = r.options.iter().enumerate().find(|&(_, &o)| o as u64 >= vocab_size) {
        return Err(RequestError::OptionOutOfVocab { index: index as u64, id: id as u64 }.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> InferenceRequest {
        InferenceRequest {
            start: Start { spec_root: [1; 32], model_root: [2; 32], state_root: [3, 4, 5, 6] },
            input_tokens: vec![1000, 1001, 1002, 1003],
            max_output_tokens: 6,
            temperature_q12: 2867,
            top_p_q16: 58982,
            client_nonce: [9; 32],
            state_commit_interval: 4,
        }
    }

    /// **The control-token gate: K3.1's control tokens, an allowlist.** The table holds 16 distinct
    /// ids inside the 256-slot range, its media entries are `MEDIA_TOKENS`, its stop entry the one id the template ends
    /// messages with; `is_control_token` holds exactly on the range (its edges included); the gate returns the FIRST
    /// control id outside the allowlist with its position, admits what the allowlist names and nothing else (a media,
    /// a declared and an unnamed id stay denied under the template allowlist), and finds nothing in plain text.
    #[test]
    fn the_control_tokens_and_the_allowlist_gate() {
        let ids: Vec<u64> = K31_CONTROL_TOKENS.iter().map(|c| c.id).collect();
        let mut sorted = ids.clone();
        sorted.dedup();
        assert_eq!(sorted.len(), 16, "16 distinct ids, ascending");
        assert!(ids.windows(2).all(|w| w[0] < w[1]) && ids.iter().all(|&i| K31_CONTROL_RANGE.contains(&i)), "ascending, in the range");
        let of = |k: ControlKind| K31_CONTROL_TOKENS.iter().filter(|c| c.kind == k).map(|c| c.id).collect::<Vec<_>>();
        assert_eq!(of(ControlKind::Media), MEDIA_TOKENS.iter().map(|&m| m as u64).collect::<Vec<_>>(), "the media entries are MEDIA_TOKENS");
        assert_eq!(of(ControlKind::Stop), vec![163_586], "one stop token, <|end_of_msg|>");
        assert_eq!(of(ControlKind::Markup), vec![163_587, 163_588, 163_589], "the three markup tokens");
        assert_eq!(K31_TEMPLATE_TOKENS.to_vec(), [of(ControlKind::Stop), of(ControlKind::Markup)].concat(), "the template's ids");
        for (id, want) in [(163_583u64, false), (163_584, true), (163_592, true), (163_839, true), (163_840, false), (0, false)] {
            assert_eq!(is_control_token(id), want, "is_control_token({id})");
        }
        assert!(is_control_token(163_700usize) && !is_control_token(42u32), "any integer type");
        // The gate.
        let text: Vec<u64> = vec![100, 2_000, 163_583];
        assert_eq!(get_first_control_token(&text, &[]), None, "plain text holds none");
        let typed: Vec<u64> = vec![9, 163_587, 77, 163_586];
        assert_eq!(get_first_control_token(&typed, &[]), Some((1, 163_587)), "the first control id and its position");
        assert!(has_control_tokens(&typed, &[]));
        assert_eq!(get_first_control_token(&typed, &K31_TEMPLATE_TOKENS), None, "the template allowlist admits its own tokens");
        for denied in [163_605u64, 163_649, 163_700, 163_839] {
            let ids: Vec<u64> = vec![163_587, 5, denied];
            assert_eq!(get_first_control_token(&ids, &K31_TEMPLATE_TOKENS), Some((2, denied)), "{denied}: denied by default");
        }
        let one_allowed: Vec<u64> = vec![163_649];
        assert_eq!(get_first_control_token(&[163_649u64, 163_586], &one_allowed), Some((1, 163_586)), "only what is listed");
    }

    /// Every field of the request moves its root, and so the sampler's seed.
    #[test]
    fn every_field_moves_the_request_root_and_the_seed() {
        let base = request();
        let seeds: Vec<(&str, Box<dyn Fn(&mut InferenceRequest)>)> = vec![
            ("spec root", Box::new(|r| r.start.spec_root[0] ^= 1)),
            ("model root", Box::new(|r| r.start.model_root[0] ^= 1)),
            ("start state", Box::new(|r| r.start.state_root[0] ^= 1)),
            ("the first input token", Box::new(|r| r.input_tokens[0] += 1)),
            ("the last input token", Box::new(|r| r.input_tokens[3] += 1)),
            ("an input token dropped", Box::new(|r| {
                r.input_tokens.pop();
            })),
            ("max_output_tokens", Box::new(|r| r.max_output_tokens += 1)),
            ("temperature", Box::new(|r| r.temperature_q12 += 1)),
            ("top_p", Box::new(|r| r.top_p_q16 -= 1)),
            ("the nonce's first byte", Box::new(|r| r.client_nonce[0] ^= 1)),
            ("the nonce's last byte", Box::new(|r| r.client_nonce[31] ^= 1)),
            ("the cadence", Box::new(|r| r.state_commit_interval = 2)),
        ];
        for (what, seed) in &seeds {
            let mut r = base.clone();
            seed(&mut r);
            assert_ne!(r.root(), base.root(), "{what} did not move the request root");
            assert_ne!(r.sampler_seed(), base.sampler_seed(), "{what} did not move the sampler seed");
            assert!(base.first_difference(&r).is_some(), "{what}: named as a difference");
        }
        assert_eq!(base.first_difference(&base.clone()), None);
    }

    /// `spec/request_vectors.json`, made by an independent reference (`reference/request_vectors.py`, its own BLAKE3,
    /// written from the rules' text): every start root, request root, sampler seed and encoded request agrees, and so do
    /// the machine's sampler parameters and their refusals.
    #[test]
    fn request_vectors_conform() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../../spec/request_vectors.json");
        let v: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(p).expect("spec/request_vectors.json")).expect("json");
        let bytes = |e: &serde_json::Value| -> Vec<u8> {
            let s = e.as_str().expect("a hex string");
            (0..s.len() / 2).map(|j| u8::from_str_radix(&s[2 * j..2 * j + 2], 16).expect("hex")).collect()
        };
        let hex32 = |e: &serde_json::Value| -> [u8; 32] { bytes(e).try_into().expect("a 32-byte hex value") };
        let ids = |e: &serde_json::Value| -> Vec<usize> { e.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect() };
        let u = |e: &serde_json::Value| e.as_u64().expect("u64");
        let (mut checked, mut fails) = (0usize, Vec::new());
        let starts: Vec<Start> = v["starts"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let s = Start { spec_root: hex32(&e["spec_root"]), model_root: hex32(&e["model_root"]), state_root: bytes32_to_words(&hex32(&e["state_root"])) };
                checked += 1;
                if s.root() != hex32(&e["root"]) {
                    fails.push(format!("start {i}"));
                }
                s
            })
            .collect();
        for (i, e) in v["requests"].as_array().unwrap().iter().enumerate() {
            let r = InferenceRequest {
                start: starts[u(&e["start"]) as usize],
                input_tokens: ids(&e["input_tokens"]),
                max_output_tokens: u(&e["max_output_tokens"]),
                temperature_q12: u(&e["temperature_q12"]),
                top_p_q16: u(&e["top_p_q16"]),
                client_nonce: hex32(&e["client_nonce"]),
                state_commit_interval: u(&e["state_commit_interval"]),
            };
            checked += 4;
            if r.root() != hex32(&e["root"]) {
                fails.push(format!("request {i}: root"));
            }
            if r.sampler_seed() != hex32(&e["sampler_seed"]) {
                fails.push(format!("request {i}: sampler seed"));
            }
            // The request's bytes (spec §8.4), written by the reference from the text alone: this encoder's bytes, and
            // this decoder's reading of them, are the reference's.
            let want = bytes(&e["encoded"]);
            if crate::wire::encode_request(&r).ok().as_ref() != Some(&want) {
                fails.push(format!("request {i}: the encoded bytes differ from the reference's"));
            }
            if crate::wire::decode_request(&want).ok().as_ref() != Some(&r) {
                fails.push(format!("request {i}: the reference's bytes do not decode to its fields"));
            }
        }
        // The machine's inverse temperature from the request's τ × 4096, and the refusals (the reference rounds by exact
        // rational arithmetic, ties to even).
        for e in v["temperatures"].as_array().unwrap() {
            checked += 1;
            let got = SamplerParams::from_request(u(&e["temperature_q12"]), 65536).ok().map(|p| p.temp_q12 as u64);
            if got != e["inverse_q12"].as_u64() {
                fails.push(format!("temperature_q12 {}: {got:?} vs {}", e["temperature_q12"], e["inverse_q12"]));
            }
        }
        for e in v["top_ps"].as_array().unwrap() {
            checked += 1;
            let got = SamplerParams::from_request(4096, u(&e["top_p_q16"])).is_ok();
            if Some(got) != e["valid"].as_bool() {
                fails.push(format!("top_p_q16 {}: valid {got}", e["top_p_q16"]));
            }
        }
        // The decision claim's request and last post (spec §8.8): roots and bytes, both ways.
        let list = |k: &str| v[k].as_array().unwrap_or_else(|| panic!("no `{k}` in the vectors")).clone();
        let decisions = list("decision_requests");
        for (i, e) in decisions.iter().enumerate() {
            let d = DecisionRequest {
                start: starts[u(&e["start"]) as usize],
                input_tokens: ids(&e["input_tokens"]),
                options: ids(&e["options"]).into_iter().map(|o| o as u32).collect(),
                temperature_q12: u(&e["temperature_q12"]),
                client_nonce: hex32(&e["client_nonce"]),
                state_commit_interval: u(&e["state_commit_interval"]),
            };
            checked += 3;
            if d.root() != hex32(&e["root"]) {
                fails.push(format!("decision request {i}: root"));
            }
            let want = bytes(&e["encoded"]);
            if crate::wire::encode_decision_request(&d).ok().as_ref() != Some(&want) || !crate::wire::is_decision_request(&want) {
                fails.push(format!("decision request {i}: the encoded bytes differ from the reference's"));
            }
            if crate::wire::decode_decision_request(&want).ok().as_ref() != Some(&d) {
                fails.push(format!("decision request {i}: the reference's bytes do not decode to its fields"));
            }
        }
        let decision_posts = list("decision_posts");
        for (i, e) in decision_posts.iter().enumerate() {
            let p = crate::posts::DecisionPost {
                index: u(&e["index"]),
                ops_root: hex32(&e["ops_root"]),
                score: ids(&e["score"]).into_iter().map(|x| x as u32).collect(),
            };
            checked += 3;
            if p.root() != hex32(&e["root"]) {
                fails.push(format!("decision post {i}: root"));
            }
            let want = bytes(&e["encoded"]);
            if crate::wire::encode_decision_post(&p).ok().as_ref() != Some(&want) || !crate::wire::is_decision_post(&want) {
                fails.push(format!("decision post {i}: the encoded bytes differ from the reference's"));
            }
            if crate::wire::decode_decision_post(&want).ok().as_ref() != Some(&p) {
                fails.push(format!("decision post {i}: the reference's bytes do not decode to its fields"));
            }
        }
        assert!(fails.is_empty(), "{} of {checked} vectors disagree: {fails:?}", fails.len());
        assert!(decisions.len() >= 4 && decision_posts.len() >= 4, "the premise: the decision records are there");
        assert!(checked >= 3 + 4 * 6 + 20 + 9 + 3 * 4 + 3 * 4, "the premise: every vector was read ({checked})");
    }

    /// **The empty state's root is computed once per (spec root, model root)**: two requests for it
    /// must not rebuild the 452 MB commitment.
    #[test]
    fn the_empty_state_root_is_built_once_per_spec_and_model() {
        let model = crate::honest::load_model_rooted();
        let (spec, model_root) = ([0x51; 32], [0x52; 32]);
        let a = empty_state_root(spec, model_root, &model.cfg);
        let b = empty_state_root(spec, model_root, &model.cfg);
        assert_eq!(a, b, "the same pair gives the same root");
        assert_eq!(empty_builds(spec, model_root), 1, "two requests, ONE build");
    }

    fn decision() -> DecisionRequest {
        DecisionRequest {
            start: Start { spec_root: [1; 32], model_root: [2; 32], state_root: [0; DIGEST] },
            input_tokens: vec![1000, 1001, 1002],
            options: vec![10, 11],
            temperature_q12: 2867,
            client_nonce: [9; 32],
            state_commit_interval: 4,
        }
    }

    /// Every field of a decision request moves its root, and the OPTION ORDER is bound (the score is in that order).
    #[test]
    fn every_decision_field_moves_the_root_and_the_option_order_is_bound() {
        let base = decision();
        let seeds: Vec<(&str, Box<dyn Fn(&mut DecisionRequest)>)> = vec![
            ("spec root", Box::new(|r| r.start.spec_root[0] ^= 1)),
            ("model root", Box::new(|r| r.start.model_root[0] ^= 1)),
            ("start state", Box::new(|r| r.start.state_root[0] ^= 1)),
            ("an input token", Box::new(|r| r.input_tokens[1] += 1)),
            ("an option", Box::new(|r| r.options[0] += 1)),
            ("the option order", Box::new(|r| r.options.swap(0, 1))),
            ("temperature", Box::new(|r| r.temperature_q12 += 1)),
            ("the nonce", Box::new(|r| r.client_nonce[0] ^= 1)),
            ("the cadence", Box::new(|r| r.state_commit_interval = 2)),
        ];
        for (what, seed) in &seeds {
            let mut r = base.clone();
            seed(&mut r);
            assert_ne!(r.root(), base.root(), "{what} did not move the decision request root");
            assert!(base.first_difference(&r).is_some(), "{what}: named as a difference");
        }
        assert_eq!(base.first_difference(&base.clone()), None);
    }

    /// The decision admission: each rule alone refuses with its own hint; a request breaking two rules is refused, with
    /// a hint naming one of them (orderless); the edges are admitted: two and eight options.
    #[test]
    fn the_decision_check_refuses_each_rule_by_name_and_admits_the_edges() {
        use crate::start_roots::AuthorizedStartRoots;
        const VOCAB: u64 = 163_840;
        let (spec, model, empty) = ([1u8; 32], [2u8; 32], [0u64; DIGEST]);
        let none = AuthorizedStartRoots::new();
        let check = |r: &DecisionRequest| verify_decision_request(r, &spec, &model, &empty, &none, VOCAB).map_err(|e| e.hint);
        let good = decision();
        assert_eq!(check(&good), Ok(()), "the premise: the base decision is admitted");
        type Break = fn(&mut DecisionRequest);
        let rules: [(&str, Break, RequestError); 8] = [
            ("another spec", |r| r.start.spec_root[0] ^= 1, RequestError::SpecRoot),
            ("a cadence of 0", |r| r.state_commit_interval = 0, RequestError::Cadence),
            ("an empty input", |r| r.input_tokens.clear(), RequestError::EmptyInput),
            ("an input past the wire's bound", |r| r.input_tokens.resize(crate::wire::MAX_CLAIM_POSITIONS + 1, 10), RequestError::InputTooLong { got: crate::wire::MAX_CLAIM_POSITIONS as u64 + 1 }),
            ("one option", |r| r.options.truncate(1), RequestError::OptionsCount { got: 1 }),
            ("nine options", |r| r.options = (0..9).collect(), RequestError::OptionsCount { got: 9 }),
            ("a repeated option", |r| { r.options.truncate(2); r.options[0] = 7; r.options[1] = 7; }, RequestError::OptionRepeat { index: 1, id: 7 }),
            ("an option past the vocabulary", |r| r.options[0] = VOCAB as u32, RequestError::OptionOutOfVocab { index: 0, id: VOCAB }),
        ];
        for (i, (what, brk, want)) in rules.iter().enumerate() {
            let mut r = good.clone();
            brk(&mut r);
            assert_eq!(check(&r), Err(*want), "{what}");
            // Orderless: with a later rule broken too, the request is refused, and the hint names one of the two.
            for (later, later_break, later_want) in &rules[i + 1..] {
                let mut both = good.clone();
                later_break(&mut both);
                brk(&mut both);
                match check(&both) {
                    Err(hint) => assert!(hint == *want || hint == *later_want, "{what}, and {later}: refused with {hint:?}, neither of the two"),
                    Ok(()) => panic!("{what}, and {later}: admitted"),
                }
            }
        }
        // The edges: the smallest and the largest answer spaces are admitted; the temperature's bound is the sampler's.
        let mut two = good.clone();
        two.options = vec![0, VOCAB as u32 - 1];
        assert_eq!(check(&two), Ok(()), "two options, the last token in the vocabulary");
        let mut eight = good.clone();
        eight.options = (0..8).collect();
        assert_eq!(check(&eight), Ok(()), "eight options");
        let mut longest = good.clone();
        longest.input_tokens.resize(crate::wire::MAX_CLAIM_POSITIONS, 10);
        assert_eq!(check(&longest), Ok(()), "exactly the wire's bound of input tokens");
        let mut hot = good.clone();
        hot.temperature_q12 = 1 << 25;
        assert_eq!(check(&hot), Err(RequestError::Sampler), "one past the largest temperature");
        let mut hot = good.clone();
        hot.temperature_q12 = (1 << 25) - 1;
        assert_eq!(check(&hot), Ok(()), "the largest temperature");
        // The same start that was refused, once it is in the verifier's own set, is admitted.
        let mut r = good.clone();
        r.start.state_root[0] ^= 1;
        let mut set = AuthorizedStartRoots::new();
        set.add(r.start.root(), 3);
        assert_eq!(verify_decision_request(&r, &spec, &model, &empty, &set, VOCAB), Ok(()), "an authorized start");
    }
}