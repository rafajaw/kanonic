//! The claim and its disputes: the request, the posts a claim is published as, the state tree and the trace, the
//! layout of a trench's tree, the game that narrows a dispute to one value, the rules that recompute it, the moves'
//! bytes, the parties' honest moves, and the builders the tools and the tests share.

pub mod honest;
pub mod request;
pub mod sampler_gate;
pub mod stage;
pub mod descent;
pub mod adjudicate;
pub mod game;
#[cfg(test)]
pub(crate) mod harness;
pub mod moves;
pub mod play;
pub mod layout;
pub mod operator;
pub mod posts;
pub mod refusal;
pub mod start_roots;
pub mod trace;
pub mod transcript;
pub mod state_tree;
pub mod wire;
