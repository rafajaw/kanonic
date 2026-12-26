//! The claim and its disputes: the request, the posts a claim is published as, the state tree and the trace, the
//! layout of a trench's tree, the game that narrows a dispute to one value, the rules that recompute it, the moves'
//! bytes, the parties' honest moves, and the builders the tools and the tests share.

// A referee catches an unwind out of a rule's run, and hands a failed GPU run to the CPU: both need panics to unwind.
// Built with `panic = "abort"`, a failure inside a rule's run would halt the referee instead
// (SECURITY_CONSIDERATIONS.md §5, duty 7), so that build is refused here.
#[cfg(not(panic = "unwind"))]
compile_error!("kanonic-dispute requires panic = \"unwind\": a referee catches an unwind out of a rule's run instead of halting (SECURITY_CONSIDERATIONS.md §5, duty 7)");

pub mod honest;
pub mod request;
pub mod sampler_gate;
pub mod stage;
pub mod descent;
pub mod adjudicate;
pub mod by_layer;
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
