//! **A refusal** (spec §8.4, §8.5, §8.8): a request is not admitted, or a post is not accepted, and nothing changes.
//!
//! A request or a post is checked against a list of rules, and it passes exactly when EVERY rule holds: the rules are
//! a conjunction, not a sequence. A refusal carries a `hint` naming ONE rule that failed. When several fail, which one
//! the hint names is not specified, and nothing may depend on it: the protocol's answer is only that a refusal
//! happened (`is_err()`). The hint is for the person reading it, and an implementation may check the rules in any
//! order.

use std::fmt;

/// A refusal, with a hint naming one rule that failed (see the module's documentation: the hint is never normative).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Refusal<H> {
    /// One rule that failed. When several failed, which one is not specified.
    pub hint: H,
}

impl<H> From<H> for Refusal<H> {
    fn from(hint: H) -> Refusal<H> {
        Refusal { hint }
    }
}

impl<H: fmt::Debug> fmt::Display for Refusal<H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "refused (a failing rule: {:?})", self.hint)
    }
}
