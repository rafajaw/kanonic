//! The tile a replay of known tokens runs in changes no value. A backend may ask for longer tiles (the FP64
//! route pays from 512 tokens on); the posts a decision claim's run produces, which commit every pass's digests and the
//! state after every trench, are the same at a tile of 1, 3 and the default 128.

use kanonic_dispute::honest::load_model_rooted;
use kanonic_dispute::request::{DecisionRequest, Start};
use kanonic_machine::model::MatmulBackend;
use kanonic_machine::ops::{Af1, Mxfp8Vec, RawRows};
use kanonic_machine::sites::Sites;

/// A backend that computes nothing (every product on the CPU) and asks for replay tiles of `.0` tokens.
struct Tile(usize);

impl MatmulBackend for Tile {
    fn bf16(&self, _name: &str, _w: &kanonic_load::weights::Int16Tensor, _x: &Af1) -> Option<RawRows> {
        None
    }
    fn mxfp4(&self, _name: &str, _w: &kanonic_load::weights::Mxfp4Tensor, _x: &Mxfp8Vec) -> Option<(RawRows, Sites)> {
        None
    }
    fn replay_tile(&self) -> usize {
        self.0
    }
}

#[test]
fn the_replay_tile_changes_no_value() {
    let model = load_model_rooted();
    let start = model.new_state();
    let request = DecisionRequest {
        start: Start {
            // The run checks only the start's state root: the other two roots name nothing here.
            spec_root: kanonic_machine::spec::spec_hash(),
            model_root: [0; 32],
            state_root: kanonic_dispute::state_tree::commit_state(&start).root,
        },
        input_tokens: kanonic_dispute::honest::tokens_rooted()[..9].to_vec(),
        options: vec![7, 11],
        temperature_q12: 4096,
        client_nonce: [3; 32],
        state_commit_interval: 4,
    };
    assert_eq!(model.replay_tile(), 128, "the premise: no backend, the default tile");
    let want = kanonic_dispute::posts::decision_posts(&model, &request, &start).expect("the default tile");
    for tile in [1usize, 3, 4096] {
        let mut m = load_model_rooted();
        m.set_backend(Box::new(Tile(tile)));
        assert_eq!(m.replay_tile(), tile, "the premise: the backend's tile");
        let got = kanonic_dispute::posts::decision_posts(&m, &request, &start).expect("a tiled run");
        assert_eq!(got, want, "tile {tile}: the posts and the score are the default tile's");
    }
}
