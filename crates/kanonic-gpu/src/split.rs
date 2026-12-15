//! **The engine across several devices, split by layers** (`--gpu-devices N`). One [`GpuBackend`] per device, each with
//! its own context, residency, expert budget and counters, and a map from a layer to the device that holds it:
//! contiguous ranges as equal as integers allow (device `c` from layer `c·L/N`), the head on the last device. A call goes
//! to the device of the layer it names (an explicit `layer`, or a tensor name `model.layers.{l}.…`) and that device
//! becomes the CURRENT one; the two calls that name no layer follow it: `kda_norm_gate` reads the head outputs the
//! preceding `kda_heads` left on its device, and `take_mla_chunk` only counts. Every call takes its inputs from the host
//! and returns its outputs to the host, so an activation crosses devices through the host, as it crosses calls on one
//! device: no device-to-device copy.
//!
//! **Placement changes no byte.** Each layer computes the same integers wherever it runs (each device is qualified at
//! open), so a claim made across N devices is the same bytes as on one; a batched call whose items name layers of two
//! devices is refused (a panic: it would be this code's error, never an input's).
use std::cell::Cell;
use std::rc::Rc;

use kanonic_load::weights::{Int16Tensor, Mxfp4Tensor};
use kanonic_machine::lut::Luts;
use kanonic_machine::model::{DsaArgs, LayerChunkArgs, LayerDeviceArgs, MatmulBackend, MlaAttnArgs};
use kanonic_machine::ops::{Af1, Dots, Mxfp8Vec, RawRows};
use kanonic_machine::sites::Sites;
use kanonic_machine::state::KdaLayerState;

use crate::backend::{Device, GpuBackend};

/// The layer a tensor name belongs to: `model.layers.{l}.…` gives `l`; any other name (the head, a norm) none.
pub fn get_layer_of_name(name: &str) -> Option<usize> {
    name.strip_prefix("model.layers.")?.split('.').next()?.parse().ok()
}

/// The first layer of each of `devices` devices over `layers` layers, and `layers` last: device `c` holds
/// `[first[c], first[c + 1])`.
pub fn get_layer_split(layers: usize, devices: usize) -> Vec<usize> {
    assert!(devices >= 1 && devices <= layers, "{devices} devices for {layers} layers: each device holds at least one layer");
    (0..=devices).map(|c| c * layers / devices).collect()
}

/// [`GpuBackend`]s, one a device, as ONE backend for the machine (see the module's text).
pub struct SplitBackend<D: Device> {
    cards: Vec<GpuBackend<D>>,
    first: Vec<usize>,
    current: Cell<usize>,
}

impl<D: Device> SplitBackend<D> {
    /// `cards` over a model of `layers` layers ([`get_layer_split`]).
    pub fn build(cards: Vec<GpuBackend<D>>, layers: usize) -> SplitBackend<D> {
        let first = get_layer_split(layers, cards.len());
        SplitBackend { cards, first, current: Cell::new(0) }
    }

    /// The devices' backends, in device order (their names and counters, for a run's report).
    pub fn cards(&self) -> &[GpuBackend<D>] {
        &self.cards
    }

    /// The layers device `c` holds.
    pub fn layers_of(&self, c: usize) -> std::ops::Range<usize> {
        self.first[c]..self.first[c + 1]
    }

    fn get_device_of_layer(&self, l: usize) -> usize {
        assert!(l < *self.first.last().unwrap(), "layer {l} is past the model's {} layers", self.first.last().unwrap());
        self.first.partition_point(|&f| f <= l) - 1
    }

    fn get_device_of_name(&self, name: &str) -> usize {
        match get_layer_of_name(name) {
            Some(l) => self.get_device_of_layer(l),
            None if name.starts_with("lm_head") => self.cards.len() - 1,
            None => 0,
        }
    }

    /// The one device every name of a batched call belongs to.
    fn get_device_of_names<'n>(&self, mut names: impl Iterator<Item = &'n str>) -> usize {
        let first = names.next().map_or(self.current.get(), |n| self.get_device_of_name(n));
        for n in names {
            assert_eq!(self.get_device_of_name(n), first, "a batched call spans two devices (`{n}`)");
        }
        first
    }

    /// Device `c`'s backend, which becomes the current one.
    fn select(&self, c: usize) -> &GpuBackend<D> {
        self.current.set(c);
        &self.cards[c]
    }
}

impl<D: Device> MatmulBackend for SplitBackend<D> {
    fn bf16(&self, name: &str, w: &Int16Tensor, x: &Af1) -> Option<RawRows> {
        self.select(self.get_device_of_name(name)).bf16(name, w, x)
    }
    fn bf16_many(&self, name: &str, w: &Int16Tensor, xs: &[Af1]) -> Option<Vec<RawRows>> {
        self.select(self.get_device_of_name(name)).bf16_many(name, w, xs)
    }
    fn bf16_shared_stored(&self, ws: &[(&str, &Int16Tensor)], x: &Af1, stored: &[bool]) -> Option<Vec<Dots>> {
        self.select(self.get_device_of_names(ws.iter().map(|w| w.0))).bf16_shared_stored(ws, x, stored)
    }
    fn mxfp4(&self, name: &str, w: &Mxfp4Tensor, x: &Mxfp8Vec) -> Option<(RawRows, Sites)> {
        self.select(self.get_device_of_name(name)).mxfp4(name, w, x)
    }
    fn mxfp4_many(&self, items: &[(&str, &Mxfp4Tensor, &Mxfp8Vec)]) -> Option<(Vec<RawRows>, Sites)> {
        self.select(self.get_device_of_names(items.iter().map(|i| i.0))).mxfp4_many(items)
    }
    fn moe_experts(
        &self,
        w13: &[(&str, &str)],
        w2: &[&str],
        lat8: &Mxfp8Vec,
        luts: &Luts,
        fetch: &dyn Fn(&str) -> Rc<Mxfp4Tensor>,
    ) -> Option<(Vec<Af1>, Sites)> {
        let names = w13.iter().flat_map(|p| [p.0, p.1]).chain(w2.iter().copied());
        self.select(self.get_device_of_names(names)).moe_experts(w13, w2, lat8, luts, fetch)
    }
    #[allow(clippy::too_many_arguments)]
    fn kda_heads(
        &self,
        layer: usize,
        state: &mut KdaLayerState,
        alpha: &[u16],
        beta: &[u16],
        k: &[i16],
        q: &[i16],
        v: &[i32],
    ) -> Option<(Vec<i64>, i64, u64)> {
        self.select(self.get_device_of_layer(layer)).kda_heads(layer, state, alpha, beta, k, q, v)
    }
    fn mlp_dense(&self, names: [&str; 3], ws: [&Int16Tensor; 3], xa: &Af1, luts: &Luts) -> Option<(Af1, Sites)> {
        self.select(self.get_device_of_names(names.into_iter())).mlp_dense(names, ws, xa, luts)
    }
    fn kda_norm_gate(&self, heads: usize, dv: usize, e: i32, w: &Int16Tensor, gate: &[i64], site: &str) -> Option<(Vec<i32>, Vec<i32>, Sites, u64)> {
        // The head outputs it normalizes are where the preceding `kda_heads` left them: the current device.
        self.cards[self.current.get()].kda_norm_gate(heads, dv, e, w, gate, site)
    }
    fn sync_kda_state(&self, layer: usize, state: &mut KdaLayerState) {
        self.select(self.get_device_of_layer(layer)).sync_kda_state(layer, state)
    }
    fn mla_attention(&self, a: MlaAttnArgs<'_>) -> Option<(Vec<i32>, u64, i64, u64)> {
        self.select(self.get_device_of_layer(a.layer)).mla_attention(a)
    }
    fn dsa_scores(&self, a: DsaArgs<'_>) -> Option<Vec<i64>> {
        self.select(self.get_device_of_layer(a.layer)).dsa_scores(a)
    }
    fn device_states(&self) -> usize {
        self.cards.iter().map(|c| c.device_states()).sum()
    }
    fn layer_device(&self, a: LayerDeviceArgs<'_, '_>) -> Option<(Vec<i64>, Vec<i64>, Sites)> {
        self.select(self.get_device_of_layer(a.layer)).layer_device(a)
    }
    fn layer_device_chunk(&self, a: LayerChunkArgs<'_, '_>) -> Option<(Vec<Vec<i64>>, Vec<Vec<i64>>, Sites)> {
        self.select(self.get_device_of_layer(a.layer)).layer_device_chunk(a)
    }
    #[allow(clippy::too_many_arguments)]
    fn kda_attention<'m>(
        &self,
        layer: usize,
        state: &mut KdaLayerState,
        xa: &Af1,
        t: &dyn Fn(&str) -> std::borrow::Cow<'m, Int16Tensor>,
        exp_a: &[i16],
        branch_a: bool,
        q_scale: i64,
        luts: &Luts,
    ) -> Option<(Af1, Sites)> {
        self.select(self.get_device_of_layer(layer)).kda_attention(layer, state, xa, t, exp_a, branch_a, q_scale, luts)
    }
    fn preload_mxfp4(&self, name: &str, w: &Mxfp4Tensor) {
        self.select(self.get_device_of_name(name)).preload_mxfp4(name, w)
    }
    fn release(&self) {
        for c in &self.cards {
            c.release();
        }
    }
    fn replay_tile(&self) -> usize {
        let t = self.cards[0].replay_tile();
        assert!(self.cards.iter().all(|c| c.replay_tile() == t), "the devices replay in different tiles");
        t
    }
    fn take_mla_chunk(&self, tokens: usize) -> bool {
        self.cards[self.current.get()].take_mla_chunk(tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The names the machine uses: a layer's tensors and experts name it; the head and the final norm name none.
    #[test]
    fn a_tensor_name_gives_its_layer() {
        assert_eq!(get_layer_of_name("model.layers.0.self_attn.q_proj.weight"), Some(0));
        assert_eq!(get_layer_of_name("model.layers.92.block_sparse_moe.experts.895.w2.weight"), Some(92));
        assert_eq!(get_layer_of_name("lm_head.weight"), None);
        assert_eq!(get_layer_of_name("model.norm.weight"), None);
        assert_eq!(get_layer_of_name("model.layers.x.self_attn"), None);
    }

    /// K3.1's 93 layers over 8 devices: ranges of 11 or 12, contiguous, covering every layer once; one device a layer at
    /// the edge (N = L), and N = 1 holds them all.
    #[test]
    fn the_layers_split_contiguously_and_cover_every_layer() {
        let f = get_layer_split(93, 8);
        assert_eq!(f, vec![0, 11, 23, 34, 46, 58, 69, 81, 93]);
        assert!(f.windows(2).all(|w| (11..=12).contains(&(w[1] - w[0]))));
        assert_eq!(get_layer_split(8, 8), (0..=8).collect::<Vec<_>>());
        assert_eq!(get_layer_split(8, 3), vec![0, 2, 5, 8]);
        assert_eq!(get_layer_split(8, 1), vec![0, 8]);
    }

    #[test]
    #[should_panic(expected = "each device holds at least one layer")]
    fn more_devices_than_layers_is_refused() {
        get_layer_split(8, 9);
    }
}
