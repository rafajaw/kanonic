//! The FP64 dense route's operands, its read-back and its exactness bound, on the host (no card here).
//!
//! The route runs cuBLAS's DGEMM on a card with FP64; with its two operands swapped it would fail its own self-test on
//! a card (and read past the activations' buffer). Here the call is checked against
//! cuBLAS's documented column-major definition (`compute_dgemm_nt_reference`), fed exactly as the device is
//! (`order_fp64_operands`, `read_fp64_dots`), against the integer ALU's `matmul_bf16`. What a card computes is checked
//! on a card.

use kanonic_gpu::backend::{compute_dgemm_nt_reference, fp64_exact_by_format, is_fp64_exact, order_fp64_operands, read_fp64_dots};
use kanonic_load::weights::Int16Tensor;
use kanonic_machine::ops::{matmul_bf16, Af1};

#[test]
fn the_fp64_routes_operands_and_read_back_follow_cublas_documented_layout() {
    let (t, rows, cols) = (3usize, 5usize, 7usize);
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move |m: i64| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s % (2 * m as u64 + 1)) as i64 - m
    };
    let w = Int16Tensor {
        shape: vec![rows, cols],
        rows,
        cols,
        q: (0..rows * cols).map(|_| next(32767) as i16).collect(),
        e_rows: (0..rows).map(|r| -(r as i32)).collect(),
        per_tensor: false,
    };
    let xs: Vec<Af1> = (0..t).map(|k| Af1 { vals: (0..cols).map(|_| next((1 << 21) - 1) as i32).collect(), e: -(k as i32) }).collect();
    // The device's layouts: the weights row-major (as uploaded), the activations column-major (`k3q_i32_to_f64_cm`).
    let q: Vec<f64> = w.q.iter().map(|&v| v as f64).collect();
    let mut x_cm = vec![0.0; t * cols];
    for (k, x) in xs.iter().enumerate() {
        for c in 0..cols {
            x_cm[k + c * t] = x.vals[c] as f64;
        }
    }
    let (a, b) = order_fp64_operands(&x_cm[..], &q[..]);
    let c = compute_dgemm_nt_reference(t, rows, cols, a, b);
    for (k, x) in xs.iter().enumerate() {
        assert_eq!(read_fp64_dots(&c, t, rows, k), matmul_bf16(&w, x).dots, "token {k}: the route's dots are the ALU's");
    }
    // The premise, that the order is seen: swapped, the call reads other elements (here past the activations' end).
    let swapped = std::panic::catch_unwind(|| {
        let c = compute_dgemm_nt_reference(t, rows, cols, &q, &x_cm);
        (0..t).map(|k| read_fp64_dots(&c, t, rows, k)).collect::<Vec<_>>()
    });
    let alu: Vec<Vec<i64>> = xs.iter().map(|x| matmul_bf16(&w, x).dots).collect();
    assert!(swapped.map_or(true, |d| d != alu), "the swapped operands must not reproduce the ALU's dots");
}

#[test]
fn the_fp64_route_is_taken_only_inside_2_to_the_53() {
    let x = |m: i32| vec![Af1 { vals: vec![m, -3, 0], e: 0 }];
    assert!(is_fp64_exact(&x((1 << 22) - 1), 1 << 16), "AF1's largest magnitude at width 2^16: 2^53 − 2^31, exact");
    assert!(!is_fp64_exact(&x(1 << 22), 1 << 16), "2^22 at width 2^16 reaches 2^53: refused");
    assert!(is_fp64_exact(&x((1 << 22) - 1), 33_792), "K3.1's widest dense input");
    assert!(!is_fp64_exact(&x(1 << 20), 1 << 18), "a width past 2^17 at 2^20: refused");
    assert!(is_fp64_exact(&[], 1 << 20), "no activation: nothing to overflow");
}

/// The bound a chunk's device-resident products are taken under is [`is_fp64_exact`] at the format's largest
/// value (KF19's rail), at every width around the edge and at K3.1's: it reads no value, so it must never admit a width
/// the largest value would overflow.
#[test]
fn the_format_bound_is_the_value_bound_at_the_largest_value() {
    let w = kanonic_machine::ops::KF19_W_MAX;
    let rail = [Af1 { vals: vec![w, -w], e: 0 }];
    let edge = ((1u128 << 53) - 1) / ((1u128 << 15) * w as u128);
    for cols in [1usize, 7_168, 33_792, 1 << 16, edge as usize - 1, edge as usize, edge as usize + 1, 1 << 17] {
        assert_eq!(fp64_exact_by_format(cols), is_fp64_exact(&rail, cols), "width {cols}");
    }
    assert!(fp64_exact_by_format(1 << 16) && fp64_exact_by_format(33_792), "K3.1's widest dense input and 2^16 pass");
    assert!(!fp64_exact_by_format(edge as usize + 1), "one past the edge is refused");
}

/// What a run says of the FP64 route: nothing when its backend does not hold it, and with it the DGEMM calls it made
/// and what its first-use check found. The host device has no FP64, so a backend on it holds no route.
#[test]
fn a_run_says_what_the_fp64_route_did_only_when_its_backend_holds_it() {
    let st = kanonic_gpu::backend::GpuStats::default();
    assert_eq!(st.fp64_line(), None, "no route, no line");
    st.fp64_enabled.set(true);
    assert_eq!(st.fp64_line().as_deref(), Some("FP64 route: 0 DGEMM call(s); first-use check not reached"));
    st.fp64_dgemms.set(7);
    st.fp64_checked.set(Some(true));
    assert_eq!(st.fp64_line().as_deref(), Some("FP64 route: 7 DGEMM call(s); first-use check passed"));
    st.fp64_checked.set(Some(false));
    assert_eq!(st.fp64_line().as_deref(), Some("FP64 route: 7 DGEMM call(s); first-use check REFUSED"));
    st.fp64_dev_checked.set(Some(true));
    assert_eq!(st.fp64_line().as_deref(), Some("FP64 route: 7 DGEMM call(s); first-use check REFUSED; the device-resident path's check passed"));
    st.fp64_dev_checked.set(Some(false));
    assert_eq!(st.fp64_line().as_deref(), Some("FP64 route: 7 DGEMM call(s); first-use check REFUSED; the device-resident path's check REFUSED"));
    let host = kanonic_gpu::backend::GpuBackend::new(kanonic_gpu::backend::HostDevice::default());
    assert!(!host.stats().fp64_enabled.get() && host.stats().fp64_line().is_none(), "the host device holds no FP64 route");
}
