//! **K3PDAM's table**: the bytes `K3pdaItem::table` writes are the ones the kernel's
//! `struct k3q_k3pda_item` reads. The kernel source asserts its layout (`static_assert` with `offsetof`); this test
//! holds the Rust side to the same numbers, and reads the kernel source to hold both to one statement.

use kanonic_gpu::backend::K3pdaItem;

fn u64_at(t: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(t[at..at + 8].try_into().expect("8 bytes"))
}

fn i32_at(t: &[u8], at: usize) -> i32 {
    i32::from_le_bytes(t[at..at + 4].try_into().expect("4 bytes"))
}

#[test]
fn the_k3pdam_table_is_the_kernels_layout() {
    let a = K3pdaItem { codes: 0x1111, w_se: 0x2222, planes: 0x3333, x_se: 0x4444, rows: 17, cols: 2048, dots: 0x5555, e_acc: 0x6666 };
    let b = K3pdaItem { codes: 0x7777, rows: 9, cols: 512, ..a };
    let c = K3pdaItem { codes: 0x8888, rows: 8, ..a };
    let (t, blocks) = K3pdaItem::table(&[a, b, c], 8);
    assert_eq!(t.len(), 3 * 64, "64 bytes an item");
    for (k, it) in [a, b, c].iter().enumerate() {
        let o = 64 * k;
        let ptrs: Vec<u64> = (0..6).map(|j| u64_at(&t, o + 8 * j)).collect();
        assert_eq!(ptrs, vec![it.codes, it.w_se, it.planes, it.x_se, it.dots, it.e_acc], "item {k}: the six pointers at 0, 8, .., 40");
        assert_eq!((i32_at(&t, o + 48), i32_at(&t, o + 52), i32_at(&t, o + 60)), (it.rows as i32, it.cols as i32, 0), "item {k}: rows at 48, cols at 52, a zero pad at 60");
    }
    // The first blocks: 0, then ceil(17 / 8) = 3, then 3 + ceil(9 / 8) = 5; the grid 5 + 1 = 6.
    assert_eq!((i32_at(&t, 56), i32_at(&t, 64 + 56), i32_at(&t, 128 + 56)), (0, 3, 5), "each item's first block at 56");
    assert_eq!(blocks, 6, "the launch's blocks: ceil(rows / 8) an item");
    let src = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("c/k3q_kernels.cu")).expect("the kernel source");
    for stated in [
        "sizeof(struct k3q_k3pda_item) == 64",
        "offsetof(struct k3q_k3pda_item, planes) == 16",
        "offsetof(struct k3q_k3pda_item, e_acc) == 40",
        "offsetof(struct k3q_k3pda_item, rows) == 48",
        "offsetof(struct k3q_k3pda_item, cols) == 52",
        "offsetof(struct k3q_k3pda_item, block0) == 56",
    ] {
        assert!(src.contains(stated), "the kernel source asserts `{stated}`");
    }
    assert!(src.contains("unsigned long long bytes, w_se, planes, x_se, dots, e_acc;"), "the kernel's pointer order is the table's");
}
