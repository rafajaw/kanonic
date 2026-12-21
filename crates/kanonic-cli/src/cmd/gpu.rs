//! The one way a command opens a card: `--gpu <ptx>` with `--gpu-test-vectors DIR`, the test vector sets the device
//! is qualified on before it serves (`kanonic_gpu::qualify`). The source tree holds them under
//! [`kanonic_gpu::qualify::CORPUS_DIR`].

use std::collections::BTreeMap;
use kanonic_gpu::backend::CudaDevice;
use kanonic_gpu::qualify::CORPUS_DIR;

/// The flag that names the test vector sets' directory, without its dashes: the key the three functions below read.
/// Each command's own list of flags names it too (`claim`, `stream layer`, `verify`, `challenge`, `check-tokens`).
const FLAG: &str = "gpu-test-vectors";

/// What a command says of `--gpu <ptx>` given without the flag.
fn say_what_a_ptx_needs(ptx: &str) -> String {
    format!("--gpu {ptx} needs --{FLAG} DIR, the test vector sets the device is qualified on before it serves (the source tree's {CORPUS_DIR})")
}

/// `--gpu-test-vectors` goes with a PTX. With `--gpu host` or with no `--gpu` there is no card to qualify, and a flag
/// a mode cannot honour is refused (exit 2).
pub(crate) fn refuse_vectors_without_a_ptx(a: &BTreeMap<String, String>, tool: &str) {
    if a.contains_key(FLAG) && matches!(a.get("gpu").map(String::as_str), None | Some("host")) {
        eprintln!("{tool}: --{FLAG} goes with --gpu <ptx>: the host device and the CPU are not qualified on test vector sets");
        std::process::exit(2);
    }
}

/// A command that STOPS when its card does not open (a claim, a layer run) refuses `--gpu <ptx>` with no
/// `--gpu-test-vectors` at once, before any load (exit 2). The verifier does not call this: a card it cannot open is
/// said, and the CPU rules.
pub(crate) fn require_vectors_with_a_ptx(a: &BTreeMap<String, String>, tool: &str) {
    if let Some(ptx) = a.get("gpu").filter(|g| g.as_str() != "host") {
        if !a.contains_key(FLAG) {
            eprintln!("{tool}: {}", say_what_a_ptx_needs(ptx));
            std::process::exit(2);
        }
    }
}

/// The card `--gpu <ptx>` names, qualified on the sets `--gpu-test-vectors` names, or why it did not open: the flag
/// missing, the PTX unreadable, or [`CudaDevice::open`]'s refusal. What a command does with a card that did not open
/// is the command's (a claim stops; the verifier rules on the CPU).
pub(crate) fn open_card(a: &BTreeMap<String, String>, ptx: &str) -> Result<CudaDevice, String> {
    open_card_at(a, ptx, 0)
}

/// [`open_card`] for the card of driver ordinal `ordinal` (`--gpu-devices`: each card is opened and qualified).
pub(crate) fn open_card_at(a: &BTreeMap<String, String>, ptx: &str, ordinal: i32) -> Result<CudaDevice, String> {
    let vectors = a.get(FLAG).ok_or_else(|| say_what_a_ptx_needs(ptx))?;
    let text = std::fs::read_to_string(ptx).map_err(|e| format!("{ptx}: {e}"))?;
    let opts = kanonic_gpu::cuda::CudaOptions { ordinal, ..cuda_options(a, "kanonic") };
    CudaDevice::open_with(&text, std::path::Path::new(vectors), opts)
}

/// `--gpu-devices N`: the devices `--gpu` spreads the model over, split by layers (`kanonic_gpu::split`). Read by the
/// commands that run the whole model (`claim`, `check-tokens`, `challenge`); 1 when absent.
pub(crate) const DEVICES_FLAG: &str = "gpu-devices";

/// `--gpu-shard N`: the cards `--gpu` splits the products over, by rows: every dense product but the router's, and
/// the routed experts (`kanonic_gpu::backend::GpuBackend::with_shards`). Card 0, the home card, runs everything else
/// and gathers the exact dots. Read by the commands that run the whole model; 1 when absent; not with `--gpu-devices`
/// or `--gpu-expert-budget-mb`.
pub(crate) const SHARD_FLAG: &str = "gpu-shard";

/// `--gpu-w2-placed LIST` (with `--gpu-shard N`, N of 2 or more): every routed expert's w2 placed WHOLE on the cards
/// (`kanonic_gpu::backend::GpuBackend::with_w2_placed`) instead of split by rows; LIST the experts given a second
/// placement, comma-separated ids, or `none`.
pub(crate) const W2_FLAG: &str = "gpu-w2-placed";

/// The experts `--gpu-w2-placed` gives a second placement; `None` when the flag is absent. Refused without
/// `--gpu-shard N` of 2 or more, and on a LIST that is neither `none` nor ids.
fn get_w2_placed(a: &BTreeMap<String, String>, tool: &str, shards: usize) -> Option<Vec<usize>> {
    let v = a.get(W2_FLAG)?;
    if shards < 2 {
        eprintln!("{tool}: --{W2_FLAG} needs --{SHARD_FLAG} N with N of 2 or more (the cards it places w2 on)");
        std::process::exit(2);
    }
    if v == "none" {
        return Some(Vec::new());
    }
    match v.split(',').map(|x| x.trim().parse::<usize>()).collect::<Result<Vec<usize>, _>>() {
        Ok(ids) => Some(ids),
        Err(_) => {
            eprintln!("{tool}: --{W2_FLAG} `{v}` is neither `none` nor expert ids, comma-separated");
            std::process::exit(2)
        }
    }
}

/// The count `--gpu-devices` gives (1 when absent); a count that is not 1 or more, or the flag without `--gpu`, stops
/// the command (exit 2).
fn get_device_count(a: &BTreeMap<String, String>, tool: &str) -> usize {
    get_card_count(a, tool, DEVICES_FLAG)
}

/// The count of cards a flag (`--gpu-devices`, `--gpu-shard`) gives: 1 when absent; not 1 or more, or the flag without
/// `--gpu`, stops the command (exit 2).
fn get_card_count(a: &BTreeMap<String, String>, tool: &str, flag: &str) -> usize {
    let Some(v) = a.get(flag) else { return 1 };
    if !a.contains_key("gpu") {
        eprintln!("{tool}: --{flag} needs --gpu (the devices it names)");
        std::process::exit(2);
    }
    match v.parse::<usize>() {
        Ok(n) if n >= 1 => n,
        _ => {
            eprintln!("{tool}: --{flag} `{v}` is not a count of devices (1 or more)");
            std::process::exit(2)
        }
    }
}

/// One backend sharded over cards: `home` (card 0) with `extra` (cards 1 … N−1) splitting the FFN products by rows; one
/// device line, the home card's. `Err` when the cards' copies fail their self-test (this machine failed).
fn assemble_sharded<D: kanonic_gpu::backend::Device + 'static>(
    home: kanonic_gpu::backend::GpuBackend<D>,
    extra: Vec<D>,
    w2_twice: Option<&[usize]>,
) -> Result<(Box<dyn kanonic_machine::model::MatmulBackend>, Device), String> {
    let n = extra.len() + 1;
    let name = home.device_name();
    let mut b = home.with_shards(extra)?;
    if let Some(t) = w2_twice {
        b = b.with_w2_placed(t);
    }
    let d = Device { devices: vec![(format!("{name} (the home card of {n}, the FFN products split by rows)"), b.stats())] };
    Ok((Box::new(b), d))
}

/// One backend for the machine over `cards`: the card itself when there is one, the layer split over `layers` layers
/// otherwise; and the run's record of every device.
fn assemble<D: kanonic_gpu::backend::Device + 'static>(
    cards: Vec<kanonic_gpu::backend::GpuBackend<D>>,
    layers: usize,
) -> (Box<dyn kanonic_machine::model::MatmulBackend>, Device) {
    let n = cards.len();
    if n == 1 {
        let b = cards.into_iter().next().unwrap();
        let d = Device { devices: vec![(b.device_name(), b.stats())] };
        return (Box::new(b), d);
    }
    let split = kanonic_gpu::split::SplitBackend::build(cards, layers);
    let devices = split
        .cards()
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let r = split.layers_of(i);
            (format!("{} (device {} of {n}, layers {}-{})", b.device_name(), i + 1, r.start, r.end - 1), b.stats())
        })
        .collect();
    (Box::new(split), Device { devices })
}

/// The backend `--gpu` names, over the `--gpu-devices` devices ([`DEVICES_FLAG`]), for a model of `layers` layers: `host`
/// the host device (N of them: the tests' stand-in for cards), or a PTX's cards 0..N, each opened and qualified
/// ([`open_card_at`]). `None` with no `--gpu`; `Err` names the first card that did not open or qualify (exit 3 at the
/// callers: this machine failed). A device count the model cannot hold is a refused flag (exit 2), here.
pub(crate) fn build_backend(
    a: &BTreeMap<String, String>,
    layers: usize,
    tool: &str,
) -> Option<Result<(Box<dyn kanonic_machine::model::MatmulBackend>, Device), String>> {
    // The counts first: `--gpu-devices` or `--gpu-shard` without `--gpu` is refused, not ignored.
    let n = get_device_count(a, tool);
    let s = get_card_count(a, tool, SHARD_FLAG);
    if s > 1 && a.contains_key(DEVICES_FLAG) {
        eprintln!("{tool}: --{SHARD_FLAG} and --{DEVICES_FLAG} split the model two ways: give one");
        std::process::exit(2);
    }
    if s > 1 && a.contains_key("gpu-expert-budget-mb") {
        eprintln!("{tool}: --{SHARD_FLAG} and --gpu-expert-budget-mb do not go together: give one");
        std::process::exit(2);
    }
    let w2 = get_w2_placed(a, tool, s);
    let gpu = a.get("gpu")?;
    if s > 1 {
        return Some(if gpu == "host" {
            let home = kanonic_gpu::backend::GpuBackend::build(host_device(), gpu_options(a, tool));
            assemble_sharded(home, (1..s).map(|_| host_device()).collect(), w2.as_deref())
        } else {
            let mut cards = Vec::with_capacity(s);
            for i in 0..s {
                match open_card_at(a, gpu, i as i32) {
                    Ok(dev) => cards.push(dev),
                    Err(e) => return Some(Err(format!("device {i}: {e}"))),
                }
            }
            let extra = cards.split_off(1);
            let home = kanonic_gpu::backend::GpuBackend::build(cards.pop().expect("card 0"), gpu_options(a, tool));
            assemble_sharded(home, extra, w2.as_deref())
        });
    }
    if n > layers {
        eprintln!("{tool}: --{DEVICES_FLAG} {n}: the model has {layers} layers (each device holds at least one)");
        std::process::exit(2);
    }
    Some(if gpu == "host" {
        let cards = (0..n).map(|_| kanonic_gpu::backend::GpuBackend::build(host_device(), gpu_options(a, tool))).collect();
        Ok(assemble(cards, layers))
    } else {
        let mut cards = Vec::with_capacity(n);
        for i in 0..n {
            match open_card_at(a, gpu, i as i32) {
                Ok(dev) => cards.push(kanonic_gpu::backend::GpuBackend::build(dev, gpu_options(a, tool))),
                Err(e) => return Some(Err(if n > 1 { format!("device {i}: {e}") } else { e })),
            }
        }
        Ok(assemble(cards, layers))
    })
}

/// The flags every command with `--gpu` reads beside it (the route and report switches are flags; the
/// libraries read no environment). None changes a value: each routes or reports.
pub(crate) const DEVICE_FLAGS: &[&str] = &["gpu-expert-budget-mb", "gpu-fp64", "gpu-off", "kernel-times"];

/// A `--name 0|1` flag: absent, `false`; refused by name (exit 2) when it is not `0` or `1`.
pub(crate) fn get_switch(a: &BTreeMap<String, String>, tool: &str, name: &str) -> bool {
    crate::get_flag_with::<u8>(a, tool, name, "0 or 1", |&v| v <= 1) == Some(1)
}

/// The backend's options from the flags: `--gpu-off LIST` (kernel families, comma-separated: `mid`, `kda`,
/// `norm`, `shared`, `katt`, `layer`, `mla`, `dsa`, `chunk`, `k2f`, `k13f`, `k6p`; an unknown one refused
/// by name), `--gpu-fp64 1`,
/// `--gpu-expert-budget-mb N`. TESTING, from the environment until the tools binary holds it: `K3Q_GPU_LIFETIME=1`.
pub(crate) fn gpu_options(a: &BTreeMap<String, String>, tool: &str) -> kanonic_gpu::backend::GpuOptions {
    let mut o = kanonic_gpu::backend::GpuOptions::default();
    if let Some(list) = a.get("gpu-off") {
        for name in list.split(',') {
            if !o.turn_off(name.trim()) {
                eprintln!("{tool}: --gpu-off: `{name}` is not a kernel family (mid, kda, norm, shared, katt, layer, mla, dsa, chunk, k2f, k13f, k6p)");
                std::process::exit(2);
            }
        }
    }
    o.fp64 = get_switch(a, tool, "gpu-fp64");
    o.expert_budget_mb = crate::get_flag(a, tool, "gpu-expert-budget-mb", "a count of MiB");
    o.say_lifetime = say_lifetime();
    o
}

/// The CUDA context's options from the flags: `--kernel-times 1`. TESTING: `K3Q_GPU_LIFETIME=1`.
pub(crate) fn cuda_options(a: &BTreeMap<String, String>, tool: &str) -> kanonic_gpu::cuda::CudaOptions {
    kanonic_gpu::cuda::CudaOptions { kernel_times: get_switch(a, tool, "kernel-times"), say_lifetime: say_lifetime(), ordinal: 0 }
}

/// TESTING: `K3Q_GPU_LIFETIME=1` (the only environment the binary reads for a device, with the host device's fault).
fn say_lifetime() -> bool {
    crate::is_tools() && std::env::var_os("K3Q_GPU_LIFETIME").is_some_and(|v| v == "1")
}

/// The host device; TESTING: `K3Q_GPU_HOST_FAULT_AT=N` makes its N-th memory call, and every later one, fail.
pub(crate) fn host_device() -> kanonic_gpu::backend::HostDevice {
    if !crate::is_tools() {
        return kanonic_gpu::backend::HostDevice::default();
    }
    match std::env::var("K3Q_GPU_HOST_FAULT_AT") {
        Ok(v) => kanonic_gpu::backend::HostDevice::fail_from(v.parse::<u64>().unwrap_or_else(|_| {
            eprintln!("K3Q_GPU_HOST_FAULT_AT `{v}` is not a call number");
            std::process::exit(2)
        })),
        Err(_) => kanonic_gpu::backend::HostDevice::default(),
    }
}

/// The devices a command runs on (one, or `--gpu-devices` of them), kept to say what each ran ([`Device::report`]).
pub struct Device {
    devices: Vec<(String, std::rc::Rc<kanonic_gpu::backend::GpuStats>)>,
}

impl Device {
    /// The first device's name and counters: the one device, or the home card of a row split.
    pub(crate) fn home(&self) -> (String, std::rc::Rc<kanonic_gpu::backend::GpuStats>) {
        self.devices[0].clone()
    }

    /// What each device ran ([`report_device`]), in device order.
    pub fn report(&self) {
        for (name, stats) in &self.devices {
            report_device(name, stats);
        }
    }
}

/// The batching paths a run took, on stderr (each line only when the path ran): K3PDAM's launches and the expert
/// products they carried, the BF16 groups (an MLA pass's products of one activation, one round trip each) and the
/// products AF1-stored on the device. `report_device` and `stream layer` print them, so a card's run shows which paths it took.
pub(crate) fn report_levers(st: &kanonic_gpu::backend::GpuStats) {
    if st.k3pdam_calls.get() > 0 {
        eprintln!("K3PDAM: {} launches over {} expert products", st.k3pdam_calls.get(), st.k3pdam_items.get());
    }
    if st.bf16_groups.get() > 0 {
        eprintln!("BF16 GROUPS: {} (products of one activation, one round trip each)", st.bf16_groups.get());
    }
    if st.bf16_stored.get() > 0 {
        eprintln!("BF16 STORED: {} products AF1-stored on the device where they were computed", st.bf16_stored.get());
    }
    if st.shard_products.get() > 0 || st.shard_expert_batches.get() > 0 {
        eprintln!("SHARDED: {} dense products and {} routed expert batches split by rows over the cards", st.shard_products.get(), st.shard_expert_batches.get());
    }
}

/// **What a device ran, on stderr**, so a run whose work was done on the CPU cannot pass for the device's, and a timed
/// run says what its time bought: the `GPU <device>: ...` line (its counts), the FP64 route's line when the backend
/// holds the route, the memory it was given (`DEVICE MEMORY:`), and with `--kernel-times 1` on a card one `KTIME` line a
/// kernel and their total.
pub(crate) fn report_device(name: &str, st: &kanonic_gpu::backend::GpuStats) {
    eprintln!(
        "GPU {name}: {} whole-layer steps; {} FFN-half steps; {} whole KDA attentions; {} MLA cores; {} DSA score sets; \
         {} dense and {} expert products; {} declined; {} KDA syncs",
        st.layer_calls.get(), st.ffn_calls.get(), st.katt_calls.get(), st.mla_calls.get(), st.dsa_calls.get(),
        st.dense_calls.get(), st.expert_calls.get(), st.declined.get(), st.kda_syncs.get()
    );
    if st.chunk_calls.get() > 0 {
        eprintln!("CHUNKED LAYER STEPS: {} over {} token-layers", st.chunk_calls.get(), st.chunk_tokens.get());
    }
    if st.mla_chunk_calls.get() > 0 {
        eprintln!("CHUNKED MLA HALVES: {} over {} token-layers", st.mla_chunk_calls.get(), st.mla_chunk_tokens.get());
    }
    if st.ffn_chunk_calls.get() > 0 {
        eprintln!("CHUNKED FFN HALVES: {} over {} token-layers", st.ffn_chunk_calls.get(), st.ffn_chunk_tokens.get());
    }
    if st.mla_appends.get() > 0 {
        eprintln!(
            "MLA APPENDS: {} rows derived into the device's mirrors, {} uploaded to them, {} mirrors grown on the device",
            st.mla_appends.get(), st.mla_rows.get(), st.mla_grows.get()
        );
    }
    if st.w2_placed_slots.get() > 0 {
        eprintln!("W2 PLACED: {} expert slots ran their w2 on a placement, {} of them on a second one", st.w2_placed_slots.get(), st.w2_second_slots.get());
    }
    if st.leaf_hashes.get() > 0 {
        eprintln!("STATE LEAVES: {} KDA head leaves hashed on the device (the states left there at a commit)", st.leaf_hashes.get());
    }
    if st.mla_halves.get() > 0 {
        eprintln!("MLA PASSES: {} on the device as one chain; {} of them read their scores to select", st.mla_halves.get(), st.mla_score_reads.get());
    }
    report_levers(st);
    if let Some(l) = st.fp64_line() {
        eprintln!("{l}");
    }
    eprintln!(
        "DEVICE MEMORY: {} tensors uploaded ({} bytes); the experts' resident peak {} bytes",
        st.tensors_uploaded.get(), st.bytes_uploaded.get(), st.expert_bytes_peak.get()
    );
    let ktime = st.ktime.borrow().clone();
    if let Some(t) = ktime {
        match t.report() {
            Ok(rows) => {
                for (n, c, ms) in &rows {
                    eprintln!("KTIME {n}: {c} launches, {ms:.3} ms in all, {:.4} ms a launch", ms / (*c).max(1) as f64);
                }
                eprintln!("KTIME total: {:.3} ms of kernel time", rows.iter().map(|r| r.2).sum::<f64>());
            }
            Err(e) => eprintln!("KTIME !! the kernel timer could not be read: {e}"),
        }
    }
}

/// Install on `model` the device `--gpu` names: `host` (the host device), or a PTX's card ([`open_card`]). `None` with
/// no `--gpu`. For a command that must not finish on the CPU when a device was asked for (a replay, a token check: a
/// run that fell back would be read, and timed, as the device's): a card that does not open or qualify is said, and the
/// command stops (exit 3: this machine failed).
pub(crate) fn install_device(a: &BTreeMap<String, String>, model: &mut kanonic_machine::model::Model, tool: &str) -> Option<Device> {
    let (b, d) = build_backend(a, model.cfg.num_hidden_layers, tool)?.unwrap_or_else(|e| {
        eprintln!("{tool}: --gpu: {e}");
        std::process::exit(3);
    });
    model.set_backend(b);
    Some(d)
}
