//! Test utilities: the synthetic tiny `qwen4exp` GGUF builder shared by the
//! integration tests and the `synthetic_dump` example — also the fixture
//! for cross-checks against llama.cpp itself (the reference engine runs
//! the same file).

use std::fs;
use std::path::Path;

use deepinfer_core::Result;

/// A minimal deterministic f32 fill (xorshift on the tensor index).
fn fill(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 8) as i32 % 2000) as f32 / 1000.0 - 1.0
        })
        .collect()
}

/// The metadata values the writer emits.
#[derive(Clone)]
pub enum Val {
    /// u32
    U32(u32),
    /// f32
    F32(f32),
    /// string
    Str(String),
    /// i64 array
    I64(Vec<i64>),
    /// u64 array (the PLE hash constants — the reference writes u64)
    U64Arr(Vec<u64>),
    /// u32 array
    U32Arr(Vec<u32>),
    /// f32 array
    F32Arr(Vec<f32>),
    /// string array
    StrArr(Vec<String>),
}

/// The in-test GGUF v3 writer (F32 tensors only — geometry, not speed).
pub struct Writer {
    /// Metadata pairs in file order.
    pub kv: Vec<(String, Val)>,
    /// Tensors: name, dims, values.
    pub tensors: Vec<(String, Vec<u64>, Vec<f32>)>,
}

impl Writer {
    /// An empty writer.
    #[must_use]
    pub fn new() -> Writer {
        Writer { kv: Vec::new(), tensors: Vec::new() }
    }

    fn put_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn put_val(out: &mut Vec<u8>, v: &Val) {
        match v {
            Val::U32(x) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
            }
            Val::F32(x) => {
                out.extend_from_slice(&6u32.to_le_bytes());
                out.extend_from_slice(&x.to_le_bytes());
            }
            Val::Str(s) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                Self::put_str(out, s);
            }
            Val::I64(vs) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&11u32.to_le_bytes());
                out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
                for x in vs {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Val::U64Arr(vs) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&10u32.to_le_bytes());
                out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
                for x in vs {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Val::U32Arr(vs) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
                for x in vs {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Val::F32Arr(vs) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&6u32.to_le_bytes());
                out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
                for x in vs {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
            Val::StrArr(vs) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&8u32.to_le_bytes());
                out.extend_from_slice(&(vs.len() as u64).to_le_bytes());
                for s in vs {
                    Self::put_str(out, s);
                }
            }
        }
    }

    /// The serialized file.
    #[must_use]
    pub fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&0x4655_4747u32.to_le_bytes()); // GGUF
        out.extend_from_slice(&3u32.to_le_bytes()); // v3
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kv.len() as u64).to_le_bytes());
        for (k, v) in &self.kv {
            Self::put_str(&mut out, k);
            Self::put_val(&mut out, v);
        }
        let mut dir = Vec::new();
        let mut data: Vec<u8> = Vec::new();
        let mut cur = 0u64;
        for (name, dims, vals) in &self.tensors {
            let aligned = cur.div_ceil(32) * 32;
            Self::put_str(&mut dir, name);
            dir.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                dir.extend_from_slice(&d.to_le_bytes());
            }
            dir.extend_from_slice(&0u32.to_le_bytes()); // F32
            dir.extend_from_slice(&aligned.to_le_bytes());
            let mut tdata = Vec::new();
            for v in vals {
                tdata.extend_from_slice(&v.to_le_bytes());
            }
            while data.len() < aligned as usize {
                data.push(0);
            }
            data.extend_from_slice(&tdata);
            cur = aligned + tdata.len() as u64;
        }
        out.extend_from_slice(&dir);
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(&data);
        out
    }
}

impl Default for Writer {
    fn default() -> Self {
        Self::new()
    }
}

/// Which modules the synthetic model carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Modules {
    /// The 4th layer runs QSA (else all four are GDN).
    pub qsa: bool,
    /// Layer 1 carries the PLE module.
    pub ple: bool,
    /// `blk.4` carries the MTP head (a QSA block + `nextn.*`).
    pub mtp: bool,
}

impl Default for Modules {
    fn default() -> Self {
        Modules { qsa: true, ple: true, mtp: false }
    }
}

/// Writes a variant synthetic model to `path`. Returns the vocab.
///
/// # Errors
/// [`deepinfer_core::Error::Io`] on write failure.
pub fn write_variant(path: &Path, m: Modules) -> Result<u32> {
    let (bytes, vocab) = build_with(m);
    fs::write(path, bytes).map_err(|e| deepinfer_core::Error::Io(format!("write {}: {e}", path.display())))?;
    Ok(vocab)
}

/// Builds the synthetic model and writes it to `path`. Returns the vocab.
///
/// # Errors
/// [`deepinfer_core::Error::Io`] on write failure.
pub fn write_synthetic_gguf(path: &Path) -> Result<u32> {
    let (bytes, vocab) = build();
    fs::write(path, bytes).map_err(|e| deepinfer_core::Error::Io(format!("write {}: {e}", path.display())))?;
    Ok(vocab)
}

/// The synthetic geometry (every module present; 41-token vocab).
#[must_use]
pub fn build() -> (Vec<u8>, u32) {
    build_with(Modules::default())
}

/// The parameterized synthetic geometry (the bisect fixtures).
#[must_use]
pub fn build_with(m: Modules) -> (Vec<u8>, u32) {
    const D: u64 = 64; // n_embd
    const HC: u64 = 2;
    const LR: u64 = 16;
    const HCD: u64 = D * HC;
    const VH: u64 = 4; // gdn value heads
    const VD: u64 = 8; // gdn value head dim
    const KH: u64 = 2; // gdn key heads
    const KD: u64 = 8; // gdn key head dim
    const KEYD: u64 = KH * KD;
    const VALD: u64 = VH * VD;
    const CONVD: u64 = 2 * KEYD + VALD;
    const HEADS: u64 = 2; // qsa heads
    const KVH: u64 = 1;
    const HD: u64 = 16; // head dim (>= n_rot)
    const IDXH: u64 = 2;
    const IDX: u64 = 16; // indexer key length (>= n_rot)
    const NFF: u64 = 16;
    const NEXP: u64 = 4;
    const PLE_HEADS: u64 = 4;
    const PLE_HD: u64 = 16; // the table row width (embedding_length_per_layer_input)
    const VOCAB: u32 = 41;

    let mut w = Writer::new();
    let kv = |w: &mut Writer, k: &str, v: Val| w.kv.push((k.to_string(), v));
    kv(&mut w, "general.architecture", Val::Str("qwen4exp".into()));
    kv(&mut w, "general.alignment", Val::U32(32));
    kv(&mut w, "qwen4exp.embedding_length", Val::U32(D as u32));
    kv(&mut w, "qwen4exp.vocab_size", Val::U32(VOCAB));
    kv(&mut w, "qwen4exp.block_count", Val::U32(if m.mtp { 5 } else { 4 }));
    if m.mtp {
        kv(&mut w, "qwen4exp.nextn_predict_layers", Val::U32(1));
    }
    kv(&mut w, "qwen4exp.context_length", Val::U32(512));
    kv(&mut w, "qwen4exp.attention.head_count", Val::U32(HEADS as u32));
    kv(&mut w, "qwen4exp.attention.head_count_kv", Val::U32(KVH as u32));
    kv(&mut w, "qwen4exp.attention.key_length", Val::U32(HD as u32));
    kv(&mut w, "qwen4exp.attention.value_length", Val::U32(HD as u32));
    kv(&mut w, "qwen4exp.attention.layer_norm_rms_epsilon", Val::F32(1e-6));
    kv(&mut w, "qwen4exp.rope.freq_base", Val::F32(10_000.0));
    kv(&mut w, "qwen4exp.rope.dimension_sections", Val::U32Arr(vec![4, 2, 2, 0]));
    kv(
        &mut w,
        "qwen4exp.attention.recurrent_layers",
        Val::U32Arr(if m.qsa {
            if m.mtp {
                vec![1, 1, 1, 0, 0]
            } else {
                vec![1, 1, 1, 0]
            }
        } else {
            if m.mtp {
                vec![1, 1, 1, 1, 0]
            } else {
                vec![1, 1, 1, 1]
            }
        }),
    );
    kv(&mut w, "qwen4exp.full_attention_interval", Val::U32(4));
    kv(&mut w, "qwen4exp.ssm.conv_kernel", Val::U32(4));
    kv(&mut w, "qwen4exp.ssm.inner_size", Val::U32(VALD as u32));
    kv(&mut w, "qwen4exp.ssm.state_size", Val::U32(KD as u32));
    kv(&mut w, "qwen4exp.ssm.time_step_rank", Val::U32(VH as u32));
    kv(&mut w, "qwen4exp.ssm.group_count", Val::U32(KH as u32));
    kv(&mut w, "qwen4exp.hyper_connection.count", Val::U32(HC as u32));
    kv(&mut w, "qwen4exp.hyper_connection.low_rank", Val::U32(LR as u32));
    kv(&mut w, "qwen4exp.attention.indexer.head_count", Val::U32(IDXH as u32));
    kv(&mut w, "qwen4exp.attention.indexer.key_length", Val::U32(IDX as u32));
    kv(&mut w, "qwen4exp.attention.indexer.top_k", Val::U32(8));
    kv(
        &mut w,
        "qwen4exp.attention.compress_ratios",
        Val::U32Arr(if m.qsa {
            if m.mtp {
                vec![0, 0, 0, 4, 4]
            } else {
                vec![0, 0, 0, 4]
            }
        } else {
            vec![0, 0, 0, 0]
        }),
    );
    kv(&mut w, "qwen4exp.expert_count", Val::U32(NEXP as u32));
    kv(&mut w, "qwen4exp.expert_used_count", Val::U32(2));
    kv(&mut w, "qwen4exp.expert_feed_forward_length", Val::U32(NFF as u32));
    kv(&mut w, "qwen4exp.expert_shared_feed_forward_length", Val::U32(NFF as u32));
    if m.ple {
        kv(&mut w, "qwen4exp.ple.layers", Val::U32Arr(vec![1]));
    }
    if m.ple {
        kv(&mut w, "qwen4exp.ple.ngram_size", Val::U32(3));
        kv(&mut w, "qwen4exp.ple.heads_per_ngram", Val::U32(2));
        kv(&mut w, "qwen4exp.ple.conv_kernel", Val::U32(3));
        kv(&mut w, "qwen4exp.ple.eos_token_id", Val::U32(3));
        kv(&mut w, "qwen4exp.embedding_length_per_layer_input", Val::U32(PLE_HD as u32));
        kv(&mut w, "qwen4exp.ple.layer_multipliers", Val::U64Arr(vec![11, 22, 33]));
        kv(&mut w, "qwen4exp.ple.head_offsets", Val::U64Arr(vec![0, 32, 64, 96]));
        kv(&mut w, "qwen4exp.ple.head_vocab_sizes", Val::U64Arr(vec![32, 40, 48, 56]));
    }
    // The tokenizer: 30 printable chars + 'Ġ' (byte-level space) — BPE
    // merges omitted (per-byte fallback), scores all zero.
    let mut tokens: Vec<String> = "abcdefghijklmnopqrstuvwxyz0123456789".chars().map(|c| c.to_string()).collect();
    tokens.push("!".into());
    tokens.push("?".into());
    tokens.push(".".into());
    tokens.push("#".into());
    tokens.push("\u{0120}".to_string());
    debug_assert_eq!(tokens.len(), VOCAB as usize);
    kv(&mut w, "tokenizer.ggml.model", Val::Str("gpt2".into()));
    kv(&mut w, "tokenizer.ggml.pre", Val::Str("qwen4".into()));
    kv(&mut w, "tokenizer.ggml.tokens", Val::StrArr(tokens));
    kv(&mut w, "tokenizer.ggml.scores", Val::F32Arr(vec![0.0; VOCAB as usize]));
    kv(&mut w, "tokenizer.ggml.merges", Val::StrArr(vec![]));
    kv(&mut w, "tokenizer.ggml.eos_token_id", Val::U32(39));

    let t = |w: &mut Writer, name: String, dims: Vec<u64>, seed: u64| {
        let n: usize = dims.iter().product::<u64>() as usize;
        w.tensors.push((name, dims, fill(seed, n)));
    };
    // Model level.
    t(&mut w, "token_embd.weight".into(), vec![D, VOCAB as u64], 1);
    t(&mut w, "output.weight".into(), vec![D, VOCAB as u64], 2);
    t(&mut w, "output_hc_norm.weight".into(), vec![HCD], 3);
    t(&mut w, "output_hc_down.weight".into(), vec![HCD, LR], 4);
    t(&mut w, "output_hc_up.weight".into(), vec![LR, HCD], 5);
    // The PLE table [head_dim, rows].
    let ple_rows: u64 = 96 + 56;
    if m.ple {
        t(&mut w, "per_layer_token_embd.weight".into(), vec![PLE_HD, ple_rows], 6);
    }
    for il in 0..4u64 {
        let n = |p: &str| format!("blk.{il}.{p}");
        t(&mut w, n("hc_attn_norm.weight"), vec![HCD], 10 + il * 10);
        t(&mut w, n("hc_attn_down_inject.weight"), vec![HCD, LR + HC], 11 + il * 10);
        t(&mut w, n("hc_attn_up.weight"), vec![LR, HCD], 12 + il * 10);
        t(&mut w, n("hc_ffn_norm.weight"), vec![HCD], 13 + il * 10);
        t(&mut w, n("hc_ffn_down_inject.weight"), vec![HCD, LR + HC], 14 + il * 10);
        t(&mut w, n("hc_ffn_up.weight"), vec![LR, HCD], 15 + il * 10);
        t(&mut w, n("ffn_gate_inp.weight"), vec![D, NEXP], 16 + il * 10);
        t(&mut w, n("ffn_gate_exps.weight"), vec![D, NFF, NEXP], 17 + il * 10);
        t(&mut w, n("ffn_up_exps.weight"), vec![D, NFF, NEXP], 18 + il * 10);
        t(&mut w, n("ffn_down_exps.weight"), vec![NFF, D, NEXP], 19 + il * 10);
        t(&mut w, n("ffn_gate_inp_shexp.weight"), vec![D], 20 + il * 10);
        t(&mut w, n("ffn_gate_shexp.weight"), vec![D, NFF], 21 + il * 10);
        t(&mut w, n("ffn_up_shexp.weight"), vec![D, NFF], 22 + il * 10);
        t(&mut w, n("ffn_down_shexp.weight"), vec![NFF, D], 23 + il * 10);
        if il == 3 && m.qsa {
            // The QSA layer.
            t(&mut w, n("attn_q.weight"), vec![D, 2 * HEADS * HD], 30);
            t(&mut w, n("attn_k.weight"), vec![D, KVH * HD], 31);
            t(&mut w, n("attn_v.weight"), vec![D, KVH * HD], 32);
            t(&mut w, n("attn_output.weight"), vec![HEADS * HD, D], 33);
            t(&mut w, n("attn_q_norm.weight"), vec![HD], 34);
            t(&mut w, n("attn_k_norm.weight"), vec![HD], 35);
            t(&mut w, n("indexer.q_proj.weight"), vec![D, IDXH * IDX], 36);
            t(&mut w, n("indexer.k_proj.weight"), vec![D, IDX], 37);
            t(&mut w, n("indexer.q_norm.weight"), vec![IDX], 38);
            t(&mut w, n("indexer.k_norm.weight"), vec![IDX], 39);
        } else {
            // The GDN layers.
            t(&mut w, n("attn_qkv_gate.weight"), vec![D, CONVD + VALD], 40 + il * 10);
            t(&mut w, n("ssm_beta_alpha.weight"), vec![D, 2 * VH], 41 + il * 10);
            t(&mut w, n("ssm_dt.bias"), vec![VH], 42 + il * 10);
            t(&mut w, n("ssm_a"), vec![VH], 43 + il * 10);
            t(&mut w, n("ssm_conv1d.weight"), vec![4, CONVD], 44 + il * 10);
            t(&mut w, n("ssm_norm.weight"), vec![VD], 45 + il * 10);
            t(&mut w, n("ssm_out.weight"), vec![VALD, D], 46 + il * 10);
        }
        if il == 1 && m.ple {
            // The PLE module (layer 1, a GDN layer).
            t(&mut w, n("ple_key.weight"), vec![PLE_HEADS * PLE_HD, HCD], 50);
            t(&mut w, n("ple_value.weight"), vec![PLE_HEADS * PLE_HD, D], 51);
            t(&mut w, n("ple_norm_key.weight"), vec![HCD], 52);
            t(&mut w, n("ple_norm_query.weight"), vec![HCD], 53);
            t(&mut w, n("ple_norm_conv.weight"), vec![HCD], 54);
            t(&mut w, n("ple_conv1d.weight"), vec![3, HCD], 55);
        }
    }
    if m.mtp {
        // The MTP block at blk.4: a QSA layer + the nextn projection and
        // its own head mixer (the shape grammar of the real file).
        debug_assert!(m.qsa, "the synthetic MTP block is a QSA layer");
        let n = |p: &str| format!("blk.4.{p}");
        t(&mut w, n("hc_attn_norm.weight"), vec![HCD], 200);
        t(&mut w, n("hc_attn_down_inject.weight"), vec![HCD, LR + HC], 201);
        t(&mut w, n("hc_attn_up.weight"), vec![LR, HCD], 202);
        t(&mut w, n("hc_ffn_norm.weight"), vec![HCD], 203);
        t(&mut w, n("hc_ffn_down_inject.weight"), vec![HCD, LR + HC], 204);
        t(&mut w, n("hc_ffn_up.weight"), vec![LR, HCD], 205);
        t(&mut w, n("attn_q.weight"), vec![D, 2 * HEADS * HD], 206);
        t(&mut w, n("attn_k.weight"), vec![D, KVH * HD], 207);
        t(&mut w, n("attn_v.weight"), vec![D, KVH * HD], 208);
        t(&mut w, n("attn_output.weight"), vec![HEADS * HD, D], 209);
        t(&mut w, n("attn_q_norm.weight"), vec![HD], 210);
        t(&mut w, n("attn_k_norm.weight"), vec![HD], 211);
        t(&mut w, n("indexer.q_proj.weight"), vec![D, IDXH * IDX], 212);
        t(&mut w, n("indexer.k_proj.weight"), vec![D, IDX], 213);
        t(&mut w, n("indexer.q_norm.weight"), vec![IDX], 214);
        t(&mut w, n("indexer.k_norm.weight"), vec![IDX], 215);
        t(&mut w, n("ffn_gate_inp.weight"), vec![D, NEXP], 216);
        t(&mut w, n("ffn_gate_exps.weight"), vec![D, NFF, NEXP], 217);
        t(&mut w, n("ffn_up_exps.weight"), vec![D, NFF, NEXP], 218);
        t(&mut w, n("ffn_down_exps.weight"), vec![NFF, D, NEXP], 219);
        t(&mut w, n("ffn_gate_inp_shexp.weight"), vec![D], 220);
        t(&mut w, n("ffn_gate_shexp.weight"), vec![D, NFF], 221);
        t(&mut w, n("ffn_up_shexp.weight"), vec![D, NFF], 222);
        t(&mut w, n("ffn_down_shexp.weight"), vec![NFF, D], 223);
        t(&mut w, n("nextn.eh_proj.weight"), vec![2 * D, D], 224);
        t(&mut w, n("nextn.enorm.weight"), vec![D], 225);
        t(&mut w, n("nextn.hnorm.weight"), vec![HCD], 226);
        t(&mut w, n("nextn.hc_head_norm.weight"), vec![HCD], 227);
        t(&mut w, n("nextn.hc_head_down.weight"), vec![HCD, LR], 228);
        t(&mut w, n("nextn.hc_head_up.weight"), vec![LR, HCD], 229);
    }
    (w.bytes(), VOCAB)
}
