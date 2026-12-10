//! The LAMQ MoE forward: the routing and shared expert of
//! [`crate::moe`] (softmax top-8, sigmoid-gated shared expert) with
//! the packed expert path — hot experts decode from their per-format
//! slabs, cold experts stream through the `ColdStore` LRU, both
//! through the same rotate → decode → lane-16 dot → unrotate flow as
//! every other packed matrix.

use deepinfer_core::{ensure, Result};

use crate::config::Qwen4Config;
use crate::lamq::fmt as lf;
use crate::lamq::linear::LamqLinear;
use crate::lamq::loader::{HotSlab, LamqMoe};
use crate::lamq::store::{dot_row, LamqStore};
use crate::rope::silu;
use crate::tier::{project, WeightTier};

/// The MoE forward (mirrors `moe::forward_chunk`'s contract: `x
/// [T * n_embd]` in, `out [T * n_embd]` out).
///
/// # Errors
/// Shape errors; codec errors; cold-store reads.
pub fn forward_chunk(
    tier: &WeightTier,
    m: &LamqMoe,
    cfg: &Qwen4Config,
    _s: &mut crate::moe::MoeScratch,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    let d = cfg.n_embd;
    let t_count = x.len() / d;
    ensure!(x.len() == t_count * d, DimensionMismatch, "lamq moe x shape");
    ensure!(out.len() == t_count * d, DimensionMismatch, "lamq moe out shape");
    out.fill(0.0);
    let store = tier.lamq_model_store().ok_or_else(|| deepinfer_core::Error::invalid("the lamq store is absent"))?;

    // Router logits, batched (local scratch: the GGUF MoeScratch is
    // private to its module).
    let mut router_logits = vec![0.0f32; t_count * cfg.n_expert];
    let mut dequant = Vec::new();
    project(tier, &m.router, x, t_count, &mut router_logits, &mut dequant)?;

    let n_ff = cfg.n_ff_exp;
    let mut xr_gu = vec![0.0f32; d]; // the shared gu input rotation
    let mut wrow = vec![0.0f32; d.max(2 * n_ff)];
    let mut sh_gate = vec![0.0f32; n_ff];
    let mut sh_up = vec![0.0f32; n_ff];
    let mut sh_hidden = vec![0.0f32; n_ff];
    let mut shexp = vec![0.0f32; d];
    for t in 0..t_count {
        let xt = &x[t * d..(t + 1) * d];
        let r = crate::moe::route(&router_logits[t * cfg.n_expert..(t + 1) * cfg.n_expert], cfg.n_expert_used);
        // The gu input rotation is shared by every expert of the layer.
        xr_gu.copy_from_slice(xt);
        lf::rht_in(&mut xr_gu, &m.gu_s_in).map_err(|e| deepinfer_core::Error::invalid(format!("moe gu rot: {e}")))?;
        let mut acc = vec![0.0f32; d];
        for (k, &e) in r.experts.iter().enumerate() {
            let wgt = r.weights[k];
            // gu: [2I, H] — decode, dot, output-rotate.
            let mut gu = vec![0.0f32; 2 * n_ff];
            expert_gu(m, e, &store, &xr_gu, &mut wrow, &mut gu)?;
            // hidden = silu(gate) * up.
            let mut hidden = vec![0.0f32; n_ff];
            for i in 0..n_ff {
                hidden[i] = silu(gu[i]) * gu[n_ff + i];
            }
            // dn: [H, I] — per-expert input rotation.
            let mut y = vec![0.0f32; d];
            expert_dn(m, e, &store, &hidden, &mut wrow, &mut y)?;
            for (a, v) in acc.iter_mut().zip(y.iter()) {
                *a += wgt * v;
            }
        }
        // The shared expert and its scalar sigmoid gate.
        let mut shr = vec![0.0f32; 1];
        tier.gemv(&m.shexp_router, xt, &mut shr)?;
        let g = 1.0 / (1.0 + (-shr[0]).exp());
        project(tier, &m.sh_gate, xt, 1, &mut sh_gate, &mut dequant)?;
        project(tier, &m.sh_up, xt, 1, &mut sh_up, &mut dequant)?;
        for i in 0..n_ff {
            sh_hidden[i] = silu(sh_gate[i]) * sh_up[i];
        }
        project(tier, &m.sh_down, &sh_hidden, 1, &mut shexp, &mut dequant)?;
        for (o, v) in out[t * d..(t + 1) * d].iter_mut().zip(acc.iter()) {
            *o += v;
        }
        for (o, v) in out[t * d..(t + 1) * d].iter_mut().zip(shexp.iter()) {
            *o += g * v;
        }
    }
    Ok(())
}

/// The gu half of expert `e` into `gu` (`2 * n_ff` values). `xr` is the
/// already-rotated input (the gu rotation is shared layer-wide).
fn expert_gu(m: &LamqMoe, e: usize, store: &LamqStore, xr: &[f32], wrow: &mut [f32], gu: &mut [f32]) -> Result<()> {
    let slot = m.gu_slot[e];
    if slot >= 0 {
        let slab = &m.gu_slabs[slab_index(&m.gu_slabs, m.gu_fmt[e])?];
        decode_slab_rowset(slab, slot as usize, xr, wrow, gu, store)?;
        if let Some(all) = &slab.s_out {
            lf::rht_out(gu, &all[slot as usize])?;
        }
        Ok(())
    } else if let Some(cold) = &m.cold {
        let ex = cold.get(m.layer, e)?;
        let n = m.gu_s_in.len();
        let lut = cold_lut(store, &ex.gu_fmt)?;
        let per = row_bytes_of(&ex.gu_fmt, n)?;
        for (r, gv) in gu.iter_mut().enumerate() {
            let bytes = &ex.gu_codes[r * per..(r + 1) * per];
            decode_row_bytes(&ex.gu_fmt, bytes, ex.gu_scales[r], lut, n, wrow)?;
            *gv = dot_row(wrow, xr);
        }
        if let Some(so) = &ex.gu_s_out {
            lf::rht_out(gu, so)?;
        }
        Ok(())
    } else {
        Err(deepinfer_core::Error::invalid(format!("expert {e} has no cold store")))
    }
}

/// The dn half of expert `e` into `y` (`n_embd` values).
fn expert_dn(m: &LamqMoe, e: usize, store: &LamqStore, hidden: &[f32], wrow: &mut [f32], y: &mut [f32]) -> Result<()> {
    let slot = m.dn_slot[e];
    if slot >= 0 {
        let fmt = &m.dn_slabs[slab_index(&m.dn_slabs, m.dn_fmt[e])?];
        // The dn input rotation is per expert.
        let mut xr = hidden.to_vec();
        if let Some(all) = &fmt.s_in {
            lf::rht_in(&mut xr, &all[slot as usize]).map_err(|e| deepinfer_core::Error::invalid(format!("moe dn hot rot: {e}")))?;
        }
        decode_slab_rows_dn(fmt, slot as usize, &xr, wrow, y, store)?;
        if let Some(all) = &fmt.s_out {
            lf::rht_out(y, &all[slot as usize])?;
        }
        Ok(())
    } else if let Some(cold) = &m.cold {
        let ex = cold.get(m.layer, e)?;
        let mut xr = hidden.to_vec();
        lf::rht_in(&mut xr, &ex.dn_s_in)?;
        let n = ex.dn_s_in.len();
        let lut = cold_lut(store, &ex.dn_fmt)?;
        let per = ex.dn_codes.len() / y.len();
        for (r, yv) in y.iter_mut().enumerate() {
            let bytes = &ex.dn_codes[r * per..(r + 1) * per];
            decode_row_bytes(&ex.dn_fmt, bytes, ex.dn_scales[r], lut, n, wrow)?;
            *yv = dot_row(wrow, &xr);
        }
        if let Some(so) = &ex.dn_s_out {
            lf::rht_out(y, so)?;
        }
        Ok(())
    } else {
        Err(deepinfer_core::Error::invalid(format!("expert {e} has no cold store")))
    }
}

fn slab_index(slabs: &[HotSlab], fmt_id: u8) -> Result<usize> {
    let name = crate::lamq::loader::fmt_name(fmt_id)?;
    slabs
        .iter()
        .position(|s| s.fmt == name)
        .ok_or_else(|| deepinfer_core::Error::invalid(format!("no hot slab for format {name}")))
}

/// Decodes one slab slot's row set (`[rows, n]`) and dots against the
/// (already rotated) input.
fn decode_slab_rowset(
    slab: &HotSlab,
    slot: usize,
    xr: &[f32],
    wrow: &mut [f32],
    out: &mut [f32],
    store: &LamqStore,
) -> Result<()> {
    let per = crate::lamq::linear::lm_row_bytes(slab.n, 8).unwrap_or(0); // replaced below
    let _ = per;
    let bytes_per = row_bytes_of(&slab.fmt, slab.n)?;
    let base = slot * slab.rows * bytes_per;
    let lut = cold_lut(store, &slab.fmt)?;
    for (r, ov) in out.iter_mut().enumerate() {
        let off = base + r * bytes_per;
        let scale = slab.scales[slot * slab.rows + r];
        decode_row_bytes(&slab.fmt, &slab.codes[off..off + bytes_per], scale, lut, slab.n, wrow)?;
        *ov = dot_row(wrow, xr);
    }
    Ok(())
}

/// The dn slab variant (rows = n_embd).
fn decode_slab_rows_dn(
    slab: &HotSlab,
    slot: usize,
    xr: &[f32],
    wrow: &mut [f32],
    y: &mut [f32],
    store: &LamqStore,
) -> Result<()> {
    decode_slab_rowset(slab, slot, xr, wrow, y, store)
}

/// The row payload bytes of a format over `n` columns.
fn row_bytes_of(fmt: &str, n: usize) -> Result<usize> {
    Ok(if fmt == "fp16" {
        n * 2
    } else if fmt == "nvfp4r" {
        n / 2
    } else if lf::is_rtr_fmt(fmt) {
        lf::rtr_wpr(n, fmt)? * 4
    } else {
        let bits: u32 = fmt.strip_prefix("lm").and_then(|b| b.parse().ok()).unwrap_or(0);
        crate::lamq::linear::lm_row_bytes(n, bits)?
    })
}

/// Decodes one row's payload into `wrow`.
fn decode_row_bytes(fmt: &str, bytes: &[u8], scale: u16, lut: &[f32], n: usize, wrow: &mut [f32]) -> Result<()> {
    if fmt == "fp16" {
        for (c, o) in wrow.iter_mut().enumerate().take(n) {
            let h = u16::from_le_bytes([bytes[c * 2], bytes[c * 2 + 1]]);
            *o = f32::from_bits(u32::from(h) << 16);
        }
        return Ok(());
    }
    if lf::is_rtr_fmt(fmt) {
        let lut4096: &[f32; 4096] = lut.try_into().map_err(|_| deepinfer_core::Error::invalid("trellis lut"))?;
        return lf::decode_trellis_row(bytes, scale, lut4096, n, fmt, wrow);
    }
    let bits: u32 = fmt.strip_prefix("lm").and_then(|b| b.parse().ok()).unwrap_or(0);
    lf::decode_lm_row(bytes, scale, lut, n, bits, wrow)
}

/// The shared LUT of a format (the store's table).
fn cold_lut<'a>(store: &'a LamqStore, fmt: &str) -> Result<&'a [f32]> {
    store
        .luts
        .get(fmt)
        .map(|l| l.as_slice())
        .ok_or_else(|| deepinfer_core::Error::invalid(format!("no lut for {fmt}")))
}
