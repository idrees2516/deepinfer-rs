//! The virtual-region execution: the tier's `project` / `gemv` /
//! `gather_rows` surface dispatched onto the LAMQ store. A lamq region
//! carries `shard == LAMQ_SHARD` and `start` = the store index; this
//! module is the single seam where the packed codecs meet the engine's
//! graph (every `GdnWeights` / `QsaWeights` / `HcWeights` projection
//! flows through here unchanged).

use std::sync::Arc;

use deepinfer_core::{ensure, Error, Result};

use super::fmt as lf;
use super::linear::LamqLinear;
use super::store::{dot_row, LamqStore, LamqTensor};

/// The placeholder LUT for dense paths (never gathered: the linear
/// prefers its own table, the store's table is resolved separately).
const NO_LUT: [f32; 4096] = [0.0; 4096];

/// The trellis LUT a packed linear decodes with (its own, else the
/// store's shared table).
fn lut_for<'a>(store: &'a LamqStore, lin: &LamqLinear) -> Result<&'a [f32; 4096]> {
    if lin.lut.is_some() {
        // decode_rows prefers the linear's own table; the global slice
        // is never read.
        return Ok(&NO_LUT);
    }
    if lf::is_rtr_fmt(&lin.fmt) {
        store
            .trellis_lut(&lin.fmt)
            .ok_or_else(|| Error::invalid(format!("no shared lut for {}", lin.fmt)))
    } else {
        Ok(&NO_LUT)
    }
}

/// `y = x @ Wᵀ` for one token against a store tensor.
///
/// # Errors
/// Shape and codec errors.
pub fn gemv(store: &LamqStore, start: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
    match store.tensors.get(start).ok_or_else(|| Error::invalid("lamq region out of range"))? {
        LamqTensor::Packed(lin) => lin.gemv(lut_for(store, lin)?, x, y),
        LamqTensor::Dense(w, m, n) => {
            ensure!(x.len() == *n && y.len() == *m, DimensionMismatch, "dense gemv shapes");
            for (i, yv) in y.iter_mut().enumerate() {
                *yv = dot_row(&w[i * *n..(i + 1) * *n], x);
            }
            Ok(())
        }
        LamqTensor::Head(h) => h.gemv(&store.luts, x, y),
        LamqTensor::Embed(_) | LamqTensor::Ple(_) => Err(Error::invalid("the embedding gathers, it does not gemv")),
    }
}

/// The parallel GEMV: rows split over the global pool (a disjoint row
/// split — identical results), then the whole-vector output rotations
/// and corrections.
///
/// # Errors
/// As [`gemv`].
pub fn gemv_par(store: &LamqStore, start: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
    match store.tensors.get(start).ok_or_else(|| Error::invalid("lamq region out of range"))? {
        LamqTensor::Dense(w, m, n) => {
            ensure!(x.len() == *n && y.len() == *m, DimensionMismatch, "dense gemv shapes");
            if *m < 512 {
                return gemv(store, start, x, y);
            }
            let w = Arc::clone(w);
            let (m, n) = (*m, *n);
            let x = Arc::new(x.to_vec());
            let y_out = Arc::new(std::sync::Mutex::new(vec![0.0f32; m]));
            {
                let w = Arc::clone(&w);
                let x = Arc::clone(&x);
                let y_out = Arc::clone(&y_out);
                deepinfer_core::sync::global_pool().par_for(m, 256, move |s, e| {
                    let mut local = vec![0.0f32; e - s];
                    for (i, lv) in local.iter_mut().enumerate() {
                        let row = s + i;
                        *lv = dot_row(&w[row * n..(row + 1) * n], &x);
                    }
                    let mut g = y_out.lock().unwrap_or_else(|p| p.into_inner());
                    g[s..e].copy_from_slice(&local);
                });
            }
            let g = y_out.lock().unwrap_or_else(|p| p.into_inner());
            y.copy_from_slice(&g);
            Ok(())
        }
        LamqTensor::Packed(lin) => {
            let lut = *lut_for(store, lin)?;
            ensure!(x.len() == lin.n && y.len() == lin.m, DimensionMismatch, "lamq gemv shapes");
            if lin.m < 512 {
                return lin.gemv(&lut, x, y);
            }
            let mut xr = x.to_vec();
            lin.rotate_in(&mut xr)?;
            let lin = Arc::clone(lin);
            let xr = Arc::new(xr);
            let y_out = Arc::new(std::sync::Mutex::new(vec![0.0f32; lin.m]));
            {
                let lin = Arc::clone(&lin);
                let xr = Arc::clone(&xr);
                let y_out = Arc::clone(&y_out);
                let m = lin.m;
                deepinfer_core::sync::global_pool().par_for(m, 256, move |s, e| {
                    let mut wrow = vec![0.0f32; lin.n];
                    let mut local = vec![0.0f32; e - s];
                    for (i, lv) in local.iter_mut().enumerate() {
                        let row = s + i;
                        let _ = lin.decode_rows(&lut, row, 1, &mut wrow);
                        *lv = dot_row(&wrow, &xr);
                    }
                    let mut g = y_out.lock().unwrap_or_else(|p| p.into_inner());
                    g[s..e].copy_from_slice(&local);
                });
            }
            let mut g = y_out.lock().unwrap_or_else(|p| p.into_inner());
            lin.post(&mut g, x)?;
            y.copy_from_slice(&g);
            Ok(())
        }
        LamqTensor::Head(h) => head_gemv_par(h, &store.luts, x, y),
        LamqTensor::Embed(_) | LamqTensor::Ple(_) => Err(Error::invalid("the embedding gathers, it does not gemv")),
    }
}

/// The bucketed head: per bucket, rotate the input once, then split the
/// bucket's rows over the pool.
fn head_gemv_par(
    h: &super::store::LamqHead,
    luts: &std::collections::HashMap<String, Arc<Vec<f32>>>,
    x: &[f32],
    y: &mut [f32],
) -> Result<()> {
    ensure!(x.len() == h.dim && y.len() == h.vocab, DimensionMismatch, "head gemv shapes");
    for v in y.iter_mut() {
        *v = f32::NEG_INFINITY;
    }
    let h = Arc::new(h);
    let luts: std::collections::HashMap<String, Arc<Vec<f32>>> = luts.clone();
    let out = Arc::new(std::sync::Mutex::new(vec![0.0f32; h.vocab]));
    for bk in &h.buckets {
        let mut xr = x.to_vec();
        if bk.fmt != "fp16" {
            lf::rht_in(&mut xr, &bk.s_in)?;
        }
        let xr = Arc::new(xr);
        let lut: Arc<Vec<f32>> = match &bk.lut {
            Some(l) => Arc::clone(l),
            None => match luts.get(&bk.fmt) {
                Some(l) => Arc::clone(l),
                // fp16 buckets carry their own payload, no codebook.
                None if bk.fmt == "fp16" => Arc::new(Vec::new()),
                None => return Err(Error::invalid(format!("no lut for head bucket {}", bk.fmt))),
            },
        };
        let codes = Arc::clone(&bk.codes);
        let scales = Arc::clone(&bk.scales);
        let rows = Arc::clone(&bk.rows);
        let fmt = bk.fmt.clone();
        let (m, dim) = (bk.m, h.dim);
        let out = Arc::clone(&out);
        deepinfer_core::sync::global_pool().par_for(m, 2048, move |s, e| {
            let mut wrow = vec![0.0f32; dim];
            for r in s..e {
                decode_bucket_row(&fmt, &codes, &scales, &lut, r, dim, &mut wrow);
                let val = dot_row(&wrow, &xr);
                let mut g = out.lock().unwrap_or_else(|p| p.into_inner());
                g[rows[r] as usize] = val;
            }
        });
    }
    let g = out.lock().unwrap_or_else(|p| p.into_inner());
    y.copy_from_slice(&g);
    Ok(())
}

/// Decodes one bucketed row (head / embedding payloads) into `wrow`.
fn decode_bucket_row(fmt: &str, codes: &[u8], scales: &[u16], lut: &[f32], r: usize, dim: usize, wrow: &mut [f32]) {
    if fmt == "fp16" {
        for (c, o) in wrow.iter_mut().enumerate() {
            let h = u16::from_le_bytes([codes[r * dim * 2 + c * 2], codes[r * dim * 2 + c * 2 + 1]]);
            *o = f32::from_bits(u32::from(h) << 16);
        }
    } else if lf::is_rtr_fmt(fmt) {
        if let Ok(wpr) = lf::rtr_wpr(dim, fmt) {
            if let Ok(lut4096) = lut.try_into() {
                let bytes = &codes[r * wpr * 4..(r + 1) * wpr * 4];
                let _ = lf::decode_trellis_row(bytes, scales[r], lut4096, dim, fmt, wrow);
            }
        }
    } else if let Some(bits) = fmt.strip_prefix("lm").and_then(|b| b.parse::<u32>().ok()) {
        if let Ok(per) = super::linear::lm_row_bytes(dim, bits) {
            let bytes = &codes[r * per..(r + 1) * per];
            let _ = lf::decode_lm_row(bytes, scales[r], lut, dim, bits, wrow);
        }
    }
}

/// The projection: `T == 1` GEMV; larger `T` decodes the whole matrix
/// once, GEMMs, then applies the rotations and corrections per token.
///
/// # Errors
/// Shape and codec errors.
pub fn project(store: &LamqStore, start: usize, x: &[f32], t_count: usize, out: &mut [f32], scratch: &mut Vec<f32>) -> Result<()> {
    match store.tensors.get(start).ok_or_else(|| Error::invalid("lamq region out of range"))? {
        LamqTensor::Dense(w, m, n) => {
            ensure!(
                x.len() == t_count * n && out.len() == t_count * m,
                DimensionMismatch,
                "dense project shapes"
            );
            if t_count == 1 {
                return gemv(store, start, x, out);
            }
            for t in 0..t_count {
                let xt = &x[t * *n..(t + 1) * *n];
                for i in 0..*m {
                    out[t * *m + i] = dot_row(&w[i * *n..(i + 1) * *n], xt);
                }
            }
            Ok(())
        }
        LamqTensor::Packed(lin) => project_packed(store, lin, x, t_count, out, scratch),
        LamqTensor::Embed(_) | LamqTensor::Ple(_) => Err(Error::invalid("the embedding gathers, it does not project")),
        LamqTensor::Head(h) => {
            ensure!(
                x.len() == t_count * h.dim && out.len() == t_count * h.vocab,
                DimensionMismatch,
                "head project shapes"
            );
            for t in 0..t_count {
                let yt = &mut out[t * h.vocab..(t + 1) * h.vocab];
                h.gemv(&store.luts, &x[t * h.dim..(t + 1) * h.dim], yt)?;
            }
            Ok(())
        }
    }
}

fn project_packed(
    store: &LamqStore,
    lin: &LamqLinear,
    x: &[f32],
    t_count: usize,
    out: &mut [f32],
    scratch: &mut Vec<f32>,
) -> Result<()> {
    let (m, n) = (lin.m, lin.n);
    ensure!(x.len() == t_count * n && out.len() == t_count * m, DimensionMismatch, "lamq project shapes");
    if t_count == 1 {
        return lin.gemv(lut_for(store, lin)?, x, out);
    }
    // 1. Rotate every token's input.
    let mut xr = vec![0.0f32; t_count * n];
    xr.copy_from_slice(x);
    for t in 0..t_count {
        lin.rotate_in(&mut xr[t * n..(t + 1) * n])?;
    }
    // 2. Decode the whole rotated matrix (the prefill transient).
    let need = m * n;
    if scratch.len() != need {
        *scratch = vec![0.0; need];
    }
    lin.decode_rows(lut_for(store, lin)?, 0, m, scratch)?;
    // 3. The GEMM over the moved buffers (no re-copies).
    let a: Arc<Vec<f32>> = Arc::new(xr);
    let b: Arc<Vec<f32>> = Arc::new(std::mem::take(scratch));
    let y = crate::tier::gemm_nt_shared(&a, &b, t_count, m, n)?;
    *scratch = match Arc::try_unwrap(b) {
        Ok(v) => v,
        Err(shared) => (*shared).clone(),
    };
    out.copy_from_slice(&y);
    // 4. The output rotations and corrections per token.
    for t in 0..t_count {
        let xt = &x[t * n..(t + 1) * n];
        lin.post(&mut out[t * m..(t + 1) * m], xt)?;
    }
    Ok(())
}

/// The embedding gather through a virtual region.
///
/// # Errors
/// As [`super::store::LamqEmbed::gather`].
pub fn gather_embed(store: &LamqStore, start: usize, rows: &[u64], out: &mut [f32]) -> Result<()> {
    match store.tensors.get(start).ok_or_else(|| Error::invalid("lamq region out of range"))? {
        LamqTensor::Embed(e) => e.gather(&store.luts, rows, out),
        LamqTensor::Ple(t) => {
            let vals = t.lock().unwrap_or_else(|p| p.into_inner()).lookup(rows)?;
            ensure!(vals.len() == out.len(), DimensionMismatch, "ple gather {} vs {}", vals.len(), out.len());
            out.copy_from_slice(&vals);
            Ok(())
        }
        _ => Err(Error::invalid("not an embedding region")),
    }
}
