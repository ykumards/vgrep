use std::ffi::c_int;

use crate::error::{Result, VgrepError};

const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;
const CBLAS_TRANS: c_int = 112;
const SQRT_2_OVER_PI: f64 = 0.797_884_560_802_865_4;

#[allow(unsafe_code)]
unsafe extern "C" {
    fn cblas_sgemm(
        order: c_int,
        trans_a: c_int,
        trans_b: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: f32,
        c: *mut f32,
        ldc: c_int,
    );
}

#[derive(Debug, Default)]
pub(crate) struct AttentionScratch {
    pub(crate) scores: Vec<f32>,
}

pub(crate) struct SgemmParams<'a> {
    pub(crate) trans_lhs: bool,
    pub(crate) trans_rhs: bool,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) inner: usize,
    pub(crate) alpha: f32,
    pub(crate) lhs: &'a [f32],
    pub(crate) lhs_stride: usize,
    pub(crate) rhs: &'a [f32],
    pub(crate) rhs_stride: usize,
    pub(crate) beta: f32,
    pub(crate) out_stride: usize,
}

fn to_c_int(value: usize, label: &str) -> Result<c_int> {
    c_int::try_from(value)
        .map_err(|_| VgrepError::Model(format!("{label} exceeds c_int range: {value}")))
}

fn check_matrix_bounds(
    slice_len: usize,
    rows: usize,
    cols: usize,
    stride: usize,
    name: &str,
) -> Result<()> {
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    if stride < cols {
        return Err(VgrepError::Model(format!(
            "{name} leading dimension {stride} < cols {cols}"
        )));
    }
    let required = (rows - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(cols))
        .ok_or_else(|| VgrepError::Model(format!("{name} buffer size overflow")))?;
    if slice_len < required {
        return Err(VgrepError::Model(format!(
            "{name} slice length {slice_len} < required {required}"
        )));
    }
    Ok(())
}

#[allow(unsafe_code)]
pub(crate) fn sgemm_row_major(params: &SgemmParams<'_>, out: &mut [f32]) -> Result<()> {
    let rows = params.rows;
    let cols = params.cols;
    let inner = params.inner;
    if rows == 0 || cols == 0 {
        return Ok(());
    }
    let (lhs_rows, lhs_cols) = if params.trans_lhs {
        (inner, rows)
    } else {
        (rows, inner)
    };
    let (rhs_rows, rhs_cols) = if params.trans_rhs {
        (cols, inner)
    } else {
        (inner, cols)
    };
    check_matrix_bounds(
        params.lhs.len(),
        lhs_rows,
        lhs_cols,
        params.lhs_stride,
        "sgemm lhs",
    )?;
    check_matrix_bounds(
        params.rhs.len(),
        rhs_rows,
        rhs_cols,
        params.rhs_stride,
        "sgemm rhs",
    )?;
    check_matrix_bounds(out.len(), rows, cols, params.out_stride, "sgemm out")?;

    if inner == 0 {
        for row in 0..rows {
            let start = row * params.out_stride;
            let end = start + cols;
            if params.beta == 0.0 {
                out[start..end].fill(0.0);
            } else {
                for val in &mut out[start..end] {
                    *val *= params.beta;
                }
            }
        }
        return Ok(());
    }

    let c_rows = to_c_int(rows, "rows")?;
    let c_cols = to_c_int(cols, "cols")?;
    let c_inner = to_c_int(inner, "inner")?;
    let stride_first = to_c_int(params.lhs_stride.max(1), "lhs_stride")?;
    let stride_second = to_c_int(params.rhs_stride.max(1), "rhs_stride")?;
    let stride_dest = to_c_int(params.out_stride.max(1), "out_stride")?;
    let op_first = if params.trans_lhs {
        CBLAS_TRANS
    } else {
        CBLAS_NO_TRANS
    };
    let op_second = if params.trans_rhs {
        CBLAS_TRANS
    } else {
        CBLAS_NO_TRANS
    };

    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            op_first,
            op_second,
            c_rows,
            c_cols,
            c_inner,
            params.alpha,
            params.lhs.as_ptr(),
            stride_first,
            params.rhs.as_ptr(),
            stride_second,
            params.beta,
            out.as_mut_ptr(),
            stride_dest,
        );
    }
    Ok(())
}

pub(crate) fn linear(
    input: &[f32],
    rows: usize,
    in_dim: usize,
    weight: &[f32],
    out_dim: usize,
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> Result<()> {
    if input.len() != rows * in_dim {
        return Err(VgrepError::Model(format!(
            "linear input len {} != rows*in_dim {}",
            input.len(),
            rows * in_dim
        )));
    }
    if weight.len() != out_dim * in_dim {
        return Err(VgrepError::Model(format!(
            "linear weight len {} != out_dim*in_dim {}",
            weight.len(),
            out_dim * in_dim
        )));
    }
    if out.len() != rows * out_dim {
        return Err(VgrepError::Model(format!(
            "linear output len {} != rows*out_dim {}",
            out.len(),
            rows * out_dim
        )));
    }
    if let Some(bias_vec) = bias {
        if bias_vec.len() != out_dim {
            return Err(VgrepError::Model(format!(
                "linear bias len {} != out_dim {out_dim}",
                bias_vec.len()
            )));
        }
    }

    sgemm_row_major(
        &SgemmParams {
            trans_lhs: false,
            trans_rhs: true,
            rows,
            cols: out_dim,
            inner: in_dim,
            alpha: 1.0,
            lhs: input,
            lhs_stride: in_dim,
            rhs: weight,
            rhs_stride: in_dim,
            beta: 0.0,
            out_stride: out_dim,
        },
        out,
    )?;

    if let Some(bias_vec) = bias {
        for row in out.chunks_exact_mut(out_dim) {
            for (dst, &bias_val) in row.iter_mut().zip(bias_vec.iter()) {
                *dst += bias_val;
            }
        }
    }
    Ok(())
}

pub(crate) fn add_in_place(dst: &mut [f32], src: &[f32]) -> Result<()> {
    if dst.len() != src.len() {
        return Err(VgrepError::Model(format!(
            "add_in_place length mismatch: {} != {}",
            dst.len(),
            src.len()
        )));
    }
    for (dst_val, &src_val) in dst.iter_mut().zip(src.iter()) {
        *dst_val += src_val;
    }
    Ok(())
}

pub(crate) fn layer_norm(
    input: &[f32],
    rows: usize,
    dim: usize,
    weight: &[f32],
    bias: &[f32],
    eps: f64,
    out: &mut [f32],
) -> Result<()> {
    if dim == 0 {
        return Err(VgrepError::Model("layer_norm dim must be positive".into()));
    }
    if input.len() != rows * dim || out.len() != rows * dim {
        return Err(VgrepError::Model(
            "layer_norm buffer length mismatch".into(),
        ));
    }
    if weight.len() != dim || bias.len() != dim {
        return Err(VgrepError::Model(
            "layer_norm parameter length mismatch".into(),
        ));
    }

    let inv_n = (dim as f64).recip();
    for (in_row, out_row) in input.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mut sum = 0.0_f64;
        for &val in in_row {
            sum += f64::from(val);
        }
        let mean = sum * inv_n;

        let mut var_sum = 0.0_f64;
        for &val in in_row {
            let diff = f64::from(val) - mean;
            var_sum += diff * diff;
        }
        let inv_std = (var_sum * inv_n + eps).sqrt().recip();

        for ((&val, &w), (&b, dst)) in in_row
            .iter()
            .zip(weight.iter())
            .zip(bias.iter().zip(out_row.iter_mut()))
        {
            let norm = (f64::from(val) - mean) * inv_std;
            *dst = (norm * f64::from(w) + f64::from(b)) as f32;
        }
    }
    Ok(())
}

pub(crate) fn gelu_pytorch_tanh_in_place(values: &mut [f32]) {
    for val in values {
        let x = f64::from(*val);
        let inner = SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x);
        *val = (0.5 * x * (1.0 + inner.tanh())) as f32;
    }
}

pub(crate) fn gelu_erf_in_place(values: &mut [f32]) {
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    for val in values {
        let x = f64::from(*val);
        *val = (0.5 * x * (1.0 + erf_approx(x * inv_sqrt2))) as f32;
    }
}

fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-ax * ax).exp();
    sign * y
}

pub(crate) struct AttentionInputs<'a> {
    pub(crate) query: &'a [f32],
    pub(crate) key: &'a [f32],
    pub(crate) value: &'a [f32],
    pub(crate) q_len: usize,
    pub(crate) kv_len: usize,
    pub(crate) num_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) additive_mask: Option<&'a [f32]>,
}

pub(crate) fn multihead_attention(
    inputs: &AttentionInputs<'_>,
    out: &mut [f32],
    scratch: &mut AttentionScratch,
) -> Result<()> {
    let hidden = inputs
        .num_heads
        .checked_mul(inputs.head_dim)
        .ok_or_else(|| VgrepError::Model("attention hidden size overflow".into()))?;
    if hidden == 0 || inputs.q_len == 0 || inputs.kv_len == 0 {
        return Err(VgrepError::Model("attention dimensions must be > 0".into()));
    }
    if inputs.query.len() != inputs.q_len * hidden
        || inputs.key.len() != inputs.kv_len * hidden
        || inputs.value.len() != inputs.kv_len * hidden
        || out.len() != inputs.q_len * hidden
    {
        return Err(VgrepError::Model("attention tensor shape mismatch".into()));
    }
    if let Some(mask) = inputs.additive_mask {
        if mask.len() != inputs.q_len * inputs.kv_len && mask.len() != inputs.kv_len {
            return Err(VgrepError::Model(format!(
                "attention mask length {} does not match q_len*kv_len {} or kv_len {}",
                mask.len(),
                inputs.q_len * inputs.kv_len,
                inputs.kv_len
            )));
        }
    }

    let score_len = inputs.q_len * inputs.kv_len;
    if scratch.scores.len() < score_len {
        scratch.scores.resize(score_len, 0.0);
    }
    let scores = &mut scratch.scores[..score_len];
    let scale = (inputs.head_dim as f32).sqrt().recip();

    for head in 0..inputs.num_heads {
        let offset = head * inputs.head_dim;
        sgemm_row_major(
            &SgemmParams {
                trans_lhs: false,
                trans_rhs: true,
                rows: inputs.q_len,
                cols: inputs.kv_len,
                inner: inputs.head_dim,
                alpha: scale,
                lhs: &inputs.query[offset..],
                lhs_stride: hidden,
                rhs: &inputs.key[offset..],
                rhs_stride: hidden,
                beta: 0.0,
                out_stride: inputs.kv_len,
            },
            scores,
        )?;

        for (row_idx, row_scores) in scores.chunks_exact_mut(inputs.kv_len).enumerate() {
            if let Some(mask) = inputs.additive_mask {
                let mask_slice = if mask.len() == inputs.kv_len {
                    mask
                } else {
                    &mask[row_idx * inputs.kv_len..(row_idx + 1) * inputs.kv_len]
                };
                for (score_val, &mask_val) in row_scores.iter_mut().zip(mask_slice.iter()) {
                    *score_val += mask_val;
                }
            }

            let mut max_val = f32::NEG_INFINITY;
            for &score_val in row_scores.iter() {
                if score_val > max_val {
                    max_val = score_val;
                }
            }
            let mut sum = 0.0_f64;
            for score_val in row_scores.iter_mut() {
                let exp_val = f64::from(*score_val - max_val).exp();
                *score_val = exp_val as f32;
                sum += exp_val;
            }
            let inv_sum = if sum > 0.0 { sum.recip() } else { 0.0 };
            for score_val in row_scores.iter_mut() {
                *score_val = (f64::from(*score_val) * inv_sum) as f32;
            }
        }

        sgemm_row_major(
            &SgemmParams {
                trans_lhs: false,
                trans_rhs: false,
                rows: inputs.q_len,
                cols: inputs.head_dim,
                inner: inputs.kv_len,
                alpha: 1.0,
                lhs: scores,
                lhs_stride: inputs.kv_len,
                rhs: &inputs.value[offset..],
                rhs_stride: hidden,
                beta: 0.0,
                out_stride: hidden,
            },
            &mut out[offset..],
        )?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_matches_naive_matmul_with_bias() {
        let x = [1.0_f32, 2.0, 3.0, -1.0, 0.5, 4.0];
        let w = [0.2_f32, -0.5, 1.0, 1.5, 0.0, -2.0];
        let b = [0.25_f32, -0.75];
        let mut out = [0.0_f32; 4];
        linear(&x, 2, 3, &w, 2, Some(&b), &mut out).unwrap();

        let expected = [
            1.0 * 0.2 + 2.0 * (-0.5) + 3.0 * 1.0 + 0.25,
            1.0 * 1.5 + 2.0 * 0.0 + 3.0 * (-2.0) - 0.75,
            (-1.0) * 0.2 + 0.5 * (-0.5) + 4.0 * 1.0 + 0.25,
            (-1.0) * 1.5 + 0.5 * 0.0 + 4.0 * (-2.0) - 0.75,
        ];
        for (got, want) in out.iter().zip(expected.iter()) {
            assert!((got - want).abs() < 1e-6);
        }
    }

    #[test]
    fn layer_norm_uses_f64_stats_and_eps() {
        let x = [1.0_f32, 2.0, 3.0, 4.0];
        let w = [1.0_f32, 2.0, 0.5, -1.0];
        let b = [0.1_f32, -0.2, 0.3, 0.4];
        let mut out = [0.0_f32; 4];
        layer_norm(&x, 1, 4, &w, &b, 1e-6, &mut out).unwrap();

        let mean = 2.5_f64;
        let var: f64 = (2.25 + 0.25 + 0.25 + 2.25) / 4.0;
        let inv_std = (var + 1e-6).sqrt().recip();
        for i in 0..4 {
            let want =
                (((f64::from(x[i]) - mean) * inv_std) * f64::from(w[i]) + f64::from(b[i])) as f32;
            assert!((out[i] - want).abs() < 1e-6);
        }
    }

    #[test]
    fn gelu_pytorch_tanh_matches_formula() {
        let mut vals = [-3.0_f32, -1.0, 0.0, 1.0, 3.0];
        gelu_pytorch_tanh_in_place(&mut vals);
        let expected = [-0.003_637_522, -0.158_808, 0.0, 0.841_192, 2.996_362_4];
        for (got, want) in vals.iter().zip(expected.iter()) {
            assert!((got - want).abs() < 1e-5, "got {got} vs want {want}");
        }
    }

    #[test]
    fn multihead_cross_attention_matches_naive() {
        let query = [1.0_f32, 0.0, 0.5, -0.5];
        let key = [1.0_f32, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let value = [2.0_f32, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0];
        let mut out = [0.0_f32; 4];
        let mut scratch = AttentionScratch::default();
        multihead_attention(
            &AttentionInputs {
                query: &query,
                key: &key,
                value: &value,
                q_len: 1,
                kv_len: 2,
                num_heads: 2,
                head_dim: 2,
                additive_mask: None,
            },
            &mut out,
            &mut scratch,
        )
        .unwrap();

        let scale = 2.0_f32.sqrt().recip();
        let s0_0 = (1.0 * 1.0 + 0.0 * 0.0) * scale;
        let s0_1 = (1.0 * 0.0 + 0.0 * 1.0) * scale;
        let e0_0 = s0_0.exp();
        let e0_1 = s0_1.exp();
        let p0_0 = e0_0 / (e0_0 + e0_1);
        let p0_1 = e0_1 / (e0_0 + e0_1);
        assert!((out[0] - (p0_0 * 2.0 + p0_1 * 10.0)).abs() < 1e-5);
        assert!((out[1] - (p0_0 * 4.0 + p0_1 * 12.0)).abs() < 1e-5);

        let s1_0 = (0.5 * 0.0 + (-0.5) * 1.0) * scale;
        let s1_1 = (0.5 * 1.0 + (-0.5) * 0.0) * scale;
        let e1_0 = s1_0.exp();
        let e1_1 = s1_1.exp();
        let p1_0 = e1_0 / (e1_0 + e1_1);
        let p1_1 = e1_1 / (e1_0 + e1_1);
        assert!((out[2] - (p1_0 * 6.0 + p1_1 * 14.0)).abs() < 1e-5);
        assert!((out[3] - (p1_0 * 8.0 + p1_1 * 16.0)).abs() < 1e-5);
    }

    #[test]
    fn sgemm_rejects_out_of_bounds_slice() {
        let lhs = [1.0_f32; 3];
        let rhs = [1.0_f32; 4];
        let mut out = [0.0_f32; 4];
        let outcome = sgemm_row_major(
            &SgemmParams {
                trans_lhs: false,
                trans_rhs: false,
                rows: 2,
                cols: 2,
                inner: 2,
                alpha: 1.0,
                lhs: &lhs,
                lhs_stride: 2,
                rhs: &rhs,
                rhs_stride: 2,
                beta: 0.0,
                out_stride: 2,
            },
            &mut out,
        );
        assert!(outcome.is_err());
    }
}
