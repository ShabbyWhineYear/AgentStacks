use crate::threadpool::SpinBarrierPool;
use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

thread_local! {
    static TL_GDN_CONV_OUT: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static TL_ATTN_SCORES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: runtime check confirms AVX2 + FMA.
        return unsafe { dot_f32_avx2(a.as_ptr(), b.as_ptr(), a.len()) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { dot_f32_neon(a.as_ptr(), b.as_ptr(), a.len()) };
    }
    #[allow(unreachable_code)]
    {
        let mut sum = 0.0f32;
        for i in 0..a.len() {
            sum += a[i] * b[i];
        }
        sum
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_f32_neon(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut i = 0usize;
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    while i + 16 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a.add(i + 4)), vld1q_f32(b.add(i + 4)));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a.add(i + 8)), vld1q_f32(b.add(i + 8)));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a.add(i + 12)), vld1q_f32(b.add(i + 12)));
        i += 16;
    }
    while i + 4 <= n {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a.add(i)), vld1q_f32(b.add(i)));
        i += 4;
    }
    let mut sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    while i < n {
        sum += (*a.add(i)) * (*b.add(i));
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn add_inplace_neon(dst: *mut f32, src: *const f32, n: usize) {
    let mut i = 0usize;
    while i + 16 <= n {
        vst1q_f32(dst.add(i), vaddq_f32(vld1q_f32(dst.add(i)), vld1q_f32(src.add(i))));
        vst1q_f32(dst.add(i + 4), vaddq_f32(vld1q_f32(dst.add(i + 4)), vld1q_f32(src.add(i + 4))));
        vst1q_f32(dst.add(i + 8), vaddq_f32(vld1q_f32(dst.add(i + 8)), vld1q_f32(src.add(i + 8))));
        vst1q_f32(dst.add(i + 12), vaddq_f32(vld1q_f32(dst.add(i + 12)), vld1q_f32(src.add(i + 12))));
        i += 16;
    }
    while i + 4 <= n {
        vst1q_f32(dst.add(i), vaddq_f32(vld1q_f32(dst.add(i)), vld1q_f32(src.add(i))));
        i += 4;
    }
    while i < n {
        *dst.add(i) += *src.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn axpy_neon(dst: *mut f32, alpha: f32, src: *const f32, n: usize) {
    let va = vdupq_n_f32(alpha);
    let mut i = 0usize;
    while i + 16 <= n {
        vst1q_f32(dst.add(i), vfmaq_f32(vld1q_f32(dst.add(i)), va, vld1q_f32(src.add(i))));
        vst1q_f32(dst.add(i + 4), vfmaq_f32(vld1q_f32(dst.add(i + 4)), va, vld1q_f32(src.add(i + 4))));
        vst1q_f32(dst.add(i + 8), vfmaq_f32(vld1q_f32(dst.add(i + 8)), va, vld1q_f32(src.add(i + 8))));
        vst1q_f32(dst.add(i + 12), vfmaq_f32(vld1q_f32(dst.add(i + 12)), va, vld1q_f32(src.add(i + 12))));
        i += 16;
    }
    while i + 4 <= n {
        vst1q_f32(dst.add(i), vfmaq_f32(vld1q_f32(dst.add(i)), va, vld1q_f32(src.add(i))));
        i += 4;
    }
    while i < n {
        *dst.add(i) += alpha * (*src.add(i));
        i += 1;
    }
}

/// L1d-blocked 16-column ARM64 NEON fused Gated DeltaNet recurrent step (decay + pred + delta write + query readout).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn gdn_fused_step_neon(
    s_mat: *mut f32,
    kn: *const f32,
    qn: *const f32,
    v_raw: *const f32,
    y_vec: *mut f32,
    decay: f32,
    beta: f32,
    dk: usize,
    dv: usize,
) {
    let v_decay = vdupq_n_f32(decay);
    let mut jb = 0usize;
    while jb + 16 <= dv {
        let mut p0 = vdupq_n_f32(0.0);
        let mut p1 = vdupq_n_f32(0.0);
        let mut p2 = vdupq_n_f32(0.0);
        let mut p3 = vdupq_n_f32(0.0);

        for i in 0..dk {
            let sr = s_mat.add(i * dv + jb);
            let vk = vdupq_n_f32(*kn.add(i));
            let s0 = vmulq_f32(vld1q_f32(sr), v_decay);
            let s1 = vmulq_f32(vld1q_f32(sr.add(4)), v_decay);
            let s2 = vmulq_f32(vld1q_f32(sr.add(8)), v_decay);
            let s3 = vmulq_f32(vld1q_f32(sr.add(12)), v_decay);
            vst1q_f32(sr, s0);
            vst1q_f32(sr.add(4), s1);
            vst1q_f32(sr.add(8), s2);
            vst1q_f32(sr.add(12), s3);
            p0 = vfmaq_f32(p0, s0, vk);
            p1 = vfmaq_f32(p1, s1, vk);
            p2 = vfmaq_f32(p2, s2, vk);
            p3 = vfmaq_f32(p3, s3, vk);
        }

        let d0 = vsubq_f32(vld1q_f32(v_raw.add(jb)), p0);
        let d1 = vsubq_f32(vld1q_f32(v_raw.add(jb + 4)), p1);
        let d2 = vsubq_f32(vld1q_f32(v_raw.add(jb + 8)), p2);
        let d3 = vsubq_f32(vld1q_f32(v_raw.add(jb + 12)), p3);

        let mut y0 = vdupq_n_f32(0.0);
        let mut y1 = vdupq_n_f32(0.0);
        let mut y2 = vdupq_n_f32(0.0);
        let mut y3 = vdupq_n_f32(0.0);

        for i in 0..dk {
            let sr = s_mat.add(i * dv + jb);
            let vbk = vdupq_n_f32(beta * (*kn.add(i)));
            let vq = vdupq_n_f32(*qn.add(i));
            let s0 = vfmaq_f32(vld1q_f32(sr), vbk, d0);
            let s1 = vfmaq_f32(vld1q_f32(sr.add(4)), vbk, d1);
            let s2 = vfmaq_f32(vld1q_f32(sr.add(8)), vbk, d2);
            let s3 = vfmaq_f32(vld1q_f32(sr.add(12)), vbk, d3);
            vst1q_f32(sr, s0);
            vst1q_f32(sr.add(4), s1);
            vst1q_f32(sr.add(8), s2);
            vst1q_f32(sr.add(12), s3);
            y0 = vfmaq_f32(y0, s0, vq);
            y1 = vfmaq_f32(y1, s1, vq);
            y2 = vfmaq_f32(y2, s2, vq);
            y3 = vfmaq_f32(y3, s3, vq);
        }

        vst1q_f32(y_vec.add(jb), y0);
        vst1q_f32(y_vec.add(jb + 4), y1);
        vst1q_f32(y_vec.add(jb + 8), y2);
        vst1q_f32(y_vec.add(jb + 12), y3);
        jb += 16;
    }

    if jb < dv {
        for j in jb..dv {
            let mut pred = 0.0f32;
            for i in 0..dk {
                let ptr = s_mat.add(i * dv + j);
                let sv = (*ptr) * decay;
                *ptr = sv;
                pred += sv * (*kn.add(i));
            }
            let diff = (*v_raw.add(j)) - pred;
            let mut y = 0.0f32;
            for i in 0..dk {
                let ptr = s_mat.add(i * dv + j);
                let sv = (*ptr) + (beta * (*kn.add(i))) * diff;
                *ptr = sv;
                y += sv * (*qn.add(i));
            }
            *y_vec.add(j) = y;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256_ps(v: __m256) -> f32 {
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s128 = _mm_add_ps(lo, hi);
    let s64 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    let s32 = _mm_add_ss(s64, _mm_shuffle_ps(s64, s64, 1));
    _mm_cvtss_f32(s32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dot_f32_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    let mut i = 0usize;
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    while i + 16 <= n {
        let a0 = _mm256_loadu_ps(a.add(i));
        let b0 = _mm256_loadu_ps(b.add(i));
        let a1 = _mm256_loadu_ps(a.add(i + 8));
        let b1 = _mm256_loadu_ps(b.add(i + 8));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        i += 16;
    }
    while i + 8 <= n {
        let a0 = _mm256_loadu_ps(a.add(i));
        let b0 = _mm256_loadu_ps(b.add(i));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        sum += (*a.add(i)) * (*b.add(i));
        i += 1;
    }
    sum
}

/// Elementwise residual addition: `dst[i] += src[i]`.
pub fn add_inplace(dst: &mut [f32], src: &[f32]) {
    assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: runtime check confirms AVX2.
        unsafe {
            add_inplace_avx2(dst.as_mut_ptr(), src.as_ptr(), dst.len());
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            add_inplace_neon(dst.as_mut_ptr(), src.as_ptr(), dst.len());
        }
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..dst.len() {
        dst[i] += src[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_inplace_avx2(dst: *mut f32, src: *const f32, n: usize) {
    let mut i = 0usize;
    while i + 16 <= n {
        let d0 = _mm256_loadu_ps(dst.add(i));
        let s0 = _mm256_loadu_ps(src.add(i));
        let d1 = _mm256_loadu_ps(dst.add(i + 8));
        let s1 = _mm256_loadu_ps(src.add(i + 8));
        _mm256_storeu_ps(dst.add(i), _mm256_add_ps(d0, s0));
        _mm256_storeu_ps(dst.add(i + 8), _mm256_add_ps(d1, s1));
        i += 16;
    }
    while i + 8 <= n {
        let d0 = _mm256_loadu_ps(dst.add(i));
        let s0 = _mm256_loadu_ps(src.add(i));
        _mm256_storeu_ps(dst.add(i), _mm256_add_ps(d0, s0));
        i += 8;
    }
    while i < n {
        *dst.add(i) += *src.add(i);
        i += 1;
    }
}

/// Parallel elementwise residual addition when buffer exceeds L2 cache threshold.
pub fn add_inplace_par(dst: &mut [f32], src: &[f32], pool: &SpinBarrierPool) {
    assert_eq!(dst.len(), src.len());
    let n = dst.len();
    if n < 65_536 || pool.num_threads() <= 1 {
        add_inplace(dst, src);
        return;
    }
    let d_ptr = dst.as_mut_ptr() as usize;
    let s_ptr = src.as_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");
    pool.parallel_for(|tid, nth| {
        let start = (tid * n) / nth;
        let end = ((tid + 1) * n) / nth;
        let len = end - start;
        let d = (d_ptr as *mut f32).wrapping_add(start);
        let s = (s_ptr as *const f32).wrapping_add(start);
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                add_inplace_avx2(d, s, len);
            }
            return;
        }
        for i in 0..len {
            unsafe {
                *d.add(i) += *s.add(i);
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rmsnorm_one_avx2(src: *const f32, w: *const f32, dst: *mut f32, dim: usize, eps: f32) {
    let sq = dot_f32_avx2(src, src, dim);
    let inv = 1.0 / (sq / (dim as f32) + eps).sqrt();
    let inv_v = _mm256_set1_ps(inv);
    let mut i = 0usize;
    while i + 8 <= dim {
        let x = _mm256_loadu_ps(src.add(i));
        let wv = _mm256_loadu_ps(w.add(i));
        _mm256_storeu_ps(dst.add(i), _mm256_mul_ps(_mm256_mul_ps(x, inv_v), wv));
        i += 8;
    }
    while i < dim {
        *dst.add(i) = (*src.add(i)) * inv * (*w.add(i));
        i += 1;
    }
}

/// RMSNorm across `nt` rows of length `dim`: `out[t, i] = (x[t, i] / sqrt(mean(x^2) + eps)) * weight[i]`.
pub fn rmsnorm_rows(x: &[f32], weight: &[f32], nt: usize, dim: usize, eps: f32, out: &mut [f32]) {
    assert_eq!(x.len(), nt * dim);
    assert_eq!(out.len(), nt * dim);
    assert_eq!(weight.len(), dim);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe {
            for t in 0..nt {
                rmsnorm_one_avx2(
                    x.as_ptr().add(t * dim),
                    weight.as_ptr(),
                    out.as_mut_ptr().add(t * dim),
                    dim,
                    eps,
                );
            }
        }
        return;
    }
    for t in 0..nt {
        let src = &x[t * dim..(t + 1) * dim];
        let dst = &mut out[t * dim..(t + 1) * dim];
        let mut sq = 0.0f32;
        for &v in src {
            sq += v * v;
        }
        let inv = 1.0 / (sq / (dim as f32) + eps).sqrt();
        for i in 0..dim {
            dst[i] = src[i] * inv * weight[i];
        }
    }
}

/// Parallel RMSNorm across `nt` rows when `nt * dim >= 65536`.
pub fn rmsnorm_rows_par(
    x: &[f32],
    weight: &[f32],
    nt: usize,
    dim: usize,
    eps: f32,
    out: &mut [f32],
    pool: &SpinBarrierPool,
) {
    if nt * dim < 65_536 || nt < 16 || pool.num_threads() <= 1 {
        rmsnorm_rows(x, weight, nt, dim, eps, out);
        return;
    }
    assert_eq!(x.len(), nt * dim);
    assert_eq!(out.len(), nt * dim);
    assert_eq!(weight.len(), dim);
    let x_ptr = x.as_ptr() as usize;
    let w_ptr = weight.as_ptr() as usize;
    let o_ptr = out.as_mut_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    pool.parallel_for(|tid, nth| {
        let t_start = (tid * nt) / nth;
        let t_end = ((tid + 1) * nt) / nth;
        let xp = x_ptr as *const f32;
        let wp = w_ptr as *const f32;
        let op = o_ptr as *mut f32;
        for t in t_start..t_end {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    rmsnorm_one_avx2(xp.add(t * dim), wp, op.add(t * dim), dim, eps);
                }
                continue;
            }
            unsafe {
                let mut sq = 0.0f32;
                let src = xp.add(t * dim);
                let dst = op.add(t * dim);
                for i in 0..dim {
                    let v = *src.add(i);
                    sq += v * v;
                }
                let inv = 1.0 / (sq / (dim as f32) + eps).sqrt();
                for i in 0..dim {
                    *dst.add(i) = (*src.add(i)) * inv * (*wp.add(i));
                }
            }
        }
    });
}

/// Per-head RMSNorm (Qwen3 QK-Norm and Qwen3.5 Gated RMSNorm).
pub fn rmsnorm_heads_inplace(
    x: &mut [f32],
    weight: &[f32],
    nt: usize,
    num_heads: usize,
    head_dim: usize,
    eps: f32,
) {
    assert_eq!(x.len(), nt * num_heads * head_dim);
    assert_eq!(weight.len(), head_dim);
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe {
            let total_heads = nt * num_heads;
            for idx in 0..total_heads {
                let ptr = x.as_mut_ptr().add(idx * head_dim);
                rmsnorm_one_avx2(ptr, weight.as_ptr(), ptr, head_dim, eps);
            }
        }
        return;
    }
    for t in 0..nt {
        for h in 0..num_heads {
            let off = (t * num_heads + h) * head_dim;
            let slice = &mut x[off..off + head_dim];
            let mut sq = 0.0f32;
            for &v in slice.iter() {
                sq += v * v;
            }
            let inv = 1.0 / (sq / (head_dim as f32) + eps).sqrt();
            for i in 0..head_dim {
                slice[i] = slice[i] * inv * weight[i];
            }
        }
    }
}

/// Rotary Position Embedding supporting both full RoPE (Qwen3: rotary_dim == head_dim)
/// and partial RoPE (Qwen3.5: partial_rotary_factor = 0.25 -> rotary_dim = 64 of 256).
/// Precomputes `inv_freq` once and `(cos, sin)` once per position (eliminating O(nt * heads * half) powf/trig calls).
pub fn rope_inplace(
    x: &mut [f32],
    nt: usize,
    pos_offset: usize,
    num_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
) {
    let half = rotary_dim / 2;
    if half == 0 || nt == 0 {
        return;
    }
    let mut inv_freq = [0.0f32; 256];
    let mut cos_buf = [0.0f32; 256];
    let mut sin_buf = [0.0f32; 256];
    assert!(half <= 256, "rotary half dim exceeds 256");

    let inv_rdim = 1.0 / (rotary_dim as f32);
    for i in 0..half {
        inv_freq[i] = 1.0 / rope_theta.powf((2 * i) as f32 * inv_rdim);
    }

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

    for t in 0..nt {
        let pos = (pos_offset + t) as f32;
        for i in 0..half {
            let (s, c) = (pos * inv_freq[i]).sin_cos();
            sin_buf[i] = s;
            cos_buf[i] = c;
        }
        for h in 0..num_heads {
            let base = (t * num_heads + h) * head_dim;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    rope_head_avx2(
                        x.as_mut_ptr().add(base),
                        cos_buf.as_ptr(),
                        sin_buf.as_ptr(),
                        half,
                    );
                }
                continue;
            }
            for i in 0..half {
                let x0 = x[base + i];
                let x1 = x[base + half + i];
                let c = cos_buf[i];
                let s = sin_buf[i];
                x[base + i] = x0 * c - x1 * s;
                x[base + half + i] = x0 * s + x1 * c;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rope_head_avx2(base: *mut f32, cos_p: *const f32, sin_p: *const f32, half: usize) {
    let mut i = 0usize;
    while i + 8 <= half {
        let x0 = _mm256_loadu_ps(base.add(i));
        let x1 = _mm256_loadu_ps(base.add(half + i));
        let c = _mm256_loadu_ps(cos_p.add(i));
        let s = _mm256_loadu_ps(sin_p.add(i));
        let y0 = _mm256_fmsub_ps(x0, c, _mm256_mul_ps(x1, s));
        let y1 = _mm256_fmadd_ps(x0, s, _mm256_mul_ps(x1, c));
        _mm256_storeu_ps(base.add(i), y0);
        _mm256_storeu_ps(base.add(half + i), y1);
        i += 8;
    }
    while i < half {
        let x0 = *base.add(i);
        let x1 = *base.add(half + i);
        let c = *cos_p.add(i);
        let s = *sin_p.add(i);
        *base.add(i) = x0 * c - x1 * s;
        *base.add(half + i) = x0 * s + x1 * c;
        i += 1;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Fast 8-wide AVX2+FMA `exp(x)` via Cody-Waite reduction + degree-6 polynomial (max rel err < 1e-6).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn exp_ps_avx2(x: __m256) -> __m256 {
    let min_x = _mm256_set1_ps(-88.3762626647949);
    let max_x = _mm256_set1_ps(88.3762626647949);
    let xc = _mm256_max_ps(min_x, _mm256_min_ps(max_x, x));

    let inv_ln2 = _mm256_set1_ps(1.4426950408889634);
    let ln2_hi = _mm256_set1_ps(0.693359375);
    let ln2_lo = _mm256_set1_ps(-2.12194440e-4);

    let n = _mm256_round_ps(
        _mm256_mul_ps(xc, inv_ln2),
        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC,
    );
    let r = _mm256_fnmadd_ps(n, ln2_lo, _mm256_fnmadd_ps(n, ln2_hi, xc));

    // Degree-6 Taylor polynomial on |r| <= ln(2)/2 = 0.3466 (max error ~8e-8)
    let c6 = _mm256_set1_ps(1.3888889e-3);
    let c5 = _mm256_set1_ps(8.333334e-3);
    let c4 = _mm256_set1_ps(4.1666668e-2);
    let c3 = _mm256_set1_ps(1.6666667e-1);
    let c2 = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);

    let p = _mm256_fmadd_ps(c6, r, c5);
    let p = _mm256_fmadd_ps(p, r, c4);
    let p = _mm256_fmadd_ps(p, r, c3);
    let p = _mm256_fmadd_ps(p, r, c2);
    let p = _mm256_fmadd_ps(p, r, one);
    let p = _mm256_fmadd_ps(p, r, one);

    // Multiply by 2^n using IEEE-754 exponent bits
    let ni = _mm256_cvtps_epi32(n);
    let pow2n_i = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
    let pow2n = _mm256_castsi256_ps(pow2n_i);
    _mm256_mul_ps(p, pow2n)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn sigmoid_ps_avx2(x: __m256) -> __m256 {
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let neg_x = _mm256_sub_ps(zero, x);
    _mm256_div_ps(one, _mm256_add_ps(one, exp_ps_avx2(neg_x)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
pub unsafe fn silu_ps_avx2(x: __m256) -> __m256 {
    _mm256_mul_ps(x, sigmoid_ps_avx2(x))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu_mul_slice_avx2(g: *mut f32, u: *const f32, n: usize) {
    let mut i = 0usize;
    while i + 8 <= n {
        let gv = _mm256_loadu_ps(g.add(i));
        let uv = _mm256_loadu_ps(u.add(i));
        _mm256_storeu_ps(g.add(i), _mm256_mul_ps(silu_ps_avx2(gv), uv));
        i += 8;
    }
    while i < n {
        let gv = *g.add(i);
        *g.add(i) = silu(gv) * (*u.add(i));
        i += 1;
    }
}

/// SwiGLU elementwise fusion: `gate[i] = silu(gate[i]) * up[i]`.
pub fn silu_mul_inplace(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe {
            silu_mul_slice_avx2(gate.as_mut_ptr(), up.as_ptr(), gate.len());
        }
        return;
    }
    for i in 0..gate.len() {
        gate[i] = silu(gate[i]) * up[i];
    }
}

/// Parallel SwiGLU elementwise fusion across `pool` for large intermediate activations.
pub fn silu_mul_inplace_par(gate: &mut [f32], up: &[f32], pool: &SpinBarrierPool) {
    assert_eq!(gate.len(), up.len());
    let n = gate.len();
    if n < 32_768 || pool.num_threads() <= 1 {
        silu_mul_inplace(gate, up);
        return;
    }
    let gate_ptr = gate.as_mut_ptr() as usize;
    let up_ptr = up.as_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    pool.parallel_for(|tid, nth| {
        let start = (tid * n) / nth;
        let end = ((tid + 1) * n) / nth;
        let g = (gate_ptr as *mut f32).wrapping_add(start);
        let u = (up_ptr as *const f32).wrapping_add(start);
        let len = end - start;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe {
                silu_mul_slice_avx2(g, u, len);
            }
            return;
        }
        for i in 0..len {
            unsafe {
                let gv = *g.add(i);
                *g.add(i) = silu(gv) * (*u.add(i));
            }
        }
    });
}

/// Exact PyTorch `F.adaptive_avg_pool1d` over sequence axis [seq_len, dim] -> [target_len, dim].
/// Used by `Jasper-Token-Compression-600M` (`length_threshold = 80`, `compression_ratio = 0.333..0.5`).
pub fn adaptive_avg_pool1d(
    input: &[f32],
    seq_len: usize,
    dim: usize,
    target_len: usize,
) -> Vec<f32> {
    assert_eq!(input.len(), seq_len * dim);
    assert!(target_len > 0 && target_len <= seq_len);
    if target_len == seq_len {
        return input.to_vec();
    }
    let mut out = vec![0.0f32; target_len * dim];
    for o in 0..target_len {
        let start = (o * seq_len) / target_len;
        let end = ((o + 1) * seq_len + target_len - 1) / target_len;
        let count = (end - start).max(1) as f32;
        let inv = 1.0 / count;
        let dst = &mut out[o * dim..(o + 1) * dim];
        for s in start..end {
            let src = &input[s * dim..(s + 1) * dim];
            add_inplace(dst, src);
        }
        for d in 0..dim {
            dst[d] *= inv;
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn mul_sigmoid_gate_avx2(acc: *const f32, gate: *const f32, dst: *mut f32, n: usize) {
    let mut d = 0usize;
    while d + 8 <= n {
        let av = _mm256_loadu_ps(acc.add(d));
        let gv = _mm256_loadu_ps(gate.add(d));
        _mm256_storeu_ps(dst.add(d), _mm256_mul_ps(av, sigmoid_ps_avx2(gv)));
        d += 8;
    }
    while d < n {
        *dst.add(d) = (*acc.add(d)) * sigmoid(*gate.add(d));
        d += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn silu_store8_avx2(acc8: &[f32; 8], dst: *mut f32) {
    let v = _mm256_loadu_ps(acc8.as_ptr());
    _mm256_storeu_ps(dst, silu_ps_avx2(v));
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn axpy_avx2(acc: *mut f32, p: f32, v: *const f32, n: usize) {
    let p_v = _mm256_set1_ps(p);
    let mut i = 0usize;
    while i + 32 <= n {
        let a0 = _mm256_loadu_ps(acc.add(i));
        let a1 = _mm256_loadu_ps(acc.add(i + 8));
        let a2 = _mm256_loadu_ps(acc.add(i + 16));
        let a3 = _mm256_loadu_ps(acc.add(i + 24));
        _mm256_storeu_ps(acc.add(i), _mm256_fmadd_ps(p_v, _mm256_loadu_ps(v.add(i)), a0));
        _mm256_storeu_ps(acc.add(i + 8), _mm256_fmadd_ps(p_v, _mm256_loadu_ps(v.add(i + 8)), a1));
        _mm256_storeu_ps(acc.add(i + 16), _mm256_fmadd_ps(p_v, _mm256_loadu_ps(v.add(i + 16)), a2));
        _mm256_storeu_ps(acc.add(i + 24), _mm256_fmadd_ps(p_v, _mm256_loadu_ps(v.add(i + 24)), a3));
        i += 32;
    }
    while i + 8 <= n {
        let a0 = _mm256_loadu_ps(acc.add(i));
        _mm256_storeu_ps(acc.add(i), _mm256_fmadd_ps(p_v, _mm256_loadu_ps(v.add(i)), a0));
        i += 8;
    }
    while i < n {
        *acc.add(i) += p * (*v.add(i));
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn softmax_inplace_avx2(scores: *mut f32, n: usize, max_val: f32) -> f32 {
    let mv = _mm256_set1_ps(max_val);
    let mut sum_v = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let s = _mm256_sub_ps(_mm256_loadu_ps(scores.add(i)), mv);
        let e = exp_ps_avx2(s);
        _mm256_storeu_ps(scores.add(i), e);
        sum_v = _mm256_add_ps(sum_v, e);
        i += 8;
    }
    let mut l = hsum256_ps(sum_v);
    while i < n {
        let e = (*scores.add(i) - max_val).exp();
        *scores.add(i) = e;
        l += e;
        i += 1;
    }
    let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
    let inv_v = _mm256_set1_ps(inv_l);
    let mut j = 0usize;
    while j + 8 <= n {
        _mm256_storeu_ps(scores.add(j), _mm256_mul_ps(_mm256_loadu_ps(scores.add(j)), inv_v));
        j += 8;
    }
    while j < n {
        *scores.add(j) *= inv_l;
        j += 1;
    }
    inv_l
}

/// Cache-friendly two-pass AVX2 softmax GQA attention with optional prefix KV cache & output gate.
/// Dynamically steals `(head, token_tile)` tasks across heterogeneous P+E cores.
#[allow(clippy::too_many_arguments)]
pub fn gqa_attention(
    q: &[f32],                // [nt, n_q * head_dim]
    k_total: &[f32],          // [total_len, n_kv * head_dim]
    v_total: &[f32],          // [total_len, n_kv * head_dim]
    out_gate: Option<&[f32]>, // optional [nt, n_q * head_dim] sigmoid gate (Qwen3.5 attn_output_gate)
    nt: usize,
    past_len: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    causal: bool,
    out: &mut [f32],          // [nt, n_q * head_dim]
    pool: &SpinBarrierPool,
) {
    if nt == 0 || n_q == 0 {
        return;
    }
    let total_len = past_len + nt;
    let q_stride = n_q * head_dim;
    let kv_stride = n_kv * head_dim;
    let gqa_group = n_q / n_kv;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let out_ptr = out.as_mut_ptr() as usize;

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

    let tok_tile = if nt >= 32 { 16 } else { nt };
    let num_tiles = (nt + tok_tile - 1) / tok_tile;
    let total_tasks = n_q * num_tiles;
    let next_task = AtomicUsize::new(0);

    pool.parallel_for(|_tid, _nthreads| {
        TL_ATTN_SCORES.with(|cell| {
            let mut scores_buf = cell.borrow_mut();
            if scores_buf.len() < total_len {
                scores_buf.resize(total_len, 0.0f32);
            }
            let scores = &mut scores_buf[..total_len];

            let mut acc_stack = [0.0f32; 256];
            let mut acc_heap = if head_dim > 256 {
                vec![0.0f32; head_dim]
            } else {
                Vec::new()
            };
            let acc: &mut [f32] = if head_dim <= 256 {
                &mut acc_stack[..head_dim]
            } else {
                &mut acc_heap[..head_dim]
            };

            loop {
                let task_id = next_task.fetch_add(1, Ordering::Relaxed);
                if task_id >= total_tasks {
                    break;
                }
                let h = task_id / num_tiles;
                let tile_idx = task_id % num_tiles;
                let t_start = tile_idx * tok_tile;
                let t_end = (t_start + tok_tile).min(nt);
                let kvh = h / gqa_group;

                for t in t_start..t_end {
                    let q_vec = &q[t * q_stride + h * head_dim..t * q_stride + (h + 1) * head_dim];
                    let max_pos = if causal { past_len + t + 1 } else { total_len };

                    // Pass 1: Q·K^T scores & running max
                    let mut m = f32::NEG_INFINITY;
                    for s in 0..max_pos {
                        let kv_off = s * kv_stride + kvh * head_dim;
                        let k_vec = &k_total[kv_off..kv_off + head_dim];
                        #[cfg(target_arch = "x86_64")]
                        let dot = if use_avx2 {
                            unsafe { dot_f32_avx2(q_vec.as_ptr(), k_vec.as_ptr(), head_dim) }
                        } else {
                            let mut d0 = 0.0f32;
                            for d in 0..head_dim {
                                d0 += q_vec[d] * k_vec[d];
                            }
                            d0
                        };
                        #[cfg(target_arch = "aarch64")]
                        let dot = unsafe { dot_f32_neon(q_vec.as_ptr(), k_vec.as_ptr(), head_dim) };
                        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                        let dot = {
                            let mut d0 = 0.0f32;
                            for d in 0..head_dim {
                                d0 += q_vec[d] * k_vec[d];
                            }
                            d0
                        };
                        let sc = dot * scale;
                        scores[s] = sc;
                        if sc > m {
                            m = sc;
                        }
                    }

                    // Pass 2: 8-wide AVX2 exp & normalize probabilities in place
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe {
                            softmax_inplace_avx2(scores.as_mut_ptr(), max_pos, m);
                        }
                    } else {
                        let mut l = 0.0f32;
                        for s in 0..max_pos {
                            let e = (scores[s] - m).exp();
                            scores[s] = e;
                            l += e;
                        }
                        let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
                        for s in 0..max_pos {
                            scores[s] *= inv_l;
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    {
                        let mut l = 0.0f32;
                        for s in 0..max_pos {
                            let e = (scores[s] - m).exp();
                            scores[s] = e;
                            l += e;
                        }
                        let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
                        for s in 0..max_pos {
                            scores[s] *= inv_l;
                        }
                    }

                    // Pass 3: Single-FMA P @ V accumulation (zero exp_old rescaling!)
                    acc.fill(0.0);
                    for s in 0..max_pos {
                        let p = scores[s];
                        let kv_off = s * kv_stride + kvh * head_dim;
                        let v_vec = &v_total[kv_off..kv_off + head_dim];
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2 {
                            unsafe {
                                axpy_avx2(acc.as_mut_ptr(), p, v_vec.as_ptr(), head_dim);
                            }
                        } else {
                            for d in 0..head_dim {
                                acc[d] += p * v_vec[d];
                            }
                        }
                        #[cfg(target_arch = "aarch64")]
                        unsafe {
                            axpy_neon(acc.as_mut_ptr(), p, v_vec.as_ptr(), head_dim);
                        }
                        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                        for d in 0..head_dim {
                            acc[d] += p * v_vec[d];
                        }
                    }

                    let dst_base = (out_ptr as *mut f32).wrapping_add(t * q_stride + h * head_dim);
                    if let Some(gate) = out_gate {
                        let g_vec = &gate[t * q_stride + h * head_dim..t * q_stride + (h + 1) * head_dim];
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2 {
                            unsafe {
                                mul_sigmoid_gate_avx2(acc.as_ptr(), g_vec.as_ptr(), dst_base, head_dim);
                            }
                            continue;
                        }
                        for d in 0..head_dim {
                            unsafe {
                                *dst_base.add(d) = acc[d] * sigmoid(g_vec[d]);
                            }
                        }
                    } else {
                        unsafe {
                            std::ptr::copy_nonoverlapping(acc.as_ptr(), dst_base, head_dim);
                        }
                    }
                }
            }
        });
    });
}

/// Small dense FP32 matmul: `out[nt, rows] = x[nt, cols] @ w[rows, cols]^T + bias`.
/// Used for tiny high-precision tensors (48 GDN gates, 255-way readout, linear_1).
pub fn dense_matmul_f32(
    w: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    x: &[f32],
    nt: usize,
    out: &mut [f32],
) {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(x.len(), nt * cols);
    assert_eq!(out.len(), nt * rows);
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");

    for t in 0..nt {
        let x_row = &x[t * cols..(t + 1) * cols];
        let o_row = &mut out[t * rows..(t + 1) * rows];
        for r in 0..rows {
            let w_row = &w[r * cols..(r + 1) * cols];
            let b = bias.map(|bv| bv[r]).unwrap_or(0.0);
            #[cfg(target_arch = "x86_64")]
            let dot = if use_avx2 {
                unsafe { dot_f32_avx2(x_row.as_ptr(), w_row.as_ptr(), cols) }
            } else {
                let mut s = 0.0f32;
                for c in 0..cols {
                    s += x_row[c] * w_row[c];
                }
                s
            };
            #[cfg(target_arch = "aarch64")]
            let dot = unsafe { dot_f32_neon(x_row.as_ptr(), w_row.as_ptr(), cols) };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let dot = {
                let mut s = 0.0f32;
                for c in 0..cols {
                    s += x_row[c] * w_row[c];
                }
                s
            };
            o_row[r] = b + dot;
        }
    }
}

/// Parallel small dense FP32 matmul across tokens when `nt >= 16`.
#[allow(clippy::too_many_arguments)]
pub fn dense_matmul_f32_par(
    w: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    cols: usize,
    x: &[f32],
    nt: usize,
    out: &mut [f32],
    pool: &SpinBarrierPool,
) {
    if nt < 16 || nt * rows * cols < 131_072 || pool.num_threads() <= 1 {
        dense_matmul_f32(w, bias, rows, cols, x, nt, out);
        return;
    }
    assert_eq!(w.len(), rows * cols);
    assert_eq!(x.len(), nt * cols);
    assert_eq!(out.len(), nt * rows);
    let o_ptr = out.as_mut_ptr() as usize;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    pool.parallel_for(|tid, nth| {
        let t_start = (tid * nt) / nth;
        let t_end = ((tid + 1) * nt) / nth;
        let op = o_ptr as *mut f32;
        for t in t_start..t_end {
            let x_row = &x[t * cols..(t + 1) * cols];
            let o_row = unsafe { std::slice::from_raw_parts_mut(op.add(t * rows), rows) };
            for r in 0..rows {
                let w_row = &w[r * cols..(r + 1) * cols];
                let b = bias.map(|bv| bv[r]).unwrap_or(0.0);
                #[cfg(target_arch = "x86_64")]
                let dot = if use_avx2 {
                    unsafe { dot_f32_avx2(x_row.as_ptr(), w_row.as_ptr(), cols) }
                } else {
                    let mut s = 0.0f32;
                    for c in 0..cols {
                        s += x_row[c] * w_row[c];
                    }
                    s
                };
                #[cfg(target_arch = "aarch64")]
                let dot = unsafe { dot_f32_neon(x_row.as_ptr(), w_row.as_ptr(), cols) };
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                let dot = {
                    let mut s = 0.0f32;
                    for c in 0..cols {
                        s += x_row[c] * w_row[c];
                    }
                    s
                };
                o_row[r] = b + dot;
            }
        }
    });
}

/// Cloneable recurrent state snapshot for a single Qwen3.5 Gated DeltaNet layer.
/// Fixed size independent of prefix length.
#[derive(Clone)]
pub struct GdnLayerState {
    pub num_v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub conv_dim: usize,
    pub conv_kernel: usize,
    /// Recurrent memory matrix S: [num_v_heads, k_dim, v_dim] in FP32.
    pub s_mem: Vec<f32>,
    /// Causal Conv1d rolling history of last (conv_kernel - 1) tokens: [conv_kernel - 1, conv_dim].
    pub conv_hist: Vec<f32>,
}

impl GdnLayerState {
    pub fn new(
        num_v_heads: usize,
        k_dim: usize,
        v_dim: usize,
        conv_dim: usize,
        conv_kernel: usize,
    ) -> Self {
        Self {
            num_v_heads,
            k_dim,
            v_dim,
            conv_dim,
            conv_kernel,
            s_mem: vec![0.0f32; num_v_heads * k_dim * v_dim],
            conv_hist: vec![0.0f32; conv_kernel.saturating_sub(1) * conv_dim],
        }
    }

    pub fn copy_from(&mut self, src: &Self) {
        debug_assert_eq!(self.s_mem.len(), src.s_mem.len());
        debug_assert_eq!(self.conv_hist.len(), src.conv_hist.len());
        self.s_mem.copy_from_slice(&src.s_mem);
        self.conv_hist.copy_from_slice(&src.conv_hist);
    }

    pub fn byte_size(&self) -> usize {
        (self.s_mem.len() + self.conv_hist.len()) * 4
    }
}

/// L1d-cache-blocked, register-accumulated fused GDN step for 1 token & 1 value head.
/// Processes 32 columns at a time (16 KiB slice of S[dk, dv] stays 100% resident in private L1d!)
/// with `pred`, `diff`, and `y` held purely in AVX2 YMM registers across all `dk` rows.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gdn_fused_step_avx2(
    s_mat: *mut f32,
    kn: *const f32,
    qn: *const f32,
    v_raw: *const f32,
    y_vec: *mut f32,
    decay: f32,
    beta: f32,
    dk: usize,
    dv: usize,
) {
    let decay_v = _mm256_set1_ps(decay);
    let beta_v = _mm256_set1_ps(beta);

    let mut j = 0usize;
    while j + 32 <= dv {
        let mut p0 = _mm256_setzero_ps();
        let mut p1 = _mm256_setzero_ps();
        let mut p2 = _mm256_setzero_ps();
        let mut p3 = _mm256_setzero_ps();

        // Pass A: S[:, j..j+32] *= decay, pred = S^T @ kn (S slice stays hot in L1d!)
        for i in 0..dk {
            let ki_v = _mm256_set1_ps(*kn.add(i));
            let row = s_mat.add(i * dv + j);
            let s0 = _mm256_mul_ps(_mm256_loadu_ps(row), decay_v);
            let s1 = _mm256_mul_ps(_mm256_loadu_ps(row.add(8)), decay_v);
            let s2 = _mm256_mul_ps(_mm256_loadu_ps(row.add(16)), decay_v);
            let s3 = _mm256_mul_ps(_mm256_loadu_ps(row.add(24)), decay_v);
            _mm256_storeu_ps(row, s0);
            _mm256_storeu_ps(row.add(8), s1);
            _mm256_storeu_ps(row.add(16), s2);
            _mm256_storeu_ps(row.add(24), s3);
            p0 = _mm256_fmadd_ps(s0, ki_v, p0);
            p1 = _mm256_fmadd_ps(s1, ki_v, p1);
            p2 = _mm256_fmadd_ps(s2, ki_v, p2);
            p3 = _mm256_fmadd_ps(s3, ki_v, p3);
        }

        // Compute beta * (v - pred) purely in registers!
        let bd0 = _mm256_mul_ps(beta_v, _mm256_sub_ps(_mm256_loadu_ps(v_raw.add(j)), p0));
        let bd1 = _mm256_mul_ps(beta_v, _mm256_sub_ps(_mm256_loadu_ps(v_raw.add(j + 8)), p1));
        let bd2 = _mm256_mul_ps(beta_v, _mm256_sub_ps(_mm256_loadu_ps(v_raw.add(j + 16)), p2));
        let bd3 = _mm256_mul_ps(beta_v, _mm256_sub_ps(_mm256_loadu_ps(v_raw.add(j + 24)), p3));

        let mut y0 = _mm256_setzero_ps();
        let mut y1 = _mm256_setzero_ps();
        let mut y2 = _mm256_setzero_ps();
        let mut y3 = _mm256_setzero_ps();

        // Pass B: S += kn * (beta * diff), y = S^T @ qn (reads S straight from L1d!)
        for i in 0..dk {
            let ki_v = _mm256_set1_ps(*kn.add(i));
            let qi_v = _mm256_set1_ps(*qn.add(i));
            let row = s_mat.add(i * dv + j);
            let s0 = _mm256_fmadd_ps(ki_v, bd0, _mm256_loadu_ps(row));
            let s1 = _mm256_fmadd_ps(ki_v, bd1, _mm256_loadu_ps(row.add(8)));
            let s2 = _mm256_fmadd_ps(ki_v, bd2, _mm256_loadu_ps(row.add(16)));
            let s3 = _mm256_fmadd_ps(ki_v, bd3, _mm256_loadu_ps(row.add(24)));
            _mm256_storeu_ps(row, s0);
            _mm256_storeu_ps(row.add(8), s1);
            _mm256_storeu_ps(row.add(16), s2);
            _mm256_storeu_ps(row.add(24), s3);
            y0 = _mm256_fmadd_ps(s0, qi_v, y0);
            y1 = _mm256_fmadd_ps(s1, qi_v, y1);
            y2 = _mm256_fmadd_ps(s2, qi_v, y2);
            y3 = _mm256_fmadd_ps(s3, qi_v, y3);
        }

        _mm256_storeu_ps(y_vec.add(j), y0);
        _mm256_storeu_ps(y_vec.add(j + 8), y1);
        _mm256_storeu_ps(y_vec.add(j + 16), y2);
        _mm256_storeu_ps(y_vec.add(j + 24), y3);
        j += 32;
    }

    while j + 8 <= dv {
        let mut p0 = _mm256_setzero_ps();
        for i in 0..dk {
            let ki_v = _mm256_set1_ps(*kn.add(i));
            let row = s_mat.add(i * dv + j);
            let s0 = _mm256_mul_ps(_mm256_loadu_ps(row), decay_v);
            _mm256_storeu_ps(row, s0);
            p0 = _mm256_fmadd_ps(s0, ki_v, p0);
        }
        let bd0 = _mm256_mul_ps(beta_v, _mm256_sub_ps(_mm256_loadu_ps(v_raw.add(j)), p0));
        let mut y0 = _mm256_setzero_ps();
        for i in 0..dk {
            let ki_v = _mm256_set1_ps(*kn.add(i));
            let qi_v = _mm256_set1_ps(*qn.add(i));
            let row = s_mat.add(i * dv + j);
            let s0 = _mm256_fmadd_ps(ki_v, bd0, _mm256_loadu_ps(row));
            _mm256_storeu_ps(row, s0);
            y0 = _mm256_fmadd_ps(s0, qi_v, y0);
        }
        _mm256_storeu_ps(y_vec.add(j), y0);
        j += 8;
    }

    while j < dv {
        let mut pred = 0.0f32;
        for i in 0..dk {
            let p = s_mat.add(i * dv + j);
            let sv = (*p) * decay;
            *p = sv;
            pred += sv * (*kn.add(i));
        }
        let bd = beta * (*v_raw.add(j) - pred);
        let mut yv = 0.0f32;
        for i in 0..dk {
            let p = s_mat.add(i * dv + j);
            let sv = *p + (*kn.add(i)) * bd;
            *p = sv;
            yv += sv * (*qn.add(i));
        }
        *y_vec.add(j) = yv;
        j += 1;
    }
}

/// Exact Qwen3.5 Gated DeltaNet recurrence step across `nt` tokens, updating `state` in place.
/// Performs: parallel causal depthwise Conv1d(k=4) + SiLU -> L2-norm Q/K -> AVX2 delta rule -> gated RMSNorm.
#[allow(clippy::too_many_arguments)]
pub fn gdn_recurrent_step(
    qkv: &[f32],         // [nt, conv_dim] where conv_dim = n_k*dk + n_k*dk + n_v*dv
    z_gate: &[f32],      // [nt, n_v * dv] output gate
    alpha_raw: &[f32],   // [nt, n_v] decay pre-activation
    beta_raw: &[f32],    // [nt, n_v] write-strength pre-activation
    conv_w: &[f32],      // [conv_dim, conv_kernel] depthwise conv weights
    a_log: &[f32],       // [n_v] log decay base
    dt_bias: &[f32],     // [n_v] decay bias
    norm_w: &[f32],      // [dv] gated RMSNorm weight
    nt: usize,
    n_k: usize,
    n_v: usize,
    dk: usize,
    dv: usize,
    eps: f32,
    state: &mut GdnLayerState,
    out: &mut [f32],     // [nt, n_v * dv]
    pool: &SpinBarrierPool,
) {
    let conv_dim = n_k * dk * 2 + n_v * dv;
    let k_size = state.conv_kernel;
    let hist_len = k_size - 1;
    assert_eq!(qkv.len(), nt * conv_dim);

    TL_GDN_CONV_OUT.with(|cell| {
        let mut conv_out_vec = cell.borrow_mut();
        let need = nt * conv_dim;
        if conv_out_vec.len() < need {
            conv_out_vec.resize(need, 0.0f32);
        }
        let conv_out = &mut conv_out_vec[..need];

        // 1. Parallel causal depthwise Conv1d + 8-wide AVX2 SiLU across channels
        let conv_out_ptr = conv_out.as_mut_ptr() as usize;
        let conv_hist_ref: &[f32] = &state.conv_hist;
        #[cfg(target_arch = "x86_64")]
        let use_avx2_conv = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        pool.parallel_for(|tid, nth| {
            let c_start = (tid * conv_dim) / nth;
            let c_end = ((tid + 1) * conv_dim) / nth;
            let dst_base = conv_out_ptr as *mut f32;
            for t in 0..nt {
                let row_off = t * conv_dim;
                let mut c = c_start;
                #[cfg(target_arch = "x86_64")]
                if use_avx2_conv {
                    let mut acc8 = [0.0f32; 8];
                    while c + 8 <= c_end {
                        for lane in 0..8 {
                            let ch = c + lane;
                            let w_base = ch * k_size;
                            let mut acc = 0.0f32;
                            for j in 0..k_size {
                                let w = conv_w[w_base + j];
                                let src_idx = t as isize - (k_size - 1 - j) as isize;
                                let val = if src_idx >= 0 {
                                    qkv[(src_idx as usize) * conv_dim + ch]
                                } else {
                                    let h_idx = (hist_len as isize + src_idx) as usize;
                                    conv_hist_ref[h_idx * conv_dim + ch]
                                };
                                acc += val * w;
                            }
                            acc8[lane] = acc;
                        }
                        unsafe {
                            silu_store8_avx2(&acc8, dst_base.add(row_off + c));
                        }
                        c += 8;
                    }
                }
                while c < c_end {
                    let w_base = c * k_size;
                    let mut acc = 0.0f32;
                    for j in 0..k_size {
                        let w = conv_w[w_base + j];
                        let src_idx = t as isize - (k_size - 1 - j) as isize;
                        let val = if src_idx >= 0 {
                            qkv[(src_idx as usize) * conv_dim + c]
                        } else {
                            let h_idx = (hist_len as isize + src_idx) as usize;
                            conv_hist_ref[h_idx * conv_dim + c]
                        };
                        acc += val * w;
                    }
                    unsafe {
                        *dst_base.add(row_off + c) = silu(acc);
                    }
                    c += 1;
                }
            }
        });

        // Update rolling conv history with last `hist_len` raw tokens
        if nt >= hist_len {
            let start = nt - hist_len;
            state
                .conv_hist
                .copy_from_slice(&qkv[start * conv_dim..nt * conv_dim]);
        } else if hist_len > 0 {
            let keep = hist_len - nt;
            state
                .conv_hist
                .copy_within(nt * conv_dim..hist_len * conv_dim, 0);
            state.conv_hist[keep * conv_dim..hist_len * conv_dim].copy_from_slice(qkv);
        }

        // 2. Per-value-head AVX2 delta rule recurrence in FP32 (parallel across n_v heads!)
        let q_off = 0usize;
        let k_off = n_k * dk;
        let v_off = 2 * n_k * dk;
        let head_repeat = (n_v / n_k).max(1);
        let q_scale = 1.0 / (dk as f32).sqrt();

        let s_ptr = state.s_mem.as_mut_ptr() as usize;
        let out_ptr = out.as_mut_ptr() as usize;
        let conv_out_ro: &[f32] = conv_out;

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        let next_hv = AtomicUsize::new(0);

        pool.parallel_for(|_tid, _nthreads| {
            let mut qn_s = [0.0f32; 256];
            let mut kn_s = [0.0f32; 256];
            let mut pred_s = [0.0f32; 256];
            let mut diff_s = [0.0f32; 256];
            let mut y_s = [0.0f32; 256];
            assert!(dk <= 256 && dv <= 256, "GDN head dim > 256 unsupported");

            let qn = &mut qn_s[..dk];
            let kn = &mut kn_s[..dk];
            #[allow(unused_variables)]
            let pred = &mut pred_s[..dv];
            #[allow(unused_variables)]
            let diff = &mut diff_s[..dv];
            let y_vec = &mut y_s[..dv];

            loop {
                let hv = next_hv.fetch_add(1, Ordering::Relaxed);
                if hv >= n_v {
                    break;
                }
                let hk = hv / head_repeat;
                let s_mat = unsafe {
                    std::slice::from_raw_parts_mut(
                        (s_ptr as *mut f32).add(hv * dk * dv),
                        dk * dv,
                    )
                };

                for t in 0..nt {
                    let row = &conv_out_ro[t * conv_dim..(t + 1) * conv_dim];
                    let q_raw = &row[q_off + hk * dk..q_off + (hk + 1) * dk];
                    let k_raw = &row[k_off + hk * dk..k_off + (hk + 1) * dk];
                    let v_raw = &row[v_off + hv * dv..v_off + (hv + 1) * dv];

                    // L2-normalize Q and K
                    #[cfg(target_arch = "x86_64")]
                    let (q2, k2) = if use_avx2 {
                        unsafe {
                            (
                                dot_f32_avx2(q_raw.as_ptr(), q_raw.as_ptr(), dk),
                                dot_f32_avx2(k_raw.as_ptr(), k_raw.as_ptr(), dk),
                            )
                        }
                    } else {
                        let (mut a, mut b) = (0.0f32, 0.0f32);
                        for i in 0..dk {
                            a += q_raw[i] * q_raw[i];
                            b += k_raw[i] * k_raw[i];
                        }
                        (a, b)
                    };
                    #[cfg(target_arch = "aarch64")]
                    let (q2, k2) = unsafe {
                        (
                            dot_f32_neon(q_raw.as_ptr(), q_raw.as_ptr(), dk),
                            dot_f32_neon(k_raw.as_ptr(), k_raw.as_ptr(), dk),
                        )
                    };
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    let (q2, k2) = {
                        let (mut a, mut b) = (0.0f32, 0.0f32);
                        for i in 0..dk {
                            a += q_raw[i] * q_raw[i];
                            b += k_raw[i] * k_raw[i];
                        }
                        (a, b)
                    };

                    let q_inv = q_scale / (q2 + eps).sqrt();
                    let k_inv = 1.0 / (k2 + eps).sqrt();
                    for i in 0..dk {
                        qn[i] = q_raw[i] * q_inv;
                        kn[i] = k_raw[i] * k_inv;
                    }

                    // Decay and write strength
                    let decay_rate =
                        a_log[hv].exp() * softplus(alpha_raw[t * n_v + hv] + dt_bias[hv]);
                    let decay = (-decay_rate).exp();
                    let beta = sigmoid(beta_raw[t * n_v + hv]);

                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe {
                            gdn_fused_step_avx2(
                                s_mat.as_mut_ptr(),
                                kn.as_ptr(),
                                qn.as_ptr(),
                                v_raw.as_ptr(),
                                y_vec.as_mut_ptr(),
                                decay,
                                beta,
                                dk,
                                dv,
                            );
                        }
                    } else {
                        pred.fill(0.0);
                        for i in 0..dk {
                            let ki = kn[i];
                            let s_row = &mut s_mat[i * dv..(i + 1) * dv];
                            for j in 0..dv {
                                let sv = s_row[j] * decay;
                                s_row[j] = sv;
                                pred[j] += sv * ki;
                            }
                        }
                        for j in 0..dv {
                            diff[j] = v_raw[j] - pred[j];
                        }
                        y_vec.fill(0.0);
                        for i in 0..dk {
                            let b_ki = beta * kn[i];
                            let qi = qn[i];
                            let s_row = &mut s_mat[i * dv..(i + 1) * dv];
                            for j in 0..dv {
                                let sv = s_row[j] + b_ki * diff[j];
                                s_row[j] = sv;
                                y_vec[j] += sv * qi;
                            }
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    unsafe {
                        gdn_fused_step_neon(
                            s_mat.as_mut_ptr(),
                            kn.as_ptr(),
                            qn.as_ptr(),
                            v_raw.as_ptr(),
                            y_vec.as_mut_ptr(),
                            decay,
                            beta,
                            dk,
                            dv,
                        );
                    }
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    {
                        pred.fill(0.0);
                        for i in 0..dk {
                            let ki = kn[i];
                            let s_row = &mut s_mat[i * dv..(i + 1) * dv];
                            for j in 0..dv {
                                let sv = s_row[j] * decay;
                                s_row[j] = sv;
                                pred[j] += sv * ki;
                            }
                        }
                        for j in 0..dv {
                            diff[j] = v_raw[j] - pred[j];
                        }
                        y_vec.fill(0.0);
                        for i in 0..dk {
                            let b_ki = beta * kn[i];
                            let qi = qn[i];
                            let s_row = &mut s_mat[i * dv..(i + 1) * dv];
                            for j in 0..dv {
                                let sv = s_row[j] + b_ki * diff[j];
                                s_row[j] = sv;
                                y_vec[j] += sv * qi;
                            }
                        }
                    }

                    // 3) Gated RMSNorm: RMSNorm(y) * silu(z_gate)
                    #[cfg(target_arch = "x86_64")]
                    let sq = if use_avx2 {
                        unsafe { dot_f32_avx2(y_vec.as_ptr(), y_vec.as_ptr(), dv) }
                    } else {
                        y_vec.iter().map(|&v| v * v).sum()
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let sq: f32 = y_vec.iter().map(|&v| v * v).sum();

                    let inv_rms = 1.0 / (sq / (dv as f32) + eps).sqrt();
                    let z_slice =
                        &z_gate[t * n_v * dv + hv * dv..t * n_v * dv + (hv + 1) * dv];
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            (out_ptr as *mut f32).add(t * n_v * dv + hv * dv),
                            dv,
                        )
                    };
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe {
                            let inv_v = _mm256_set1_ps(inv_rms);
                            let mut j = 0usize;
                            while j + 8 <= dv {
                                let yv = _mm256_loadu_ps(y_vec.as_ptr().add(j));
                                let wv = _mm256_loadu_ps(norm_w.as_ptr().add(j));
                                let zv = _mm256_loadu_ps(z_slice.as_ptr().add(j));
                                let res = _mm256_mul_ps(
                                    _mm256_mul_ps(_mm256_mul_ps(yv, inv_v), wv),
                                    silu_ps_avx2(zv),
                                );
                                _mm256_storeu_ps(dst.as_mut_ptr().add(j), res);
                                j += 8;
                            }
                            while j < dv {
                                dst[j] = y_vec[j] * inv_rms * norm_w[j] * silu(z_slice[j]);
                                j += 1;
                            }
                        }
                    } else {
                        for j in 0..dv {
                            dst[j] = y_vec[j] * inv_rms * norm_w[j] * silu(z_slice[j]);
                        }
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    for j in 0..dv {
                        dst[j] = y_vec[j] * inv_rms * norm_w[j] * silu(z_slice[j]);
                    }
                }
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_exp_avx2_matches_std_exp_across_range() {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            let mut vals = [0.0f32; 8];
            let mut out = [0.0f32; 8];
            for base in (-40i32..=40).step_by(8) {
                for j in 0..8 {
                    vals[j] = (base + j as i32) as f32 * 0.5;
                }
                unsafe {
                    let v = _mm256_loadu_ps(vals.as_ptr());
                    _mm256_storeu_ps(out.as_mut_ptr(), exp_ps_avx2(v));
                }
                for j in 0..8 {
                    let exact = vals[j].exp();
                    let rel = (out[j] - exact).abs() / exact.max(1e-30);
                    assert!(
                        rel < 2e-6,
                        "exp_ps_avx2 rel err {rel} at x={} (got {}, exact {})",
                        vals[j],
                        out[j],
                        exact
                    );
                }
            }
        }
    }

    #[test]
    fn adaptive_avg_pool1d_matches_pytorch_indices() {
        let inp = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let out = adaptive_avg_pool1d(&inp, 5, 1, 3);
        assert!((out[0] - 1.5).abs() < 1e-6);
        assert!((out[1] - 3.0).abs() < 1e-6);
        assert!((out[2] - 4.5).abs() < 1e-6);
    }

    #[test]
    fn rope_avx2_matches_scalar_formula() {
        let (nt, nh, hd, rdim) = (5, 4, 64, 64);
        let theta = 1_000_000.0f32;
        let orig: Vec<f32> = (0..nt * nh * hd).map(|i| ((i * 13 % 97) as f32 - 48.0) * 0.05).collect();
        let mut fast = orig.clone();
        rope_inplace(&mut fast, nt, 7, nh, hd, rdim, theta);

        let half = rdim / 2;
        for t in 0..nt {
            let pos = (7 + t) as f32;
            for h in 0..nh {
                let base = (t * nh + h) * hd;
                for i in 0..half {
                    let freq = 1.0 / theta.powf((2 * i) as f32 / (rdim as f32));
                    let (s, c) = (pos * freq).sin_cos();
                    let e0 = orig[base + i] * c - orig[base + half + i] * s;
                    let e1 = orig[base + i] * s + orig[base + half + i] * c;
                    assert!((fast[base + i] - e0).abs() < 1e-5);
                    assert!((fast[base + half + i] - e1).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn gdn_prefix_snapshot_exact_equivalence() {
        let pool = SpinBarrierPool::new_p_cores(Some(2));
        let (n_k, n_v, dk, dv, k_size) = (2, 4, 16, 16, 4);
        let conv_dim = n_k * dk * 2 + n_v * dv;
        let total = 6;
        let qkv: Vec<f32> = (0..total * conv_dim)
            .map(|i| ((i * 19 % 100) as f32 - 50.0) * 0.02)
            .collect();
        let z: Vec<f32> = (0..total * n_v * dv)
            .map(|i| ((i * 7 % 50) as f32 - 25.0) * 0.03)
            .collect();
        let alpha: Vec<f32> = vec![0.1; total * n_v];
        let beta: Vec<f32> = vec![0.2; total * n_v];
        let conv_w: Vec<f32> = vec![0.25; conv_dim * k_size];
        let a_log = vec![-1.0; n_v];
        let dt_bias = vec![0.0; n_v];
        let norm_w = vec![1.0; dv];

        let mut st_full = GdnLayerState::new(n_v, dk, dv, conv_dim, k_size);
        let mut out_full = vec![0.0f32; total * n_v * dv];
        gdn_recurrent_step(
            &qkv, &z, &alpha, &beta, &conv_w, &a_log, &dt_bias, &norm_w, total, n_k, n_v, dk, dv,
            1e-6, &mut st_full, &mut out_full, &pool,
        );

        let mut st_pref = GdnLayerState::new(n_v, dk, dv, conv_dim, k_size);
        let mut out_pref = vec![0.0f32; 4 * n_v * dv];
        gdn_recurrent_step(
            &qkv[..4 * conv_dim],
            &z[..4 * n_v * dv],
            &alpha[..4 * n_v],
            &beta[..4 * n_v],
            &conv_w,
            &a_log,
            &dt_bias,
            &norm_w,
            4,
            n_k,
            n_v,
            dk,
            dv,
            1e-6,
            &mut st_pref,
            &mut out_pref,
            &pool,
        );
        let mut st_snap = st_pref.clone();
        let mut out_suf = vec![0.0f32; 2 * n_v * dv];
        gdn_recurrent_step(
            &qkv[4 * conv_dim..],
            &z[4 * n_v * dv..],
            &alpha[4 * n_v..],
            &beta[4 * n_v..],
            &conv_w,
            &a_log,
            &dt_bias,
            &norm_w,
            2,
            n_k,
            n_v,
            dk,
            dv,
            1e-6,
            &mut st_snap,
            &mut out_suf,
            &pool,
        );

        for i in 0..out_suf.len() {
            assert!(
                (out_suf[i] - out_full[4 * n_v * dv + i]).abs() < 1e-5,
                "snapshot mismatch at {i}: suf={} full={}",
                out_suf[i],
                out_full[4 * n_v * dv + i]
            );
        }
    }
}
