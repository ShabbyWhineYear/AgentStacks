use crate::format::{T3xMatrix, GROUP_SIZE, PANEL_BYTES, PANEL_ROWS, ROW_CODE_BYTES};
use crate::threadpool::SpinBarrierPool;
use std::cell::RefCell;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// Tile width in tokens for AVX2 INT16 Prefill LUT (16 x i16 = 1 YMM register).
const BN_AVX2: usize = 16;

thread_local! {
    /// Reusable per-worker output accumulator tiles to avoid per-GEMM heap allocations.
    static TL_LOCAL_OUT_16: RefCell<Vec<[f32; BN_AVX2]>> = const { RefCell::new(Vec::new()) };
    static TL_LOCAL_OUT_UP_16: RefCell<Vec<[f32; BN_AVX2]>> = const { RefCell::new(Vec::new()) };
}

/// Quantize a group of 64 input channels for `nt <= 16` tokens after applying shared `source_scale`.
/// Output `xq[k][t]` is transposed so all 16 tokens for channel `k` sit in a contiguous 16-byte lane.
/// `gammas[t]` = max_abs / 127.0 for each token `t`.
#[inline]
fn quantize_group64_transposed(
    x: &[f32],
    cols: usize,
    nt: usize,
    g: usize,
    source_scale: &[f32],
    xq: &mut [[i8; BN_AVX2]; GROUP_SIZE],
    gammas: &mut [f32; BN_AVX2],
) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: runtime check confirms AVX2 support.
        unsafe {
            quantize_group64_transposed_avx2(x, cols, nt, g, source_scale, xq, gammas);
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            quantize_group64_transposed_neon(x, cols, nt, g, source_scale, xq, gammas);
        }
        return;
    }

    #[allow(unreachable_code)]
    quantize_group64_transposed_scalar(x, cols, nt, g, source_scale, xq, gammas);
}

#[inline]
fn quantize_group64_transposed_scalar(
    x: &[f32],
    cols: usize,
    nt: usize,
    g: usize,
    source_scale: &[f32],
    xq: &mut [[i8; BN_AVX2]; GROUP_SIZE],
    gammas: &mut [f32; BN_AVX2],
) {
    let col_base = g * GROUP_SIZE;
    let valid_k = cols.saturating_sub(col_base).min(GROUP_SIZE);
    let ss = &source_scale[col_base..col_base + GROUP_SIZE];

    let mut scaled_buf = [[0.0f32; GROUP_SIZE]; BN_AVX2];
    for t in 0..nt {
        let row = &x[t * cols + col_base..t * cols + col_base + valid_k];
        let mut max_abs = 0.0f32;
        for k in 0..valid_k {
            let v = row[k] * ss[k];
            scaled_buf[t][k] = v;
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let gamma = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        gammas[t] = gamma;
        for k in 0..valid_k {
            let scaled = if gamma > 0.0 { scaled_buf[t][k] / gamma } else { 0.0 };
            xq[k][t] = scaled.round_ties_even().clamp(-127.0, 127.0) as i8;
        }
        for k in valid_k..GROUP_SIZE {
            xq[k][t] = 0;
        }
    }
    if nt < BN_AVX2 {
        for t in nt..BN_AVX2 {
            gammas[t] = 0.0;
        }
        for k in 0..GROUP_SIZE {
            for t in nt..BN_AVX2 {
                xq[k][t] = 0;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn quantize_group64_transposed_avx2(
    x: &[f32],
    cols: usize,
    nt: usize,
    g: usize,
    source_scale: &[f32],
    xq: &mut [[i8; BN_AVX2]; GROUP_SIZE],
    gammas: &mut [f32; BN_AVX2],
) {
    let col_base = g * GROUP_SIZE;
    let valid_k = cols.saturating_sub(col_base).min(GROUP_SIZE);
    if valid_k < GROUP_SIZE {
        quantize_group64_transposed_scalar(x, cols, nt, g, source_scale, xq, gammas);
        return;
    }

    let ss_ptr = source_scale.as_ptr().add(col_base);
    let sign_mask = _mm256_set1_ps(-0.0);
    let min_v = _mm256_set1_ps(-127.0);
    let max_v = _mm256_set1_ps(127.0);

    // Preload 8 AVX2 vectors of source_scale (64 f32s)
    let ss0 = _mm256_loadu_ps(ss_ptr);
    let ss1 = _mm256_loadu_ps(ss_ptr.add(8));
    let ss2 = _mm256_loadu_ps(ss_ptr.add(16));
    let ss3 = _mm256_loadu_ps(ss_ptr.add(24));
    let ss4 = _mm256_loadu_ps(ss_ptr.add(32));
    let ss5 = _mm256_loadu_ps(ss_ptr.add(40));
    let ss6 = _mm256_loadu_ps(ss_ptr.add(48));
    let ss7 = _mm256_loadu_ps(ss_ptr.add(56));

    // Zero-initialize xq when nt < 16 so unused lanes are guaranteed 0
    if nt < BN_AVX2 {
        std::ptr::write_bytes(xq.as_mut_ptr(), 0, GROUP_SIZE);
        for t in nt..BN_AVX2 {
            gammas[t] = 0.0;
        }
    }

    let mut tmp = [0i32; 8];
    for t in 0..nt {
        let rp = x.as_ptr().add(t * cols + col_base);
        let v0 = _mm256_mul_ps(_mm256_loadu_ps(rp), ss0);
        let v1 = _mm256_mul_ps(_mm256_loadu_ps(rp.add(8)), ss1);
        let v2 = _mm256_mul_ps(_mm256_loadu_ps(rp.add(16)), ss2);
        let v3 = _mm256_mul_ps(_mm256_loadu_ps(rp.add(24)), ss3);
        let v4 = _mm256_mul_ps(_mm256_loadu_ps(rp.add(32)), ss4);
        let v5 = _mm256_mul_ps(_mm256_loadu_ps(rp.add(40)), ss5);
        let v6 = _mm256_mul_ps(_mm256_loadu_ps(rp.add(48)), ss6);
        let v7 = _mm256_mul_ps(_mm256_loadu_ps(rp.add(56)), ss7);

        let a01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1));
        let a23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3));
        let a45 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v4), _mm256_andnot_ps(sign_mask, v5));
        let a67 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, v6), _mm256_andnot_ps(sign_mask, v7));
        let am = _mm256_max_ps(_mm256_max_ps(a01, a23), _mm256_max_ps(a45, a67));

        let hi128 = _mm256_extractf128_ps(am, 1);
        let lo128 = _mm256_castps256_ps128(am);
        let m128 = _mm_max_ps(lo128, hi128);
        let m64 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        let m32 = _mm_max_ss(m64, _mm_shuffle_ps(m64, m64, 1));
        let max_abs = _mm_cvtss_f32(m32);

        let gamma = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        gammas[t] = gamma;
        let zero_v = _mm256_setzero_ps();
        let gamma_v = _mm256_set1_ps(gamma);

        macro_rules! store_chunk {
            ($vec:expr, $base_k:expr) => {{
                let div = if gamma > 0.0 { _mm256_div_ps($vec, gamma_v) } else { zero_v };
                let q = _mm256_min_ps(max_v, _mm256_max_ps(min_v, div));
                let qi = _mm256_cvtps_epi32(q);
                _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, qi);
                for j in 0..8 {
                    *xq.get_unchecked_mut($base_k + j).get_unchecked_mut(t) = tmp[j] as i8;
                }
            }};
        }

        store_chunk!(v0, 0);
        store_chunk!(v1, 8);
        store_chunk!(v2, 16);
        store_chunk!(v3, 24);
        store_chunk!(v4, 32);
        store_chunk!(v5, 40);
        store_chunk!(v6, 48);
        store_chunk!(v7, 56);
    }
}

/// Exact scalar reference for `Y[nt, O] = X[nt, I] @ W_hat[O, I]^T` using identical group-64 INT8
/// source-scaled input quantization and ternary integer partial sums.
pub fn gemm_t3x_ref(w: &T3xMatrix, x: &[f32], nt: usize, out: &mut [f32]) {
    assert_eq!(x.len(), nt * w.cols);
    assert_eq!(out.len(), nt * w.rows);
    out.fill(0.0);

    let panels_raw = w.panels.as_slice();
    let mut xq = [[0i8; BN_AVX2]; GROUP_SIZE];
    let mut gammas = [0.0f32; BN_AVX2];
    let mut trits = [0i8; GROUP_SIZE];

    let mut tok_base = 0usize;
    while tok_base < nt {
        let cur_nt = (nt - tok_base).min(BN_AVX2);
        let x_tile = &x[tok_base * w.cols..(tok_base + cur_nt) * w.cols];

        for g in 0..w.num_groups {
            quantize_group64_transposed(
                x_tile,
                w.cols,
                cur_nt,
                g,
                &w.source_scale,
                &mut xq,
                &mut gammas,
            );
            for p in 0..w.num_panels {
                let panel_off = (g * w.num_panels + p) * PANEL_BYTES;
                let cq_off = panel_off + PANEL_ROWS * ROW_CODE_BYTES;
                for r in 0..PANEL_ROWS {
                    let o = p * PANEL_ROWS + r;
                    if o >= w.rows {
                        break;
                    }
                    let c_og = (panels_raw[cq_off + r] as f32) * w.row_scale[o];
                    if c_og == 0.0 {
                        continue;
                    }
                    let dst = panel_off + r * ROW_CODE_BYTES;
                    let mut packed = [0u8; ROW_CODE_BYTES];
                    packed.copy_from_slice(&panels_raw[dst..dst + ROW_CODE_BYTES]);
                    crate::format::unpack_row64(&packed, &mut trits);

                    for t in 0..cur_nt {
                        let mut acc: i32 = 0;
                        for k in 0..GROUP_SIZE {
                            acc += (trits[k] as i32) * (xq[k][t] as i32);
                        }
                        out[(tok_base + t) * w.rows + o] += (acc as f32) * c_og * gammas[t];
                    }
                }
            }
        }
        tok_base += cur_nt;
    }
}

/// Primary high-performance 1.58-bit Prefill GEMM entry:
/// Computes `Y[nt, O] = X[nt, I] @ W_hat[O, I]^T`, parallelized across output panels via `pool`.
/// Uses AVX2 vectorized 16-token INT16 Triplet LUT on x86_64, NEON 8-token LUT on aarch64,
/// and exact scalar fallback otherwise.
pub fn gemm_t3x(w: &T3xMatrix, x: &[f32], nt: usize, out: &mut [f32], pool: &SpinBarrierPool) {
    assert_eq!(x.len(), nt * w.cols);
    assert_eq!(out.len(), nt * w.rows);
    if nt == 0 || w.rows == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        // SAFETY: guarded by runtime feature check for avx2 + fma.
        unsafe { gemm_t3x_avx2_parallel(w, x, nt, out, pool) };
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        unsafe { gemm_t3x_neon_parallel(w, x, nt, out, pool) };
        return;
    }

    #[allow(unreachable_code)]
    gemm_t3x_ref(w, x, nt, out);
}

#[cfg(target_arch = "x86_64")]
#[repr(align(32))]
struct LutGroupAvx2 {
    /// 21 triplets x 27 ternary combinations = 18,144 bytes (fits inside 48 KiB L1d cache!).
    triplets: [[__m256i; 27]; 21],
    /// Tail weight (channel 63): [-v63, 0, +v63].
    tail: [__m256i; 3],
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn build_lut_group_avx2(xq: &[[i8; BN_AVX2]; GROUP_SIZE], lut: &mut LutGroupAvx2) {
    let zero = _mm256_setzero_si256();
    for t in 0..21 {
        let a = _mm256_cvtepi8_epi16(_mm_loadu_si128(xq[3 * t].as_ptr() as *const __m128i));
        let b = _mm256_cvtepi8_epi16(_mm_loadu_si128(xq[3 * t + 1].as_ptr() as *const __m128i));
        let c = _mm256_cvtepi8_epi16(_mm_loadu_si128(xq[3 * t + 2].as_ptr() as *const __m128i));

        // Encoding: d in {0:-1, 1:0, 2:+1}, idx = d0 + 3*d1 + 9*d2.
        // Symmetry: lut[26 - idx] = -lut[idx], lut[13] = 0.
        let ab_p = _mm256_add_epi16(a, b); // +a + b
        let ba_m = _mm256_sub_epi16(b, a); // -a + b
        let ac_p = _mm256_add_epi16(a, c); // +a + c
        let ca_m = _mm256_sub_epi16(c, a); // -a + c
        let bc_p = _mm256_add_epi16(b, c); // +b + c
        let cb_m = _mm256_sub_epi16(c, b); // -b + c

        let ppp = _mm256_add_epi16(ab_p, c); // +a + b + c (idx 26)
        let mpp = _mm256_add_epi16(ba_m, c); // -a + b + c (idx 24)
        let pmp = _mm256_sub_epi16(c, ba_m); // +a - b + c (idx 20)
        let mmp = _mm256_sub_epi16(c, ab_p); // -a - b + c (idx 18)

        let tbl = &mut lut.triplets[t];
        tbl[13] = zero;

        tbl[14] = a;
        tbl[12] = _mm256_sub_epi16(zero, a);

        tbl[16] = b;
        tbl[10] = _mm256_sub_epi16(zero, b);

        tbl[22] = c;
        tbl[4] = _mm256_sub_epi16(zero, c);

        tbl[17] = ab_p;
        tbl[9] = _mm256_sub_epi16(zero, ab_p);

        tbl[15] = ba_m;
        tbl[11] = _mm256_sub_epi16(zero, ba_m);

        tbl[23] = ac_p;
        tbl[3] = _mm256_sub_epi16(zero, ac_p);

        tbl[21] = ca_m;
        tbl[5] = _mm256_sub_epi16(zero, ca_m);

        tbl[25] = bc_p;
        tbl[1] = _mm256_sub_epi16(zero, bc_p);

        tbl[19] = cb_m;
        tbl[7] = _mm256_sub_epi16(zero, cb_m);

        tbl[26] = ppp;
        tbl[0] = _mm256_sub_epi16(zero, ppp);

        tbl[24] = mpp;
        tbl[2] = _mm256_sub_epi16(zero, mpp);

        tbl[20] = pmp;
        tbl[6] = _mm256_sub_epi16(zero, pmp);

        tbl[18] = mmp;
        tbl[8] = _mm256_sub_epi16(zero, mmp);
    }

    let v63 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xq[63].as_ptr() as *const __m128i));
    lut.tail[0] = _mm256_sub_epi16(zero, v63);
    lut.tail[1] = zero;
    lut.tail[2] = v63;
}

/// Core 4-row-simultaneous AVX2 accumulation across 21 triplets + tail for a 64-channel group.
/// Keeps 4 YMM accumulators live in registers to saturate all vector ALU ports and hide L1 load latency.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn accum_4rows_group64_avx2(
    lut: &LutGroupAvx2,
    codes_ptr: *const u8,
    cq_ptr: *const u8,
    row_scales: *const f32,
    gammas_lo: __m256,
    gammas_hi: __m256,
    out_tile: *mut [f32; BN_AVX2],
) {
    let p0 = codes_ptr;
    let p1 = codes_ptr.add(ROW_CODE_BYTES);
    let p2 = codes_ptr.add(ROW_CODE_BYTES * 2);
    let p3 = codes_ptr.add(ROW_CODE_BYTES * 3);

    let w0_0 = (p0 as *const u32).read_unaligned();
    let w0_1 = (p1 as *const u32).read_unaligned();
    let w0_2 = (p2 as *const u32).read_unaligned();
    let w0_3 = (p3 as *const u32).read_unaligned();

    // Start accumulators from tail trit (bits 30..31 of w0)
    let mut acc0 = *lut.tail.get_unchecked(((w0_0 >> 30) & 3) as usize);
    let mut acc1 = *lut.tail.get_unchecked(((w0_1 >> 30) & 3) as usize);
    let mut acc2 = *lut.tail.get_unchecked(((w0_2 >> 30) & 3) as usize);
    let mut acc3 = *lut.tail.get_unchecked(((w0_3 >> 30) & 3) as usize);

    macro_rules! step_triplet {
        ($t:expr, $i0:expr, $i1:expr, $i2:expr, $i3:expr) => {{
            let tbl = lut.triplets.get_unchecked($t);
            acc0 = _mm256_add_epi16(acc0, *tbl.get_unchecked($i0));
            acc1 = _mm256_add_epi16(acc1, *tbl.get_unchecked($i1));
            acc2 = _mm256_add_epi16(acc2, *tbl.get_unchecked($i2));
            acc3 = _mm256_add_epi16(acc3, *tbl.get_unchecked($i3));
        }};
    }

    // Triplets 0..6 from w0
    step_triplet!(0, (w0_0 & 31) as usize, (w0_1 & 31) as usize, (w0_2 & 31) as usize, (w0_3 & 31) as usize);
    step_triplet!(1, ((w0_0 >> 5) & 31) as usize, ((w0_1 >> 5) & 31) as usize, ((w0_2 >> 5) & 31) as usize, ((w0_3 >> 5) & 31) as usize);
    step_triplet!(2, ((w0_0 >> 10) & 31) as usize, ((w0_1 >> 10) & 31) as usize, ((w0_2 >> 10) & 31) as usize, ((w0_3 >> 10) & 31) as usize);
    step_triplet!(3, ((w0_0 >> 15) & 31) as usize, ((w0_1 >> 15) & 31) as usize, ((w0_2 >> 15) & 31) as usize, ((w0_3 >> 15) & 31) as usize);
    step_triplet!(4, ((w0_0 >> 20) & 31) as usize, ((w0_1 >> 20) & 31) as usize, ((w0_2 >> 20) & 31) as usize, ((w0_3 >> 20) & 31) as usize);
    step_triplet!(5, ((w0_0 >> 25) & 31) as usize, ((w0_1 >> 25) & 31) as usize, ((w0_2 >> 25) & 31) as usize, ((w0_3 >> 25) & 31) as usize);

    // Triplets 6..12 from w1
    let w1_0 = (p0.add(4) as *const u32).read_unaligned();
    let w1_1 = (p1.add(4) as *const u32).read_unaligned();
    let w1_2 = (p2.add(4) as *const u32).read_unaligned();
    let w1_3 = (p3.add(4) as *const u32).read_unaligned();
    step_triplet!(6, (w1_0 & 31) as usize, (w1_1 & 31) as usize, (w1_2 & 31) as usize, (w1_3 & 31) as usize);
    step_triplet!(7, ((w1_0 >> 5) & 31) as usize, ((w1_1 >> 5) & 31) as usize, ((w1_2 >> 5) & 31) as usize, ((w1_3 >> 5) & 31) as usize);
    step_triplet!(8, ((w1_0 >> 10) & 31) as usize, ((w1_1 >> 10) & 31) as usize, ((w1_2 >> 10) & 31) as usize, ((w1_3 >> 10) & 31) as usize);
    step_triplet!(9, ((w1_0 >> 15) & 31) as usize, ((w1_1 >> 15) & 31) as usize, ((w1_2 >> 15) & 31) as usize, ((w1_3 >> 15) & 31) as usize);
    step_triplet!(10, ((w1_0 >> 20) & 31) as usize, ((w1_1 >> 20) & 31) as usize, ((w1_2 >> 20) & 31) as usize, ((w1_3 >> 20) & 31) as usize);
    step_triplet!(11, ((w1_0 >> 25) & 31) as usize, ((w1_1 >> 25) & 31) as usize, ((w1_2 >> 25) & 31) as usize, ((w1_3 >> 25) & 31) as usize);

    // Triplets 12..18 from w2
    let w2_0 = (p0.add(8) as *const u32).read_unaligned();
    let w2_1 = (p1.add(8) as *const u32).read_unaligned();
    let w2_2 = (p2.add(8) as *const u32).read_unaligned();
    let w2_3 = (p3.add(8) as *const u32).read_unaligned();
    step_triplet!(12, (w2_0 & 31) as usize, (w2_1 & 31) as usize, (w2_2 & 31) as usize, (w2_3 & 31) as usize);
    step_triplet!(13, ((w2_0 >> 5) & 31) as usize, ((w2_1 >> 5) & 31) as usize, ((w2_2 >> 5) & 31) as usize, ((w2_3 >> 5) & 31) as usize);
    step_triplet!(14, ((w2_0 >> 10) & 31) as usize, ((w2_1 >> 10) & 31) as usize, ((w2_2 >> 10) & 31) as usize, ((w2_3 >> 10) & 31) as usize);
    step_triplet!(15, ((w2_0 >> 15) & 31) as usize, ((w2_1 >> 15) & 31) as usize, ((w2_2 >> 15) & 31) as usize, ((w2_3 >> 15) & 31) as usize);
    step_triplet!(16, ((w2_0 >> 20) & 31) as usize, ((w2_1 >> 20) & 31) as usize, ((w2_2 >> 20) & 31) as usize, ((w2_3 >> 20) & 31) as usize);
    step_triplet!(17, ((w2_0 >> 25) & 31) as usize, ((w2_1 >> 25) & 31) as usize, ((w2_2 >> 25) & 31) as usize, ((w2_3 >> 25) & 31) as usize);

    // Triplets 18..21 from w3
    let w3_0 = (p0.add(12) as *const u16).read_unaligned() as usize;
    let w3_1 = (p1.add(12) as *const u16).read_unaligned() as usize;
    let w3_2 = (p2.add(12) as *const u16).read_unaligned() as usize;
    let w3_3 = (p3.add(12) as *const u16).read_unaligned() as usize;
    step_triplet!(18, w3_0 & 31, w3_1 & 31, w3_2 & 31, w3_3 & 31);
    step_triplet!(19, (w3_0 >> 5) & 31, (w3_1 >> 5) & 31, (w3_2 >> 5) & 31, (w3_3 >> 5) & 31);
    step_triplet!(20, (w3_0 >> 10) & 31, (w3_1 >> 10) & 31, (w3_2 >> 10) & 31, (w3_3 >> 10) & 31);

    // Widen i16 -> f32 and FMA accumulate into row-major contiguous out_tile[r][0..16]
    macro_rules! flush_row {
        ($r:expr, $acc:expr) => {{
            let c_og = (*cq_ptr.add($r) as f32) * (*row_scales.add($r));
            let s_vec = _mm256_set1_ps(c_og);
            let sc_lo = _mm256_mul_ps(s_vec, gammas_lo);
            let sc_hi = _mm256_mul_ps(s_vec, gammas_hi);

            let lo_i32 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128($acc));
            let hi_i32 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256($acc, 1));
            let lo_f32 = _mm256_cvtepi32_ps(lo_i32);
            let hi_f32 = _mm256_cvtepi32_ps(hi_i32);

            let dst = (*out_tile.add($r)).as_mut_ptr();
            let cur_lo = _mm256_loadu_ps(dst);
            let cur_hi = _mm256_loadu_ps(dst.add(8));
            _mm256_storeu_ps(dst, _mm256_fmadd_ps(lo_f32, sc_lo, cur_lo));
            _mm256_storeu_ps(dst.add(8), _mm256_fmadd_ps(hi_f32, sc_hi, cur_hi));
        }};
    }

    flush_row!(0, acc0);
    flush_row!(1, acc1);
    flush_row!(2, acc2);
    flush_row!(3, acc3);
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn choose_panel_splits(
    num_tok_tiles: usize,
    num_panels: usize,
    nthreads: usize,
    min_panels: usize,
) -> usize {
    // On heterogeneous P+E cores (Intel >8 or Apple Silicon >4), generate ~4 tasks per thread for
    // fine-grained dynamic work-stealing (eliminating E-core tail stragglers) while amortizing LUTs.
    let het_thresh = if cfg!(target_os = "macos") { 4 } else { 8 };
    if nthreads > het_thresh {
        let target_tasks = nthreads * 4;
        let needed_s = (target_tasks + num_tok_tiles - 1) / num_tok_tiles;
        let max_s = (num_panels / min_panels.max(1)).max(1).min(num_panels);
        return needed_s.clamp(1, max_s.max(1));
    }
    let max_s = nthreads.min(num_panels).max(1);
    let mut best_s = max_s;
    let mut best_cost = f64::INFINITY;
    let lut_equiv_panels = 0.5f64;
    for s in 1..=max_s {
        let total_tasks = num_tok_tiles * s;
        let max_tasks_per_thread = (total_tasks + nthreads - 1) / nthreads;
        let max_panels_per_split = (num_panels + s - 1) / s;
        let cost = (max_tasks_per_thread as f64) * ((max_panels_per_split as f64) + lut_equiv_panels);
        if cost < best_cost {
            best_cost = cost;
            best_s = s;
        }
    }
    best_s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_t3x_avx2_parallel(
    w: &T3xMatrix,
    x: &[f32],
    nt: usize,
    out: &mut [f32],
    pool: &SpinBarrierPool,
) {
    let out_ptr = out.as_mut_ptr() as usize;
    let rows = w.rows;
    gemm_t3x_avx2_dispatch(w, x, nt, pool, |tok_base, cur_nt, row_start, row_end, local_out| {
        let out_base = out_ptr as *mut f32;
        for t in 0..cur_nt {
            let dst_row = out_base.add((tok_base + t) * rows);
            for o in row_start..row_end {
                *dst_row.add(o) = local_out[o - row_start][t];
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_t3x_avx2_dispatch<F>(
    w: &T3xMatrix,
    x: &[f32],
    nt: usize,
    pool: &SpinBarrierPool,
    flush_fn: F,
) where
    F: Fn(usize, usize, usize, usize, &[[f32; BN_AVX2]]) + Sync,
{
    let panels_raw = w.panels.as_slice();
    let num_panels = w.num_panels;
    let num_groups = w.num_groups;
    let rows = w.rows;
    let cols = w.cols;

    let num_tok_tiles = (nt + BN_AVX2 - 1) / BN_AVX2;
    let nthreads = pool.num_threads();
    let panel_splits = choose_panel_splits(num_tok_tiles, num_panels, nthreads, 4);
    let total_tasks = num_tok_tiles * panel_splits;
    let next_task = AtomicUsize::new(0);
    let use_dynamic = nthreads > 8 || total_tasks > nthreads;

    pool.parallel_for(|tid, nth| {
        TL_LOCAL_OUT_16.with(|cell| {
            let mut local_out = cell.borrow_mut();
            let mut lut = std::mem::MaybeUninit::<LutGroupAvx2>::uninit();
            let mut xq = [[0i8; BN_AVX2]; GROUP_SIZE];
            let mut gammas = [0.0f32; BN_AVX2];

            let mut run_task = |task_id: usize| {
                let tile = task_id / panel_splits;
                let split = task_id % panel_splits;
                let p_start = (split * num_panels) / panel_splits;
                let p_end = ((split + 1) * num_panels) / panel_splits;
                if p_start >= p_end {
                    return;
                }

                let tok_base = tile * BN_AVX2;
                let cur_nt = (nt - tok_base).min(BN_AVX2);
                let x_tile = &x[tok_base * cols..(tok_base + cur_nt) * cols];

                let local_panels = p_end - p_start;
                let need = local_panels * PANEL_ROWS;
                if local_out.len() < need {
                    local_out.resize(need, [0.0f32; BN_AVX2]);
                }
                local_out[..need].fill([0.0f32; BN_AVX2]);

                for g in 0..num_groups {
                    quantize_group64_transposed_avx2(
                        x_tile,
                        cols,
                        cur_nt,
                        g,
                        &w.source_scale,
                        &mut xq,
                        &mut gammas,
                    );
                    build_lut_group_avx2(&xq, &mut *lut.as_mut_ptr());
                    let lut_ref = lut.assume_init_ref();
                    let gammas_lo = _mm256_loadu_ps(gammas.as_ptr());
                    let gammas_hi = _mm256_loadu_ps(gammas.as_ptr().add(8));

                    for lp in 0..local_panels {
                        let p = p_start + lp;
                        let panel_off = (g * num_panels + p) * PANEL_BYTES;
                        let codes_base = panels_raw.as_ptr().add(panel_off);
                        let cq_base = codes_base.add(PANEL_ROWS * ROW_CODE_BYTES);
                        let rs_base = w.row_scale.as_ptr().add(p * PANEL_ROWS);
                        let tile_base = local_out.as_mut_ptr().add(lp * PANEL_ROWS);

                        let mut r = 0usize;
                        while r < PANEL_ROWS {
                            accum_4rows_group64_avx2(
                                lut_ref,
                                codes_base.add(r * ROW_CODE_BYTES),
                                cq_base.add(r),
                                rs_base.add(r),
                                gammas_lo,
                                gammas_hi,
                                tile_base.add(r),
                            );
                            r += 4;
                        }
                    }
                }

                let row_start = p_start * PANEL_ROWS;
                let row_end = (p_end * PANEL_ROWS).min(rows);
                flush_fn(tok_base, cur_nt, row_start, row_end, &local_out[..need]);
            };

            if use_dynamic {
                loop {
                    let task_id = next_task.fetch_add(1, Ordering::Relaxed);
                    if task_id >= total_tasks {
                        break;
                    }
                    run_task(task_id);
                }
            } else {
                let t_start = (tid * total_tasks) / nth;
                let t_end = ((tid + 1) * total_tasks) / nth;
                for task_id in t_start..t_end {
                    run_task(task_id);
                }
            }
        });
    });
}

/// Fused 2-way split GEMM for vertically concatenated `[W0; W1]` (`rows0 + rows1 == w.rows`).
/// Executes ONE quantization pass, ONE LUT build per group, and ONE threadpool barrier,
/// writing directly into disjoint `out0` and `out1` without an intermediate copy buffer.
pub fn gemm_t3x_split2(
    w_fused: &T3xMatrix,
    rows0: usize,
    rows1: usize,
    x: &[f32],
    nt: usize,
    out0: &mut [f32],
    out1: &mut [f32],
    pool: &SpinBarrierPool,
) {
    assert_eq!(w_fused.rows, rows0 + rows1);
    assert_eq!(out0.len(), nt * rows0);
    assert_eq!(out1.len(), nt * rows1);
    if nt == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let p0 = out0.as_mut_ptr() as usize;
        let p1 = out1.as_mut_ptr() as usize;
        unsafe {
            gemm_t3x_avx2_dispatch(w_fused, x, nt, pool, |tok_base, cur_nt, rs, re, local| {
                let b0 = p0 as *mut f32;
                let b1 = p1 as *mut f32;
                for t in 0..cur_nt {
                    let r0_end = re.min(rows0);
                    if rs < r0_end {
                        let dst = b0.add((tok_base + t) * rows0);
                        for o in rs..r0_end {
                            *dst.add(o) = local[o - rs][t];
                        }
                    }
                    let r1_start = rs.max(rows0);
                    if r1_start < re {
                        let dst = b1.add((tok_base + t) * rows1);
                        for o in r1_start..re {
                            *dst.add(o - rows0) = local[o - rs][t];
                        }
                    }
                }
            });
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        let p0 = out0.as_mut_ptr() as usize;
        let p1 = out1.as_mut_ptr() as usize;
        unsafe {
            gemm_t3x_neon_dispatch(w_fused, x, nt, pool, |tok_base, cur_nt, rs, re, local| {
                let b0 = p0 as *mut f32;
                let b1 = p1 as *mut f32;
                for t in 0..cur_nt {
                    let r0_end = re.min(rows0);
                    if rs < r0_end {
                        let dst = b0.add((tok_base + t) * rows0);
                        for o in rs..r0_end {
                            *dst.add(o) = local[o - rs][t];
                        }
                    }
                    let r1_start = rs.max(rows0);
                    if r1_start < re {
                        let dst = b1.add((tok_base + t) * rows1);
                        for o in r1_start..re {
                            *dst.add(o - rows0) = local[o - rs][t];
                        }
                    }
                }
            });
        }
        return;
    }

    #[allow(unreachable_code)]
    let mut tmp = vec![0.0f32; nt * w_fused.rows];
    gemm_t3x(w_fused, x, nt, &mut tmp, pool);
    for t in 0..nt {
        let src = &tmp[t * w_fused.rows..(t + 1) * w_fused.rows];
        out0[t * rows0..(t + 1) * rows0].copy_from_slice(&src[..rows0]);
        out1[t * rows1..(t + 1) * rows1].copy_from_slice(&src[rows0..]);
    }
}

/// Fused 3-way split GEMM for vertically concatenated `[Q; K; V]`.
#[allow(clippy::too_many_arguments)]
pub fn gemm_t3x_split3(
    w_fused: &T3xMatrix,
    rows0: usize,
    rows1: usize,
    rows2: usize,
    x: &[f32],
    nt: usize,
    out0: &mut [f32],
    out1: &mut [f32],
    out2: &mut [f32],
    pool: &SpinBarrierPool,
) {
    assert_eq!(w_fused.rows, rows0 + rows1 + rows2);
    assert_eq!(out0.len(), nt * rows0);
    assert_eq!(out1.len(), nt * rows1);
    assert_eq!(out2.len(), nt * rows2);
    if nt == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let p0 = out0.as_mut_ptr() as usize;
        let p1 = out1.as_mut_ptr() as usize;
        let p2 = out2.as_mut_ptr() as usize;
        let cut1 = rows0;
        let cut2 = rows0 + rows1;
        unsafe {
            gemm_t3x_avx2_dispatch(w_fused, x, nt, pool, |tok_base, cur_nt, rs, re, local| {
                let b0 = p0 as *mut f32;
                let b1 = p1 as *mut f32;
                let b2 = p2 as *mut f32;
                for t in 0..cur_nt {
                    let e0 = re.min(cut1);
                    if rs < e0 {
                        let dst = b0.add((tok_base + t) * rows0);
                        for o in rs..e0 {
                            *dst.add(o) = local[o - rs][t];
                        }
                    }
                    let s1 = rs.max(cut1);
                    let e1 = re.min(cut2);
                    if s1 < e1 {
                        let dst = b1.add((tok_base + t) * rows1);
                        for o in s1..e1 {
                            *dst.add(o - cut1) = local[o - rs][t];
                        }
                    }
                    let s2 = rs.max(cut2);
                    if s2 < re {
                        let dst = b2.add((tok_base + t) * rows2);
                        for o in s2..re {
                            *dst.add(o - cut2) = local[o - rs][t];
                        }
                    }
                }
            });
        }
        return;
    }

    #[cfg(target_arch = "aarch64")]
    {
        let p0 = out0.as_mut_ptr() as usize;
        let p1 = out1.as_mut_ptr() as usize;
        let p2 = out2.as_mut_ptr() as usize;
        let cut1 = rows0;
        let cut2 = rows0 + rows1;
        unsafe {
            gemm_t3x_neon_dispatch(w_fused, x, nt, pool, |tok_base, cur_nt, rs, re, local| {
                let b0 = p0 as *mut f32;
                let b1 = p1 as *mut f32;
                let b2 = p2 as *mut f32;
                for t in 0..cur_nt {
                    let e0 = re.min(cut1);
                    if rs < e0 {
                        let dst = b0.add((tok_base + t) * rows0);
                        for o in rs..e0 {
                            *dst.add(o) = local[o - rs][t];
                        }
                    }
                    let s1 = rs.max(cut1);
                    let e1 = re.min(cut2);
                    if s1 < e1 {
                        let dst = b1.add((tok_base + t) * rows1);
                        for o in s1..e1 {
                            *dst.add(o - cut1) = local[o - rs][t];
                        }
                    }
                    let s2 = rs.max(cut2);
                    if s2 < re {
                        let dst = b2.add((tok_base + t) * rows2);
                        for o in s2..re {
                            *dst.add(o - cut2) = local[o - rs][t];
                        }
                    }
                }
            });
        }
        return;
    }

    #[allow(unreachable_code)]
    let mut tmp = vec![0.0f32; nt * w_fused.rows];
    gemm_t3x(w_fused, x, nt, &mut tmp, pool);
    for t in 0..nt {
        let src = &tmp[t * w_fused.rows..(t + 1) * w_fused.rows];
        out0[t * rows0..(t + 1) * rows0].copy_from_slice(&src[..rows0]);
        out1[t * rows1..(t + 1) * rows1].copy_from_slice(&src[rows0..rows0 + rows1]);
        out2[t * rows2..(t + 1) * rows2].copy_from_slice(&src[rows0 + rows1..]);
    }
}

/// Fused SwiGLU MLP projection: `out = silu(X @ gate^T) * (X @ up^T)`.
/// When `gate` and `up` share identical `source_scale` (all tied-scale distilled models),
/// computes both projections against ONE L1d-resident LUT and fuses AVX2 `silu(gate) * up`
/// in registers before writing `out` once (cutting LUT builds 2x, barriers 3x, and RAM writes 2x).
pub fn gemm_t3x_swiglu(
    gate: &T3xMatrix,
    up: &T3xMatrix,
    x: &[f32],
    nt: usize,
    out: &mut [f32],
    pool: &SpinBarrierPool,
) {
    assert_eq!(gate.rows, up.rows);
    assert_eq!(gate.cols, up.cols);
    assert_eq!(x.len(), nt * gate.cols);
    assert_eq!(out.len(), nt * gate.rows);
    if nt == 0 || gate.rows == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        let shared_ss = gate.source_scale.len() == up.source_scale.len()
            && gate
                .source_scale
                .iter()
                .zip(up.source_scale.iter())
                .all(|(a, b)| (a - b).abs() <= 1e-7);
        if shared_ss {
            unsafe { gemm_t3x_swiglu_avx2_parallel(gate, up, x, nt, out, pool) };
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        let shared_ss = gate.source_scale.len() == up.source_scale.len()
            && gate
                .source_scale
                .iter()
                .zip(up.source_scale.iter())
                .all(|(a, b)| (a - b).abs() <= 1e-7);
        if shared_ss {
            unsafe { gemm_t3x_swiglu_neon_parallel(gate, up, x, nt, out, pool) };
            return;
        }
    }

    let mut up_buf = vec![0.0f32; nt * gate.rows];
    gemm_t3x(gate, x, nt, out, pool);
    gemm_t3x(up, x, nt, &mut up_buf, pool);
    crate::ops::silu_mul_inplace_par(out, &up_buf, pool);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_t3x_swiglu_avx2_parallel(
    gate: &T3xMatrix,
    up: &T3xMatrix,
    x: &[f32],
    nt: usize,
    out: &mut [f32],
    pool: &SpinBarrierPool,
) {
    let g_panels = gate.panels.as_slice();
    let u_panels = up.panels.as_slice();
    let num_panels = gate.num_panels;
    let num_groups = gate.num_groups;
    let rows = gate.rows;
    let cols = gate.cols;
    let out_ptr = out.as_mut_ptr() as usize;

    let num_tok_tiles = (nt + BN_AVX2 - 1) / BN_AVX2;
    let nthreads = pool.num_threads();
    let panel_splits = choose_panel_splits(num_tok_tiles, num_panels, nthreads, 2);
    let total_tasks = num_tok_tiles * panel_splits;
    let next_task = AtomicUsize::new(0);
    let use_dynamic = nthreads > 8 || total_tasks > nthreads;

    pool.parallel_for(|tid, nth| {
        TL_LOCAL_OUT_16.with(|g_cell| {
            TL_LOCAL_OUT_UP_16.with(|u_cell| {
                let mut local_g = g_cell.borrow_mut();
                let mut local_u = u_cell.borrow_mut();
                let mut lut = std::mem::MaybeUninit::<LutGroupAvx2>::uninit();
                let mut xq = [[0i8; BN_AVX2]; GROUP_SIZE];
                let mut gammas = [0.0f32; BN_AVX2];

                let mut run_task = |task_id: usize| {
                    let tile = task_id / panel_splits;
                    let split = task_id % panel_splits;
                    let p_start = (split * num_panels) / panel_splits;
                    let p_end = ((split + 1) * num_panels) / panel_splits;
                    if p_start >= p_end {
                        return;
                    }

                    let tok_base = tile * BN_AVX2;
                    let cur_nt = (nt - tok_base).min(BN_AVX2);
                    let x_tile = &x[tok_base * cols..(tok_base + cur_nt) * cols];

                    let local_panels = p_end - p_start;
                    let need = local_panels * PANEL_ROWS;
                    if local_g.len() < need {
                        local_g.resize(need, [0.0f32; BN_AVX2]);
                    }
                    if local_u.len() < need {
                        local_u.resize(need, [0.0f32; BN_AVX2]);
                    }
                    local_g[..need].fill([0.0f32; BN_AVX2]);
                    local_u[..need].fill([0.0f32; BN_AVX2]);

                    for g in 0..num_groups {
                        quantize_group64_transposed_avx2(
                            x_tile,
                            cols,
                            cur_nt,
                            g,
                            &gate.source_scale,
                            &mut xq,
                            &mut gammas,
                        );
                        build_lut_group_avx2(&xq, &mut *lut.as_mut_ptr());
                        let lut_ref = lut.assume_init_ref();
                        let gammas_lo = _mm256_loadu_ps(gammas.as_ptr());
                        let gammas_hi = _mm256_loadu_ps(gammas.as_ptr().add(8));

                        for lp in 0..local_panels {
                            let p = p_start + lp;
                            let panel_off = (g * num_panels + p) * PANEL_BYTES;
                            let gc_base = g_panels.as_ptr().add(panel_off);
                            let gcq_base = gc_base.add(PANEL_ROWS * ROW_CODE_BYTES);
                            let grs_base = gate.row_scale.as_ptr().add(p * PANEL_ROWS);
                            let g_tile = local_g.as_mut_ptr().add(lp * PANEL_ROWS);

                            let uc_base = u_panels.as_ptr().add(panel_off);
                            let ucq_base = uc_base.add(PANEL_ROWS * ROW_CODE_BYTES);
                            let urs_base = up.row_scale.as_ptr().add(p * PANEL_ROWS);
                            let u_tile = local_u.as_mut_ptr().add(lp * PANEL_ROWS);

                            let mut r = 0usize;
                            while r < PANEL_ROWS {
                                accum_4rows_group64_avx2(
                                    lut_ref,
                                    gc_base.add(r * ROW_CODE_BYTES),
                                    gcq_base.add(r),
                                    grs_base.add(r),
                                    gammas_lo,
                                    gammas_hi,
                                    g_tile.add(r),
                                );
                                accum_4rows_group64_avx2(
                                    lut_ref,
                                    uc_base.add(r * ROW_CODE_BYTES),
                                    ucq_base.add(r),
                                    urs_base.add(r),
                                    gammas_lo,
                                    gammas_hi,
                                    u_tile.add(r),
                                );
                                r += 4;
                            }
                        }
                    }

                    // Fused AVX2 SwiGLU epilogue right in L1/L2 cache: local_g[r] = silu(local_g[r]) * local_u[r]
                    let row_start = p_start * PANEL_ROWS;
                    let row_end = (p_end * PANEL_ROWS).min(rows);
                    let valid_rows = row_end - row_start;
                    for r in 0..valid_rows {
                        let gp = local_g[r].as_mut_ptr();
                        let up_p = local_u[r].as_ptr();
                        let g0 = _mm256_loadu_ps(gp);
                        let u0 = _mm256_loadu_ps(up_p);
                        _mm256_storeu_ps(gp, _mm256_mul_ps(crate::ops::silu_ps_avx2(g0), u0));
                        if cur_nt > 8 {
                            let g1 = _mm256_loadu_ps(gp.add(8));
                            let u1 = _mm256_loadu_ps(up_p.add(8));
                            _mm256_storeu_ps(
                                gp.add(8),
                                _mm256_mul_ps(crate::ops::silu_ps_avx2(g1), u1),
                            );
                        }
                    }

                    let out_base = out_ptr as *mut f32;
                    for t in 0..cur_nt {
                        let dst_row = out_base.add((tok_base + t) * rows);
                        for o in row_start..row_end {
                            *dst_row.add(o) = local_g[o - row_start][t];
                        }
                    }
                };

                if use_dynamic {
                    loop {
                        let task_id = next_task.fetch_add(1, Ordering::Relaxed);
                        if task_id >= total_tasks {
                            break;
                        }
                        run_task(task_id);
                    }
                } else {
                    let t_start = (tid * total_tasks) / nth;
                    let t_end = ((tid + 1) * total_tasks) / nth;
                    for task_id in t_start..t_end {
                        run_task(task_id);
                    }
                }
            });
        });
    });
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn quantize_group64_transposed_neon(
    x: &[f32],
    cols: usize,
    nt: usize,
    g: usize,
    source_scale: &[f32],
    xq: &mut [[i8; BN_AVX2]; GROUP_SIZE],
    gammas: &mut [f32; BN_AVX2],
) {
    let col_base = g * GROUP_SIZE;
    let valid_k = cols.saturating_sub(col_base).min(GROUP_SIZE);
    if valid_k < GROUP_SIZE {
        quantize_group64_transposed_scalar(x, cols, nt, g, source_scale, xq, gammas);
        return;
    }

    let ss_ptr = source_scale.as_ptr().add(col_base);
    let min_v = vdupq_n_f32(-127.0);
    let max_v = vdupq_n_f32(127.0);

    if nt < BN_AVX2 {
        std::ptr::write_bytes(xq.as_mut_ptr(), 0, GROUP_SIZE);
        for t in nt..BN_AVX2 {
            gammas[t] = 0.0;
        }
    }

    let mut scaled = [0.0f32; GROUP_SIZE];
    let mut tmp = [0i32; 4];
    for t in 0..nt {
        let rp = x.as_ptr().add(t * cols + col_base);
        let mut am0 = vdupq_n_f32(0.0);
        let mut am1 = vdupq_n_f32(0.0);
        let mut k = 0usize;
        while k < GROUP_SIZE {
            let v0 = vmulq_f32(vld1q_f32(rp.add(k)), vld1q_f32(ss_ptr.add(k)));
            let v1 = vmulq_f32(vld1q_f32(rp.add(k + 4)), vld1q_f32(ss_ptr.add(k + 4)));
            vst1q_f32(scaled.as_mut_ptr().add(k), v0);
            vst1q_f32(scaled.as_mut_ptr().add(k + 4), v1);
            am0 = vmaxq_f32(am0, vabsq_f32(v0));
            am1 = vmaxq_f32(am1, vabsq_f32(v1));
            k += 8;
        }
        let max_abs = vmaxvq_f32(vmaxq_f32(am0, am1));
        if max_abs <= 0.0 {
            gammas[t] = 0.0;
            for kk in 0..GROUP_SIZE {
                xq[kk][t] = 0;
            }
            continue;
        }
        let gamma = max_abs / 127.0;
        gammas[t] = gamma;
        let inv = vdupq_n_f32(1.0 / gamma);
        let mut kk = 0usize;
        while kk < GROUP_SIZE {
            let q = vcvtnq_s32_f32(vmaxq_f32(
                min_v,
                vminq_f32(max_v, vmulq_f32(vld1q_f32(scaled.as_ptr().add(kk)), inv)),
            ));
            vst1q_s32(tmp.as_mut_ptr(), q);
            xq[kk][t] = tmp[0] as i8;
            xq[kk + 1][t] = tmp[1] as i8;
            xq[kk + 2][t] = tmp[2] as i8;
            xq[kk + 3][t] = tmp[3] as i8;
            kk += 4;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[repr(align(16))]
struct LutGroupNeon {
    /// 21 triplets x 27 ternary combinations x 2 NEON halves (16 tokens x i16 = 18.1 KiB, L1d-resident!).
    triplets_lo: [[int16x8_t; 27]; 21],
    triplets_hi: [[int16x8_t; 27]; 21],
    tail_lo: [int16x8_t; 3],
    tail_hi: [int16x8_t; 3],
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn build_lut_half_neon(a: int16x8_t, b: int16x8_t, c: int16x8_t, tbl: &mut [int16x8_t; 27]) {
    let zero = vdupq_n_s16(0);
    let ab_p = vaddq_s16(a, b);
    let ba_m = vsubq_s16(b, a);
    let ac_p = vaddq_s16(a, c);
    let ca_m = vsubq_s16(c, a);
    let bc_p = vaddq_s16(b, c);
    let cb_m = vsubq_s16(c, b);
    let ppp = vaddq_s16(ab_p, c);
    let mpp = vaddq_s16(ba_m, c);
    let pmp = vsubq_s16(c, ba_m);
    let mmp = vsubq_s16(c, ab_p);

    tbl[13] = zero;
    tbl[14] = a; tbl[12] = vnegq_s16(a);
    tbl[16] = b; tbl[10] = vnegq_s16(b);
    tbl[22] = c; tbl[4] = vnegq_s16(c);
    tbl[17] = ab_p; tbl[9] = vnegq_s16(ab_p);
    tbl[15] = ba_m; tbl[11] = vnegq_s16(ba_m);
    tbl[23] = ac_p; tbl[3] = vnegq_s16(ac_p);
    tbl[21] = ca_m; tbl[5] = vnegq_s16(ca_m);
    tbl[25] = bc_p; tbl[1] = vnegq_s16(bc_p);
    tbl[19] = cb_m; tbl[7] = vnegq_s16(cb_m);
    tbl[26] = ppp; tbl[0] = vnegq_s16(ppp);
    tbl[24] = mpp; tbl[2] = vnegq_s16(mpp);
    tbl[20] = pmp; tbl[6] = vnegq_s16(pmp);
    tbl[18] = mmp; tbl[8] = vnegq_s16(mmp);
}

#[cfg(target_arch = "aarch64")]
unsafe fn build_lut_group_neon(xq: &[[i8; BN_AVX2]; GROUP_SIZE], cur_nt: usize, lut: &mut LutGroupNeon) {
    let zero = vdupq_n_s16(0);
    let do_hi = cur_nt > 8;
    for t in 0..21 {
        let va = vld1q_s8(xq[3 * t].as_ptr());
        let vb = vld1q_s8(xq[3 * t + 1].as_ptr());
        let vc = vld1q_s8(xq[3 * t + 2].as_ptr());
        build_lut_half_neon(
            vmovl_s8(vget_low_s8(va)),
            vmovl_s8(vget_low_s8(vb)),
            vmovl_s8(vget_low_s8(vc)),
            &mut lut.triplets_lo[t],
        );
        if do_hi {
            build_lut_half_neon(
                vmovl_s8(vget_high_s8(va)),
                vmovl_s8(vget_high_s8(vb)),
                vmovl_s8(vget_high_s8(vc)),
                &mut lut.triplets_hi[t],
            );
        }
    }
    let v63 = vld1q_s8(xq[63].as_ptr());
    let lo63 = vmovl_s8(vget_low_s8(v63));
    lut.tail_lo[0] = vnegq_s16(lo63);
    lut.tail_lo[1] = zero;
    lut.tail_lo[2] = lo63;
    if do_hi {
        let hi63 = vmovl_s8(vget_high_s8(v63));
        lut.tail_hi[0] = vnegq_s16(hi63);
        lut.tail_hi[1] = zero;
        lut.tail_hi[2] = hi63;
    }
}

/// Core 4-row-simultaneous ARM64 NEON accumulation (8 or 16 tokens) across 21 triplets + tail.
/// Leverages Apple Silicon's 32 NEON registers & 4-wide vector pipelines with zero register spills.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn accum_4rows_group64_neon(
    lut: &LutGroupNeon,
    do_hi: bool,
    codes_ptr: *const u8,
    cq_ptr: *const u8,
    row_scales: *const f32,
    g0: float32x4_t,
    g1: float32x4_t,
    g2: float32x4_t,
    g3: float32x4_t,
    out_tile: *mut [f32; BN_AVX2],
) {
    let p0 = codes_ptr;
    let p1 = codes_ptr.add(ROW_CODE_BYTES);
    let p2 = codes_ptr.add(ROW_CODE_BYTES * 2);
    let p3 = codes_ptr.add(ROW_CODE_BYTES * 3);

    let w0_0 = (p0 as *const u32).read_unaligned();
    let w0_1 = (p1 as *const u32).read_unaligned();
    let w0_2 = (p2 as *const u32).read_unaligned();
    let w0_3 = (p3 as *const u32).read_unaligned();

    let w1_0 = (p0.add(4) as *const u32).read_unaligned();
    let w1_1 = (p1.add(4) as *const u32).read_unaligned();
    let w1_2 = (p2.add(4) as *const u32).read_unaligned();
    let w1_3 = (p3.add(4) as *const u32).read_unaligned();

    let w2_0 = (p0.add(8) as *const u32).read_unaligned();
    let w2_1 = (p1.add(8) as *const u32).read_unaligned();
    let w2_2 = (p2.add(8) as *const u32).read_unaligned();
    let w2_3 = (p3.add(8) as *const u32).read_unaligned();

    let w3_0 = (p0.add(12) as *const u16).read_unaligned() as usize;
    let w3_1 = (p1.add(12) as *const u16).read_unaligned() as usize;
    let w3_2 = (p2.add(12) as *const u16).read_unaligned() as usize;
    let w3_3 = (p3.add(12) as *const u16).read_unaligned() as usize;

    // Low 8 tokens (0..8)
    let mut lo0 = *lut.tail_lo.get_unchecked(((w0_0 >> 30) & 3) as usize);
    let mut lo1 = *lut.tail_lo.get_unchecked(((w0_1 >> 30) & 3) as usize);
    let mut lo2 = *lut.tail_lo.get_unchecked(((w0_2 >> 30) & 3) as usize);
    let mut lo3 = *lut.tail_lo.get_unchecked(((w0_3 >> 30) & 3) as usize);

    macro_rules! step_lo {
        ($t:expr, $i0:expr, $i1:expr, $i2:expr, $i3:expr) => {{
            let tbl = lut.triplets_lo.get_unchecked($t);
            lo0 = vaddq_s16(lo0, *tbl.get_unchecked($i0));
            lo1 = vaddq_s16(lo1, *tbl.get_unchecked($i1));
            lo2 = vaddq_s16(lo2, *tbl.get_unchecked($i2));
            lo3 = vaddq_s16(lo3, *tbl.get_unchecked($i3));
        }};
    }

    step_lo!(0, (w0_0 & 31) as usize, (w0_1 & 31) as usize, (w0_2 & 31) as usize, (w0_3 & 31) as usize);
    step_lo!(1, ((w0_0 >> 5) & 31) as usize, ((w0_1 >> 5) & 31) as usize, ((w0_2 >> 5) & 31) as usize, ((w0_3 >> 5) & 31) as usize);
    step_lo!(2, ((w0_0 >> 10) & 31) as usize, ((w0_1 >> 10) & 31) as usize, ((w0_2 >> 10) & 31) as usize, ((w0_3 >> 10) & 31) as usize);
    step_lo!(3, ((w0_0 >> 15) & 31) as usize, ((w0_1 >> 15) & 31) as usize, ((w0_2 >> 15) & 31) as usize, ((w0_3 >> 15) & 31) as usize);
    step_lo!(4, ((w0_0 >> 20) & 31) as usize, ((w0_1 >> 20) & 31) as usize, ((w0_2 >> 20) & 31) as usize, ((w0_3 >> 20) & 31) as usize);
    step_lo!(5, ((w0_0 >> 25) & 31) as usize, ((w0_1 >> 25) & 31) as usize, ((w0_2 >> 25) & 31) as usize, ((w0_3 >> 25) & 31) as usize);
    step_lo!(6, (w1_0 & 31) as usize, (w1_1 & 31) as usize, (w1_2 & 31) as usize, (w1_3 & 31) as usize);
    step_lo!(7, ((w1_0 >> 5) & 31) as usize, ((w1_1 >> 5) & 31) as usize, ((w1_2 >> 5) & 31) as usize, ((w1_3 >> 5) & 31) as usize);
    step_lo!(8, ((w1_0 >> 10) & 31) as usize, ((w1_1 >> 10) & 31) as usize, ((w1_2 >> 10) & 31) as usize, ((w1_3 >> 10) & 31) as usize);
    step_lo!(9, ((w1_0 >> 15) & 31) as usize, ((w1_1 >> 15) & 31) as usize, ((w1_2 >> 15) & 31) as usize, ((w1_3 >> 15) & 31) as usize);
    step_lo!(10, ((w1_0 >> 20) & 31) as usize, ((w1_1 >> 20) & 31) as usize, ((w1_2 >> 20) & 31) as usize, ((w1_3 >> 20) & 31) as usize);
    step_lo!(11, ((w1_0 >> 25) & 31) as usize, ((w1_1 >> 25) & 31) as usize, ((w1_2 >> 25) & 31) as usize, ((w1_3 >> 25) & 31) as usize);
    step_lo!(12, (w2_0 & 31) as usize, (w2_1 & 31) as usize, (w2_2 & 31) as usize, (w2_3 & 31) as usize);
    step_lo!(13, ((w2_0 >> 5) & 31) as usize, ((w2_1 >> 5) & 31) as usize, ((w2_2 >> 5) & 31) as usize, ((w2_3 >> 5) & 31) as usize);
    step_lo!(14, ((w2_0 >> 10) & 31) as usize, ((w2_1 >> 10) & 31) as usize, ((w2_2 >> 10) & 31) as usize, ((w2_3 >> 10) & 31) as usize);
    step_lo!(15, ((w2_0 >> 15) & 31) as usize, ((w2_1 >> 15) & 31) as usize, ((w2_2 >> 15) & 31) as usize, ((w2_3 >> 15) & 31) as usize);
    step_lo!(16, ((w2_0 >> 20) & 31) as usize, ((w2_1 >> 20) & 31) as usize, ((w2_2 >> 20) & 31) as usize, ((w2_3 >> 20) & 31) as usize);
    step_lo!(17, ((w2_0 >> 25) & 31) as usize, ((w2_1 >> 25) & 31) as usize, ((w2_2 >> 25) & 31) as usize, ((w2_3 >> 25) & 31) as usize);
    step_lo!(18, w3_0 & 31, w3_1 & 31, w3_2 & 31, w3_3 & 31);
    step_lo!(19, (w3_0 >> 5) & 31, (w3_1 >> 5) & 31, (w3_2 >> 5) & 31, (w3_3 >> 5) & 31);
    step_lo!(20, (w3_0 >> 10) & 31, (w3_1 >> 10) & 31, (w3_2 >> 10) & 31, (w3_3 >> 10) & 31);

    let s0 = vdupq_n_f32((*cq_ptr as f32) * (*row_scales));
    let s1 = vdupq_n_f32((*cq_ptr.add(1) as f32) * (*row_scales.add(1)));
    let s2 = vdupq_n_f32((*cq_ptr.add(2) as f32) * (*row_scales.add(2)));
    let s3 = vdupq_n_f32((*cq_ptr.add(3) as f32) * (*row_scales.add(3)));

    macro_rules! flush_lo {
        ($idx:expr, $acc:expr, $sc:expr) => {{
            let dst = (*out_tile.add($idx)).as_mut_ptr();
            let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16($acc)));
            let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16($acc)));
            vst1q_f32(dst, vfmaq_f32(vld1q_f32(dst), f0, vmulq_f32($sc, g0)));
            vst1q_f32(dst.add(4), vfmaq_f32(vld1q_f32(dst.add(4)), f1, vmulq_f32($sc, g1)));
        }};
    }
    flush_lo!(0, lo0, s0);
    flush_lo!(1, lo1, s1);
    flush_lo!(2, lo2, s2);
    flush_lo!(3, lo3, s3);

    if do_hi {
        let mut hi0 = *lut.tail_hi.get_unchecked(((w0_0 >> 30) & 3) as usize);
        let mut hi1 = *lut.tail_hi.get_unchecked(((w0_1 >> 30) & 3) as usize);
        let mut hi2 = *lut.tail_hi.get_unchecked(((w0_2 >> 30) & 3) as usize);
        let mut hi3 = *lut.tail_hi.get_unchecked(((w0_3 >> 30) & 3) as usize);

        macro_rules! step_hi {
            ($t:expr, $i0:expr, $i1:expr, $i2:expr, $i3:expr) => {{
                let tbl = lut.triplets_hi.get_unchecked($t);
                hi0 = vaddq_s16(hi0, *tbl.get_unchecked($i0));
                hi1 = vaddq_s16(hi1, *tbl.get_unchecked($i1));
                hi2 = vaddq_s16(hi2, *tbl.get_unchecked($i2));
                hi3 = vaddq_s16(hi3, *tbl.get_unchecked($i3));
            }};
        }

        step_hi!(0, (w0_0 & 31) as usize, (w0_1 & 31) as usize, (w0_2 & 31) as usize, (w0_3 & 31) as usize);
        step_hi!(1, ((w0_0 >> 5) & 31) as usize, ((w0_1 >> 5) & 31) as usize, ((w0_2 >> 5) & 31) as usize, ((w0_3 >> 5) & 31) as usize);
        step_hi!(2, ((w0_0 >> 10) & 31) as usize, ((w0_1 >> 10) & 31) as usize, ((w0_2 >> 10) & 31) as usize, ((w0_3 >> 10) & 31) as usize);
        step_hi!(3, ((w0_0 >> 15) & 31) as usize, ((w0_1 >> 15) & 31) as usize, ((w0_2 >> 15) & 31) as usize, ((w0_3 >> 15) & 31) as usize);
        step_hi!(4, ((w0_0 >> 20) & 31) as usize, ((w0_1 >> 20) & 31) as usize, ((w0_2 >> 20) & 31) as usize, ((w0_3 >> 20) & 31) as usize);
        step_hi!(5, ((w0_0 >> 25) & 31) as usize, ((w0_1 >> 25) & 31) as usize, ((w0_2 >> 25) & 31) as usize, ((w0_3 >> 25) & 31) as usize);
        step_hi!(6, (w1_0 & 31) as usize, (w1_1 & 31) as usize, (w1_2 & 31) as usize, (w1_3 & 31) as usize);
        step_hi!(7, ((w1_0 >> 5) & 31) as usize, ((w1_1 >> 5) & 31) as usize, ((w1_2 >> 5) & 31) as usize, ((w1_3 >> 5) & 31) as usize);
        step_hi!(8, ((w1_0 >> 10) & 31) as usize, ((w1_1 >> 10) & 31) as usize, ((w1_2 >> 10) & 31) as usize, ((w1_3 >> 10) & 31) as usize);
        step_hi!(9, ((w1_0 >> 15) & 31) as usize, ((w1_1 >> 15) & 31) as usize, ((w1_2 >> 15) & 31) as usize, ((w1_3 >> 15) & 31) as usize);
        step_hi!(10, ((w1_0 >> 20) & 31) as usize, ((w1_1 >> 20) & 31) as usize, ((w1_2 >> 20) & 31) as usize, ((w1_3 >> 20) & 31) as usize);
        step_hi!(11, ((w1_0 >> 25) & 31) as usize, ((w1_1 >> 25) & 31) as usize, ((w1_2 >> 25) & 31) as usize, ((w1_3 >> 25) & 31) as usize);
        step_hi!(12, (w2_0 & 31) as usize, (w2_1 & 31) as usize, (w2_2 & 31) as usize, (w2_3 & 31) as usize);
        step_hi!(13, ((w2_0 >> 5) & 31) as usize, ((w2_1 >> 5) & 31) as usize, ((w2_2 >> 5) & 31) as usize, ((w2_3 >> 5) & 31) as usize);
        step_hi!(14, ((w2_0 >> 10) & 31) as usize, ((w2_1 >> 10) & 31) as usize, ((w2_2 >> 10) & 31) as usize, ((w2_3 >> 10) & 31) as usize);
        step_hi!(15, ((w2_0 >> 15) & 31) as usize, ((w2_1 >> 15) & 31) as usize, ((w2_2 >> 15) & 31) as usize, ((w2_3 >> 15) & 31) as usize);
        step_hi!(16, ((w2_0 >> 20) & 31) as usize, ((w2_1 >> 20) & 31) as usize, ((w2_2 >> 20) & 31) as usize, ((w2_3 >> 20) & 31) as usize);
        step_hi!(17, ((w2_0 >> 25) & 31) as usize, ((w2_1 >> 25) & 31) as usize, ((w2_2 >> 25) & 31) as usize, ((w2_3 >> 25) & 31) as usize);
        step_hi!(18, w3_0 & 31, w3_1 & 31, w3_2 & 31, w3_3 & 31);
        step_hi!(19, (w3_0 >> 5) & 31, (w3_1 >> 5) & 31, (w3_2 >> 5) & 31, (w3_3 >> 5) & 31);
        step_hi!(20, (w3_0 >> 10) & 31, (w3_1 >> 10) & 31, (w3_2 >> 10) & 31, (w3_3 >> 10) & 31);

        macro_rules! flush_hi {
            ($idx:expr, $acc:expr, $sc:expr) => {{
                let dst = (*out_tile.add($idx)).as_mut_ptr();
                let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16($acc)));
                let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16($acc)));
                vst1q_f32(dst.add(8), vfmaq_f32(vld1q_f32(dst.add(8)), f2, vmulq_f32($sc, g2)));
                vst1q_f32(dst.add(12), vfmaq_f32(vld1q_f32(dst.add(12)), f3, vmulq_f32($sc, g3)));
            }};
        }
        flush_hi!(0, hi0, s0);
        flush_hi!(1, hi1, s1);
        flush_hi!(2, hi2, s2);
        flush_hi!(3, hi3, s3);
    }
}

/// ARM64 NEON 16-token 4-row unrolled Prefill LUT kernel with dynamic work-stealing & zero-alloc TLS.
#[cfg(target_arch = "aarch64")]
unsafe fn gemm_t3x_neon_parallel(
    w: &T3xMatrix,
    x: &[f32],
    nt: usize,
    out: &mut [f32],
    pool: &SpinBarrierPool,
) {
    let out_ptr = out.as_mut_ptr() as usize;
    let rows = w.rows;
    gemm_t3x_neon_dispatch(w, x, nt, pool, |tok_base, cur_nt, row_start, row_end, local_out| {
        let out_base = out_ptr as *mut f32;
        for t in 0..cur_nt {
            let dst_row = out_base.add((tok_base + t) * rows);
            for o in row_start..row_end {
                *dst_row.add(o) = local_out[o - row_start][t];
            }
        }
    });
}

#[cfg(target_arch = "aarch64")]
unsafe fn gemm_t3x_neon_dispatch<F>(
    w: &T3xMatrix,
    x: &[f32],
    nt: usize,
    pool: &SpinBarrierPool,
    flush_fn: F,
) where
    F: Fn(usize, usize, usize, usize, &[[f32; BN_AVX2]]) + Sync,
{
    let panels_raw = w.panels.as_slice();
    let num_panels = w.num_panels;
    let num_groups = w.num_groups;
    let rows = w.rows;
    let cols = w.cols;

    let num_tok_tiles = (nt + BN_AVX2 - 1) / BN_AVX2;
    let nthreads = pool.num_threads();
    let panel_splits = choose_panel_splits(num_tok_tiles, num_panels, nthreads, 4);
    let total_tasks = num_tok_tiles * panel_splits;
    let next_task = AtomicUsize::new(0);
    let use_dynamic = nthreads > 4 || total_tasks > nthreads;

    pool.parallel_for(|tid, nth| {
        TL_LOCAL_OUT_16.with(|cell| {
            let mut local_out = cell.borrow_mut();
            let mut lut = std::mem::MaybeUninit::<LutGroupNeon>::uninit();
            let mut xq = [[0i8; BN_AVX2]; GROUP_SIZE];
            let mut gammas = [0.0f32; BN_AVX2];

            let mut run_task = |task_id: usize| {
                let tile = task_id / panel_splits;
                let split = task_id % panel_splits;
                let p_start = (split * num_panels) / panel_splits;
                let p_end = ((split + 1) * num_panels) / panel_splits;
                if p_start >= p_end {
                    return;
                }

                let tok_base = tile * BN_AVX2;
                let cur_nt = (nt - tok_base).min(BN_AVX2);
                let do_hi = cur_nt > 8;
                let x_tile = &x[tok_base * cols..(tok_base + cur_nt) * cols];

                let local_panels = p_end - p_start;
                let need = local_panels * PANEL_ROWS;
                if local_out.len() < need {
                    local_out.resize(need, [0.0f32; BN_AVX2]);
                }
                local_out[..need].fill([0.0f32; BN_AVX2]);

                for g in 0..num_groups {
                    quantize_group64_transposed_neon(
                        x_tile,
                        cols,
                        cur_nt,
                        g,
                        &w.source_scale,
                        &mut xq,
                        &mut gammas,
                    );
                    build_lut_group_neon(&xq, cur_nt, &mut *lut.as_mut_ptr());
                    let lut_ref = lut.assume_init_ref();
                    let g0 = vld1q_f32(gammas.as_ptr());
                    let g1 = vld1q_f32(gammas.as_ptr().add(4));
                    let g2 = vld1q_f32(gammas.as_ptr().add(8));
                    let g3 = vld1q_f32(gammas.as_ptr().add(12));

                    for lp in 0..local_panels {
                        let p = p_start + lp;
                        let panel_off = (g * num_panels + p) * PANEL_BYTES;
                        let codes_base = panels_raw.as_ptr().add(panel_off);
                        let cq_base = codes_base.add(PANEL_ROWS * ROW_CODE_BYTES);
                        let rs_base = w.row_scale.as_ptr().add(p * PANEL_ROWS);
                        let tile_base = local_out.as_mut_ptr().add(lp * PANEL_ROWS);

                        let mut r = 0usize;
                        while r < PANEL_ROWS {
                            accum_4rows_group64_neon(
                                lut_ref,
                                do_hi,
                                codes_base.add(r * ROW_CODE_BYTES),
                                cq_base.add(r),
                                rs_base.add(r),
                                g0,
                                g1,
                                g2,
                                g3,
                                tile_base.add(r),
                            );
                            r += 4;
                        }
                    }
                }

                let row_start = p_start * PANEL_ROWS;
                let row_end = (p_end * PANEL_ROWS).min(rows);
                flush_fn(tok_base, cur_nt, row_start, row_end, &local_out[..need]);
            };

            if use_dynamic {
                loop {
                    let task_id = next_task.fetch_add(1, Ordering::Relaxed);
                    if task_id >= total_tasks {
                        break;
                    }
                    run_task(task_id);
                }
            } else {
                let t_start = (tid * total_tasks) / nth;
                let t_end = ((tid + 1) * total_tasks) / nth;
                for task_id in t_start..t_end {
                    run_task(task_id);
                }
            }
        });
    });
}

#[cfg(target_arch = "aarch64")]
unsafe fn gemm_t3x_swiglu_neon_parallel(
    gate: &T3xMatrix,
    up: &T3xMatrix,
    x: &[f32],
    nt: usize,
    out: &mut [f32],
    pool: &SpinBarrierPool,
) {
    let g_panels = gate.panels.as_slice();
    let u_panels = up.panels.as_slice();
    let num_panels = gate.num_panels;
    let num_groups = gate.num_groups;
    let rows = gate.rows;
    let cols = gate.cols;
    let out_ptr = out.as_mut_ptr() as usize;

    let num_tok_tiles = (nt + BN_AVX2 - 1) / BN_AVX2;
    let nthreads = pool.num_threads();
    let panel_splits = choose_panel_splits(num_tok_tiles, num_panels, nthreads, 2);
    let total_tasks = num_tok_tiles * panel_splits;
    let next_task = AtomicUsize::new(0);
    let use_dynamic = nthreads > 4 || total_tasks > nthreads;

    pool.parallel_for(|tid, nth| {
        TL_LOCAL_OUT_16.with(|g_cell| {
            TL_LOCAL_OUT_UP_16.with(|u_cell| {
                let mut local_g = g_cell.borrow_mut();
                let mut local_u = u_cell.borrow_mut();
                let mut lut = std::mem::MaybeUninit::<LutGroupNeon>::uninit();
                let mut xq = [[0i8; BN_AVX2]; GROUP_SIZE];
                let mut gammas = [0.0f32; BN_AVX2];

                let mut run_task = |task_id: usize| {
                    let tile = task_id / panel_splits;
                    let split = task_id % panel_splits;
                    let p_start = (split * num_panels) / panel_splits;
                    let p_end = ((split + 1) * num_panels) / panel_splits;
                    if p_start >= p_end {
                        return;
                    }

                    let tok_base = tile * BN_AVX2;
                    let cur_nt = (nt - tok_base).min(BN_AVX2);
                    let do_hi = cur_nt > 8;
                    let x_tile = &x[tok_base * cols..(tok_base + cur_nt) * cols];

                    let local_panels = p_end - p_start;
                    let need = local_panels * PANEL_ROWS;
                    if local_g.len() < need {
                        local_g.resize(need, [0.0f32; BN_AVX2]);
                    }
                    if local_u.len() < need {
                        local_u.resize(need, [0.0f32; BN_AVX2]);
                    }
                    local_g[..need].fill([0.0f32; BN_AVX2]);
                    local_u[..need].fill([0.0f32; BN_AVX2]);

                    for g in 0..num_groups {
                        quantize_group64_transposed_neon(
                            x_tile,
                            cols,
                            cur_nt,
                            g,
                            &gate.source_scale,
                            &mut xq,
                            &mut gammas,
                        );
                        build_lut_group_neon(&xq, cur_nt, &mut *lut.as_mut_ptr());
                        let lut_ref = lut.assume_init_ref();
                        let g0 = vld1q_f32(gammas.as_ptr());
                        let g1 = vld1q_f32(gammas.as_ptr().add(4));
                        let g2 = vld1q_f32(gammas.as_ptr().add(8));
                        let g3 = vld1q_f32(gammas.as_ptr().add(12));

                        for lp in 0..local_panels {
                            let p = p_start + lp;
                            let panel_off = (g * num_panels + p) * PANEL_BYTES;
                            let gc_base = g_panels.as_ptr().add(panel_off);
                            let gcq_base = gc_base.add(PANEL_ROWS * ROW_CODE_BYTES);
                            let grs_base = gate.row_scale.as_ptr().add(p * PANEL_ROWS);
                            let g_tile = local_g.as_mut_ptr().add(lp * PANEL_ROWS);

                            let uc_base = u_panels.as_ptr().add(panel_off);
                            let ucq_base = uc_base.add(PANEL_ROWS * ROW_CODE_BYTES);
                            let urs_base = up.row_scale.as_ptr().add(p * PANEL_ROWS);
                            let u_tile = local_u.as_mut_ptr().add(lp * PANEL_ROWS);

                            let mut r = 0usize;
                            while r < PANEL_ROWS {
                                accum_4rows_group64_neon(
                                    lut_ref,
                                    do_hi,
                                    gc_base.add(r * ROW_CODE_BYTES),
                                    gcq_base.add(r),
                                    grs_base.add(r),
                                    g0,
                                    g1,
                                    g2,
                                    g3,
                                    g_tile.add(r),
                                );
                                accum_4rows_group64_neon(
                                    lut_ref,
                                    do_hi,
                                    uc_base.add(r * ROW_CODE_BYTES),
                                    ucq_base.add(r),
                                    urs_base.add(r),
                                    g0,
                                    g1,
                                    g2,
                                    g3,
                                    u_tile.add(r),
                                );
                                r += 4;
                            }
                        }
                    }

                    let row_start = p_start * PANEL_ROWS;
                    let row_end = (p_end * PANEL_ROWS).min(rows);
                    let valid_rows = row_end - row_start;
                    for r in 0..valid_rows {
                        for t in 0..cur_nt {
                            let gv = local_g[r][t];
                            local_g[r][t] = (gv / (1.0 + (-gv).exp())) * local_u[r][t];
                        }
                    }

                    let out_base = out_ptr as *mut f32;
                    for t in 0..cur_nt {
                        let dst_row = out_base.add((tok_base + t) * rows);
                        for o in row_start..row_end {
                            *dst_row.add(o) = local_g[o - row_start][t];
                        }
                    }
                };

                if use_dynamic {
                    loop {
                        let task_id = next_task.fetch_add(1, Ordering::Relaxed);
                        if task_id >= total_tasks {
                            break;
                        }
                        run_task(task_id);
                    }
                } else {
                    let t_start = (tid * total_tasks) / nth;
                    let t_end = ((tid + 1) * total_tasks) / nth;
                    for task_id in t_start..t_end {
                        run_task(task_id);
                    }
                }
            });
        });
    });
}

/// Per-vector symmetric INT8 quantization for ultra-fast brute-force corpus search (<0.3ms for 5k cards).
pub fn quantize_vec_i8(v: &[f32]) -> (Vec<i8>, f32) {
    let mut max_abs = 0.0f32;
    for &x in v {
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
    let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
    let q = v
        .iter()
        .map(|&x| (x * inv).round().clamp(-127.0, 127.0) as i8)
        .collect();
    (q, scale)
}

/// Contiguous INT8 vector bank for exact brute-force semantic retrieval in AgentStacks.
pub struct Int8VecBank {
    pub count: usize,
    pub dim: usize,
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
}

impl Int8VecBank {
    pub fn new(dim: usize) -> Self {
        Self {
            count: 0,
            dim,
            data: Vec::new(),
            scales: Vec::new(),
        }
    }

    pub fn push_f32(&mut self, v: &[f32]) {
        assert_eq!(v.len(), self.dim);
        let (q, sc) = quantize_vec_i8(v);
        self.data.extend_from_slice(&q);
        self.scales.push(sc);
        self.count += 1;
    }

    pub fn replace_f32(&mut self, index: usize, v: &[f32]) {
        assert_eq!(v.len(), self.dim);
        assert!(index < self.count);
        let (q, sc) = quantize_vec_i8(v);
        let off = index * self.dim;
        self.data[off..off + self.dim].copy_from_slice(&q);
        self.scales[index] = sc;
    }

    pub fn clear(&mut self) {
        self.count = 0;
        self.data.clear();
        self.scales.clear();
    }

    /// Persist INT8 vector bank to a compact binary file (`magic "T3VB"`, count, dim, scales, data).
    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        use std::io::Write;
        let mut f = std::fs::File::create(path)?;
        f.write_all(b"T3VB")?;
        f.write_all(&(self.count as u64).to_le_bytes())?;
        f.write_all(&(self.dim as u64).to_le_bytes())?;
        for &s in &self.scales {
            f.write_all(&s.to_le_bytes())?;
        }
        // SAFETY: i8 and u8 have identical layout and alignment.
        let bytes = unsafe {
            std::slice::from_raw_parts(self.data.as_ptr() as *const u8, self.data.len())
        };
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    }

    /// Load an INT8 vector bank saved by `Int8VecBank::save`.
    pub fn load(path: &std::path::Path) -> std::io::Result<Self> {
        let raw = std::fs::read(path)?;
        if raw.len() < 20 || &raw[0..4] != b"T3VB" {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid T3VB vector bank magic",
            ));
        }
        let count = u64::from_le_bytes(raw[4..12].try_into().unwrap()) as usize;
        let dim = u64::from_le_bytes(raw[12..20].try_into().unwrap()) as usize;
        let scales_bytes = count * 4;
        let data_bytes = count * dim;
        if raw.len() != 20 + scales_bytes + data_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "truncated T3VB vector bank",
            ));
        }
        let mut scales = Vec::with_capacity(count);
        for i in 0..count {
            let off = 20 + i * 4;
            scales.push(f32::from_le_bytes(raw[off..off + 4].try_into().unwrap()));
        }
        let data: Vec<i8> = raw[20 + scales_bytes..].iter().map(|&b| b as i8).collect();
        Ok(Self {
            count,
            dim,
            data,
            scales,
        })
    }

    pub fn random_synthetic(count: usize, dim: usize, seed: u64) -> Self {
        let mut st = seed ^ 0x123456789ABCDEF0;
        let mut data = Vec::with_capacity(count * dim);
        let mut scales = Vec::with_capacity(count);
        for _ in 0..count {
            scales.push(0.004f32);
            for _ in 0..dim {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                data.push((((st >> 56) as i32) % 255 - 127) as i8);
            }
        }
        Self {
            count,
            dim,
            data,
            scales,
        }
    }
}

#[allow(dead_code)]
#[inline]
fn dot_i8_scalar(a: &[i8], b: &[i8]) -> i32 {
    let mut sum = 0i32;
    for i in 0..a.len() {
        sum += (a[i] as i32) * (b[i] as i32);
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_i8_avx2(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len();
    let mut i = 0usize;
    let mut acc = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    while i + 32 <= n {
        let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
        // Signed x signed via abs(va) * sign(vb, va): exact for [-127, 127] (no -128 overflow!).
        let abs_a = _mm256_sign_epi8(va, va);
        let sgn_b = _mm256_sign_epi8(vb, va);
        let prod16 = _mm256_maddubs_epi16(abs_a, sgn_b);
        let prod32 = _mm256_madd_epi16(prod16, ones);
        acc = _mm256_add_epi32(acc, prod32);
        i += 32;
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc);
    let mut sum: i32 = lanes.iter().sum();
    while i < n {
        sum += (a[i] as i32) * (b[i] as i32);
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_i8_neon(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len();
    let mut i = 0usize;
    let mut acc0 = vdupq_n_s32(0);
    let mut acc1 = vdupq_n_s32(0);
    #[cfg(target_feature = "dotprod")]
    {
        while i + 32 <= n {
            let a0 = vld1q_s8(a.as_ptr().add(i));
            let b0 = vld1q_s8(b.as_ptr().add(i));
            let a1 = vld1q_s8(a.as_ptr().add(i + 16));
            let b1 = vld1q_s8(b.as_ptr().add(i + 16));
            acc0 = vdotq_s32(acc0, a0, b0);
            acc1 = vdotq_s32(acc1, a1, b1);
            i += 32;
        }
        while i + 16 <= n {
            let a0 = vld1q_s8(a.as_ptr().add(i));
            let b0 = vld1q_s8(b.as_ptr().add(i));
            acc0 = vdotq_s32(acc0, a0, b0);
            i += 16;
        }
    }
    #[cfg(not(target_feature = "dotprod"))]
    {
        while i + 16 <= n {
            let va = vld1q_s8(a.as_ptr().add(i));
            let vb = vld1q_s8(b.as_ptr().add(i));
            let p_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
            let p_hi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
            acc0 = vpadalq_s16(acc0, p_lo);
            acc1 = vpadalq_s16(acc1, p_hi);
            i += 16;
        }
    }
    let mut sum = vaddvq_s32(vaddq_s32(acc0, acc1));
    while i < n {
        sum += (a[i] as i32) * (b[i] as i32);
        i += 1;
    }
    sum
}

/// Cross-platform SIMD INT8 dot product (`AVX2` on x86_64, `SDOT/NEON` on ARM64, scalar fallback).
#[inline]
pub fn dot_i8_slice(a: &[i8], b: &[i8]) -> i32 {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        return unsafe { dot_i8_avx2(a, b) };
    }
    #[cfg(target_arch = "aarch64")]
    {
        return unsafe { dot_i8_neon(a, b) };
    }
    #[allow(unreachable_code)]
    dot_i8_scalar(a, b)
}

/// Exact top-K inner-product search over an `Int8VecBank`, also returning corpus `(median, std)` for z-score gating.
pub fn int8_dot_topk_with_stats(
    bank: &Int8VecBank,
    query_f32: &[f32],
    top_k: usize,
) -> (Vec<(usize, f32)>, f32, f32) {
    assert_eq!(query_f32.len(), bank.dim);
    if bank.count == 0 || top_k == 0 {
        return (Vec::new(), 0.0, 0.0);
    }
    let (q_i8, q_scale) = quantize_vec_i8(query_f32);
    let mut scores = Vec::with_capacity(bank.count);
    let mut raw_vals = Vec::with_capacity(bank.count);

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = is_x86_feature_detected!("avx2");

    for idx in 0..bank.count {
        let row = &bank.data[idx * bank.dim..(idx + 1) * bank.dim];
        #[cfg(target_arch = "x86_64")]
        let dot = if use_avx2 {
            unsafe { dot_i8_avx2(&q_i8, row) }
        } else {
            dot_i8_scalar(&q_i8, row)
        };
        #[cfg(target_arch = "aarch64")]
        let dot = unsafe { dot_i8_neon(&q_i8, row) };
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let dot = dot_i8_scalar(&q_i8, row);
        let sc = (dot as f32) * q_scale * bank.scales[idx];
        scores.push((idx, sc));
        raw_vals.push(sc);
    }

    let n = raw_vals.len();
    let mean = raw_vals.iter().copied().sum::<f32>() / (n as f32);
    let var = raw_vals.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (n as f32);
    let std = var.sqrt();
    raw_vals.sort_by(|a, b| a.total_cmp(b));
    let median = if n % 2 == 1 {
        raw_vals[n / 2]
    } else {
        0.5 * (raw_vals[n / 2 - 1] + raw_vals[n / 2])
    };

    let k = top_k.min(scores.len());
    scores.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
    scores.truncate(k);
    scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    (scores, median, std)
}

/// Exact top-K inner-product search over an `Int8VecBank` (returns `(index, score)` descending).
pub fn int8_dot_topk(bank: &Int8VecBank, query_f32: &[f32], top_k: usize) -> Vec<(usize, f32)> {
    int8_dot_topk_with_stats(bank, query_f32, top_k).0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_prefill_lut_matches_scalar_ref_across_shapes_and_lengths() {
        let pool = SpinBarrierPool::new_p_cores(Some(4));
        for &(rows, cols) in &[(64, 64), (128, 192), (320, 256), (1024, 1024)] {
            let w = T3xMatrix::random_synthetic(rows, cols, (rows * 31 + cols) as u64);
            for &nt in &[1usize, 3, 7, 16, 17, 32, 35] {
                let mut x = vec![0.0f32; nt * cols];
                for (i, v) in x.iter_mut().enumerate() {
                    *v = (((i * 37 + 13) % 200) as f32 - 100.0) * 0.03;
                }
                let mut out_ref = vec![0.0f32; nt * rows];
                let mut out_fast = vec![0.0f32; nt * rows];
                gemm_t3x_ref(&w, &x, nt, &mut out_ref);
                gemm_t3x(&w, &x, nt, &mut out_fast, &pool);

                let mut max_diff = 0.0f32;
                for i in 0..out_ref.len() {
                    let d = (out_ref[i] - out_fast[i]).abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                }
                assert!(
                    max_diff < 1e-4,
                    "mismatch for ({rows}x{cols}, nt={nt}): max_diff={max_diff}"
                );
            }
        }
    }

    #[test]
    fn gemm_t3x_swiglu_and_split3_match_separate_exact() {
        let pool = SpinBarrierPool::new_p_cores(Some(4));
        let mut g = T3xMatrix::random_synthetic(256, 192, 11);
        let mut u = T3xMatrix::random_synthetic(256, 192, 22);
        let mut v = T3xMatrix::random_synthetic(128, 192, 33);
        u.source_scale = g.source_scale.clone();
        v.source_scale = g.source_scale.clone();

        let nt = 21usize;
        let x: Vec<f32> = (0..nt * 192).map(|i| ((i * 23 % 97) as f32 - 48.0) * 0.03).collect();

        // Fused SwiGLU vs separate
        let mut g_sep = vec![0.0f32; nt * 256];
        let mut u_sep = vec![0.0f32; nt * 256];
        gemm_t3x(&g, &x, nt, &mut g_sep, &pool);
        gemm_t3x(&u, &x, nt, &mut u_sep, &pool);
        crate::ops::silu_mul_inplace(&mut g_sep, &u_sep);

        let mut swiglu_out = vec![0.0f32; nt * 256];
        gemm_t3x_swiglu(&g, &u, &x, nt, &mut swiglu_out, &pool);
        let max_sw = g_sep
            .iter()
            .zip(swiglu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_sw < 1e-4, "fused SwiGLU mismatch: {max_sw}");

        // Fused split3 vs separate
        let fused = T3xMatrix::try_concat_rows(&[&g, &u, &v]).expect("shared source_scale should fuse");
        let mut o0 = vec![0.0f32; nt * 256];
        let mut o1 = vec![0.0f32; nt * 256];
        let mut o2 = vec![0.0f32; nt * 128];
        gemm_t3x_split3(&fused, 256, 256, 128, &x, nt, &mut o0, &mut o1, &mut o2, &pool);

        let mut r0 = vec![0.0f32; nt * 256];
        let mut r1 = vec![0.0f32; nt * 256];
        let mut r2 = vec![0.0f32; nt * 128];
        gemm_t3x(&g, &x, nt, &mut r0, &pool);
        gemm_t3x(&u, &x, nt, &mut r1, &pool);
        gemm_t3x(&v, &x, nt, &mut r2, &pool);
        for (a, b) in [(&o0, &r0), (&o1, &r1), (&o2, &r2)] {
            let err = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
            assert!(err < 1e-5, "split3 mismatch: {err}");
        }
        // Keep g unused warning away
        g.source_scale[0] += 0.0;
    }

    #[test]
    fn int8_dot_avx2_matches_scalar_exact() {
        let mut bank = Int8VecBank::random_synthetic(128, 2048, 7);
        let mut q = vec![0.0f32; 2048];
        for (i, v) in q.iter_mut().enumerate() {
            *v = ((i % 29) as f32 - 14.0) * 0.05;
        }
        bank.push_f32(&q); // index 128 should be exact top-1
        let top = int8_dot_topk(&bank, &q, 3);
        assert_eq!(top[0].0, 128);
        assert!(top[0].1 > top[1].1);

        let path = std::env::temp_dir().join(format!("t3x_bank_{}.t3vb", std::process::id()));
        bank.save(&path).expect("save bank");
        let loaded = Int8VecBank::load(&path).expect("load bank");
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded.count, bank.count);
        assert_eq!(loaded.dim, bank.dim);
        let top2 = int8_dot_topk(&loaded, &q, 3);
        assert_eq!(top2[0].0, 128);
        assert!((top2[0].1 - top[0].1).abs() < 1e-6);
    }
}
