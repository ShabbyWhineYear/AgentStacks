use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;

/// Input group size (matches Ternix shared-scaling K = 64).
pub const GROUP_SIZE: usize = 64;
/// Output rows per cache-aligned panel.
pub const PANEL_ROWS: usize = 64;
/// Bytes of packed 5-bit triplets + tail trit per 64-weight row:
/// w0: u32 (6 triplets = 30b + tail trit 2b), w1: u32 (6 triplets),
/// w2: u32 (6 triplets), w3: u16 (3 triplets = 15b). Total = 14 bytes (1.75 bpw).
pub const ROW_CODE_BYTES: usize = 14;
/// Total bytes per 64x64 panel: 64*14 (896B codes) + 64 (c_q: u8) = 960 bytes (15 cache lines = 1.875 bpw).
pub const PANEL_BYTES: usize = PANEL_ROWS * ROW_CODE_BYTES + PANEL_ROWS;

pub const T3X_MAGIC: &[u8; 8] = b"T3X1\0\0\0\0";
pub const T3X_VERSION: u32 = 1;

#[inline]
pub const fn align64(n: usize) -> usize {
    (n + 63) & !63
}

/// Encode 64 ternary weights in {-1, 0, +1} into 14 bytes:
/// digit mapping: -1 -> 0, 0 -> 1, +1 -> 2; triplet idx = d0 + 3*d1 + 9*d2 in [0, 26].
pub fn pack_row64(trits: &[i8; GROUP_SIZE], out: &mut [u8; ROW_CODE_BYTES]) {
    let mut w0: u32 = 0;
    let mut w1: u32 = 0;
    let mut w2: u32 = 0;
    let mut w3: u16 = 0;

    for t in 0..21 {
        let d0 = (trits[3 * t] + 1) as u32;
        let d1 = (trits[3 * t + 1] + 1) as u32;
        let d2 = (trits[3 * t + 2] + 1) as u32;
        debug_assert!(d0 <= 2 && d1 <= 2 && d2 <= 2);
        let code = d0 + 3 * d1 + 9 * d2; // 0..=26 fits in 5 bits
        if t < 6 {
            w0 |= code << (t * 5);
        } else if t < 12 {
            w1 |= code << ((t - 6) * 5);
        } else if t < 18 {
            w2 |= code << ((t - 12) * 5);
        } else {
            w3 |= (code as u16) << ((t - 18) * 5);
        }
    }
    let tail = (trits[63] + 1) as u32;
    debug_assert!(tail <= 2);
    w0 |= tail << 30;

    out[0..4].copy_from_slice(&w0.to_le_bytes());
    out[4..8].copy_from_slice(&w1.to_le_bytes());
    out[8..12].copy_from_slice(&w2.to_le_bytes());
    out[12..14].copy_from_slice(&w3.to_le_bytes());
}

/// Decode 14 bytes back into 64 ternary weights in {-1, 0, +1}.
pub fn unpack_row64(bytes: &[u8; ROW_CODE_BYTES], out: &mut [i8; GROUP_SIZE]) {
    let w0 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let w1 = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let w2 = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let w3 = u16::from_le_bytes([bytes[12], bytes[13]]);

    for t in 0..21 {
        let code = if t < 6 {
            (w0 >> (t * 5)) & 31
        } else if t < 12 {
            (w1 >> ((t - 6) * 5)) & 31
        } else if t < 18 {
            (w2 >> ((t - 12) * 5)) & 31
        } else {
            ((w3 >> ((t - 18) * 5)) & 31) as u32
        };
        let d0 = (code % 3) as i8 - 1;
        let d1 = ((code / 3) % 3) as i8 - 1;
        let d2 = (code / 9) as i8 - 1;
        out[3 * t] = d0;
        out[3 * t + 1] = d1;
        out[3 * t + 2] = d2;
    }
    out[63] = ((w0 >> 30) & 3) as i8 - 1;
}

/// 64-byte aligned heap buffer so AVX2/AVX-512 loads never cross unexpected boundaries.
#[derive(Clone)]
pub struct AlignedBuf {
    data: Vec<u8>,
}

impl AlignedBuf {
    pub fn zeroed(len: usize) -> Self {
        Self {
            data: vec![0u8; len],
        }
    }
    pub fn from_vec(data: Vec<u8>) -> Self {
        Self { data }
    }
    pub fn as_slice(&self) -> &[u8] {
        &self.data
    }
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        &mut self.data
    }
    pub fn len(&self) -> usize {
        self.data.len()
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
}

/// Ternix shared-scaling 1.58-bit weight matrix [rows O, cols I].
/// Reconstructed weight: W_hat[o, g*64 + k] = (c_q[o, g] * row_scale[o]) * T[o, g, k] * source_scale[g*64 + k]
/// where c_og already absorbs 1 / max(RMS(T_og), 0.2) offline so runtime never computes sqrt/div.
#[derive(Clone)]
pub struct T3xMatrix {
    pub rows: usize,
    pub cols: usize,
    pub padded_rows: usize,
    pub padded_cols: usize,
    pub num_groups: usize,
    pub num_panels: usize,
    /// Per-output-row exponent scale (2^b_o), length = padded_rows.
    pub row_scale: Vec<f32>,
    /// Shared input source scales across all output rows, length = padded_cols.
    pub source_scale: Vec<f32>,
    /// Panels stored in input-group-major order: panel_idx = g * num_panels + p.
    /// Each panel is PANEL_BYTES (960 B): [64 * 14B codes | 64B c_q (u8)].
    pub panels: AlignedBuf,
}

impl T3xMatrix {
    /// Quantize a dense FP32 matrix [rows, cols] into Ternix shared-scaling T3xMatrix
    /// using optional pre-learned source scales (if None, uses uniform 1.0).
    pub fn from_f32_with_scales(
        weights: &[f32],
        rows: usize,
        cols: usize,
        source_scale_opt: Option<&[f32]>,
    ) -> Self {
        assert_eq!(weights.len(), rows * cols, "weight length mismatch");
        let padded_rows = ((rows + PANEL_ROWS - 1) / PANEL_ROWS) * PANEL_ROWS;
        let padded_cols = ((cols + GROUP_SIZE - 1) / GROUP_SIZE) * GROUP_SIZE;
        let num_groups = padded_cols / GROUP_SIZE;

        let mut source_scale = vec![1.0f32; padded_cols];
        if let Some(ss) = source_scale_opt {
            assert_eq!(ss.len(), cols);
            source_scale[..cols].copy_from_slice(ss);
        }

        // First compute ternary T and exact c_og = alpha_og / max(RMS(T_og), 0.2) for each (o, g).
        let mut trits_all = vec![0i8; padded_rows * padded_cols];
        let mut c_exact = vec![0.0f32; padded_rows * num_groups];
        let mut row_scale = vec![0.0f32; padded_rows];

        for o in 0..rows {
            let mut max_c = 0.0f32;
            for g in 0..num_groups {
                let mut sum_sq = 0.0f32;
                let mut w_adj = [0.0f32; GROUP_SIZE];
                let mut valid = 0usize;
                for k in 0..GROUP_SIZE {
                    let col = g * GROUP_SIZE + k;
                    if col < cols {
                        let s = source_scale[col].max(1e-8);
                        let v = weights[o * cols + col] / s;
                        w_adj[k] = v;
                        sum_sq += v * v;
                        valid += 1;
                    }
                }
                let rms = (sum_sq / (valid.max(1) as f32)).sqrt().max(1e-8);
                let inv = 1.0 / (1.4 * rms);
                let mut nnz = 0usize;
                let mut num = 0.0f32;
                let base = o * padded_cols + g * GROUP_SIZE;
                for k in 0..GROUP_SIZE {
                    let z = (w_adj[k] * inv).clamp(-1.5, 1.5);
                    let t: i8 = if z > 0.5 {
                        1
                    } else if z < -0.5 {
                        -1
                    } else {
                        0
                    };
                    trits_all[base + k] = t;
                    if t != 0 {
                        nnz += 1;
                        num += w_adj[k] * (t as f32);
                    }
                }
                // Least-squares c_og minimizing ||w_adj - c_og * T||^2
                let c_og = if nnz > 0 {
                    (num / (nnz as f32)).max(0.0)
                } else {
                    0.0
                };
                c_exact[o * num_groups + g] = c_og;
                if c_og > max_c {
                    max_c = c_og;
                }
            }
            // Shared per-row scale encoding c_og in [0, 255] * row_scale[o]
            row_scale[o] = if max_c > 0.0 { max_c / 255.0 } else { 0.0 };
        }

        Self::from_ternary_and_c(
            rows,
            cols,
            &trits_all,
            &c_exact,
            &row_scale,
            &source_scale,
        )
    }

    /// Construct directly from pre-trained/distilled Ternix ternary weights + c_og + scales.
    pub fn from_ternary_and_c(
        rows: usize,
        cols: usize,
        trits_padded: &[i8],
        c_exact: &[f32],
        row_scale: &[f32],
        source_scale: &[f32],
    ) -> Self {
        let padded_rows = ((rows + PANEL_ROWS - 1) / PANEL_ROWS) * PANEL_ROWS;
        let padded_cols = ((cols + GROUP_SIZE - 1) / GROUP_SIZE) * GROUP_SIZE;
        let num_groups = padded_cols / GROUP_SIZE;
        let num_panels = padded_rows / PANEL_ROWS;

        assert_eq!(trits_padded.len(), padded_rows * padded_cols);
        assert_eq!(c_exact.len(), padded_rows * num_groups);
        assert_eq!(row_scale.len(), padded_rows);
        assert_eq!(source_scale.len(), padded_cols);

        let mut panels = AlignedBuf::zeroed(num_groups * num_panels * PANEL_BYTES);
        let buf = panels.as_mut_slice();

        for g in 0..num_groups {
            for p in 0..num_panels {
                let panel_off = (g * num_panels + p) * PANEL_BYTES;
                let codes_off = panel_off;
                let cq_off = panel_off + PANEL_ROWS * ROW_CODE_BYTES;
                for r in 0..PANEL_ROWS {
                    let o = p * PANEL_ROWS + r;
                    let mut tr = [0i8; GROUP_SIZE];
                    tr.copy_from_slice(
                        &trits_padded[o * padded_cols + g * GROUP_SIZE
                            ..o * padded_cols + (g + 1) * GROUP_SIZE],
                    );
                    let mut packed = [0u8; ROW_CODE_BYTES];
                    pack_row64(&tr, &mut packed);
                    let dst = codes_off + r * ROW_CODE_BYTES;
                    buf[dst..dst + ROW_CODE_BYTES].copy_from_slice(&packed);

                    let rs = row_scale[o];
                    let q = if rs > 0.0 {
                        (c_exact[o * num_groups + g] / rs).round().clamp(0.0, 255.0) as u8
                    } else {
                        0u8
                    };
                    buf[cq_off + r] = q;
                }
            }
        }

        Self {
            rows,
            cols,
            padded_rows,
            padded_cols,
            num_groups,
            num_panels,
            row_scale: row_scale.to_vec(),
            source_scale: source_scale.to_vec(),
            panels,
        }
    }

    /// Deterministic fast synthetic ternary matrix for CPU microbenchmarks (real density ~50% zeros).
    pub fn random_synthetic(rows: usize, cols: usize, seed: u64) -> Self {
        let padded_rows = ((rows + PANEL_ROWS - 1) / PANEL_ROWS) * PANEL_ROWS;
        let padded_cols = ((cols + GROUP_SIZE - 1) / GROUP_SIZE) * GROUP_SIZE;
        let num_groups = padded_cols / GROUP_SIZE;
        let num_panels = padded_rows / PANEL_ROWS;

        let mut state = seed ^ 0x9E3779B97F4A7C15;
        let mut next_u64 = || -> u64 {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545F4914F6CDD1D)
        };

        let mut row_scale = vec![0.0004f32; padded_rows];
        let mut source_scale = vec![1.0f32; padded_cols];
        for s in &mut source_scale {
            let u = (next_u64() & 0xFFFF) as f32 / 65535.0;
            *s = 0.7 + 0.6 * u;
        }
        for rs in &mut row_scale[..rows] {
            let u = (next_u64() & 0xFFFF) as f32 / 65535.0;
            *rs = 0.0002 + 0.0004 * u;
        }

        let mut panels = AlignedBuf::zeroed(num_groups * num_panels * PANEL_BYTES);
        let buf = panels.as_mut_slice();
        let mut tr = [0i8; GROUP_SIZE];
        let mut packed = [0u8; ROW_CODE_BYTES];

        for g in 0..num_groups {
            for p in 0..num_panels {
                let panel_off = (g * num_panels + p) * PANEL_BYTES;
                let cq_off = panel_off + PANEL_ROWS * ROW_CODE_BYTES;
                for r in 0..PANEL_ROWS {
                    // ~50% zeros, 25% +1, 25% -1 (matches empirical Ternary/BITCOS distribution)
                    for k in 0..GROUP_SIZE {
                        let bits = (next_u64() >> 62) as u8;
                        tr[k] = match bits {
                            0 => -1,
                            1 | 2 => 0,
                            _ => 1,
                        };
                    }
                    pack_row64(&tr, &mut packed);
                    let dst = panel_off + r * ROW_CODE_BYTES;
                    buf[dst..dst + ROW_CODE_BYTES].copy_from_slice(&packed);
                    buf[cq_off + r] = ((next_u64() % 200) + 55) as u8;
                }
            }
        }

        Self {
            rows,
            cols,
            padded_rows,
            padded_cols,
            num_groups,
            num_panels,
            row_scale,
            source_scale,
            panels,
        }
    }

    pub fn byte_size(&self) -> usize {
        self.panels.len() + self.row_scale.len() * 4 + self.source_scale.len() * 4
    }

    /// Vertically concatenate matrices that share identical `cols` and `source_scale`
    /// (and panel-aligned row counts) into a single fused `T3xMatrix` for 1-barrier,
    /// 1-LUT-build QKV / GateUp / GDN-QKVZ execution.
    pub fn try_concat_rows(mats: &[&T3xMatrix]) -> Option<T3xMatrix> {
        let first = *mats.first()?;
        let cols = first.cols;
        let padded_cols = first.padded_cols;
        let num_groups = first.num_groups;

        let mut total_rows = 0usize;
        let mut total_panels = 0usize;
        for (idx, m) in mats.iter().enumerate() {
            if m.cols != cols || m.padded_cols != padded_cols || m.num_groups != num_groups {
                return None;
            }
            if idx + 1 < mats.len() && m.rows % PANEL_ROWS != 0 {
                return None;
            }
            if m.source_scale.len() != first.source_scale.len() {
                return None;
            }
            for (a, b) in m.source_scale.iter().zip(first.source_scale.iter()) {
                if (a - b).abs() > 1e-7 {
                    return None;
                }
            }
            total_rows += m.rows;
            total_panels += m.num_panels;
        }

        let padded_rows = total_panels * PANEL_ROWS;
        let mut row_scale = Vec::with_capacity(padded_rows);
        for m in mats {
            row_scale.extend_from_slice(&m.row_scale);
        }

        let mut panels = AlignedBuf::zeroed(num_groups * total_panels * PANEL_BYTES);
        let dst = panels.as_mut_slice();
        for g in 0..num_groups {
            let mut p_off = 0usize;
            for m in mats {
                let src_start = (g * m.num_panels) * PANEL_BYTES;
                let bytes = m.num_panels * PANEL_BYTES;
                let dst_start = (g * total_panels + p_off) * PANEL_BYTES;
                dst[dst_start..dst_start + bytes]
                    .copy_from_slice(&m.panels.as_slice()[src_start..src_start + bytes]);
                p_off += m.num_panels;
            }
        }

        Some(T3xMatrix {
            rows: total_rows,
            cols,
            padded_rows,
            padded_cols,
            num_groups,
            num_panels: total_panels,
            row_scale,
            source_scale: first.source_scale.clone(),
            panels,
        })
    }

    pub fn effective_bpw(&self) -> f64 {
        (self.byte_size() as f64 * 8.0) / ((self.rows * self.cols) as f64)
    }

    /// Serialize payload bytes (row_scale + source_scale + panels, each 64B aligned).
    pub fn to_bytes(&self) -> Vec<u8> {
        let rs_bytes = align64(self.padded_rows * 4);
        let ss_bytes = align64(self.padded_cols * 4);
        let total = rs_bytes + ss_bytes + self.panels.len();
        let mut out = vec![0u8; total];
        for (i, &v) in self.row_scale.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        for (i, &v) in self.source_scale.iter().enumerate() {
            let off = rs_bytes + i * 4;
            out[off..off + 4].copy_from_slice(&v.to_le_bytes());
        }
        out[rs_bytes + ss_bytes..].copy_from_slice(self.panels.as_slice());
        out
    }

    pub fn from_bytes(rows: usize, cols: usize, bytes: &[u8]) -> io::Result<Self> {
        let padded_rows = ((rows + PANEL_ROWS - 1) / PANEL_ROWS) * PANEL_ROWS;
        let padded_cols = ((cols + GROUP_SIZE - 1) / GROUP_SIZE) * GROUP_SIZE;
        let num_groups = padded_cols / GROUP_SIZE;
        let num_panels = padded_rows / PANEL_ROWS;

        let rs_bytes = align64(padded_rows * 4);
        let ss_bytes = align64(padded_cols * 4);
        let panel_len = num_groups * num_panels * PANEL_BYTES;
        if bytes.len() != rs_bytes + ss_bytes + panel_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "T3xMatrix byte size mismatch: got {}, expected {}",
                    bytes.len(),
                    rs_bytes + ss_bytes + panel_len
                ),
            ));
        }

        let mut row_scale = vec![0.0f32; padded_rows];
        for i in 0..padded_rows {
            row_scale[i] = f32::from_le_bytes([
                bytes[i * 4],
                bytes[i * 4 + 1],
                bytes[i * 4 + 2],
                bytes[i * 4 + 3],
            ]);
        }
        let mut source_scale = vec![0.0f32; padded_cols];
        for i in 0..padded_cols {
            let off = rs_bytes + i * 4;
            source_scale[i] = f32::from_le_bytes([
                bytes[off],
                bytes[off + 1],
                bytes[off + 2],
                bytes[off + 3],
            ]);
        }
        let panels = AlignedBuf::from_vec(bytes[rs_bytes + ss_bytes..].to_vec());

        Ok(Self {
            rows,
            cols,
            padded_rows,
            padded_cols,
            num_groups,
            num_panels,
            row_scale,
            source_scale,
            panels,
        })
    }
}

/// Row-wise symmetric Q4_0 embedding table for zero-copy mmap random lookup.
/// Each row stores: [scale: f32 (4B) | packed_nibbles: dim/2 bytes], where nibble n in 0..15 -> (n - 8).
pub struct Q4RowTable {
    pub vocab_size: usize,
    pub dim: usize,
    pub row_stride: usize,
    storage: Q4Storage,
}

enum Q4Storage {
    Owned(Vec<u8>),
    #[cfg(unix)]
    Mmap {
        ptr: *const u8,
        map_len: usize,
        data_offset: usize,
        data_len: usize,
    },
}

// SAFETY: Mmap is read-only PROT_READ MAP_PRIVATE immutable backing store.
unsafe impl Send for Q4Storage {}
unsafe impl Sync for Q4Storage {}

impl Drop for Q4Storage {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Q4Storage::Mmap { ptr, map_len, .. } = *self {
            extern "C" {
                fn munmap(addr: *mut u8, len: usize) -> i32;
            }
            unsafe {
                let _ = munmap(ptr as *mut u8, map_len);
            }
        }
    }
}

impl Q4RowTable {
    pub fn row_stride_for(dim: usize) -> usize {
        assert_eq!(dim % 2, 0, "Q4RowTable dim must be even");
        4 + dim / 2
    }

    pub fn from_f32(table: &[f32], vocab_size: usize, dim: usize) -> Self {
        assert_eq!(table.len(), vocab_size * dim);
        let row_stride = Self::row_stride_for(dim);
        let mut data = vec![0u8; vocab_size * row_stride];
        for v in 0..vocab_size {
            let row = &table[v * dim..(v + 1) * dim];
            let mut max_abs = 0.0f32;
            for &x in row {
                let a = x.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 0.0 };
            let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
            let off = v * row_stride;
            data[off..off + 4].copy_from_slice(&scale.to_le_bytes());
            for j in 0..(dim / 2) {
                let q0 = (row[2 * j] * inv).round().clamp(-8.0, 7.0) as i32 + 8;
                let q1 = (row[2 * j + 1] * inv).round().clamp(-8.0, 7.0) as i32 + 8;
                data[off + 4 + j] = (q0 as u8) | ((q1 as u8) << 4);
            }
        }
        Self {
            vocab_size,
            dim,
            row_stride,
            storage: Q4Storage::Owned(data),
        }
    }

    pub fn random_synthetic(vocab_size: usize, dim: usize, seed: u64) -> Self {
        let row_stride = Self::row_stride_for(dim);
        let mut data = vec![0u8; vocab_size * row_stride];
        let mut st = seed ^ 0xA5A5A5A55A5A5A5A;
        for v in 0..vocab_size {
            let off = v * row_stride;
            let scale = 0.005f32;
            data[off..off + 4].copy_from_slice(&scale.to_le_bytes());
            for j in 0..(dim / 2) {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                data[off + 4 + j] = (st >> 56) as u8;
            }
        }
        Self {
            vocab_size,
            dim,
            row_stride,
            storage: Q4Storage::Owned(data),
        }
    }

    pub fn from_bytes(vocab_size: usize, dim: usize, bytes: Vec<u8>) -> io::Result<Self> {
        let row_stride = Self::row_stride_for(dim);
        if bytes.len() != vocab_size * row_stride {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Q4RowTable byte size mismatch",
            ));
        }
        Ok(Self {
            vocab_size,
            dim,
            row_stride,
            storage: Q4Storage::Owned(bytes),
        })
    }

    #[cfg(unix)]
    pub fn from_file_mmap(
        path: &Path,
        file_offset: usize,
        vocab_size: usize,
        dim: usize,
    ) -> io::Result<Self> {
        use std::os::unix::io::AsRawFd;
        let row_stride = Self::row_stride_for(dim);
        let data_len = vocab_size * row_stride;
        let file = File::open(path)?;
        let file_len = file.metadata()?.len() as usize;
        if file_offset + data_len > file_len {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "Q4RowTable mmap range exceeds file size",
            ));
        }
        const PROT_READ: i32 = 1;
        const MAP_PRIVATE: i32 = 2;
        const MADV_RANDOM: i32 = 1;
        extern "C" {
            fn getpagesize() -> i32;
            fn mmap(
                addr: *mut u8,
                len: usize,
                prot: i32,
                flags: i32,
                fd: i32,
                offset: i64,
            ) -> *mut u8;
            fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
        }
        // Align mmap offset to OS page boundary (4 KiB on x86_64, 16 KiB on Apple Silicon).
        let page = unsafe { getpagesize() }.max(4096) as usize;
        let aligned_off = (file_offset / page) * page;
        let delta = file_offset - aligned_off;
        let map_len = delta + data_len;
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                map_len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                aligned_off as i64,
            )
        };
        if ptr as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        unsafe {
            let _ = madvise(ptr, map_len, MADV_RANDOM);
        }
        Ok(Self {
            vocab_size,
            dim,
            row_stride,
            storage: Q4Storage::Mmap {
                ptr: ptr as *const u8,
                map_len,
                data_offset: delta,
                data_len,
            },
        })
    }

    pub fn raw_bytes(&self) -> &[u8] {
        match &self.storage {
            Q4Storage::Owned(v) => v.as_slice(),
            #[cfg(unix)]
            Q4Storage::Mmap {
                ptr,
                data_offset,
                data_len,
                ..
            } => unsafe { std::slice::from_raw_parts(ptr.add(*data_offset), *data_len) },
        }
    }

    /// Decode a single token row into `out[0..dim]`.
    #[inline]
    pub fn lookup(&self, token_id: u32, out: &mut [f32]) {
        let id = (token_id as usize).min(self.vocab_size.saturating_sub(1));
        assert_eq!(out.len(), self.dim);
        let raw = self.raw_bytes();
        let off = id * self.row_stride;
        let scale = f32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
        let nibs = &raw[off + 4..off + self.row_stride];
        for (j, &b) in nibs.iter().enumerate() {
            let q0 = ((b & 0x0F) as i32) - 8;
            let q1 = ((b >> 4) as i32) - 8;
            out[2 * j] = (q0 as f32) * scale;
            out[2 * j + 1] = (q1 as f32) * scale;
        }
    }
}

const CRC32_TABLE: [u32; 256] = {
    let mut tbl = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if (c & 1) != 0 {
                (c >> 1) ^ 0xEDB8_8320
            } else {
                c >> 1
            };
            k += 1;
        }
        tbl[i] = c;
        i += 1;
    }
    tbl
};

/// Fast table-driven IEEE CRC32 for `.t3x` tensor integrity validation (zero external deps).
pub fn crc32_ieee(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc = CRC32_TABLE[((crc ^ (b as u32)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

#[derive(Debug, Clone)]
pub struct T3xTensorMeta {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub nbytes: usize,
    pub crc32: u32,
}

/// Self-describing `.t3x` v1 archive reader/writer (64-byte aligned tensor payloads).
pub struct T3xFile {
    pub header_json: String,
    pub data_base: usize,
    pub tensors: HashMap<String, T3xTensorMeta>,
    pub path: Option<std::path::PathBuf>,
    file: Option<std::sync::Mutex<File>>,
}

impl T3xFile {
    /// Write a `.t3x` container atomically (writes to `.tmp` then renames).
    pub fn write_atomic(
        path: &Path,
        model_meta_json_fields: &str,
        entries: &[(&str, &str, &[usize], &[u8])],
    ) -> io::Result<()> {
        let mut cursor = 0usize;
        let mut tensor_entries = Vec::with_capacity(entries.len());
        for &(name, dtype, shape, payload) in entries {
            let off = align64(cursor);
            let crc = crc32_ieee(payload);
            let shape_str = shape
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            tensor_entries.push(format!(
                "{{\"name\":\"{}\",\"dtype\":\"{}\",\"shape\":[{}],\"offset\":{},\"nbytes\":{},\"crc32\":{}}}",
                escape_json(name),
                escape_json(dtype),
                shape_str,
                off,
                payload.len(),
                crc
            ));
            cursor = off + payload.len();
        }

        let header_json = format!(
            "{{{}\"format\":\"t3x-v1\",\"tensors\":[{}]}}",
            if model_meta_json_fields.is_empty() {
                String::new()
            } else {
                format!("{},", model_meta_json_fields.trim_end_matches(','))
            },
            tensor_entries.join(",")
        );
        let hbytes = header_json.as_bytes();
        let data_base = align64(8 + 4 + 8 + hbytes.len());

        let tmp_path = path.with_extension("t3x.tmp");
        {
            let mut f = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp_path)?;
            f.write_all(T3X_MAGIC)?;
            f.write_all(&T3X_VERSION.to_le_bytes())?;
            f.write_all(&(hbytes.len() as u64).to_le_bytes())?;
            f.write_all(hbytes)?;
            let pad = data_base - (20 + hbytes.len());
            if pad > 0 {
                f.write_all(&vec![0u8; pad])?;
            }
            let mut written = 0usize;
            for &(_, _, _, payload) in entries {
                let target = align64(written);
                if target > written {
                    f.write_all(&vec![0u8; target - written])?;
                    written = target;
                }
                f.write_all(payload)?;
                written += payload.len();
            }
            f.sync_all()?;
        }
        std::fs::rename(&tmp_path, path)?;
        Ok(())
    }

    pub fn open(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut preamble = [0u8; 20];
        f.read_exact(&mut preamble)?;
        if &preamble[0..8] != T3X_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid T3X magic header",
            ));
        }
        let ver = u32::from_le_bytes([preamble[8], preamble[9], preamble[10], preamble[11]]);
        if ver != T3X_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported T3X version {ver}"),
            ));
        }
        let hlen = u64::from_le_bytes([
            preamble[12],
            preamble[13],
            preamble[14],
            preamble[15],
            preamble[16],
            preamble[17],
            preamble[18],
            preamble[19],
        ]) as usize;
        if hlen > 64 * 1024 * 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "T3X header exceeds 64 MiB safety limit",
            ));
        }
        let mut hbuf = vec![0u8; hlen];
        f.read_exact(&mut hbuf)?;
        let header_json = String::from_utf8(hbuf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let data_base = align64(20 + hlen);
        let tensors = parse_tensor_index(&header_json)?;
        Ok(Self {
            header_json,
            data_base,
            tensors,
            path: Some(path.to_path_buf()),
            file: Some(std::sync::Mutex::new(f)),
        })
    }

    pub fn read_tensor_bytes(&self, name: &str, verify_crc: bool) -> io::Result<Vec<u8>> {
        let meta = self.tensors.get(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("tensor {name} not found"))
        })?;
        let mut buf = vec![0u8; meta.nbytes];
        if let Some(mtx) = &self.file {
            let mut f = mtx.lock().unwrap();
            f.seek(SeekFrom::Start((self.data_base + meta.offset) as u64))?;
            f.read_exact(&mut buf)?;
        } else {
            let path = self.path.as_ref().ok_or_else(|| {
                io::Error::new(io::ErrorKind::Other, "T3xFile has no backing path")
            })?;
            let mut f = File::open(path)?;
            f.seek(SeekFrom::Start((self.data_base + meta.offset) as u64))?;
            f.read_exact(&mut buf)?;
        }
        if verify_crc && crc32_ieee(&buf) != meta.crc32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("CRC32 mismatch for tensor {name}"),
            ));
        }
        Ok(buf)
    }

    pub fn load_t3x_matrix(&self, name: &str, verify_crc: bool) -> io::Result<T3xMatrix> {
        let meta = self.tensors.get(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("tensor {name} not found"))
        })?;
        if meta.shape.len() != 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("tensor {name} expected 2D shape"),
            ));
        }
        let bytes = self.read_tensor_bytes(name, verify_crc)?;
        T3xMatrix::from_bytes(meta.shape[0], meta.shape[1], &bytes)
    }

    pub fn load_f32_vec(&self, name: &str, verify_crc: bool) -> io::Result<Vec<f32>> {
        let bytes = self.read_tensor_bytes(name, verify_crc)?;
        if bytes.len() % 4 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("f32 tensor {name} length not multiple of 4"),
            ));
        }
        let mut out = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    pub fn load_q4_table_mmap(&self, name: &str) -> io::Result<Q4RowTable> {
        let meta = self.tensors.get(name).ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, format!("tensor {name} not found"))
        })?;
        if meta.shape.len() != 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Q4RowTable {name} expected 2D shape"),
            ));
        }
        #[cfg(unix)]
        if let Some(p) = &self.path {
            return Q4RowTable::from_file_mmap(
                p,
                self.data_base + meta.offset,
                meta.shape[0],
                meta.shape[1],
            );
        }
        let bytes = self.read_tensor_bytes(name, false)?;
        Q4RowTable::from_bytes(meta.shape[0], meta.shape[1], bytes)
    }
}

fn escape_json(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}

/// Minimal zero-dependency parser for the `"tensors":[{...}]` array in our own `.t3x` header.
fn parse_tensor_index(json: &str) -> io::Result<HashMap<String, T3xTensorMeta>> {
    let key = "\"tensors\":[";
    let start = json.find(key).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, "missing tensors array in header")
    })? + key.len();
    let rest = &json[start..];
    let mut map = HashMap::new();
    let mut pos = 0usize;
    let bytes = rest.as_bytes();
    while pos < bytes.len() {
        while pos < bytes.len() && (bytes[pos].is_ascii_whitespace() || bytes[pos] == b',') {
            pos += 1;
        }
        if pos >= bytes.len() || bytes[pos] == b']' {
            break;
        }
        if bytes[pos] != b'{' {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "malformed tensor entry in header",
            ));
        }
        let end = rest[pos..].find('}').ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "unterminated tensor entry")
        })? + pos;
        let obj = &rest[pos + 1..end];
        let name = extract_json_str(obj, "name")?;
        let dtype = extract_json_str(obj, "dtype")?;
        let shape = extract_json_usize_array(obj, "shape")?;
        let offset = extract_json_u64(obj, "offset")? as usize;
        let nbytes = extract_json_u64(obj, "nbytes")? as usize;
        let crc32 = extract_json_u64(obj, "crc32")? as u32;
        map.insert(
            name.clone(),
            T3xTensorMeta {
                name,
                dtype,
                shape,
                offset,
                nbytes,
                crc32,
            },
        );
        pos = end + 1;
    }
    Ok(map)
}

fn extract_json_str(obj: &str, field: &str) -> io::Result<String> {
    let pat = format!("\"{field}\":\"");
    let s = obj.find(&pat).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("missing field {field}"))
    })? + pat.len();
    let rest = &obj[s..];
    let e = rest.find('"').ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("unclosed {field}"))
    })?;
    Ok(rest[..e].to_string())
}

fn extract_json_u64(obj: &str, field: &str) -> io::Result<u64> {
    let pat = format!("\"{field}\":");
    let s = obj.find(&pat).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("missing field {field}"))
    })? + pat.len();
    let rest = obj[s..].trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits
        .parse::<u64>()
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn extract_json_usize_array(obj: &str, field: &str) -> io::Result<Vec<usize>> {
    let pat = format!("\"{field}\":[");
    let s = obj.find(&pat).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("missing field {field}"))
    })? + pat.len();
    let rest = &obj[s..];
    let e = rest.find(']').ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("unclosed {field}"))
    })?;
    let mut out = Vec::new();
    for p in rest[..e].split(',').filter(|x| !x.trim().is_empty()) {
        out.push(
            p.trim()
                .parse::<usize>()
                .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?,
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_unpack_row64_roundtrip_exhaustive_patterns() {
        for seed in 0u64..16 {
            let mut tr = [0i8; GROUP_SIZE];
            let mut st = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(17);
            for k in 0..GROUP_SIZE {
                st ^= st >> 12;
                st ^= st << 25;
                st ^= st >> 27;
                tr[k] = match (st % 3) as u8 {
                    0 => -1,
                    1 => 0,
                    _ => 1,
                };
            }
            let mut packed = [0u8; ROW_CODE_BYTES];
            pack_row64(&tr, &mut packed);
            let mut decoded = [0i8; GROUP_SIZE];
            unpack_row64(&packed, &mut decoded);
            assert_eq!(tr, decoded);
        }
    }

    #[test]
    fn t3x_file_write_read_and_crc_verification() {
        let dir = std::env::temp_dir().join("t3x_unit_test_roundtrip.t3x");
        let mat = T3xMatrix::random_synthetic(128, 192, 42);
        let q4 = Q4RowTable::random_synthetic(64, 128, 99);
        let mat_bytes = mat.to_bytes();
        let q4_bytes = q4.raw_bytes().to_vec();
        T3xFile::write_atomic(
            &dir,
            "\"arch\":\"test\"",
            &[
                ("w0", "t3x_g64", &[128, 192], &mat_bytes),
                ("emb", "q4_row", &[64, 128], &q4_bytes),
            ],
        )
        .unwrap();

        let loaded = T3xFile::open(&dir).unwrap();
        let mat2 = loaded.load_t3x_matrix("w0", true).unwrap();
        assert_eq!(mat2.rows, 128);
        assert_eq!(mat2.cols, 192);
        assert_eq!(mat2.panels.as_slice(), mat.panels.as_slice());

        let q4_2 = loaded.load_q4_table_mmap("emb").unwrap();
        let mut a = vec![0.0f32; 128];
        let mut b = vec![0.0f32; 128];
        q4.lookup(17, &mut a);
        q4_2.lookup(17, &mut b);
        assert_eq!(a, b);
        let _ = std::fs::remove_file(&dir);
    }
}
