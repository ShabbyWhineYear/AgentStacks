use std::io;
use std::path::Path;
use t3x_core::ops::{
    adaptive_avg_pool1d, add_inplace_par, dense_matmul_f32, gqa_attention, rmsnorm_heads_inplace,
    rmsnorm_rows_par, rope_inplace,
};
use t3x_core::{
    gemm_t3x, gemm_t3x_split3, gemm_t3x_swiglu, Q4RowTable, SpinBarrierPool, T3xFile, T3xMatrix,
};

/// Exact architecture configuration for `infgrad/Jasper-Token-Compression-600M` (Qwen3-0.6B backbone).
#[derive(Debug, Clone)]
pub struct Qwen3JasperConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub out_dim: usize,
    pub length_threshold: usize,
    pub default_compression_ratio: f32,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

impl Qwen3JasperConfig {
    pub fn jasper_600m() -> Self {
        Self {
            vocab_size: 151_669,
            hidden_size: 1024,
            intermediate_size: 3072,
            num_hidden_layers: 28,
            num_attention_heads: 16,
            num_key_value_heads: 8,
            head_dim: 128,
            out_dim: 2048,
            length_threshold: 80,
            default_compression_ratio: 0.3333,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
        }
    }

    pub fn tiny_test() -> Self {
        Self {
            vocab_size: 256,
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            out_dim: 256,
            length_threshold: 8,
            default_compression_ratio: 0.5,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
        }
    }
}

pub struct Qwen3Block {
    pub input_norm: Vec<f32>,
    pub q_proj: T3xMatrix,
    pub k_proj: T3xMatrix,
    pub v_proj: T3xMatrix,
    /// Optional fused `[Q; K; V]` matrix when Q/K/V share identical `source_scale`.
    pub qkv_fused: Option<T3xMatrix>,
    pub o_proj: T3xMatrix,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub gate_proj: T3xMatrix,
    pub up_proj: T3xMatrix,
    pub down_proj: T3xMatrix,
}

pub struct JasperMlp {
    pub gate_proj: T3xMatrix,
    pub up_proj: T3xMatrix,
    pub down_proj: T3xMatrix,
}

pub struct Qwen3JasperModel {
    pub cfg: Qwen3JasperConfig,
    pub embed_tokens: Q4RowTable,
    pub jasper_mlp: JasperMlp,
    pub layers: Vec<Qwen3Block>,
    pub final_norm: Vec<f32>,
    pub linear_1_w: Vec<f32>,
    pub linear_1_b: Vec<f32>,
}

impl Qwen3JasperModel {
    /// Build a full-scale synthetic 1.58-bit Jasper-600M model for real CPU latency/memory benchmarks.
    pub fn synthetic(cfg: Qwen3JasperConfig, seed: u64) -> Self {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

        // For synthetic benchmarking, use smaller vocab table unless real model is loaded;
        // real memory footprint of full 151,669 vocab Q4 mmap is reported explicitly in stats().
        let synth_vocab = cfg.vocab_size.min(4096);
        let embed_tokens = Q4RowTable::random_synthetic(synth_vocab, h, seed);

        let j_gate = T3xMatrix::random_synthetic(inter, h, seed + 1);
        let mut j_up = T3xMatrix::random_synthetic(inter, h, seed + 2);
        j_up.source_scale = j_gate.source_scale.clone();
        let jasper_mlp = JasperMlp {
            gate_proj: j_gate,
            up_proj: j_up,
            down_proj: T3xMatrix::random_synthetic(h, inter, seed + 3),
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let s = seed + 100 + (l as u64) * 17;
            let q_proj = T3xMatrix::random_synthetic(q_dim, h, s + 1);
            let mut k_proj = T3xMatrix::random_synthetic(kv_dim, h, s + 2);
            let mut v_proj = T3xMatrix::random_synthetic(kv_dim, h, s + 3);
            k_proj.source_scale = q_proj.source_scale.clone();
            v_proj.source_scale = q_proj.source_scale.clone();
            let qkv_fused = T3xMatrix::try_concat_rows(&[&q_proj, &k_proj, &v_proj]);

            let gate_proj = T3xMatrix::random_synthetic(inter, h, s + 5);
            let mut up_proj = T3xMatrix::random_synthetic(inter, h, s + 6);
            up_proj.source_scale = gate_proj.source_scale.clone();

            layers.push(Qwen3Block {
                input_norm: vec![1.0; h],
                q_proj,
                k_proj,
                v_proj,
                qkv_fused,
                o_proj: T3xMatrix::random_synthetic(h, q_dim, s + 4),
                q_norm: vec![1.0; cfg.head_dim],
                k_norm: vec![1.0; cfg.head_dim],
                post_norm: vec![1.0; h],
                gate_proj,
                up_proj,
                down_proj: T3xMatrix::random_synthetic(h, inter, s + 7),
            });
        }

        let mut st = seed ^ 0xCAFE_BABE_1234_5678;
        let mut linear_1_w = Vec::with_capacity(cfg.out_dim * h);
        for _ in 0..(cfg.out_dim * h) {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = (((st >> 48) as i32 % 2001) - 1000) as f32 * 2e-5;
            linear_1_w.push(v);
        }
        let linear_1_b = vec![0.0f32; cfg.out_dim];

        Self {
            cfg,
            embed_tokens,
            jasper_mlp,
            layers,
            final_norm: vec![1.0; h],
            linear_1_w,
            linear_1_b,
        }
    }

    /// Load a real exported `.t3x` checkpoint produced by `python/export_t3x.py`.
    pub fn load_t3x(path: &Path, cfg: Qwen3JasperConfig, verify_crc: bool) -> io::Result<Self> {
        let f = T3xFile::open(path)?;
        let prefix = if f.tensors.contains_key("model.embed_tokens.weight") {
            "model."
        } else {
            ""
        };
        let embed_tokens = f.load_q4_table_mmap(&format!("{prefix}embed_tokens.weight"))?;
        let jasper_mlp = JasperMlp {
            gate_proj: f.load_t3x_matrix("jasper_mlp.gate_proj.weight", verify_crc)?,
            up_proj: f.load_t3x_matrix("jasper_mlp.up_proj.weight", verify_crc)?,
            down_proj: f.load_t3x_matrix("jasper_mlp.down_proj.weight", verify_crc)?,
        };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("{prefix}layers.{l}");
            let q_proj = f.load_t3x_matrix(&format!("{p}.self_attn.q_proj.weight"), verify_crc)?;
            let k_proj = f.load_t3x_matrix(&format!("{p}.self_attn.k_proj.weight"), verify_crc)?;
            let v_proj = f.load_t3x_matrix(&format!("{p}.self_attn.v_proj.weight"), verify_crc)?;
            let qkv_fused = T3xMatrix::try_concat_rows(&[&q_proj, &k_proj, &v_proj]);
            layers.push(Qwen3Block {
                input_norm: f.load_f32_vec(&format!("{p}.input_layernorm.weight"), verify_crc)?,
                q_proj,
                k_proj,
                v_proj,
                qkv_fused,
                o_proj: f.load_t3x_matrix(&format!("{p}.self_attn.o_proj.weight"), verify_crc)?,
                q_norm: f.load_f32_vec(&format!("{p}.self_attn.q_norm.weight"), verify_crc)?,
                k_norm: f.load_f32_vec(&format!("{p}.self_attn.k_norm.weight"), verify_crc)?,
                post_norm: f.load_f32_vec(&format!("{p}.post_attention_layernorm.weight"), verify_crc)?,
                gate_proj: f.load_t3x_matrix(&format!("{p}.mlp.gate_proj.weight"), verify_crc)?,
                up_proj: f.load_t3x_matrix(&format!("{p}.mlp.up_proj.weight"), verify_crc)?,
                down_proj: f.load_t3x_matrix(&format!("{p}.mlp.down_proj.weight"), verify_crc)?,
            });
        }
        let final_norm = f.load_f32_vec(&format!("{prefix}norm.weight"), verify_crc)?;
        let linear_1_w = f.load_f32_vec("linear_1.weight", verify_crc)?;
        let linear_1_b = f.load_f32_vec("linear_1.bias", verify_crc)?;

        Ok(Self {
            cfg,
            embed_tokens,
            jasper_mlp,
            layers,
            final_norm,
            linear_1_w,
            linear_1_b,
        })
    }

    pub fn active_weight_bytes(&self) -> usize {
        let mut total = self.jasper_mlp.gate_proj.byte_size()
            + self.jasper_mlp.up_proj.byte_size()
            + self.jasper_mlp.down_proj.byte_size()
            + (self.final_norm.len() + self.linear_1_w.len() + self.linear_1_b.len()) * 4;
        for blk in &self.layers {
            total += blk.q_proj.byte_size()
                + blk.k_proj.byte_size()
                + blk.v_proj.byte_size()
                + blk.o_proj.byte_size()
                + blk.gate_proj.byte_size()
                + blk.up_proj.byte_size()
                + blk.down_proj.byte_size()
                + (blk.input_norm.len() + blk.post_norm.len() + blk.q_norm.len() + blk.k_norm.len())
                    * 4;
        }
        total
    }

    pub fn compressed_len(&self, real_len: usize, compression_ratio: Option<f32>) -> usize {
        let ratio = compression_ratio.unwrap_or(self.cfg.default_compression_ratio);
        if real_len <= self.cfg.length_threshold || ratio >= 1.0 {
            real_len
        } else {
            let extra = (real_len - self.cfg.length_threshold) as f32 * ratio;
            (self.cfg.length_threshold + extra as usize).max(1)
        }
    }

    /// Encode a single token sequence into an L2-normalized embedding vector of length `cfg.out_dim` (2048).
    /// Note: per `arXiv:2511.14405`, `emb[0..1024]` aligns with Qwen3-Embedding-8B (MRL retrieval subspace)
    /// and `emb[1024..2048]` aligns with QZhou-Embedding-7B (STS subspace).
    pub fn encode_ids(
        &self,
        token_ids: &[u32],
        compression_ratio: Option<f32>,
        pool: &SpinBarrierPool,
    ) -> Vec<f32> {
        let real_len = token_ids.len();
        assert!(real_len > 0, "token_ids cannot be empty");
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;

        // 1. Zero-copy Q4 embedding table lookup -> [real_len, h]
        let mut emb = vec![0.0f32; real_len * h];
        for (t, &id) in token_ids.iter().enumerate() {
            self.embed_tokens.lookup(id, &mut emb[t * h..(t + 1) * h]);
        }

        // 2. Jasper pre-compression fused SwiGLU MLP -> [real_len, h]
        let mut j_act = vec![0.0f32; real_len * inter];
        let mut j_out = vec![0.0f32; real_len * h];
        gemm_t3x_swiglu(
            &self.jasper_mlp.gate_proj,
            &self.jasper_mlp.up_proj,
            &emb,
            real_len,
            &mut j_act,
            pool,
        );
        gemm_t3x(&self.jasper_mlp.down_proj, &j_act, real_len, &mut j_out, pool);

        // 3. AdaptiveAvgPool1d elastic token compression
        let target_len = self.compressed_len(real_len, compression_ratio);
        let mut hidden = adaptive_avg_pool1d(&j_out, real_len, h, target_len);

        // Reusable scratch buffers across all 28 layers (zero per-layer heap churn!)
        let mut norm_buf = vec![0.0f32; target_len * h];
        let mut q = vec![0.0f32; target_len * q_dim];
        let mut k = vec![0.0f32; target_len * kv_dim];
        let mut v = vec![0.0f32; target_len * kv_dim];
        let mut attn_out = vec![0.0f32; target_len * q_dim];
        let mut proj_out = vec![0.0f32; target_len * h];
        let mut mlp_act = vec![0.0f32; target_len * inter];

        // 4. 28 Qwen3 Transformer blocks
        for blk in &self.layers {
            rmsnorm_rows_par(
                &hidden,
                &blk.input_norm,
                target_len,
                h,
                self.cfg.rms_norm_eps,
                &mut norm_buf,
                pool,
            );
            if let Some(qkv) = &blk.qkv_fused {
                gemm_t3x_split3(
                    qkv,
                    q_dim,
                    kv_dim,
                    kv_dim,
                    &norm_buf,
                    target_len,
                    &mut q,
                    &mut k,
                    &mut v,
                    pool,
                );
            } else {
                gemm_t3x(&blk.q_proj, &norm_buf, target_len, &mut q, pool);
                gemm_t3x(&blk.k_proj, &norm_buf, target_len, &mut k, pool);
                gemm_t3x(&blk.v_proj, &norm_buf, target_len, &mut v, pool);
            }

            rmsnorm_heads_inplace(
                &mut q,
                &blk.q_norm,
                target_len,
                self.cfg.num_attention_heads,
                self.cfg.head_dim,
                self.cfg.rms_norm_eps,
            );
            rmsnorm_heads_inplace(
                &mut k,
                &blk.k_norm,
                target_len,
                self.cfg.num_key_value_heads,
                self.cfg.head_dim,
                self.cfg.rms_norm_eps,
            );
            rope_inplace(
                &mut q,
                target_len,
                0,
                self.cfg.num_attention_heads,
                self.cfg.head_dim,
                self.cfg.head_dim,
                self.cfg.rope_theta,
            );
            rope_inplace(
                &mut k,
                target_len,
                0,
                self.cfg.num_key_value_heads,
                self.cfg.head_dim,
                self.cfg.head_dim,
                self.cfg.rope_theta,
            );

            gqa_attention(
                &q,
                &k,
                &v,
                None,
                target_len,
                0,
                self.cfg.num_attention_heads,
                self.cfg.num_key_value_heads,
                self.cfg.head_dim,
                true,
                &mut attn_out,
                pool,
            );
            gemm_t3x(&blk.o_proj, &attn_out, target_len, &mut proj_out, pool);
            add_inplace_par(&mut hidden, &proj_out, pool);

            rmsnorm_rows_par(
                &hidden,
                &blk.post_norm,
                target_len,
                h,
                self.cfg.rms_norm_eps,
                &mut norm_buf,
                pool,
            );
            gemm_t3x_swiglu(
                &blk.gate_proj,
                &blk.up_proj,
                &norm_buf,
                target_len,
                &mut mlp_act,
                pool,
            );
            gemm_t3x(&blk.down_proj, &mlp_act, target_len, &mut proj_out, pool);
            add_inplace_par(&mut hidden, &proj_out, pool);
        }

        // 5. Final RMSNorm -> Mean Pooling -> linear_1 (1024 -> 2048) -> L2 Normalize
        rmsnorm_rows_par(
            &hidden,
            &self.final_norm,
            target_len,
            h,
            self.cfg.rms_norm_eps,
            &mut norm_buf,
            pool,
        );
        let mut pooled = vec![0.0f32; h];
        let inv_len = 1.0 / (target_len as f32);
        for t in 0..target_len {
            let row = &norm_buf[t * h..(t + 1) * h];
            for d in 0..h {
                pooled[d] += row[d] * inv_len;
            }
        }

        let mut out = vec![0.0f32; self.cfg.out_dim];
        dense_matmul_f32(
            &self.linear_1_w,
            Some(&self.linear_1_b),
            self.cfg.out_dim,
            h,
            &pooled,
            1,
            &mut out,
        );

        let mut norm_sq = 0.0f32;
        for &v in &out {
            norm_sq += v * v;
        }
        let inv_n = 1.0 / norm_sq.sqrt().max(1e-12);
        for v in &mut out {
            *v *= inv_n;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn jasper_forward_produces_unit_norm_and_compresses_long_inputs() {
        let pool = SpinBarrierPool::new_p_cores(Some(2));
        let model = Qwen3JasperModel::synthetic(Qwen3JasperConfig::tiny_test(), 7);
        assert_eq!(model.compressed_len(6, Some(0.5)), 6);
        assert_eq!(model.compressed_len(20, Some(0.5)), 14);

        let ids: Vec<u32> = (0..20).map(|i| (i * 7) % 200).collect();
        let emb = model.encode_ids(&ids, Some(0.5), &pool);
        assert_eq!(emb.len(), 256);
        let norm: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");
    }
}
