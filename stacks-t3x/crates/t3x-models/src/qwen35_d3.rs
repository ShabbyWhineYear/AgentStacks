use std::io;
use std::path::Path;
use t3x_core::ops::{
    add_inplace_par, dense_matmul_f32_par, dot_f32, gdn_recurrent_step, gqa_attention,
    rmsnorm_heads_inplace, rmsnorm_rows, rmsnorm_rows_par, rope_inplace, GdnLayerState,
};
use t3x_core::{
    gemm_t3x, gemm_t3x_split2, gemm_t3x_split3, gemm_t3x_swiglu, Q4RowTable, SpinBarrierPool,
    T3xFile, T3xMatrix,
};

/// Exact architecture configuration for text-only stripped `vllm-sr/d3-mini` (Qwen3.5-4B)
/// and `ken-jo/QEV-2B` / `vllm-sr/d3-nano` (Qwen3.5-2B) System-1 decision models.
#[derive(Debug, Clone)]
pub struct Qwen35D3Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub full_attention_interval: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub partial_rotary_factor: f32,
    pub rope_theta: f32,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub num_answer_codes: usize,
    pub rms_norm_eps: f32,
    /// `vllm-sr/d3-mini` & `d3-nano` use `noncausal_full_attention` (bidirectional on FullAttn layers,
    /// causal on GDN layers) when scoring a full prompt; set `true` for stock causal Qwen3.5.
    pub causal_full_attention: bool,
}

impl Qwen35D3Config {
    /// Exact text-only config of `vllm-sr/d3-mini` (4.54B minus 0.33B vision = 4.21B text).
    pub fn d3_mini_text() -> Self {
        Self {
            vocab_size: 248_320,
            hidden_size: 2560,
            intermediate_size: 9216,
            num_hidden_layers: 32,
            full_attention_interval: 4,
            num_attention_heads: 16,
            num_key_value_heads: 4,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            linear_num_key_heads: 16,
            linear_num_value_heads: 32,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            num_answer_codes: 255,
            rms_norm_eps: 1e-6,
            causal_full_attention: false,
        }
    }

    /// Exact text-only config of `ken-jo/QEV-2B` / `vllm-sr/d3-nano` (2.21B minus 0.33B vision = 1.88B text).
    pub fn qev_2b_text() -> Self {
        Self {
            vocab_size: 248_320,
            hidden_size: 2048,
            intermediate_size: 6144,
            num_hidden_layers: 24,
            full_attention_interval: 4,
            num_attention_heads: 8,
            num_key_value_heads: 2,
            head_dim: 256,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            linear_num_key_heads: 16,
            linear_num_value_heads: 16,
            linear_key_head_dim: 128,
            linear_value_head_dim: 128,
            linear_conv_kernel_dim: 4,
            num_answer_codes: 255,
            rms_norm_eps: 1e-6,
            causal_full_attention: false,
        }
    }

    pub fn tiny_test() -> Self {
        Self {
            vocab_size: 256,
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: 4, // 3 GDN + 1 FullAttn
            full_attention_interval: 4,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            partial_rotary_factor: 0.25,
            rope_theta: 10_000_000.0,
            linear_num_key_heads: 2,
            linear_num_value_heads: 4,
            linear_key_head_dim: 16,
            linear_value_head_dim: 16,
            linear_conv_kernel_dim: 4,
            num_answer_codes: 255,
            rms_norm_eps: 1e-6,
            causal_full_attention: true,
        }
    }

    pub fn is_full_attention(&self, layer_idx: usize) -> bool {
        (layer_idx + 1) % self.full_attention_interval == 0
    }

    pub fn gdn_conv_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim * 2
            + self.linear_num_value_heads * self.linear_value_head_dim
    }

    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f32) * self.partial_rotary_factor) as usize
    }
}

pub enum MixerBlock {
    Gdn {
        in_proj_qkv: T3xMatrix,
        in_proj_z: T3xMatrix,
        /// Optional fused `[in_proj_qkv; in_proj_z]` when sharing `source_scale`.
        qkv_z_fused: Option<T3xMatrix>,
        /// Tiny scalar gate matrices kept in dense FP32 (Ternix §III-B3: total < 12 MiB).
        in_proj_a: Vec<f32>,
        in_proj_b: Vec<f32>,
        conv_w: Vec<f32>,
        a_log: Vec<f32>,
        dt_bias: Vec<f32>,
        norm_w: Vec<f32>,
        out_proj: T3xMatrix,
    },
    FullAttn {
        /// Outputs interleaved Q and attn_output_gate (2 * n_q * head_dim).
        q_proj: T3xMatrix,
        k_proj: T3xMatrix,
        v_proj: T3xMatrix,
        /// Optional fused `[q_proj; k_proj; v_proj]` when sharing `source_scale`.
        qkv_fused: Option<T3xMatrix>,
        o_proj: T3xMatrix,
        q_norm: Vec<f32>,
        k_norm: Vec<f32>,
    },
}

pub struct Qwen35Block {
    pub input_norm: Vec<f32>,
    pub mixer: MixerBlock,
    pub post_norm: Vec<f32>,
    pub gate_proj: T3xMatrix,
    pub up_proj: T3xMatrix,
    pub down_proj: T3xMatrix,
}

#[derive(Clone)]
pub struct KvLayerCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub seq_len: usize,
}

/// Reusable fixed-prefix state snapshot across all 32 layers:
/// 24 fixed-size GDN states (~12 MiB on d3-mini) + 8 FullAttn KV caches.
/// Cloning takes ~0.1 ms, enabling 5x-8x speedup on AgentStacks L0 routing & multi-question scoring!
#[derive(Clone)]
pub struct D3PrefixSnapshot {
    pub prefix_len: usize,
    pub gdn_states: Vec<Option<GdnLayerState>>,
    pub kv_caches: Vec<Option<KvLayerCache>>,
}

impl D3PrefixSnapshot {
    pub fn empty(cfg: &Qwen35D3Config) -> Self {
        let mut gdn_states = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kv_caches = Vec::with_capacity(cfg.num_hidden_layers);
        let conv_dim = cfg.gdn_conv_dim();
        for l in 0..cfg.num_hidden_layers {
            if cfg.is_full_attention(l) {
                gdn_states.push(None);
                kv_caches.push(Some(KvLayerCache {
                    k: Vec::new(),
                    v: Vec::new(),
                    seq_len: 0,
                }));
            } else {
                gdn_states.push(Some(GdnLayerState::new(
                    cfg.linear_num_value_heads,
                    cfg.linear_key_head_dim,
                    cfg.linear_value_head_dim,
                    conv_dim,
                    cfg.linear_conv_kernel_dim,
                )));
                kv_caches.push(None);
            }
        }
        Self {
            prefix_len: 0,
            gdn_states,
            kv_caches,
        }
    }

    pub fn copy_from(&mut self, src: &Self) {
        self.prefix_len = src.prefix_len;
        for (dst, s) in self.gdn_states.iter_mut().zip(src.gdn_states.iter()) {
            if let (Some(d), Some(sv)) = (dst.as_mut(), s.as_ref()) {
                d.copy_from(sv);
            }
        }
        for (dst, s) in self.kv_caches.iter_mut().zip(src.kv_caches.iter()) {
            if let (Some(d), Some(sv)) = (dst.as_mut(), s.as_ref()) {
                d.k.clear();
                d.k.extend_from_slice(&sv.k);
                d.v.clear();
                d.v.extend_from_slice(&sv.v);
                d.seq_len = sv.seq_len;
            }
        }
    }

    pub fn byte_size(&self) -> usize {
        let mut bytes = 0usize;
        for g in &self.gdn_states {
            if let Some(st) = g {
                bytes += st.byte_size();
            }
        }
        for kv in &self.kv_caches {
            if let Some(c) = kv {
                bytes += (c.k.len() + c.v.len()) * 4;
            }
        }
        bytes
    }
}

pub struct Qwen35D3Model {
    pub cfg: Qwen35D3Config,
    pub embed_tokens: Q4RowTable,
    pub layers: Vec<Qwen35Block>,
    pub final_norm: Vec<f32>,
    /// 255-way answer-code readout matrix [255, hidden_size] in FP32 (~1.3-2.6 MiB).
    pub readout_w: Vec<f32>,
}

impl Qwen35D3Model {
    pub fn synthetic(cfg: Qwen35D3Config, seed: u64) -> Self {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let conv_dim = cfg.gdn_conv_dim();
        let v_dim_total = cfg.linear_num_value_heads * cfg.linear_value_head_dim;

        let synth_vocab = cfg.vocab_size.min(4096);
        let embed_tokens = Q4RowTable::random_synthetic(synth_vocab, h, seed);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let s = seed + 500 + (l as u64) * 29;
            let mixer = if cfg.is_full_attention(l) {
                let q_proj = T3xMatrix::random_synthetic(q_dim * 2, h, s + 1);
                let mut k_proj = T3xMatrix::random_synthetic(kv_dim, h, s + 2);
                let mut v_proj = T3xMatrix::random_synthetic(kv_dim, h, s + 3);
                k_proj.source_scale = q_proj.source_scale.clone();
                v_proj.source_scale = q_proj.source_scale.clone();
                let qkv_fused = T3xMatrix::try_concat_rows(&[&q_proj, &k_proj, &v_proj]);
                MixerBlock::FullAttn {
                    q_proj,
                    k_proj,
                    v_proj,
                    qkv_fused,
                    o_proj: T3xMatrix::random_synthetic(h, q_dim, s + 4),
                    q_norm: vec![1.0; cfg.head_dim],
                    k_norm: vec![1.0; cfg.head_dim],
                }
            } else {
                let in_proj_qkv = T3xMatrix::random_synthetic(conv_dim, h, s + 1);
                let mut in_proj_z = T3xMatrix::random_synthetic(v_dim_total, h, s + 2);
                in_proj_z.source_scale = in_proj_qkv.source_scale.clone();
                let qkv_z_fused = T3xMatrix::try_concat_rows(&[&in_proj_qkv, &in_proj_z]);
                MixerBlock::Gdn {
                    in_proj_qkv,
                    in_proj_z,
                    qkv_z_fused,
                    in_proj_a: vec![0.01f32; cfg.linear_num_value_heads * h],
                    in_proj_b: vec![0.01f32; cfg.linear_num_value_heads * h],
                    conv_w: vec![0.25f32; conv_dim * cfg.linear_conv_kernel_dim],
                    a_log: vec![-1.0f32; cfg.linear_num_value_heads],
                    dt_bias: vec![0.0f32; cfg.linear_num_value_heads],
                    norm_w: vec![1.0f32; cfg.linear_value_head_dim],
                    out_proj: T3xMatrix::random_synthetic(h, v_dim_total, s + 3),
                }
            };
            let gate_proj = T3xMatrix::random_synthetic(inter, h, s + 10);
            let mut up_proj = T3xMatrix::random_synthetic(inter, h, s + 11);
            up_proj.source_scale = gate_proj.source_scale.clone();
            layers.push(Qwen35Block {
                input_norm: vec![1.0; h],
                mixer,
                post_norm: vec![1.0; h],
                gate_proj,
                up_proj,
                down_proj: T3xMatrix::random_synthetic(h, inter, s + 12),
            });
        }

        let mut st = seed ^ 0xDEAD_BEEF_CAFE_0001;
        let mut readout_w = Vec::with_capacity(cfg.num_answer_codes * h);
        for _ in 0..(cfg.num_answer_codes * h) {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            let v = (((st >> 48) as i32 % 2001) - 1000) as f32 * 2e-5;
            readout_w.push(v);
        }
        Self {
            cfg,
            embed_tokens,
            layers,
            final_norm: vec![1.0; h],
            readout_w,
        }
    }

    pub fn load_t3x(path: &Path, cfg: Qwen35D3Config, verify_crc: bool) -> io::Result<Self> {
        let f = T3xFile::open(path)?;
        // Qwen3_5RMSNorm computes `norm(x) * (1.0 + weight)` (zero-initialized delta weight),
        // whereas Qwen3_5RMSNormGated (`linear_attn.norm`) computes `norm(x) * weight` directly.
        let load_rmsnorm_plus_one = |name: &str| -> io::Result<Vec<f32>> {
            let mut w = f.load_f32_vec(name, verify_crc)?;
            for v in &mut w {
                *v += 1.0;
            }
            Ok(w)
        };
        let prefix = if f.tensors.contains_key("model.language_model.embed_tokens.weight") {
            "model.language_model."
        } else if f.tensors.contains_key("language_model.embed_tokens.weight") {
            "language_model."
        } else if f.tensors.contains_key("model.embed_tokens.weight") {
            "model."
        } else {
            ""
        };
        let embed_tokens = f.load_q4_table_mmap(&format!("{prefix}embed_tokens.weight"))?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("{prefix}layers.{l}");
            let mixer = if cfg.is_full_attention(l) {
                let q_proj = f.load_t3x_matrix(&format!("{p}.self_attn.q_proj.weight"), verify_crc)?;
                let k_proj = f.load_t3x_matrix(&format!("{p}.self_attn.k_proj.weight"), verify_crc)?;
                let v_proj = f.load_t3x_matrix(&format!("{p}.self_attn.v_proj.weight"), verify_crc)?;
                let qkv_fused = T3xMatrix::try_concat_rows(&[&q_proj, &k_proj, &v_proj]);
                MixerBlock::FullAttn {
                    q_proj,
                    k_proj,
                    v_proj,
                    qkv_fused,
                    o_proj: f.load_t3x_matrix(&format!("{p}.self_attn.o_proj.weight"), verify_crc)?,
                    q_norm: load_rmsnorm_plus_one(&format!("{p}.self_attn.q_norm.weight"))?,
                    k_norm: load_rmsnorm_plus_one(&format!("{p}.self_attn.k_norm.weight"))?,
                }
            } else {
                let in_proj_qkv = f.load_t3x_matrix(&format!("{p}.linear_attn.in_proj_qkv.weight"), verify_crc)?;
                let in_proj_z = f.load_t3x_matrix(&format!("{p}.linear_attn.in_proj_z.weight"), verify_crc)?;
                let qkv_z_fused = T3xMatrix::try_concat_rows(&[&in_proj_qkv, &in_proj_z]);
                MixerBlock::Gdn {
                    in_proj_qkv,
                    in_proj_z,
                    qkv_z_fused,
                    in_proj_a: f.load_f32_vec(&format!("{p}.linear_attn.in_proj_a.weight"), verify_crc)?,
                    in_proj_b: f.load_f32_vec(&format!("{p}.linear_attn.in_proj_b.weight"), verify_crc)?,
                    conv_w: f.load_f32_vec(&format!("{p}.linear_attn.conv1d.weight"), verify_crc)?,
                    a_log: f.load_f32_vec(&format!("{p}.linear_attn.A_log"), verify_crc)?,
                    dt_bias: f.load_f32_vec(&format!("{p}.linear_attn.dt_bias"), verify_crc)?,
                    norm_w: f.load_f32_vec(&format!("{p}.linear_attn.norm.weight"), verify_crc)?,
                    out_proj: f.load_t3x_matrix(&format!("{p}.linear_attn.out_proj.weight"), verify_crc)?,
                }
            };
            layers.push(Qwen35Block {
                input_norm: load_rmsnorm_plus_one(&format!("{p}.input_layernorm.weight"))?,
                mixer,
                post_norm: load_rmsnorm_plus_one(&format!("{p}.post_attention_layernorm.weight"))?,
                gate_proj: f.load_t3x_matrix(&format!("{p}.mlp.gate_proj.weight"), verify_crc)?,
                up_proj: f.load_t3x_matrix(&format!("{p}.mlp.up_proj.weight"), verify_crc)?,
                down_proj: f.load_t3x_matrix(&format!("{p}.mlp.down_proj.weight"), verify_crc)?,
            });
        }
        let final_norm = load_rmsnorm_plus_one(&format!("{prefix}norm.weight"))?;
        let readout_w = f.load_f32_vec("readout.weight", verify_crc)?;

        Ok(Self {
            cfg,
            embed_tokens,
            layers,
            final_norm,
            readout_w,
        })
    }

    pub fn active_weight_bytes(&self) -> usize {
        let mut total = (self.final_norm.len() + self.readout_w.len()) * 4;
        for blk in &self.layers {
            total += blk.gate_proj.byte_size()
                + blk.up_proj.byte_size()
                + blk.down_proj.byte_size()
                + (blk.input_norm.len() + blk.post_norm.len()) * 4;
            match &blk.mixer {
                MixerBlock::Gdn {
                    in_proj_qkv,
                    in_proj_z,
                    qkv_z_fused: _,
                    in_proj_a,
                    in_proj_b,
                    conv_w,
                    a_log,
                    dt_bias,
                    norm_w,
                    out_proj,
                } => {
                    total += in_proj_qkv.byte_size()
                        + in_proj_z.byte_size()
                        + out_proj.byte_size()
                        + (in_proj_a.len()
                            + in_proj_b.len()
                            + conv_w.len()
                            + a_log.len()
                            + dt_bias.len()
                            + norm_w.len())
                            * 4;
                }
                MixerBlock::FullAttn {
                    q_proj,
                    k_proj,
                    v_proj,
                    qkv_fused: _,
                    o_proj,
                    q_norm,
                    k_norm,
                } => {
                    total += q_proj.byte_size()
                        + k_proj.byte_size()
                        + v_proj.byte_size()
                        + o_proj.byte_size()
                        + (q_norm.len() + k_norm.len()) * 4;
                }
            }
        }
        total
    }

    /// Run `token_ids` forward updating `snapshot` in place, returning the last-token normalized hidden state.
    pub fn forward_incremental(
        &self,
        token_ids: &[u32],
        snapshot: &mut D3PrefixSnapshot,
        pool: &SpinBarrierPool,
    ) -> Vec<f32> {
        let nt = token_ids.len();
        assert!(nt > 0);
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let q_dim = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let conv_dim = self.cfg.gdn_conv_dim();
        let v_dim_total = self.cfg.linear_num_value_heads * self.cfg.linear_value_head_dim;
        let past_len = snapshot.prefix_len;

        let mut hidden = vec![0.0f32; nt * h];
        for (t, &id) in token_ids.iter().enumerate() {
            self.embed_tokens.lookup(id, &mut hidden[t * h..(t + 1) * h]);
        }

        let mut norm_buf = vec![0.0f32; nt * h];
        let mut proj_out = vec![0.0f32; nt * h];
        let mut mlp_act = vec![0.0f32; nt * inter];

        let mut gdn_qkv = vec![0.0f32; nt * conv_dim];
        let mut gdn_z = vec![0.0f32; nt * v_dim_total];
        let mut gdn_a = vec![0.0f32; nt * self.cfg.linear_num_value_heads];
        let mut gdn_b = vec![0.0f32; nt * self.cfg.linear_num_value_heads];
        let mut gdn_out = vec![0.0f32; nt * v_dim_total];

        let mut q_and_gate = vec![0.0f32; nt * q_dim * 2];
        let mut q = vec![0.0f32; nt * q_dim];
        let mut q_gate = vec![0.0f32; nt * q_dim];
        let mut k = vec![0.0f32; nt * kv_dim];
        let mut v = vec![0.0f32; nt * kv_dim];
        let mut attn_out = vec![0.0f32; nt * q_dim];

        for (l, blk) in self.layers.iter().enumerate() {
            rmsnorm_rows_par(
                &hidden,
                &blk.input_norm,
                nt,
                h,
                self.cfg.rms_norm_eps,
                &mut norm_buf,
                pool,
            );

            match &blk.mixer {
                MixerBlock::Gdn {
                    in_proj_qkv,
                    in_proj_z,
                    qkv_z_fused,
                    in_proj_a,
                    in_proj_b,
                    conv_w,
                    a_log,
                    dt_bias,
                    norm_w,
                    out_proj,
                } => {
                    if let Some(fused) = qkv_z_fused {
                        gemm_t3x_split2(
                            fused,
                            conv_dim,
                            v_dim_total,
                            &norm_buf,
                            nt,
                            &mut gdn_qkv,
                            &mut gdn_z,
                            pool,
                        );
                    } else {
                        gemm_t3x(in_proj_qkv, &norm_buf, nt, &mut gdn_qkv, pool);
                        gemm_t3x(in_proj_z, &norm_buf, nt, &mut gdn_z, pool);
                    }
                    dense_matmul_f32_par(
                        in_proj_a,
                        None,
                        self.cfg.linear_num_value_heads,
                        h,
                        &norm_buf,
                        nt,
                        &mut gdn_a,
                        pool,
                    );
                    dense_matmul_f32_par(
                        in_proj_b,
                        None,
                        self.cfg.linear_num_value_heads,
                        h,
                        &norm_buf,
                        nt,
                        &mut gdn_b,
                        pool,
                    );
                    let st = snapshot.gdn_states[l]
                        .as_mut()
                        .expect("GDN state slot missing");
                    gdn_recurrent_step(
                        &gdn_qkv,
                        &gdn_z,
                        &gdn_a,
                        &gdn_b,
                        conv_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        nt,
                        self.cfg.linear_num_key_heads,
                        self.cfg.linear_num_value_heads,
                        self.cfg.linear_key_head_dim,
                        self.cfg.linear_value_head_dim,
                        self.cfg.rms_norm_eps,
                        st,
                        &mut gdn_out,
                        pool,
                    );
                    gemm_t3x(out_proj, &gdn_out, nt, &mut proj_out, pool);
                }
                MixerBlock::FullAttn {
                    q_proj,
                    k_proj,
                    v_proj,
                    qkv_fused,
                    o_proj,
                    q_norm,
                    k_norm,
                } => {
                    if let Some(fused) = qkv_fused {
                        gemm_t3x_split3(
                            fused,
                            q_dim * 2,
                            kv_dim,
                            kv_dim,
                            &norm_buf,
                            nt,
                            &mut q_and_gate,
                            &mut k,
                            &mut v,
                            pool,
                        );
                    } else {
                        gemm_t3x(q_proj, &norm_buf, nt, &mut q_and_gate, pool);
                        gemm_t3x(k_proj, &norm_buf, nt, &mut k, pool);
                        gemm_t3x(v_proj, &norm_buf, nt, &mut v, pool);
                    }
                    // Split per-head interleaved [Q, gate] (Qwen3.5 attn_output_gate layout)
                    let hd = self.cfg.head_dim;
                    let nq = self.cfg.num_attention_heads;
                    for t in 0..nt {
                        for head in 0..nq {
                            let src_q = t * q_dim * 2 + head * hd * 2;
                            let dst = t * q_dim + head * hd;
                            q[dst..dst + hd].copy_from_slice(&q_and_gate[src_q..src_q + hd]);
                            q_gate[dst..dst + hd]
                                .copy_from_slice(&q_and_gate[src_q + hd..src_q + 2 * hd]);
                        }
                    }

                    rmsnorm_heads_inplace(
                        &mut q,
                        q_norm,
                        nt,
                        nq,
                        hd,
                        self.cfg.rms_norm_eps,
                    );
                    rmsnorm_heads_inplace(
                        &mut k,
                        k_norm,
                        nt,
                        self.cfg.num_key_value_heads,
                        hd,
                        self.cfg.rms_norm_eps,
                    );
                    let rdim = self.cfg.rotary_dim();
                    rope_inplace(&mut q, nt, past_len, nq, hd, rdim, self.cfg.rope_theta);
                    rope_inplace(
                        &mut k,
                        nt,
                        past_len,
                        self.cfg.num_key_value_heads,
                        hd,
                        rdim,
                        self.cfg.rope_theta,
                    );

                    let kv = snapshot.kv_caches[l]
                        .as_mut()
                        .expect("KV cache slot missing");
                    kv.k.extend_from_slice(&k);
                    kv.v.extend_from_slice(&v);
                    kv.seq_len += nt;

                    // Official d3-mini/d3-nano uses bidirectional FullAttn (`noncausal_full_attention`)
                    // when scoring a full prompt (past_len == 0); causal when incrementally extending a snapshot.
                    let attn_causal = self.cfg.causal_full_attention || past_len > 0;
                    gqa_attention(
                        &q,
                        &kv.k,
                        &kv.v,
                        Some(&q_gate),
                        nt,
                        past_len,
                        nq,
                        self.cfg.num_key_value_heads,
                        hd,
                        attn_causal,
                        &mut attn_out,
                        pool,
                    );
                    gemm_t3x(o_proj, &attn_out, nt, &mut proj_out, pool);
                }
            }

            add_inplace_par(&mut hidden, &proj_out, pool);

            rmsnorm_rows_par(
                &hidden,
                &blk.post_norm,
                nt,
                h,
                self.cfg.rms_norm_eps,
                &mut norm_buf,
                pool,
            );
            gemm_t3x_swiglu(&blk.gate_proj, &blk.up_proj, &norm_buf, nt, &mut mlp_act, pool);
            gemm_t3x(&blk.down_proj, &mlp_act, nt, &mut proj_out, pool);
            add_inplace_par(&mut hidden, &proj_out, pool);
        }

        snapshot.prefix_len += nt;
        let last_raw = &hidden[(nt - 1) * h..nt * h];
        let mut last_norm = vec![0.0f32; h];
        rmsnorm_rows(
            last_raw,
            &self.final_norm,
            1,
            h,
            self.cfg.rms_norm_eps,
            &mut last_norm,
        );
        last_norm
    }

    pub fn prefill_prefix(&self, prefix_ids: &[u32], pool: &SpinBarrierPool) -> D3PrefixSnapshot {
        let mut snap = D3PrefixSnapshot::empty(&self.cfg);
        let _ = self.forward_incremental(prefix_ids, &mut snap, pool);
        snap
    }

    /// Score valid option codes `[0..num_answer_codes)` using 255-way FP32 readout + softmax.
    pub fn readout_probs(&self, last_hidden: &[f32], valid_codes: &[usize]) -> Vec<f32> {
        let h = self.cfg.hidden_size;
        let mut logits = Vec::with_capacity(valid_codes.len());
        let mut max_l = f32::NEG_INFINITY;
        for &code in valid_codes {
            assert!(code < self.cfg.num_answer_codes, "code index out of bounds");
            let w_row = &self.readout_w[code * h..(code + 1) * h];
            let sum = dot_f32(last_hidden, w_row);
            if sum > max_l {
                max_l = sum;
            }
            logits.push(sum);
        }
        let mut denom = 0.0f32;
        for l in &mut logits {
            *l = (*l - max_l).exp();
            denom += *l;
        }
        let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
        for l in &mut logits {
            *l *= inv;
        }
        logits
    }

    /// Single-shot System-1 decision using a caller-owned reusable `work_buf` snapshot
    /// to avoid Linux glibc `mmap`/`munmap` page-fault overhead (~15-25 ms on 48 MiB GDN state).
    pub fn decide_with_snapshot_buf(
        &self,
        prefix: Option<&D3PrefixSnapshot>,
        work_buf: &mut D3PrefixSnapshot,
        token_ids: &[u32],
        valid_codes: &[usize],
        pool: &SpinBarrierPool,
    ) -> Vec<f32> {
        match prefix {
            Some(p) => work_buf.copy_from(p),
            None => {
                work_buf.prefix_len = 0;
                for st in work_buf.gdn_states.iter_mut().flatten() {
                    st.s_mem.fill(0.0);
                    st.conv_hist.fill(0.0);
                }
                for kv in work_buf.kv_caches.iter_mut().flatten() {
                    kv.k.clear();
                    kv.v.clear();
                    kv.seq_len = 0;
                }
            }
        }
        let last_h = self.forward_incremental(token_ids, work_buf, pool);
        self.readout_probs(&last_h, valid_codes)
    }

    /// Single-shot System-1 decision from an optional reusable `D3PrefixSnapshot`.
    pub fn decide_with_snapshot(
        &self,
        prefix: Option<&D3PrefixSnapshot>,
        token_ids: &[u32],
        valid_codes: &[usize],
        pool: &SpinBarrierPool,
    ) -> Vec<f32> {
        let mut snap = match prefix {
            Some(p) => p.clone(),
            None => D3PrefixSnapshot::empty(&self.cfg),
        };
        let last_h = self.forward_incremental(token_ids, &mut snap, pool);
        self.readout_probs(&last_h, valid_codes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn d3_prefix_snapshot_matches_full_forward_exact() {
        let pool = SpinBarrierPool::new_p_cores(Some(2));
        let model = Qwen35D3Model::synthetic(Qwen35D3Config::tiny_test(), 13);
        let full_ids: Vec<u32> = (0..12).map(|i| (i * 11 + 3) % 200).collect();
        let codes = [0usize, 1, 2, 3];

        let p_full = model.decide_with_snapshot(None, &full_ids, &codes, &pool);
        let snap = model.prefill_prefix(&full_ids[..8], &pool);
        let p_inc = model.decide_with_snapshot(Some(&snap), &full_ids[8..], &codes, &pool);

        let sum: f32 = p_inc.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        for i in 0..codes.len() {
            assert!(
                (p_full[i] - p_inc[i]).abs() < 1e-5,
                "prob mismatch at {i}: full={} inc={}",
                p_full[i],
                p_inc[i]
            );
        }
    }
}
