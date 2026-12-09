//! Top-down hierarchical decoder: context converter + local causal decoder.

use burn_tensor::{Device, FloatDType, Tensor};

use crate::{
    attention::KvCache,
    block::{TransformerBlock, run_blocks, run_blocks_batched, run_blocks_cached},
    config::LevelConfig,
    layers::{Linear, RotaryEmbedding},
};

/// Expands one level-`l` latent into `R_l` conditioning vectors of width
/// `D_{l-1}`.
#[derive(Debug, Clone)]
pub struct ContextConverter {
    pub linear: Linear,
    pub rank: usize,
    pub out_dim: usize,
}

impl ContextConverter {
    /// Build the converter.
    pub fn new(cfg: &LevelConfig, out_dim: usize, device: &Device) -> Self {
        Self {
            linear: Linear::new(cfg.hidden, cfg.converter_rank * out_dim, device),
            rank: cfg.converter_rank,
            out_dim,
        }
    }

    /// Cast converter weights to `dtype`.
    pub fn cast(self, dtype: FloatDType) -> Self {
        Self {
            linear: self.linear.cast(dtype),
            rank: self.rank,
            out_dim: self.out_dim,
        }
    }

    /// `[units, D_l] -> [units, R_l, D_{l-1}]`.
    pub fn forward(&self, x: Tensor<2>) -> Tensor<3> {
        let units = x.dims()[0];
        self.linear
            .forward(x)
            .reshape([units, self.rank, self.out_dim])
    }

    /// `[batch, units, D_l] -> [batch, units, R_l, D_{l-1}]`.
    pub fn forward_batched(&self, x: Tensor<3>) -> Tensor<4> {
        let [batch, units, _] = x.dims();
        self.linear
            .forward_3d(x)
            .reshape([batch, units, self.rank, self.out_dim])
    }
}

/// The chunk-local causal decoder `G^(l)`.
///
/// It is a next-state predictor: given `[prefix; x_0, ..., x_{j-1}]`, the
/// output at position `R_l + j - 1` predicts `x_j`. During teacher forcing we
/// feed the whole chunk and read the `C_l` predictions starting at `R_l - 1`.
#[derive(Debug, Clone)]
pub struct LocalContextDecoder {
    pub rank: usize,
    pub chunk_len: usize,
    pub dim: usize,
    pub blocks: Vec<TransformerBlock>,
    pub out_proj: Linear,
    pub rope: RotaryEmbedding,
}

/// Incremental state of one chunk in the local decoder.
#[derive(Debug, Clone)]
pub struct LocalDecoderCache {
    caches: Vec<KvCache>,
    offset: usize,
    /// Prediction for the next state, from the latest position.
    pub last: Tensor<1>,
}

impl LocalContextDecoder {
    /// Build the decoder.
    pub fn new(
        cfg: &LevelConfig,
        out_dim: usize,
        max_seq: usize,
        norm_eps: f64,
        device: &Device,
    ) -> Self {
        let head_dim = cfg.head_dim_for(out_dim);
        assert!(head_dim > 0, "head width must be non-zero");
        let blocks = (0..cfg.decoder_layers)
            .map(|_| {
                let mut block = TransformerBlock::with_gqa(
                    out_dim,
                    cfg.heads,
                    cfg.kv_heads(),
                    head_dim,
                    cfg.decoder_ffn_hidden(out_dim),
                    norm_eps,
                    device,
                );
                if cfg.qk_norm {
                    block.attn.enable_qk_norm(norm_eps, device);
                }
                if cfg.attn_gate {
                    block.attn.enable_gate(device);
                }
                block
            })
            .collect();
        Self {
            rank: cfg.converter_rank,
            chunk_len: cfg.chunk_len,
            dim: out_dim,
            blocks,
            out_proj: Linear::new(out_dim, out_dim, device),
            rope: RotaryEmbedding::with_rotary_dim(
                head_dim,
                cfg.rope_dim_for(head_dim),
                max_seq,
                cfg.rope_theta,
                device,
            ),
        }
    }

    /// Cast all local decoder weights and RoPE tables to `dtype`.
    pub fn cast(self, dtype: FloatDType) -> Self {
        Self {
            rank: self.rank,
            chunk_len: self.chunk_len,
            dim: self.dim,
            blocks: self.blocks.into_iter().map(|b| b.cast(dtype)).collect(),
            out_proj: self.out_proj.cast(dtype),
            rope: self.rope.cast(dtype),
        }
    }

    /// Teacher-forced reconstruction of `[units * C_l, dim]` targets.
    ///
    /// `prefix` is `[units, R_l, dim]` and `targets` is `[units * C_l, dim]`.
    /// Returns the reconstructed targets with the same shape.
    pub fn forward_teacher(&self, prefix: Tensor<3>, targets: Tensor<2>) -> Tensor<2> {
        let [units, rank, dim] = prefix.dims();
        let [rows, target_dim] = targets.dims();
        self.forward_teacher_batched(
            prefix.reshape([1, units, rank, dim]),
            targets.reshape([1, rows, target_dim]),
        )
        .squeeze_dim::<2>(0)
    }

    /// Batched teacher-forced reconstruction of `[batch, units * C_l, dim]` targets.
    ///
    /// `prefix` is `[batch, units, R_l, dim]` and `targets` is `[batch, units * C_l, dim]`.
    /// Collapses `batch * units` into one batched attention pass instead of looping
    /// over chunks.
    pub fn forward_teacher_batched(&self, prefix: Tensor<4>, targets: Tensor<3>) -> Tensor<3> {
        let [batch, units, rank, dim] = prefix.dims();
        assert_eq!(rank, self.rank);
        assert_eq!(dim, self.dim);
        let [t_batch, rows, target_dim] = targets.dims();
        assert_eq!(t_batch, batch);
        assert_eq!(target_dim, self.dim);
        assert_eq!(rows, units * self.chunk_len);

        let targets = targets.to_device(&prefix.device());
        let targets = if targets.dtype() == prefix.dtype() {
            targets
        } else {
            targets.cast(FloatDType::from(prefix.dtype()))
        };
        let total_units = batch * units;
        let prefix = prefix.reshape([total_units, self.rank, self.dim]);
        let targets = targets.reshape([total_units, self.chunk_len, self.dim]);
        let seq = if self.chunk_len > 1 {
            let target_in = targets.narrow(1, 0, self.chunk_len - 1);
            Tensor::cat(vec![prefix, target_in], 1)
        } else {
            prefix
        };
        let y = run_blocks_batched(&self.blocks, seq, &self.rope, 0);
        // Position R-1 predicts x_0, ..., position R+C-2 predicts x_{C-1}.
        let pred = y
            .narrow(1, self.rank - 1, self.chunk_len)
            .reshape([batch, rows, self.dim]);
        self.out_proj.forward_3d(pred)
    }

    /// One autoregressive step: predict the next state from the prefix and the
    /// states decoded so far.
    ///
    /// `decoded` holds `j < C_l` previously produced states. Returns `[dim]`.
    pub fn step(&self, prefix: &Tensor<2>, decoded: &[Tensor<1>]) -> Tensor<1> {
        assert!(decoded.len() < self.chunk_len, "chunk is already complete");
        let seq = if decoded.is_empty() {
            prefix.clone()
        } else {
            let past = Tensor::stack(decoded.to_vec(), 0).to_device(&prefix.device());
            Tensor::cat(vec![prefix.clone(), past], 0)
        };
        let last = seq.dims()[0] - 1;
        let y = run_blocks(&self.blocks, seq, &self.rope, 0);
        self.out_proj
            .forward(y.narrow(0, last, 1))
            .squeeze_dim::<1>(0)
    }

    /// Prefill the chunk prefix and return the state for the first step.
    pub fn start(&self, prefix: &Tensor<2>) -> LocalDecoderCache {
        assert_eq!(prefix.dims()[0], self.rank, "prefix must hold R_l vectors");
        let mut caches = vec![KvCache::new(); self.blocks.len()];
        let out = run_blocks_cached(&self.blocks, prefix.clone(), &self.rope, 0, &mut caches);
        let last = out.narrow(0, self.rank - 1, 1);
        let last = self.out_proj.forward(last).squeeze_dim::<1>(0);
        LocalDecoderCache {
            caches,
            offset: self.rank,
            last,
        }
    }

    /// Feed one state and return the prediction for the following state.
    pub fn step_cached(&self, cache: &mut LocalDecoderCache, input: Tensor<1>) -> Tensor<1> {
        let offset = cache.offset;
        let out = run_blocks_cached(
            &self.blocks,
            input.unsqueeze_dim::<2>(0),
            &self.rope,
            offset,
            &mut cache.caches,
        );
        cache.offset += 1;
        let last = self.out_proj.forward(out).squeeze_dim::<1>(0);
        cache.last = last.clone();
        last
    }
}

/// One decoder stage `D^(l) = G^(l) ∘ U^(l)`.
#[derive(Debug, Clone)]
pub struct DecoderLevel {
    pub converter: ContextConverter,
    pub local: LocalContextDecoder,
}

impl DecoderLevel {
    /// Build the level.
    pub fn new(
        cfg: &LevelConfig,
        out_dim: usize,
        max_seq: usize,
        norm_eps: f64,
        device: &Device,
    ) -> Self {
        Self {
            converter: ContextConverter::new(cfg, out_dim, device),
            local: LocalContextDecoder::new(cfg, out_dim, max_seq, norm_eps, device),
        }
    }

    /// Cast converter and local decoder weights to `dtype`.
    pub fn cast(self, dtype: FloatDType) -> Self {
        Self {
            converter: self.converter.cast(dtype),
            local: self.local.cast(dtype),
        }
    }

    /// Teacher-forced reconstruction.
    pub fn forward_teacher(&self, prev_latents: Tensor<2>, targets: Tensor<2>) -> Tensor<2> {
        let prefix = self.converter.forward(prev_latents);
        self.local.forward_teacher(prefix, targets)
    }

    /// Batched teacher-forced reconstruction.
    pub fn forward_teacher_batched(
        &self,
        prev_latents: Tensor<3>,
        targets: Tensor<3>,
    ) -> Tensor<3> {
        let prefix = self.converter.forward_batched(prev_latents);
        self.local.forward_teacher_batched(prefix, targets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ChunkerKind, LevelConfig};

    fn level(dim: usize, rank: usize, chunk: usize) -> LevelConfig {
        let mut cfg = LevelConfig::new(chunk, dim, 2, rank, ChunkerKind::Linear);
        cfg.ffn_mult = 2;
        cfg
    }

    #[test]
    fn converter_shape() {
        let device = crate::test_device();
        let cfg = level(8, 3, 2);
        let conv = ContextConverter::new(&cfg, 4, &device);
        let u = conv.forward(Tensor::<2>::zeros([5, 8], &device));
        assert_eq!(u.dims(), [5, 3, 4]);
    }

    #[test]
    fn local_decoder_teacher_shape() {
        let device = crate::test_device();
        let cfg = level(8, 3, 2);
        let dec = LocalContextDecoder::new(&cfg, 4, 16, 1e-5, &device);
        let prefix = Tensor::<3>::zeros([5, 3, 4], &device);
        let targets = Tensor::<2>::zeros([10, 4], &device);
        assert_eq!(dec.forward_teacher(prefix, targets).dims(), [10, 4]);
    }

    #[test]
    fn generation_step_matches_teacher_forcing() {
        let device = crate::test_device();
        let cfg = level(8, 2, 3);
        let dec = LocalContextDecoder::new(&cfg, 4, 16, 1e-5, &device);
        let prefix = Tensor::<3>::random([1, 2, 4], burn_tensor::Distribution::Default, &device);
        let targets = Tensor::<2>::random([3, 4], burn_tensor::Distribution::Default, &device);

        let full: Vec<f32> = dec
            .forward_teacher(prefix.clone(), targets.clone())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let prefix2 = prefix.squeeze_dim::<2>(0);
        let mut decoded: Vec<Tensor<1>> = Vec::new();
        for j in 0..3 {
            let pred = dec.step(&prefix2, &decoded);
            let got: Vec<f32> = pred.clone().into_data().try_to_vec::<f32>().unwrap();
            for d in 0..4 {
                assert!(
                    (full[j * 4 + d] - got[d]).abs() < 1e-5,
                    "step {j} dim {d}: {} vs {}",
                    full[j * 4 + d],
                    got[d]
                );
            }
            // Teacher forcing feeds the ground-truth prefix, not the prediction.
            decoded.push(targets.clone().narrow(0, j, 1).squeeze_dim::<1>(0));
        }
    }

    #[test]
    fn cached_steps_match_teacher_forcing() {
        let device = crate::test_device();
        let cfg = level(8, 2, 3);
        let dec = LocalContextDecoder::new(&cfg, 4, 16, 1e-5, &device);
        let prefix = Tensor::<3>::random([1, 2, 4], burn_tensor::Distribution::Default, &device);
        let targets = Tensor::<2>::random([3, 4], burn_tensor::Distribution::Default, &device);

        let full: Vec<f32> = dec
            .forward_teacher(prefix.clone(), targets.clone())
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();

        let prefix = prefix.squeeze_dim::<2>(0);
        let mut cache = dec.start(&prefix);
        for j in 0..3 {
            let got: Vec<f32> = cache.last.clone().into_data().try_to_vec::<f32>().unwrap();
            for d in 0..4 {
                assert!(
                    (full[j * 4 + d] - got[d]).abs() < 1e-5,
                    "cached step {j} dim {d}: {} vs {}",
                    full[j * 4 + d],
                    got[d]
                );
            }
            if j + 1 < 3 {
                let input = targets.clone().narrow(0, j, 1).squeeze_dim::<1>(0);
                dec.step_cached(&mut cache, input);
            }
        }
    }
}
