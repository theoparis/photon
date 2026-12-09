//! Bottom-up hierarchical encoder: context chunker + context encoder.

use burn_tensor::{Device, FloatDType, Tensor};

use crate::{
    attention::KvCache,
    block::{TransformerBlock, run_blocks, run_blocks_batched, run_blocks_cached},
    config::{ChunkerKind, LevelConfig},
    layers::{Linear, RmsNorm, RotaryEmbedding},
};

/// Maps a chunk of `C_l` fine states to one coarse summary.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum Chunker {
    /// Concatenate and keep the wide vector.
    Concat,
    /// Normalize the concatenation, then project.
    Linear { linear: Linear, norm: RmsNorm },
}

impl Chunker {
    /// Cast chunker weights to `dtype`.
    pub fn cast(self, dtype: FloatDType) -> Self {
        match self {
            Chunker::Concat => Chunker::Concat,
            Chunker::Linear { linear, norm } => Chunker::Linear {
                linear: linear.cast(dtype),
                norm: norm.cast(dtype),
            },
        }
    }

    /// Apply the chunker to `[units * chunk_len, in_dim]`.
    pub fn forward(&self, x: Tensor<2>, chunk_len: usize, out_dim: usize) -> Tensor<2> {
        let [rows, in_dim] = x.dims();
        assert_eq!(rows % chunk_len, 0, "sequence not divisible by chunk_len");
        let chunks = rows / chunk_len;
        let x = x.reshape([chunks, chunk_len * in_dim]);
        match self {
            Chunker::Concat => {
                assert_eq!(chunk_len * in_dim, out_dim, "concat chunker width mismatch");
                x
            }
            Chunker::Linear { linear, norm } => linear.forward(norm.forward(x)),
        }
    }

    /// Apply the chunker to `[batch, units * chunk_len, in_dim]`, returning
    /// `[batch, units, out_dim]`.
    pub fn forward_batched(&self, x: Tensor<3>, chunk_len: usize, out_dim: usize) -> Tensor<3> {
        let [batch, rows, in_dim] = x.dims();
        assert_eq!(rows % chunk_len, 0, "sequence not divisible by chunk_len");
        let chunks = rows / chunk_len;
        self.forward(x.reshape([batch * rows, in_dim]), chunk_len, out_dim)
            .reshape([batch, chunks, out_dim])
    }
}

/// KV caches for one encoder level, plus the number of encoded positions.
#[derive(Debug, Clone)]
pub struct EncoderCache {
    caches: Vec<KvCache>,
    offset: usize,
}

impl EncoderCache {
    /// Number of summaries already encoded.
    pub fn offset(&self) -> usize {
        self.offset
    }
}

/// One encoder stage `E^(l) = F^(l) ∘ C^(l)`.
#[derive(Debug, Clone)]
pub struct EncoderLevel {
    pub chunk_len: usize,
    pub in_dim: usize,
    pub out_dim: usize,
    pub chunker: Chunker,
    pub blocks: Vec<TransformerBlock>,
    pub rope: RotaryEmbedding,
}

impl EncoderLevel {
    /// Build a level. `max_units` sizes the RoPE table.
    pub fn new(
        cfg: &LevelConfig,
        prev_hidden: usize,
        max_units: usize,
        norm_eps: f64,
        device: &Device,
    ) -> Self {
        let chunker = match cfg.chunker {
            ChunkerKind::Concat => Chunker::Concat,
            ChunkerKind::Linear => Chunker::Linear {
                linear: Linear::new(cfg.chunk_len * prev_hidden, cfg.hidden, device),
                norm: RmsNorm::new(cfg.chunk_len * prev_hidden, norm_eps, device),
            },
        };
        let head_dim = cfg.head_dim_for(cfg.hidden);
        let blocks = (0..cfg.encoder_layers)
            .map(|_| {
                let mut block = TransformerBlock::with_gqa(
                    cfg.hidden,
                    cfg.heads,
                    cfg.kv_heads(),
                    head_dim,
                    cfg.ffn_hidden(),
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
            chunk_len: cfg.chunk_len,
            in_dim: prev_hidden,
            out_dim: cfg.hidden,
            chunker,
            blocks,
            rope: RotaryEmbedding::with_rotary_dim(
                head_dim,
                cfg.rope_dim_for(head_dim),
                max_units,
                cfg.rope_theta,
                device,
            ),
        }
    }

    /// Cast all level weights and RoPE tables to `dtype`.
    pub fn cast(self, dtype: FloatDType) -> Self {
        Self {
            chunk_len: self.chunk_len,
            in_dim: self.in_dim,
            out_dim: self.out_dim,
            chunker: self.chunker.cast(dtype),
            blocks: self.blocks.into_iter().map(|b| b.cast(dtype)).collect(),
            rope: self.rope.cast(dtype),
        }
    }

    /// Compress `[M_{l-1}, D_{l-1}]` into `[M_l, D_l]`.
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let x = self.chunker.forward(x, self.chunk_len, self.out_dim);
        run_blocks(&self.blocks, x, &self.rope, 0)
    }

    /// Compress `[batch, M_{l-1}, D_{l-1}]` into `[batch, M_l, D_l]`.
    pub fn forward_batched(&self, x: Tensor<3>) -> Tensor<3> {
        let x = self
            .chunker
            .forward_batched(x, self.chunk_len, self.out_dim);
        run_blocks_batched(&self.blocks, x, &self.rope, 0)
    }

    /// Fresh KV caches for the context encoder.
    pub fn new_cache(&self) -> EncoderCache {
        EncoderCache {
            caches: vec![KvCache::new(); self.blocks.len()],
            offset: 0,
        }
    }

    /// Contextualize chunk summaries, reusing and extending `cache`.
    ///
    /// `summaries` holds only the new rows; the returned states correspond to
    /// those rows.
    pub fn encode_summaries_cached(
        &self,
        summaries: Tensor<2>,
        cache: &mut EncoderCache,
    ) -> Tensor<2> {
        let seq = summaries.dims()[0];
        let out = run_blocks_cached(
            &self.blocks,
            summaries,
            &self.rope,
            cache.offset,
            &mut cache.caches,
        );
        cache.offset += seq;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::LevelConfig;

    #[test]
    fn concat_chunker_groups_rows() {
        let device = crate::test_device();
        let chunker = Chunker::Concat;
        let x = Tensor::<2>::from_floats([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]], &device);
        let y = chunker.forward(x, 2, 4);
        let values: Vec<f32> = y.into_data().try_to_vec::<f32>().unwrap();
        assert_eq!(values, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn encoder_level_shapes() {
        let device = crate::test_device();
        let mut cfg = LevelConfig::new(2, 8, 2, 1, ChunkerKind::Concat);
        cfg.encoder_layers = 2;
        let level = EncoderLevel::new(&cfg, 4, 8, 1e-5, &device);
        let x = Tensor::<2>::zeros([8, 4], &device);
        assert_eq!(level.forward(x).dims(), [4, 8]);
    }
}
