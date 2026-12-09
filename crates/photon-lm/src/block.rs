//! Pre-norm Transformer block shared by the context encoder and local decoder.

use burn_tensor::{Device, FloatDType, Tensor};

use crate::{
    attention::{KvCache, MultiHeadAttention},
    layers::{FeedForward, RmsNorm, RotaryEmbedding},
};

/// A LLaMA-style pre-norm block: attention then SwiGLU feed-forward.
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    pub attn_norm: RmsNorm,
    pub attn: MultiHeadAttention,
    pub ffn_norm: RmsNorm,
    pub ffn: FeedForward,
}

impl TransformerBlock {
    /// Build a block of width `dim` with plain multi-head attention.
    pub fn new(dim: usize, heads: usize, ffn_hidden: usize, eps: f64, device: &Device) -> Self {
        Self::with_gqa(dim, heads, heads, dim / heads, ffn_hidden, eps, device)
    }

    /// Build a block with grouped-query attention and an explicit head width.
    pub fn with_gqa(
        dim: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        ffn_hidden: usize,
        eps: f64,
        device: &Device,
    ) -> Self {
        Self {
            attn_norm: RmsNorm::new(dim, eps, device),
            attn: MultiHeadAttention::with_gqa(dim, heads, kv_heads, head_dim, device),
            ffn_norm: RmsNorm::new(dim, eps, device),
            ffn: FeedForward::new(dim, ffn_hidden, device),
        }
    }

    /// Cast all block weights to `dtype`.
    pub fn cast(self, dtype: FloatDType) -> Self {
        Self {
            attn_norm: self.attn_norm.cast(dtype),
            attn: self.attn.cast(dtype),
            ffn_norm: self.ffn_norm.cast(dtype),
            ffn: self.ffn.cast(dtype),
        }
    }

    /// Apply the block. Attention is causal over `[seq, dim]`.
    pub fn forward(&self, x: Tensor<2>, rope: &RotaryEmbedding, rope_offset: usize) -> Tensor<2> {
        self.forward_cached(x, rope, rope_offset, &mut KvCache::new())
    }

    /// Apply the block with a persistent attention KV cache.
    pub fn forward_cached(
        &self,
        x: Tensor<2>,
        rope: &RotaryEmbedding,
        rope_offset: usize,
        cache: &mut KvCache,
    ) -> Tensor<2> {
        let dev = self.attn_norm.gamma.device();
        let x = if x.device() == dev {
            x
        } else {
            x.to_device(&dev)
        };
        let x = if x.dtype() == self.attn_norm.gamma.dtype() {
            x
        } else {
            x.cast(FloatDType::from(self.attn_norm.gamma.dtype()))
        };
        let attn =
            self.attn
                .forward_cached(self.attn_norm.forward(x.clone()), rope, rope_offset, cache);
        let x = x.add(attn);
        let ffn = self.ffn.forward(self.ffn_norm.forward(x.clone()));
        x.add(ffn)
    }

    /// Apply the block to a batch `[batch, seq, dim]` (causal, uncached).
    pub fn forward_batched(
        &self,
        x: Tensor<3>,
        rope: &RotaryEmbedding,
        rope_offset: usize,
    ) -> Tensor<3> {
        let dev = self.attn_norm.gamma.device();
        let x = if x.device() == dev {
            x
        } else {
            x.to_device(&dev)
        };
        let x = if x.dtype() == self.attn_norm.gamma.dtype() {
            x
        } else {
            x.cast(FloatDType::from(self.attn_norm.gamma.dtype()))
        };
        let attn =
            self.attn
                .forward_batched(self.attn_norm.forward_3d(x.clone()), rope, rope_offset);
        let x = x.add(attn);
        let ffn = self.ffn.forward_3d(self.ffn_norm.forward_3d(x.clone()));
        x.add(ffn)
    }
}

/// Run a stack of blocks.
pub fn run_blocks(
    blocks: &[TransformerBlock],
    x: Tensor<2>,
    rope: &RotaryEmbedding,
    rope_offset: usize,
) -> Tensor<2> {
    let mut caches = vec![KvCache::new(); blocks.len()];
    run_blocks_cached(blocks, x, rope, rope_offset, &mut caches)
}

/// Run a stack of blocks over a batch `[batch, seq, dim]`.
pub fn run_blocks_batched(
    blocks: &[TransformerBlock],
    x: Tensor<3>,
    rope: &RotaryEmbedding,
    rope_offset: usize,
) -> Tensor<3> {
    let mut x = x;
    for block in blocks {
        x = block.forward_batched(x, rope, rope_offset);
    }
    x
}

/// Run a stack of blocks with one KV cache per block.
pub fn run_blocks_cached(
    blocks: &[TransformerBlock],
    x: Tensor<2>,
    rope: &RotaryEmbedding,
    rope_offset: usize,
    caches: &mut [KvCache],
) -> Tensor<2> {
    assert_eq!(blocks.len(), caches.len(), "one cache per block");
    let mut x = x;
    for (block, cache) in blocks.iter().zip(caches) {
        x = block.forward_cached(x, rope, rope_offset, cache);
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_preserves_shape() {
        let device = crate::test_device();
        let block = TransformerBlock::new(8, 2, 16, 1e-5, &device);
        let rope = RotaryEmbedding::new(4, 8, 10_000.0, &device);
        let x = Tensor::<2>::zeros([3, 8], &device);
        assert_eq!(block.forward(x, &rope, 0).dims(), [3, 8]);
    }
}
