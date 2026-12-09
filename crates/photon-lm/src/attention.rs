//! Multi-head causal attention and masks.

use burn_tensor::{DType, Device, FloatDType, Tensor, TensorData, activation};

use crate::layers::{Linear, RmsNorm, RotaryEmbedding};

/// Large negative number used for masked attention scores.
pub const MASK_VALUE: f32 = -1.0e9;

/// Dense lower-triangular additive mask of shape `[1, seq, seq]`.
pub fn causal_mask(seq: usize, device: &Device) -> Tensor<3> {
    causal_mask_offset(seq, seq, 0, device)
}

/// Additive causal mask for `seq` new queries against `total` keys, where the
/// first new query sits at absolute position `offset`.
pub fn causal_mask_offset(seq: usize, total: usize, offset: usize, device: &Device) -> Tensor<3> {
    causal_mask_offset_dtype(seq, total, offset, device, FloatDType::F32)
}

/// Additive causal mask in a specific floating-point `dtype`.
///
/// Uses `-1e4` for `F16` (whose max finite value is 65504) and [`MASK_VALUE`]
/// for wider types.
pub fn causal_mask_offset_dtype(
    seq: usize,
    total: usize,
    offset: usize,
    device: &Device,
    dtype: FloatDType,
) -> Tensor<3> {
    assert!(offset + seq <= total, "mask window exceeds the key length");
    let mask_val = match dtype {
        FloatDType::F16 => -1.0e4,
        _ => MASK_VALUE,
    };
    let mut data = vec![mask_val; seq * total];
    for i in 0..seq {
        for j in 0..=(offset + i) {
            data[i * total + j] = 0.0;
        }
    }
    let data = TensorData::new(data, [seq, total]).convert_dtype(DType::from(dtype));
    Tensor::<2>::from_data(data, (device, DType::from(dtype))).reshape([1, seq, total])
}

/// Key/value cache for one attention layer, `[heads, seq, head_dim]`.
#[derive(Debug, Clone, Default)]
pub struct KvCache {
    keys: Option<Tensor<3>>,
    values: Option<Tensor<3>>,
}

impl KvCache {
    /// An empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of cached positions.
    pub fn len(&self) -> usize {
        self.keys.as_ref().map(|k| k.dims()[1]).unwrap_or(0)
    }

    /// Whether the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drop everything.
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    fn append(&mut self, keys: Tensor<3>, values: Tensor<3>) {
        self.keys = Some(match self.keys.take() {
            Some(old) => Tensor::cat(vec![old, keys], 1),
            None => keys,
        });
        self.values = Some(match self.values.take() {
            Some(old) => Tensor::cat(vec![old, values], 1),
            None => values,
        });
    }

    fn keys(&self) -> &Tensor<3> {
        self.keys.as_ref().expect("cache is empty")
    }

    fn values(&self) -> &Tensor<3> {
        self.values.as_ref().expect("cache is empty")
    }
}

/// Additive mask that forbids attention across chunk boundaries.
///
/// Rows/columns are laid out as `[chunks, chunk_len]`. Within a chunk the mask
/// is causal, so position `i` of chunk `g` attends only to positions `<= i` of
/// the same chunk.
pub fn block_causal_mask(chunks: usize, chunk_len: usize, device: &Device) -> Tensor<3> {
    let seq = chunks * chunk_len;
    let mut data = vec![MASK_VALUE; seq * seq];
    for g in 0..chunks {
        for i in 0..chunk_len {
            for j in 0..=i {
                let row = g * chunk_len + i;
                let col = g * chunk_len + j;
                data[row * seq + col] = 0.0;
            }
        }
    }
    Tensor::<2>::from_data(TensorData::new(data, [seq, seq]), device).reshape([1, seq, seq])
}

/// Standard multi-head self-attention with a causal mask.
///
/// Supports grouped-query attention: `heads` query heads share `kv_heads`
/// key/value heads, and every head is `head_dim` wide. Plain MHA is the case
/// `kv_heads == heads` and `heads * head_dim == dim`.
#[derive(Debug, Clone)]
pub struct MultiHeadAttention {
    pub qkv: Linear,
    pub out: Linear,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Optional per-head RMSNorm on queries before RoPE.
    pub q_norm: Option<RmsNorm>,
    /// Optional per-head RMSNorm on keys before RoPE.
    pub k_norm: Option<RmsNorm>,
    /// Optional gate on the attention context, applied before `out`.
    pub gate: Option<Linear>,
}

impl MultiHeadAttention {
    /// Build the fused QKV and output projections for plain MHA.
    pub fn new(dim: usize, heads: usize, device: &Device) -> Self {
        assert!(dim.is_multiple_of(heads), "dim must be divisible by heads");
        Self::with_gqa(dim, heads, heads, dim / heads, device)
    }

    /// Build attention with grouped key/value heads.
    pub fn with_gqa(
        dim: usize,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        device: &Device,
    ) -> Self {
        assert!(heads > 0 && kv_heads > 0, "heads must be non-zero");
        assert!(
            heads.is_multiple_of(kv_heads),
            "query heads must be divisible by key/value heads"
        );
        assert!(head_dim > 0, "head_dim must be non-zero");
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        Self {
            qkv: Linear::new(dim, q_dim + 2 * kv_dim, device),
            out: Linear::new(q_dim, dim, device),
            heads,
            kv_heads,
            head_dim,
            q_norm: None,
            k_norm: None,
            gate: None,
        }
    }

    /// Enable per-head RMSNorm on queries and keys.
    pub fn enable_qk_norm(&mut self, eps: f64, device: &Device) {
        self.q_norm = Some(RmsNorm::new(self.head_dim, eps, device));
        self.k_norm = Some(RmsNorm::new(self.head_dim, eps, device));
    }

    /// Enable the sigmoid gate on the attention context.
    pub fn enable_gate(&mut self, device: &Device) {
        let dim = self.qkv.weight.dims()[0];
        self.gate = Some(Linear::new(dim, self.q_dim(), device));
    }

    /// Total width of the query projection.
    pub fn q_dim(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Total width of one key or value projection.
    pub fn kv_dim(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// Cast all attention weights to `dtype`.
    pub fn cast(self, dtype: FloatDType) -> Self {
        Self {
            qkv: self.qkv.cast(dtype),
            out: self.out.cast(dtype),
            heads: self.heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            q_norm: self.q_norm.map(|n| n.cast(dtype)),
            k_norm: self.k_norm.map(|n| n.cast(dtype)),
            gate: self.gate.map(|g| g.cast(dtype)),
        }
    }

    /// Apply causal self-attention to `[seq, dim]`.
    pub fn forward(&self, x: Tensor<2>, rope: &RotaryEmbedding, rope_offset: usize) -> Tensor<2> {
        self.forward_cached(x, rope, rope_offset, &mut KvCache::new())
    }

    /// Causal self-attention with a persistent KV cache.
    ///
    /// `rope_offset` is the absolute position of the first new row and must
    /// equal the number of already cached positions.
    pub fn forward_cached(
        &self,
        x: Tensor<2>,
        rope: &RotaryEmbedding,
        rope_offset: usize,
        cache: &mut KvCache,
    ) -> Tensor<2> {
        let device = x.device();
        let [seq, _dim] = x.dims();
        assert_eq!(
            cache.len(),
            rope_offset,
            "RoPE offset must match the cached length"
        );
        let q_dim = self.q_dim();
        let kv_dim = self.kv_dim();
        let gate = self.gate.as_ref().map(|gate| gate.forward(x.clone()));
        let qkv = self.qkv.forward(x);
        let q = qkv.clone().narrow(1, 0, q_dim);
        let k = qkv.clone().narrow(1, q_dim, kv_dim);
        let v = qkv.narrow(1, q_dim + kv_dim, kv_dim);

        let heads = self.heads;
        let kv_heads = self.kv_heads;
        let head_dim = self.head_dim;
        let mut q = q.reshape([seq, heads, head_dim]);
        let mut k = k.reshape([seq, kv_heads, head_dim]);
        if let Some(norm) = &self.q_norm {
            q = norm
                .forward(q.reshape([seq * heads, head_dim]))
                .reshape([seq, heads, head_dim]);
        }
        if let Some(norm) = &self.k_norm {
            k = norm
                .forward(k.reshape([seq * kv_heads, head_dim]))
                .reshape([seq, kv_heads, head_dim]);
        }
        let q = rope.apply(q.swap_dims(0, 1), rope_offset);
        let k = rope.apply(k.swap_dims(0, 1), rope_offset);
        let v = v.reshape([seq, kv_heads, head_dim]).swap_dims(0, 1);

        cache.append(k, v);
        let total = cache.len();
        let k_all = cache.keys().clone();
        let v_all = cache.values().clone();

        let group = heads / kv_heads;
        let (k_all, v_all) = if group == 1 {
            (k_all, v_all)
        } else {
            let repeat = |t: Tensor<3>| {
                let [kv, total, hd] = t.dims();
                t.reshape([kv, 1, total, hd])
                    .repeat_dim(1, group)
                    .reshape([heads, total, hd])
            };
            (repeat(k_all), repeat(v_all))
        };

        let scale = (head_dim as f32).sqrt();
        let val_dtype = FloatDType::from(v_all.dtype());
        let scores = q.matmul(k_all.swap_dims(1, 2)).div_scalar(scale);
        let scores = if scores.dtype() == DType::F32 {
            scores
        } else {
            scores.cast(FloatDType::F32)
        };
        let scores = if seq == 1 && rope_offset + 1 == total {
            scores
        } else {
            scores.add(causal_mask_offset(seq, total, rope_offset, &device))
        };
        let weights = activation::softmax(scores, 2);
        let weights = if weights.dtype() == v_all.dtype() {
            weights
        } else {
            weights.cast(val_dtype)
        };
        let context = weights.matmul(v_all);
        let merged = context.swap_dims(0, 1).reshape([seq, q_dim]);
        let merged = match gate {
            Some(gate) => merged.mul(activation::sigmoid(gate)),
            None => merged,
        };
        self.out.forward(merged)
    }

    /// Batched causal self-attention over `[batch, seq, dim]` (no KV cache).
    pub fn forward_batched(
        &self,
        x: Tensor<3>,
        rope: &RotaryEmbedding,
        rope_offset: usize,
    ) -> Tensor<3> {
        let device = x.device();
        let [batch, seq, _dim] = x.dims();
        let q_dim = self.q_dim();
        let kv_dim = self.kv_dim();
        let gate = self.gate.as_ref().map(|gate| gate.forward_3d(x.clone()));
        let qkv = self.qkv.forward_3d(x);
        let q = qkv.clone().narrow(2, 0, q_dim);
        let k = qkv.clone().narrow(2, q_dim, kv_dim);
        let v = qkv.narrow(2, q_dim + kv_dim, kv_dim);

        let heads = self.heads;
        let kv_heads = self.kv_heads;
        let head_dim = self.head_dim;
        let mut q = q.reshape([batch, seq, heads, head_dim]);
        let mut k = k.reshape([batch, seq, kv_heads, head_dim]);
        if let Some(norm) = &self.q_norm {
            q = norm
                .forward(q.reshape([batch * seq * heads, head_dim]))
                .reshape([batch, seq, heads, head_dim]);
        }
        if let Some(norm) = &self.k_norm {
            k = norm
                .forward(k.reshape([batch * seq * kv_heads, head_dim]))
                .reshape([batch, seq, kv_heads, head_dim]);
        }
        let q = rope.apply_batched(q.swap_dims(1, 2), rope_offset);
        let k = rope.apply_batched(k.swap_dims(1, 2), rope_offset);
        let v = v.reshape([batch, seq, kv_heads, head_dim]).swap_dims(1, 2);

        let group = heads / kv_heads;
        let (k, v) = if group == 1 {
            (k, v)
        } else {
            let repeat = |t: Tensor<4>| {
                t.reshape([batch, kv_heads, 1, seq, head_dim])
                    .repeat_dim(2, group)
                    .reshape([batch, heads, seq, head_dim])
            };
            (repeat(k), repeat(v))
        };

        let scale = (head_dim as f32).sqrt();
        let val_dtype = FloatDType::from(v.dtype());
        let scores = q.matmul(k.swap_dims(2, 3)).div_scalar(scale);
        let scores = if scores.dtype() == DType::F32 {
            scores
        } else {
            scores.cast(FloatDType::F32)
        };
        let scores = if seq == 1 {
            scores
        } else {
            let mask = causal_mask_offset(seq, seq, 0, &device).unsqueeze_dim::<4>(0);
            scores.add(mask)
        };
        let weights = activation::softmax(scores, 3);
        let weights = if weights.dtype() == v.dtype() {
            weights
        } else {
            weights.cast(val_dtype)
        };
        let context = weights.matmul(v);
        let merged = context.swap_dims(1, 2).reshape([batch, seq, q_dim]);
        let merged = match gate {
            Some(gate) => merged.mul(activation::sigmoid(gate)),
            None => merged,
        };
        self.out.forward_3d(merged)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_tensor::Distribution;

    fn to_vec(t: Tensor<2>) -> Vec<f32> {
        t.into_data().try_to_vec::<f32>().unwrap()
    }

    #[test]
    fn causal_mask_is_lower_triangular() {
        let device = crate::test_device();
        let mask: Vec<f32> = causal_mask(3, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(
            mask,
            vec![
                0.0, MASK_VALUE, MASK_VALUE, 0.0, 0.0, MASK_VALUE, 0.0, 0.0, 0.0
            ]
        );
    }

    #[test]
    fn block_mask_blocks_cross_chunk() {
        let device = crate::test_device();
        let mask: Vec<f32> = block_causal_mask(2, 2, &device)
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        // 4x4: rows 0-1 chunk 0, rows 2-3 chunk 1.
        assert_eq!(mask[2], MASK_VALUE);
        assert_eq!(mask[8], MASK_VALUE);
        assert_eq!(mask[3 * 4 + 2], 0.0); // same chunk, past
        assert_eq!(mask[2 * 4 + 3], MASK_VALUE); // same chunk, future
    }

    #[test]
    fn attention_shape() {
        let device = crate::test_device();
        let attn = MultiHeadAttention::new(8, 2, &device);
        let rope = RotaryEmbedding::new(4, 16, 10_000.0, &device);
        let x = Tensor::<2>::random([5, 8], Distribution::Default, &device);
        let y = attn.forward(x, &rope, 0);
        assert_eq!(y.dims(), [5, 8]);
    }

    #[test]
    fn attention_is_causal() {
        let device = crate::test_device();
        let attn = MultiHeadAttention::new(8, 2, &device);
        let rope = RotaryEmbedding::new(4, 16, 10_000.0, &device);
        let base: Vec<f32> = (0..40).map(|i| (i as f32 * 0.01).sin()).collect();
        let mut perturbed = base.clone();
        // Change the last token only.
        perturbed[4 * 8] += 10.0;

        let a = to_vec(attn.forward(
            Tensor::<2>::from_data(TensorData::new(base, [5, 8]), &device),
            &rope,
            0,
        ));
        let b = to_vec(attn.forward(
            Tensor::<2>::from_data(TensorData::new(perturbed, [5, 8]), &device),
            &rope,
            0,
        ));
        for pos in 0..4 {
            for d in 0..8 {
                let i = pos * 8 + d;
                assert!(
                    (a[i] - b[i]).abs() < 1e-5,
                    "future token changed output at position {pos}"
                );
            }
        }
    }

    #[test]
    fn gqa_matches_a_naive_single_token_reference() {
        let device = crate::test_device();
        let attn = MultiHeadAttention::with_gqa(8, 4, 2, 2, &device);
        let rope = RotaryEmbedding::new(2, 4, 10_000.0, &device);
        let x = Tensor::<2>::from_data(
            TensorData::new(vec![0.5, -1.0, 2.0, 0.25, -0.75, 1.5, 0.1, -0.3], [1, 8]),
            &device,
        );
        let got = to_vec(attn.forward(x.clone(), &rope, 0));

        fn values<const D: usize>(t: Tensor<D>) -> Vec<f32> {
            t.into_data().try_to_vec().unwrap()
        }
        let x = values(x);
        let wqkv = values(attn.qkv.weight.clone());
        let bqkv = values(attn.qkv.bias.clone());
        let wout = values(attn.out.weight.clone());
        let bout = values(attn.out.bias.clone());

        let heads = 4;
        let kv_heads = 2;
        let head_dim = 2;
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let qkv_cols = q_dim + 2 * kv_dim;
        let mut qkv = vec![0.0f32; qkv_cols];
        for (o, value) in qkv.iter_mut().enumerate() {
            *value = bqkv[o] + (0..8).map(|i| x[i] * wqkv[i * qkv_cols + o]).sum::<f32>();
        }

        // One token has a single key, so softmax is 1 and the context is the
        // value of the matching KV head.
        let mut context = vec![0.0f32; q_dim];
        for h in 0..heads {
            let kv = h * kv_heads / heads;
            for d in 0..head_dim {
                context[h * head_dim + d] = qkv[q_dim + kv_dim + kv * head_dim + d];
            }
        }
        let mut expected = vec![0.0f32; 8];
        for (o, value) in expected.iter_mut().enumerate() {
            *value = bout[o]
                + (0..q_dim)
                    .map(|i| context[i] * wout[i * 8 + o])
                    .sum::<f32>();
        }
        for (a, b) in got.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn qk_norm_and_gate_match_cached_recompute() {
        let device = crate::test_device();
        let mut attn = MultiHeadAttention::with_gqa(8, 4, 2, 2, &device);
        attn.enable_qk_norm(1e-5, &device);
        attn.enable_gate(&device);
        let rope = RotaryEmbedding::new(2, 16, 10_000.0, &device);
        let x = Tensor::<2>::from_data(
            TensorData::new(
                (0..40).map(|i| (i as f32 * 0.11).sin()).collect::<Vec<_>>(),
                [5, 8],
            ),
            &device,
        );
        let full = to_vec(attn.forward(x.clone(), &rope, 0));

        let mut cache = KvCache::new();
        let first = attn.forward_cached(x.clone().narrow(0, 0, 2), &rope, 0, &mut cache);
        let second = attn.forward_cached(x.narrow(0, 2, 3), &rope, 2, &mut cache);
        let incremental = [to_vec(first), to_vec(second)].concat();
        for (a, b) in full.iter().zip(&incremental) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn gqa_cached_attention_matches_full_recompute() {
        let device = crate::test_device();
        let attn = MultiHeadAttention::with_gqa(8, 4, 2, 2, &device);
        let rope = RotaryEmbedding::new(2, 16, 10_000.0, &device);
        let x = Tensor::<2>::from_data(
            TensorData::new(
                (0..40).map(|i| (i as f32 * 0.17).cos()).collect::<Vec<_>>(),
                [5, 8],
            ),
            &device,
        );
        let full = to_vec(attn.forward(x.clone(), &rope, 0));

        let mut cache = KvCache::new();
        let first = attn.forward_cached(x.clone().narrow(0, 0, 2), &rope, 0, &mut cache);
        let second = attn.forward_cached(x.narrow(0, 2, 3), &rope, 2, &mut cache);
        let incremental = [to_vec(first), to_vec(second)].concat();
        for (a, b) in full.iter().zip(&incremental) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn cached_attention_matches_full_recompute() {
        let device = crate::test_device();
        let attn = MultiHeadAttention::new(8, 2, &device);
        let rope = RotaryEmbedding::new(4, 16, 10_000.0, &device);
        let x = Tensor::<2>::from_data(
            TensorData::new(
                (0..40).map(|i| (i as f32 * 0.13).sin()).collect::<Vec<_>>(),
                [5, 8],
            ),
            &device,
        );
        let full = to_vec(attn.forward(x.clone(), &rope, 0));

        let mut cache = KvCache::new();
        let first = attn.forward_cached(x.clone().narrow(0, 0, 2), &rope, 0, &mut cache);
        let second = attn.forward_cached(x.narrow(0, 2, 3), &rope, 2, &mut cache);
        let incremental = [to_vec(first), to_vec(second)].concat();

        for (i, (a, b)) in full.iter().zip(&incremental).enumerate() {
            assert!((a - b).abs() < 1e-5, "row {}: {a} vs {b}", i / 8);
        }
        assert_eq!(cache.len(), 5);
    }
}
