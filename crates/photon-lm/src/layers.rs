//! Small differentiable layers used by the PHOTON blocks.
//!
//! The draft keeps layers as plain structs of tensors instead of deriving
//! Burn's `Module`: there is no training loop or recorder yet, and the GGUF
//! converter will assign weights directly.

use burn_tensor::{DType, Device, Distribution, FloatDType, Tensor, TensorData, activation};

fn match_device<const D: usize>(x: Tensor<D>, target: &Device) -> Tensor<D> {
    if x.device() == *target {
        x
    } else {
        x.to_device(target)
    }
}

fn match_dtype<const D: usize>(x: Tensor<D>, target: DType) -> Tensor<D> {
    if x.dtype() == target {
        x
    } else {
        x.cast(FloatDType::from(target))
    }
}

/// A dense affine map, `y = x W + b`.
#[derive(Debug, Clone)]
pub struct Linear {
    pub weight: Tensor<2>,
    pub bias: Tensor<1>,
}

impl Linear {
    /// Create a layer with Kaiming-normal weights and a zero bias.
    pub fn new(in_dim: usize, out_dim: usize, device: &Device) -> Self {
        let std = (2.0 / (in_dim + out_dim) as f64).sqrt();
        let weight = Tensor::<2>::random([in_dim, out_dim], Distribution::Normal(0.0, std), device);
        let bias = Tensor::<1>::zeros([out_dim], device);
        Self { weight, bias }
    }

    /// A layer with explicit weights.
    pub fn from_parts(weight: Tensor<2>, bias: Tensor<1>) -> Self {
        Self { weight, bias }
    }

    /// Cast weight and bias to `dtype`.
    pub fn cast(self, dtype: FloatDType) -> Self {
        Self {
            weight: self.weight.cast(dtype),
            bias: self.bias.cast(dtype),
        }
    }

    /// Apply to a rank-2 tensor `[seq, in_dim]`.
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let x = match_dtype(match_device(x, &self.weight.device()), self.weight.dtype());
        let bias = self.bias.clone().unsqueeze_dim::<2>(0);
        x.matmul(self.weight.clone()).add(bias)
    }

    /// Apply to a rank-3 tensor `[batch, seq, in_dim]`.
    pub fn forward_3d(&self, x: Tensor<3>) -> Tensor<3> {
        let [batch, seq, in_dim] = x.dims();
        let out_dim = self.bias.dims()[0];
        self.forward(x.reshape([batch * seq, in_dim]))
            .reshape([batch, seq, out_dim])
    }
}

/// Root-mean-square layer normalization over the last dimension.
#[derive(Debug, Clone)]
pub struct RmsNorm {
    pub gamma: Tensor<1>,
    pub eps: f64,
}

impl RmsNorm {
    /// Initialize the scale to one.
    pub fn new(dim: usize, eps: f64, device: &Device) -> Self {
        Self {
            gamma: Tensor::<1>::ones([dim], device),
            eps,
        }
    }

    /// Cast scale parameter to `dtype`.
    pub fn cast(self, dtype: FloatDType) -> Self {
        Self {
            gamma: self.gamma.cast(dtype),
            eps: self.eps,
        }
    }

    /// Normalize a rank-2 tensor (variance computed in f32 for f16/bf16 stability).
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let x = match_device(x, &self.gamma.device());
        let out_dtype = self.gamma.dtype();
        let x_f32 = match_dtype(x, DType::F32);
        let mean_sq = x_f32.clone().powf_scalar(2.0).mean_dim(1);
        let denom = mean_sq.add_scalar(self.eps).sqrt();
        let normed = match_dtype(x_f32.div(denom), out_dtype);
        let gamma = self.gamma.clone().unsqueeze_dim::<2>(0);
        normed.mul(gamma)
    }

    /// Normalize a rank-3 tensor `[batch, seq, dim]`.
    pub fn forward_3d(&self, x: Tensor<3>) -> Tensor<3> {
        let [batch, seq, dim] = x.dims();
        self.forward(x.reshape([batch * seq, dim]))
            .reshape([batch, seq, dim])
    }
}

/// SwiGLU feed-forward network.
#[derive(Debug, Clone)]
pub struct FeedForward {
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
}

impl FeedForward {
    /// Build the three projections.
    pub fn new(dim: usize, hidden: usize, device: &Device) -> Self {
        Self {
            gate: Linear::new(dim, hidden, device),
            up: Linear::new(dim, hidden, device),
            down: Linear::new(hidden, dim, device),
        }
    }

    /// Cast all projections to `dtype`.
    pub fn cast(self, dtype: FloatDType) -> Self {
        Self {
            gate: self.gate.cast(dtype),
            up: self.up.cast(dtype),
            down: self.down.cast(dtype),
        }
    }

    /// Apply the block to `[seq, dim]`.
    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let gate = activation::silu(self.gate.forward(x.clone()));
        let up = self.up.forward(x);
        self.down.forward(gate.mul(up))
    }

    /// Apply the block to `[batch, seq, dim]`.
    pub fn forward_3d(&self, x: Tensor<3>) -> Tensor<3> {
        let [batch, seq, dim] = x.dims();
        self.forward(x.reshape([batch * seq, dim]))
            .reshape([batch, seq, dim])
    }
}

/// Rotary position embeddings, precomputed for a maximum sequence length.
#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    cos: Tensor<2>,
    sin: Tensor<2>,
    head_dim: usize,
    rotary_dim: usize,
}

impl RotaryEmbedding {
    /// Precompute `cos`/`sin` tables of shape `[max_seq, head_dim / 2]`.
    pub fn new(head_dim: usize, max_seq: usize, theta: f32, device: &Device) -> Self {
        Self::with_rotary_dim(head_dim, head_dim, max_seq, theta, device)
    }

    /// Precompute tables for rotating only the first `rotary_dim` dimensions.
    pub fn with_rotary_dim(
        head_dim: usize,
        rotary_dim: usize,
        max_seq: usize,
        theta: f32,
        device: &Device,
    ) -> Self {
        assert!(
            rotary_dim > 0 && rotary_dim <= head_dim && rotary_dim.is_multiple_of(2),
            "RoPE needs an even rotary_dim in 1..=head_dim"
        );
        let half = rotary_dim / 2;
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| 1.0 / theta.powf(2.0 * i as f32 / rotary_dim as f32))
            .collect();
        let mut cos = Vec::with_capacity(max_seq * half);
        let mut sin = Vec::with_capacity(max_seq * half);
        for pos in 0..max_seq {
            for &freq in &inv_freq {
                let angle = pos as f32 * freq;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
        Self {
            cos: Tensor::<2>::from_data(TensorData::new(cos, [max_seq, half]), device),
            sin: Tensor::<2>::from_data(TensorData::new(sin, [max_seq, half]), device),
            head_dim,
            rotary_dim,
        }
    }

    /// Cast precomputed `cos`/`sin` tables to `dtype`.
    pub fn cast(self, dtype: FloatDType) -> Self {
        Self {
            cos: self.cos.cast(dtype),
            sin: self.sin.cast(dtype),
            head_dim: self.head_dim,
            rotary_dim: self.rotary_dim,
        }
    }

    /// Rotate `[heads, seq, head_dim]` queries/keys starting at position `offset`.
    pub fn apply(&self, x: Tensor<3>, offset: usize) -> Tensor<3> {
        let [heads, seq, head_dim] = x.dims();
        assert_eq!(head_dim, self.head_dim, "RoPE head_dim mismatch");
        if self.rotary_dim == head_dim {
            return self.rotate(x, offset, heads, seq);
        }
        let rotated = x.clone().narrow(2, 0, self.rotary_dim);
        let tail = x.narrow(2, self.rotary_dim, head_dim - self.rotary_dim);
        Tensor::cat(vec![self.rotate(rotated, offset, heads, seq), tail], 2)
    }

    /// Rotate `[batch, heads, seq, head_dim]` queries/keys starting at position `offset`.
    pub fn apply_batched(&self, x: Tensor<4>, offset: usize) -> Tensor<4> {
        let [batch, heads, seq, head_dim] = x.dims();
        assert_eq!(head_dim, self.head_dim, "RoPE head_dim mismatch");
        self.apply(x.reshape([batch * heads, seq, head_dim]), offset)
            .reshape([batch, heads, seq, head_dim])
    }

    fn rotate(&self, x: Tensor<3>, offset: usize, heads: usize, seq: usize) -> Tensor<3> {
        let half = self.rotary_dim / 2;
        let device = x.device();
        let dtype = x.dtype();
        let x = x.reshape([heads, seq, half, 2]);
        let x_even = x.clone().narrow(3, 0, 1);
        let x_odd = x.narrow(3, 1, 1);
        let cos = match_dtype(
            match_device(self.cos.clone().narrow(0, offset, seq), &device)
                .reshape([1, seq, half, 1]),
            dtype,
        );
        let sin = match_dtype(
            match_device(self.sin.clone().narrow(0, offset, seq), &device)
                .reshape([1, seq, half, 1]),
            dtype,
        );
        let even = x_even
            .clone()
            .mul(cos.clone())
            .sub(x_odd.clone().mul(sin.clone()));
        let odd = x_even.mul(sin).add(x_odd.mul(cos));
        Tensor::cat(vec![even, odd], 3).reshape([heads, seq, self.rotary_dim])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_shape() {
        let device = crate::test_device();
        let layer = Linear::new(4, 7, &device);
        let y = layer.forward(Tensor::<2>::zeros([3, 4], &device));
        assert_eq!(y.dims(), [3, 7]);
    }

    #[test]
    fn rms_norm_has_unit_rms_before_scale() {
        let device = crate::test_device();
        let norm = RmsNorm::new(4, 1e-5, &device);
        let x = Tensor::<2>::from_floats([[3.0, 4.0, 0.0, 0.0]], &device);
        let y = norm.forward(x);
        let values: Vec<f32> = y.into_data().try_to_vec::<f32>().unwrap();
        let rms = (values.iter().map(|v| v * v).sum::<f32>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-4, "rms = {rms}");
    }

    #[test]
    fn rope_preserves_norm() {
        let device = crate::test_device();
        let rope = RotaryEmbedding::new(4, 8, 10_000.0, &device);
        let x = Tensor::<3>::from_floats([[[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 0.0, 2.0]]], &device);
        let y = rope.apply(x.clone(), 2);
        let xs: Vec<f32> = x.into_data().try_to_vec::<f32>().unwrap();
        let ys: Vec<f32> = y.into_data().try_to_vec::<f32>().unwrap();
        let nx: f32 = xs.iter().map(|v| v * v).sum();
        let ny: f32 = ys.iter().map(|v| v * v).sum();
        assert!((nx - ny).abs() < 1e-4, "{nx} vs {ny}");
    }

    #[test]
    fn partial_rope_rotates_the_prefix() {
        let device = crate::test_device();
        let rope = RotaryEmbedding::with_rotary_dim(4, 2, 8, 10_000.0, &device);
        let x = Tensor::<3>::from_floats([[[1.0, 2.0, 3.0, 4.0]]], &device);
        let y: Vec<f32> = rope.apply(x, 1).into_data().try_to_vec().unwrap();
        let (sin, cos) = 1.0f32.sin_cos();
        assert!((y[0] - (cos - 2.0 * sin)).abs() < 1e-5, "{}", y[0]);
        assert!((y[1] - (sin + 2.0 * cos)).abs() < 1e-5, "{}", y[1]);
        assert_eq!(y[2], 3.0);
        assert_eq!(y[3], 4.0);
    }

    #[test]
    fn partial_rope_leaves_the_tail_unchanged() {
        let device = crate::test_device();
        let rope = RotaryEmbedding::with_rotary_dim(4, 2, 8, 10_000.0, &device);
        let x = Tensor::<3>::from_floats([[[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 0.0, 2.0]]], &device);
        let y = rope.apply(x.clone(), 1);
        let xs: Vec<f32> = x.into_data().try_to_vec().unwrap();
        let ys: Vec<f32> = y.into_data().try_to_vec().unwrap();
        for pos in 0..2 {
            for d in 2..4 {
                let i = pos * 4 + d;
                assert_eq!(xs[i], ys[i], "position {pos} dim {d}");
            }
        }
        assert_ne!(xs[0], ys[0]);
    }

    #[test]
    fn rope_position_zero_is_identity() {
        let device = crate::test_device();
        let rope = RotaryEmbedding::new(4, 8, 10_000.0, &device);
        let x = Tensor::<3>::from_floats([[[1.0, 2.0, 3.0, 4.0]]], &device);
        let y = rope.apply(x.clone(), 0);
        let xs: Vec<f32> = x.into_data().try_to_vec::<f32>().unwrap();
        let ys: Vec<f32> = y.into_data().try_to_vec::<f32>().unwrap();
        for (a, b) in xs.iter().zip(&ys) {
            assert!((a - b).abs() < 1e-5);
        }
    }
}
