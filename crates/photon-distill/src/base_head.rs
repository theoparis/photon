//! Frozen base-model `embed` and `lm_head` loaded from a GGUF for EAGLE-style
//! logit-level distillation (`KL(P_base || P_eagle)`) without training vocab tables.

use anyhow::{Context, Result, ensure};
use lm_loader::Gguf;
use photon_lm::burn_tensor::{DType, Device, FloatDType, Int, Tensor, TensorData};
use std::path::Path;

/// Frozen base-model token embedding `[vocab, hidden]` and transposed output
/// projection `[hidden, vocab]` in `compute_dtype` on the training device.
pub struct BaseHead {
    pub vocab: usize,
    pub hidden: usize,
    pub embed: Tensor<2>,
    pub lm_head: Tensor<2>,
}

impl BaseHead {
    /// Load `token_embd.weight` and `output.weight` (falling back to tied
    /// `token_embd.weight` when `output.weight` is absent) from `gguf_path`.
    pub fn from_gguf(gguf_path: &Path, device: &Device, dtype: FloatDType) -> Result<Self> {
        let gguf = Gguf::open(gguf_path)
            .with_context(|| format!("opening base GGUF {}", gguf_path.display()))?;
        let emb_info = gguf
            .tensors
            .get("token_embd.weight")
            .context("base GGUF missing token_embd.weight")?;
        ensure!(
            emb_info.dims.len() == 2,
            "token_embd.weight expected 2D, got {:?}",
            emb_info.dims
        );
        // GGUF stores dims[0] = hidden, dims[1] = vocab -> logical [vocab, hidden].
        let hidden = emb_info.dims[0] as usize;
        let vocab = emb_info.dims[1] as usize;

        let emb_f32 = gguf
            .dequant_tensor(emb_info)
            .context("dequantizing token_embd.weight")?;
        ensure!(
            emb_f32.len() == vocab * hidden,
            "token_embd.weight length {} != {} * {}",
            emb_f32.len(),
            vocab,
            hidden
        );

        let head_f32 = if let Some(out_info) = gguf.tensors.get("output.weight") {
            ensure!(
                out_info.dims == emb_info.dims,
                "output.weight dims {:?} != token_embd.weight {:?}",
                out_info.dims,
                emb_info.dims
            );
            let raw = gguf
                .dequant_tensor(out_info)
                .context("dequantizing output.weight")?;
            transpose_2d(&raw, vocab, hidden)
        } else {
            transpose_2d(&emb_f32, vocab, hidden)
        };

        let target_dt = DType::from(dtype);
        let embed_data = TensorData::new(emb_f32, [vocab, hidden]).convert_dtype(target_dt);
        let head_data = TensorData::new(head_f32, [hidden, vocab]).convert_dtype(target_dt);
        let embed = Tensor::<2>::from_data(embed_data, (device, target_dt)).autodiff();
        let lm_head = Tensor::<2>::from_data(head_data, (device, target_dt)).autodiff();

        Ok(Self {
            vocab,
            hidden,
            embed,
            lm_head,
        })
    }

    /// Gather `[B, T, hidden]` frozen base embeddings for `[B, T]` token IDs.
    pub fn embed_batch(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let [batch, seq_len] = tokens.dims();
        let flat = tokens
            .reshape([batch * seq_len])
            .to_device(&self.embed.device());
        self.embed
            .clone()
            .select(0, flat)
            .reshape([batch, seq_len, self.hidden])
    }

    /// Project `[B, T, hidden]` predicted hidden states to `[B, T, vocab]` logits.
    pub fn project_logits(&self, hidden: Tensor<3>) -> Tensor<3> {
        let [batch, seq_len, h] = hidden.dims();
        debug_assert_eq!(h, self.hidden);
        hidden
            .reshape([batch * seq_len, h])
            .matmul(self.lm_head.clone())
            .reshape([batch, seq_len, self.vocab])
    }
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        for (c, &v) in row.iter().enumerate() {
            dst[c * rows + r] = v;
        }
    }
    dst
}
