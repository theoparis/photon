//! Autodiff training and top-K logit distillation loop for PHOTON models.

pub mod base_head;
pub mod data;
pub mod kd;
pub mod optim;

use anyhow::{Context, Result, ensure};
use base_head::BaseHead;
use data::{EagleShard, TokenDataset, TopKTeacherShard};
use optim::{AdamWConfig, TrainablePhoton};
use photon_lm::{
    Photon,
    bundle::{BUNDLE_MAGIC, PhotonBundle},
    burn_tensor::{Device, FloatDType},
    loss::photon_loss_batched,
};
use std::{
    fs::File,
    path::{Path, PathBuf},
    time::Instant,
};

/// Training / distillation loop configuration.
#[derive(Debug, Clone)]
pub struct TrainConfig {
    pub batch_size: usize,
    pub seq_len: usize,
    pub steps: usize,
    pub lr: f32,
    pub warmup_steps: usize,
    pub adamw: AdamWConfig,
    /// Recursive consistency loss weight (`beta`).
    pub beta: f64,
    /// Top-K KL distillation weight (used only when a teacher shard is supplied).
    pub kd_weight: f32,
    /// Distillation softmax temperature.
    pub kd_temp: f32,
    pub log_every: usize,
    pub save_every: usize,
    pub out_path: Option<PathBuf>,
}

/// Metrics recorded for the final step of a run.
#[derive(Debug, Clone, Copy)]
pub struct TrainSummary {
    pub initial_loss: f32,
    pub final_loss: f32,
    pub steps: usize,
}

/// Source of training batches (raw token IDs, top-K teacher logits, EAGLE hidden states,
/// or EAGLE with frozen base `embed`/`lm_head` for combined KL + hidden distillation).
pub enum DataSource {
    Tokens(TokenDataset),
    Teacher(TopKTeacherShard),
    Eagle(EagleShard),
    EagleKl {
        shard: TopKTeacherShard,
        base: BaseHead,
    },
}

/// Cosine learning rate schedule with linear warmup.
pub fn cosine_lr(step: usize, total_steps: usize, warmup_steps: usize, peak_lr: f32) -> f32 {
    if warmup_steps > 0 && step < warmup_steps {
        return peak_lr * (step + 1) as f32 / warmup_steps as f32;
    }
    let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
    let progress =
        ((step.saturating_sub(warmup_steps)) as f32 / decay_steps as f32).clamp(0.0, 1.0);
    let min_lr = peak_lr * 0.1;
    min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + (std::f32::consts::PI * progress).cos())
}

/// Load a `.photon` or `.json` bundle via `mmap`.
pub fn load_bundle(path: &Path) -> Result<PhotonBundle> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: read-only mapping dropped before returning.
    let bytes = unsafe { memmap2::Mmap::map(&file) }
        .with_context(|| format!("mapping {}", path.display()))?;
    let bundle = if bytes.starts_with(BUNDLE_MAGIC) {
        PhotonBundle::from_bytes(&bytes)
            .with_context(|| format!("parsing binary bundle {}", path.display()))?
    } else {
        serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing JSON bundle {}", path.display()))?
    };
    Ok(bundle)
}

/// Save a `Photon` model as a compact `PHOTONB1` binary bundle.
pub fn save_bundle(model: &Photon, path: &Path) -> Result<()> {
    let bundle = model.to_bundle();
    std::fs::write(path, bundle.to_bytes())
        .with_context(|| format!("writing bundle {}", path.display()))
}

/// Run the batched autodiff training / distillation loop.
pub fn train(
    trainable: &mut TrainablePhoton,
    source: &DataSource,
    cfg: &TrainConfig,
    device: &Device,
) -> Result<TrainSummary> {
    let levels = trainable.model.config.levels();
    let compression = trainable.model.config.cumulative_chunk(levels);
    ensure!(
        cfg.seq_len > 0 && cfg.seq_len.is_multiple_of(compression),
        "seq_len {} must be a positive multiple of compression {compression}",
        cfg.seq_len
    );
    ensure!(cfg.steps > 0, "steps must be > 0");

    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    let started = Instant::now();
    let tokens_per_step = cfg.batch_size * cfg.seq_len;

    for step in 0..cfg.steps {
        let lr = cosine_lr(step, cfg.steps, cfg.warmup_steps, cfg.lr);
        let (total_loss, tok_val, rec_val, kd_val) = match source {
            DataSource::Eagle(shard) => {
                let (embed, h_prev) = shard.batch(step, cfg.batch_size, cfg.seq_len, device);
                let out = trainable.model.forward_eagle_batched(embed, h_prev.clone());
                let h_loss = kd::eagle_hidden_loss(out.predicted_hidden, h_prev);
                let h_val = h_loss.clone().into_scalar::<f32>();
                (h_loss, h_val, 0.0, 0.0)
            }
            DataSource::EagleKl { shard, base } => {
                let (tokens, t_ids, t_logits, cond) =
                    shard.batch(step, cfg.batch_size, cfg.seq_len, device);
                let h_prev = cond.expect("EagleKl requires KLOGITS2 shard with hidden states");
                let embed = base.embed_batch(tokens);
                let out = trainable.model.forward_eagle_batched(embed, h_prev.clone());
                let logits = base.project_logits(out.predicted_hidden.clone());
                let kd = kd::top_k_kl_loss(logits, t_ids, t_logits, cfg.kd_temp);
                let h_loss = kd::eagle_hidden_loss(out.predicted_hidden, h_prev);
                let kd_val = kd.clone().into_scalar::<f32>();
                let h_val = h_loss.clone().into_scalar::<f32>();
                let combined = kd
                    .mul_scalar(cfg.kd_weight)
                    .add(h_loss.mul_scalar(cfg.beta as f32));
                (combined, h_val, 0.0, kd_val)
            }
            DataSource::Tokens(ds) => {
                let tokens = ds.batch(step, cfg.batch_size, cfg.seq_len, device);
                let out = trainable.model.forward_batched(tokens.clone());
                let parts = photon_loss_batched(
                    out.reconstruction_logits,
                    tokens,
                    &out.reconstructions,
                    &out.encoder_states,
                    &out.hierarchy,
                    cfg.beta,
                );
                let tok_val = parts.token.into_scalar::<f32>();
                let rec_val = parts.recursive.into_scalar::<f32>();
                (parts.total, tok_val, rec_val, 0.0)
            }
            DataSource::Teacher(shard) => {
                let (tokens, t_ids, t_logits, cond) =
                    shard.batch(step, cfg.batch_size, cfg.seq_len, device);
                let out = trainable
                    .model
                    .forward_batched_with_cond(tokens.clone(), cond);
                let parts = photon_loss_batched(
                    out.reconstruction_logits.clone(),
                    tokens,
                    &out.reconstructions,
                    &out.encoder_states,
                    &out.hierarchy,
                    cfg.beta,
                );
                let kd = kd::top_k_kl_loss(out.reconstruction_logits, t_ids, t_logits, cfg.kd_temp);
                let kd_val = kd.clone().into_scalar::<f32>();
                let tok_val = parts.token.into_scalar::<f32>();
                let rec_val = parts.recursive.into_scalar::<f32>();
                let combined = parts.total.add(kd.mul_scalar(cfg.kd_weight));
                (combined, tok_val, rec_val, kd_val)
            }
        };

        let loss_val = total_loss.clone().into_scalar::<f32>();
        if step == 0 {
            initial_loss = loss_val;
        }
        final_loss = loss_val;

        let mut grads = total_loss.backward();
        let gnorm = trainable.step(&mut grads, lr, &cfg.adamw);

        if cfg.log_every > 0
            && (step == 0 || (step + 1) % cfg.log_every == 0 || step + 1 == cfg.steps)
        {
            let elapsed = started.elapsed().as_secs_f64().max(1e-6);
            let tok_s = ((step + 1) * tokens_per_step) as f64 / elapsed;
            eprintln!(
                "step {:4}/{} | loss {:.4} (tok {:.4}, rec {:.4}, kd {:.4}) | gnorm {:.3} | lr {:.2e} | {:.0} tok/s",
                step + 1,
                cfg.steps,
                loss_val,
                tok_val,
                rec_val,
                kd_val,
                gnorm,
                lr,
                tok_s,
            );
        }

        if cfg.save_every > 0
            && (step + 1) % cfg.save_every == 0
            && let Some(path) = &cfg.out_path
        {
            save_bundle(&trainable.model, path)?;
        }
    }

    if let Some(path) = &cfg.out_path {
        save_bundle(&trainable.model, path)?;
    }

    Ok(TrainSummary {
        initial_loss,
        final_loss,
        steps: cfg.steps,
    })
}

/// Parse a CLI dtype string (`f32`, `bf16`, `f16`).
pub fn parse_dtype(name: &str) -> Result<FloatDType> {
    match name {
        "f32" | "fp32" => Ok(FloatDType::F32),
        "bf16" | "bfloat16" => Ok(FloatDType::BF16),
        "f16" | "fp16" => Ok(FloatDType::F16),
        other => anyhow::bail!("unknown --dtype {other:?} (expected f32, bf16, or f16)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use photon_lm::{PhotonConfig, burn_tensor::Device};

    #[test]
    fn tiny_autodiff_training_reduces_loss_in_f32_and_bf16() {
        let device = Device::flex();
        for dtype in [FloatDType::F32, FloatDType::BF16] {
            let model = Photon::new(PhotonConfig::tiny(), &device);
            let mut trainable = TrainablePhoton::new(model, dtype, false);
            assert!(trainable.trainable_params() > 0);
            let ds = DataSource::Tokens(TokenDataset::synthetic(64, 256));
            let cfg = TrainConfig {
                batch_size: 4,
                seq_len: 8,
                steps: 15,
                lr: 1e-2,
                warmup_steps: 2,
                adamw: AdamWConfig::default(),
                beta: 0.5,
                kd_weight: 0.0,
                kd_temp: 1.0,
                log_every: 0,
                save_every: 0,
                out_path: None,
            };
            let summary = train(&mut trainable, &ds, &cfg, &device).unwrap();
            assert!(
                summary.final_loss < summary.initial_loss * 0.7,
                "{dtype:?}: loss did not drop enough ({} -> {})",
                summary.initial_loss,
                summary.final_loss
            );
        }
    }

    #[test]
    fn freeze_embed_trains_levels_only_and_reduces_loss() {
        let device = Device::flex();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let embed_before: Vec<f32> = model.embed.clone().into_data().try_to_vec::<f32>().unwrap();
        let mut trainable = TrainablePhoton::new(model, FloatDType::F32, true);
        let ds = DataSource::Tokens(TokenDataset::synthetic(64, 256));
        let cfg = TrainConfig {
            batch_size: 4,
            seq_len: 8,
            steps: 12,
            lr: 1e-2,
            warmup_steps: 2,
            adamw: AdamWConfig::default(),
            beta: 0.5,
            kd_weight: 0.0,
            kd_temp: 1.0,
            log_every: 0,
            save_every: 0,
            out_path: None,
        };
        let summary = train(&mut trainable, &ds, &cfg, &device).unwrap();
        assert!(summary.final_loss < summary.initial_loss);
        let embed_after: Vec<f32> = trainable
            .model
            .embed
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        assert_eq!(embed_before, embed_after, "frozen embed must not change");
    }

    #[test]
    fn top_k_teacher_distillation_reduces_loss() {
        let device = Device::flex();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let mut trainable = TrainablePhoton::new(model, FloatDType::F32, false);

        // Synthetic teacher shard with top-4 candidates per position.
        let seq_len = 32;
        let top_k = 4;
        let tokens: Vec<u32> = (0..seq_len).map(|i| (i % 8) as u32).collect();
        let mut ids = Vec::with_capacity(seq_len * top_k);
        let mut logits = Vec::with_capacity(seq_len * top_k);
        for i in 0..seq_len {
            let target = (i % 8) as u32;
            ids.extend_from_slice(&[
                target,
                (target + 1) % 64,
                (target + 2) % 64,
                (target + 3) % 64,
            ]);
            logits.extend_from_slice(&[4.0, 1.0, 0.0, -1.0]);
        }
        let shard = TopKTeacherShard {
            seq_len,
            top_k,
            hidden_dim: 0,
            tokens,
            ids,
            logits,
            hidden_bf16: Vec::new(),
        };
        let cfg = TrainConfig {
            batch_size: 2,
            seq_len: 8,
            steps: 12,
            lr: 1e-2,
            warmup_steps: 2,
            adamw: AdamWConfig::default(),
            beta: 0.5,
            kd_weight: 1.0,
            kd_temp: 2.0,
            log_every: 0,
            save_every: 0,
            out_path: None,
        };
        let summary = train(&mut trainable, &DataSource::Teacher(shard), &cfg, &device).unwrap();
        assert!(
            summary.final_loss < summary.initial_loss * 0.7,
            "KD loss did not drop enough ({} -> {})",
            summary.initial_loss,
            summary.final_loss
        );
    }

    #[test]
    fn hidden_conditioned_distillation_trains_cond_proj_and_reduces_loss() {
        let device = Device::flex();
        let mut model_cfg = PhotonConfig::tiny();
        model_cfg.cond_dim = Some(12);
        let model = Photon::new(model_cfg, &device);
        let cond_before: Vec<f32> = model
            .cond_proj
            .as_ref()
            .unwrap()
            .weight
            .clone()
            .into_data()
            .try_to_vec()
            .unwrap();
        let mut trainable = TrainablePhoton::new(model, FloatDType::F32, false);

        let seq_len = 32;
        let top_k = 4;
        let hidden_dim = 12;
        let tokens: Vec<u32> = (0..seq_len).map(|i| (i % 8) as u32).collect();
        let mut ids = Vec::with_capacity(seq_len * top_k);
        let mut logits = Vec::with_capacity(seq_len * top_k);
        let mut hidden_bf16 = Vec::with_capacity(seq_len * hidden_dim);
        for i in 0..seq_len {
            let target = (i % 8) as u32;
            ids.extend_from_slice(&[
                target,
                (target + 1) % 64,
                (target + 2) % 64,
                (target + 3) % 64,
            ]);
            logits.extend_from_slice(&[4.0, 1.0, 0.0, -1.0]);
            for h in 0..hidden_dim {
                let v = if h == (target as usize) { 1.0 } else { 0.0 };
                hidden_bf16.push(data::f32_to_bf16_bits(v));
            }
        }
        let shard = TopKTeacherShard {
            seq_len,
            top_k,
            hidden_dim,
            tokens,
            ids,
            logits,
            hidden_bf16,
        };
        let cfg = TrainConfig {
            batch_size: 2,
            seq_len: 8,
            steps: 12,
            lr: 1e-2,
            warmup_steps: 2,
            adamw: AdamWConfig::default(),
            beta: 0.5,
            kd_weight: 1.0,
            kd_temp: 2.0,
            log_every: 0,
            save_every: 0,
            out_path: None,
        };
        let summary = train(&mut trainable, &DataSource::Teacher(shard), &cfg, &device).unwrap();
        assert!(summary.final_loss < summary.initial_loss * 0.7);
        let cond_after: Vec<f32> = trainable
            .model
            .cond_proj
            .as_ref()
            .unwrap()
            .weight
            .clone()
            .into_data()
            .try_to_vec()
            .unwrap();
        assert_ne!(cond_before, cond_after, "cond_proj must receive gradients");
    }

    #[test]
    fn eagle_hidden_regression_reduces_loss_in_f32_and_bf16() {
        let device = Device::flex();
        let seq_len = 32;
        let hidden_dim = 12;
        let tokens: Vec<u32> = (0..seq_len).map(|i| (i % 8) as u32).collect();
        let mut embed_bf16 = Vec::with_capacity(seq_len * hidden_dim);
        let mut hidden_bf16 = Vec::with_capacity(seq_len * hidden_dim);
        for i in 0..seq_len {
            let tok = i % 8;
            for h in 0..hidden_dim {
                let e = if h == tok { 1.0 } else { 0.0 };
                let prev = if i > 0 && h == ((i - 1) % 8) {
                    1.0
                } else {
                    0.0
                };
                embed_bf16.push(data::f32_to_bf16_bits(e));
                hidden_bf16.push(data::f32_to_bf16_bits(prev));
            }
        }
        let shard = EagleShard {
            seq_len,
            hidden_dim,
            tokens,
            embed_bf16,
            hidden_bf16,
        };
        let ds = DataSource::Eagle(shard);
        for dtype in [FloatDType::F32, FloatDType::BF16] {
            let mut model_cfg = PhotonConfig::tiny();
            model_cfg.vocab = 248_320;
            model_cfg.eagle_hidden_dim = Some(hidden_dim);
            let model = Photon::new(model_cfg, &device);
            let mut trainable = TrainablePhoton::new(model, dtype, false);
            let cfg = TrainConfig {
                batch_size: 2,
                seq_len: 8,
                steps: 40,
                lr: 1e-2,
                warmup_steps: 2,
                adamw: AdamWConfig::default(),
                beta: 0.0,
                kd_weight: 0.0,
                kd_temp: 1.0,
                log_every: 0,
                save_every: 0,
                out_path: None,
            };
            let summary = train(&mut trainable, &ds, &cfg, &device).unwrap();
            assert!(
                summary.final_loss < summary.initial_loss * 0.7,
                "{dtype:?}: EAGLE loss did not drop enough ({} -> {})",
                summary.initial_loss,
                summary.final_loss
            );
        }
    }

    #[test]
    fn eagle_kl_plus_hidden_reduces_loss_in_f32_and_bf16() {
        let device = Device::flex();
        let seq_len = 32;
        let top_k = 4;
        let hidden_dim = 12;
        let vocab = 32;
        let tokens: Vec<u32> = (0..seq_len).map(|i| (i % 8) as u32).collect();
        let mut ids = Vec::with_capacity(seq_len * top_k);
        let mut logits = Vec::with_capacity(seq_len * top_k);
        let mut hidden_bf16 = Vec::with_capacity(seq_len * hidden_dim);
        for i in 0..seq_len {
            let target = (i % 8) as u32;
            ids.extend_from_slice(&[
                target,
                (target + 1) % vocab as u32,
                (target + 2) % vocab as u32,
                (target + 3) % vocab as u32,
            ]);
            logits.extend_from_slice(&[4.0, 1.0, 0.0, -1.0]);
            for h in 0..hidden_dim {
                let prev = if i > 0 && h == ((i - 1) % 8) {
                    1.0
                } else {
                    0.0
                };
                hidden_bf16.push(data::f32_to_bf16_bits(prev));
            }
        }
        for dtype in [FloatDType::F32, FloatDType::BF16] {
            let dt = photon_lm::burn_tensor::DType::from(dtype);
            let embed = photon_lm::burn_tensor::Tensor::<2>::random(
                [vocab, hidden_dim],
                photon_lm::burn_tensor::Distribution::Normal(0.0, 0.2),
                (&device, dt),
            )
            .autodiff();
            let lm_head = photon_lm::burn_tensor::Tensor::<2>::random(
                [hidden_dim, vocab],
                photon_lm::burn_tensor::Distribution::Normal(0.0, 0.2),
                (&device, dt),
            )
            .autodiff();
            let base = BaseHead {
                vocab,
                hidden: hidden_dim,
                embed,
                lm_head,
            };
            let mut model_cfg = PhotonConfig::tiny();
            model_cfg.vocab = vocab;
            model_cfg.eagle_hidden_dim = Some(hidden_dim);
            let model = Photon::new(model_cfg, &device);
            let mut trainable = TrainablePhoton::new(model, dtype, false);
            let cfg = TrainConfig {
                batch_size: 2,
                seq_len: 8,
                steps: 40,
                lr: 1e-2,
                warmup_steps: 2,
                adamw: AdamWConfig::default(),
                beta: 0.5,
                kd_weight: 1.0,
                kd_temp: 2.0,
                log_every: 0,
                save_every: 0,
                out_path: None,
            };
            let ds = DataSource::EagleKl {
                shard: TopKTeacherShard {
                    seq_len,
                    top_k,
                    hidden_dim,
                    tokens: tokens.clone(),
                    ids: ids.clone(),
                    logits: logits.clone(),
                    hidden_bf16: hidden_bf16.clone(),
                },
                base,
            };
            let summary = train(&mut trainable, &ds, &cfg, &device).unwrap();
            assert!(
                summary.final_loss < summary.initial_loss * 0.7,
                "{dtype:?}: EagleKl loss did not drop enough ({} -> {})",
                summary.initial_loss,
                summary.final_loss
            );
        }
    }
}
