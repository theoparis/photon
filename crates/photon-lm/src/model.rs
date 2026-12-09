//! PHOTON model assembly and forward pass.

use burn_tensor::{Device, Distribution, FloatDType, Int, Tensor};

use crate::{
    config::PhotonConfig, decoder::DecoderLevel, encoder::EncoderLevel, index::Hierarchy,
    layers::Linear,
};

/// Optional outputs of a forward pass.
#[derive(Debug)]
pub struct PhotonOutput {
    /// Reconstruction logits `[T, vocab]`: row `t` predicts token `t` from
    /// tokens `< t`. This is the internal convention, not the shifted causal-LM
    /// contract; use [`Photon::next_token_logits`] for the latter.
    pub reconstruction_logits: Tensor<2>,
    /// `X̂^(l-1)` for `l = 1..=L`, finest first: index 0 is `X̂^(0)`.
    pub reconstructions: Vec<Tensor<2>>,
    /// `X^(l)` for `l = 0..=L`: index 0 is the token embedding.
    pub encoder_states: Vec<Tensor<2>>,
    /// Level bookkeeping for this sequence length.
    pub hierarchy: Hierarchy,
}

/// Outputs of a batched forward pass (`[B, T]`).
#[derive(Debug)]
pub struct BatchedPhotonOutput {
    /// Reconstruction logits `[B, T, vocab]`.
    pub reconstruction_logits: Tensor<3>,
    /// `X̂^(l-1)` for `l = 1..=L`, finest first: `[B, M_{l-1}, D_{l-1}]`.
    pub reconstructions: Vec<Tensor<3>>,
    /// `X^(l)` for `l = 0..=L`: `[B, M_l, D_l]`.
    pub encoder_states: Vec<Tensor<3>>,
    /// Level bookkeeping for this sequence length.
    pub hierarchy: Hierarchy,
}

/// Outputs of an EAGLE-style batched hidden-state drafter pass (`[B, T, H]`).
#[derive(Debug)]
pub struct EagleBatchedOutput {
    /// Predicted base-model hidden states `[B, T, H]` (aligned to `h_prev[t]`).
    pub predicted_hidden: Tensor<3>,
    /// `X̂^(l-1)` for `l = 1..=L`, finest first: `[B, M_{l-1}, D_{l-1}]`.
    pub reconstructions: Vec<Tensor<3>>,
    /// `X^(l)` for `l = 0..=L`: `[B, M_l, D_l]`.
    pub encoder_states: Vec<Tensor<3>>,
    /// Level bookkeeping for this sequence length.
    pub hierarchy: Hierarchy,
}

/// The full hierarchical autoregressive model.
#[derive(Debug, Clone)]
pub struct Photon {
    pub config: PhotonConfig,
    pub device: Device,
    /// Encoder token embedding `[vocab, D_0]`.
    pub embed: Tensor<2>,
    /// Decoder token embedding `[vocab, D_0^dec]` when the decoder width
    /// differs from the encoder's; otherwise the decoder reuses `embed`.
    pub decoder_embed: Option<Tensor<2>>,
    /// Optional external hidden-state projection `[cond_dim, D_0]` added to
    /// encoder token embeddings when `config.cond_dim` is set.
    pub cond_proj: Option<Linear>,
    /// Optional EAGLE input fusion `[2 * H, D_0]` when `config.eagle_hidden_dim` is set.
    pub eagle_in: Option<Linear>,
    /// Optional EAGLE output head `[D_0^dec, H]` when `config.eagle_hidden_dim` is set.
    pub eagle_out: Option<Linear>,
    /// Encoder levels, level 1 first.
    pub encoder: Vec<EncoderLevel>,
    /// Decoder levels, level 1 first.
    pub decoder: Vec<DecoderLevel>,
    /// Output head `D_0 -> vocab`.
    pub lm_head: Linear,
    /// Learned start latent `X̂^(l)_0` per level, `[D_l]`.
    pub start_latents: Vec<Tensor<1>>,
}

impl Photon {
    /// Build a randomly initialized model.
    ///
    /// # Panics
    /// Panics if the configuration is invalid.
    pub fn new(config: PhotonConfig, device: &Device) -> Self {
        if let Err(err) = config.validate() {
            panic!("invalid PHOTON config: {err}");
        }
        let levels = config.levels();
        let decoder_d_model = config.decoder_d_model();
        let (embed, decoder_embed, lm_head, eagle_in, eagle_out) =
            if let Some(h) = config.eagle_hidden_dim {
                (
                    Tensor::<2>::zeros([1, config.d_model], device),
                    None,
                    Linear::from_parts(
                        Tensor::<2>::zeros([1, 1], device),
                        Tensor::<1>::zeros([1], device),
                    ),
                    Some(Linear::new(2 * h, config.d_model, device)),
                    Some(Linear::new(decoder_d_model, h, device)),
                )
            } else {
                let embed = Tensor::<2>::random(
                    [config.vocab, config.d_model],
                    Distribution::Normal(0.0, 0.02),
                    device,
                );
                let decoder_embed = (decoder_d_model != config.d_model).then(|| {
                    Tensor::<2>::random(
                        [config.vocab, decoder_d_model],
                        Distribution::Normal(0.0, 0.02),
                        device,
                    )
                });
                let lm_head = Linear::new(decoder_d_model, config.vocab, device);
                (embed, decoder_embed, lm_head, None, None)
            };
        let cond_proj = config
            .cond_dim
            .map(|cond_dim| Linear::new(cond_dim, config.d_model, device));
        let encoder = (1..=levels)
            .map(|l| {
                let max_units = config.max_seq_len / config.cumulative_chunk(l - 1);
                EncoderLevel::new(
                    &config.levels[l - 1],
                    config.input_hidden(l),
                    max_units,
                    config.norm_eps,
                    device,
                )
            })
            .collect();
        let decoder = (1..=levels)
            .map(|l| {
                let cfg = &config.levels[l - 1];
                let max_seq = cfg.converter_rank + cfg.chunk_len - 1;
                DecoderLevel::new(
                    cfg,
                    config.decoder_input_hidden(l),
                    max_seq,
                    config.norm_eps,
                    device,
                )
            })
            .collect();
        let start_latents = config
            .levels
            .iter()
            .map(|level| {
                Tensor::<1>::random([level.hidden], Distribution::Normal(0.0, 0.02), device)
            })
            .collect();
        Self {
            config,
            device: device.clone(),
            embed,
            decoder_embed,
            cond_proj,
            eagle_in,
            eagle_out,
            encoder,
            decoder,
            lm_head,
            start_latents,
        }
    }

    /// Cast all model parameters and RoPE tables to `dtype` (e.g. `FloatDType::BF16`
    /// or `FloatDType::F16`).
    pub fn cast(self, dtype: FloatDType) -> Self {
        Self {
            config: self.config,
            device: self.device,
            embed: self.embed.cast(dtype),
            decoder_embed: self.decoder_embed.map(|e| e.cast(dtype)),
            cond_proj: self.cond_proj.map(|p| p.cast(dtype)),
            eagle_in: self.eagle_in.map(|p| p.cast(dtype)),
            eagle_out: self.eagle_out.map(|p| p.cast(dtype)),
            encoder: self.encoder.into_iter().map(|e| e.cast(dtype)).collect(),
            decoder: self.decoder.into_iter().map(|d| d.cast(dtype)).collect(),
            lm_head: self.lm_head.cast(dtype),
            start_latents: self
                .start_latents
                .into_iter()
                .map(|s| s.cast(dtype))
                .collect(),
        }
    }

    /// Chunk lengths, bottom first.
    pub fn chunk_lens(&self) -> Vec<usize> {
        self.config.levels.iter().map(|l| l.chunk_len).collect()
    }

    /// Decoder-side token states `[T, D_0^dec]`.
    pub fn decoder_token_states(&self, tokens: Tensor<1, Int>) -> Tensor<2> {
        match &self.decoder_embed {
            Some(embed) => embed.clone().select(0, tokens.to_device(&embed.device())),
            None => self
                .embed
                .clone()
                .select(0, tokens.to_device(&self.embed.device())),
        }
    }

    /// Batched decoder-side token states `[B, T, D_0^dec]`.
    pub fn decoder_token_states_batched(&self, tokens: Tensor<2, Int>) -> Tensor<3> {
        let [batch, seq_len] = tokens.dims();
        let flat = tokens.reshape([batch * seq_len]);
        let states = self.decoder_token_states(flat);
        let dim = states.dims()[1];
        states.reshape([batch, seq_len, dim])
    }

    /// Run only the bottom-up encoder hierarchy on `[B, T]` token ids.
    pub fn encode_batched(&self, tokens: Tensor<2, Int>) -> Vec<Tensor<3>> {
        self.encode_batched_with_cond(tokens, None)
    }

    /// Run only the bottom-up encoder hierarchy on `[B, T]` token ids with
    /// optional external conditioning states `[B, T, cond_dim]`.
    pub fn encode_batched_with_cond(
        &self,
        tokens: Tensor<2, Int>,
        cond: Option<Tensor<3>>,
    ) -> Vec<Tensor<3>> {
        let [batch, seq_len] = tokens.dims();
        Hierarchy::new(seq_len, &self.chunk_lens())
            .unwrap_or_else(|err| panic!("cannot build hierarchy for {seq_len} tokens: {err}"));

        let flat = tokens.reshape([batch * seq_len]);
        let mut x0 = self
            .embed
            .clone()
            .select(0, flat.to_device(&self.embed.device()))
            .reshape([batch, seq_len, self.config.d_model]);
        if let (Some(proj), Some(h)) = (&self.cond_proj, cond) {
            let projected = proj.forward_3d(h);
            let target_dev = x0.device();
            let projected = if projected.device() == target_dev {
                projected
            } else {
                projected.to_device(&target_dev)
            };
            x0 = x0.add(projected);
        }
        let mut encoder_states = vec![x0];
        for (i, level) in self.encoder.iter().enumerate() {
            let x = level.forward_batched(encoder_states[i].clone());
            encoder_states.push(x);
        }
        encoder_states
    }

    /// Run the full encoder/decoder hierarchy on a batch of `[B, T]` token ids.
    pub fn forward_batched(&self, tokens: Tensor<2, Int>) -> BatchedPhotonOutput {
        self.forward_batched_with_cond(tokens, None)
    }

    /// Run the full encoder/decoder hierarchy on `[B, T]` token ids with
    /// optional external conditioning states `[B, T, cond_dim]`.
    pub fn forward_batched_with_cond(
        &self,
        tokens: Tensor<2, Int>,
        cond: Option<Tensor<3>>,
    ) -> BatchedPhotonOutput {
        let [_batch, seq_len] = tokens.dims();
        let hierarchy = Hierarchy::new(seq_len, &self.chunk_lens())
            .unwrap_or_else(|err| panic!("cannot build hierarchy for {seq_len} tokens: {err}"));

        let encoder_states = self.encode_batched_with_cond(tokens.clone(), cond);
        let decoder_x0 = self.decoder_token_states_batched(tokens);
        let levels = self.config.levels();
        let mut x_hat = encoder_states[levels].clone();
        let mut reconstructions = vec![None; levels];
        for l in (1..=levels).rev() {
            let units = hierarchy.units(l);
            let prev = shift_right_batched(x_hat.clone(), &self.start_latents[l - 1], units);
            let target = if l == 1 {
                decoder_x0.clone()
            } else {
                encoder_states[l - 1].clone()
            };
            x_hat = self.decoder[l - 1].forward_teacher_batched(prev, target);
            reconstructions[l - 1] = Some(x_hat.clone());
        }

        let reconstruction_logits = self.lm_head.forward_3d(x_hat);
        BatchedPhotonOutput {
            reconstruction_logits,
            reconstructions: reconstructions.into_iter().map(Option::unwrap).collect(),
            encoder_states,
            hierarchy,
        }
    }

    /// Run only the bottom-up encoder hierarchy on precomputed `[T, D_0]` features.
    pub fn encode_features(&self, x0: Tensor<2>) -> Vec<Tensor<2>> {
        let seq_len = x0.dims()[0];
        Hierarchy::new(seq_len, &self.chunk_lens())
            .unwrap_or_else(|err| panic!("cannot build hierarchy for {seq_len} tokens: {err}"));
        let mut encoder_states = vec![x0];
        for (i, level) in self.encoder.iter().enumerate() {
            let x = level.forward(encoder_states[i].clone());
            encoder_states.push(x);
        }
        encoder_states
    }

    /// Run only the bottom-up encoder hierarchy on precomputed `[B, T, D_0]` features.
    pub fn encode_features_batched(&self, x0: Tensor<3>) -> Vec<Tensor<3>> {
        let [_batch, seq_len, _dim] = x0.dims();
        Hierarchy::new(seq_len, &self.chunk_lens())
            .unwrap_or_else(|err| panic!("cannot build hierarchy for {seq_len} tokens: {err}"));
        let mut encoder_states = vec![x0];
        for (i, level) in self.encoder.iter().enumerate() {
            let x = level.forward_batched(encoder_states[i].clone());
            encoder_states.push(x);
        }
        encoder_states
    }

    /// Project `[T, H]` base token embeddings and `[T, H]` base hidden states into
    /// `[T, D_0]` EAGLE encoder features.
    pub fn eagle_project_input(&self, embed: Tensor<2>, h_prev: Tensor<2>) -> Tensor<2> {
        let proj = self
            .eagle_in
            .as_ref()
            .expect("eagle_project_input requires config.eagle_hidden_dim");
        let dt = proj.weight.dtype();
        let embed = if embed.dtype() == dt {
            embed
        } else {
            embed.cast(burn_tensor::FloatDType::from(dt))
        };
        let h_prev = if h_prev.dtype() == dt {
            h_prev
        } else {
            h_prev.cast(burn_tensor::FloatDType::from(dt))
        };
        let cat = Tensor::cat(vec![embed, h_prev], 1);
        proj.forward(cat)
    }

    /// Project `[B, T, H]` base token embeddings and `[B, T, H]` base hidden states
    /// into `[B, T, D_0]` EAGLE encoder features.
    pub fn eagle_project_input_batched(&self, embed: Tensor<3>, h_prev: Tensor<3>) -> Tensor<3> {
        let proj = self
            .eagle_in
            .as_ref()
            .expect("eagle_project_input_batched requires config.eagle_hidden_dim");
        let dt = proj.weight.dtype();
        let embed = if embed.dtype() == dt {
            embed
        } else {
            embed.cast(burn_tensor::FloatDType::from(dt))
        };
        let h_prev = if h_prev.dtype() == dt {
            h_prev
        } else {
            h_prev.cast(burn_tensor::FloatDType::from(dt))
        };
        let cat = Tensor::cat(vec![embed, h_prev], 2);
        proj.forward_3d(cat)
    }

    /// Run the EAGLE-style hidden-state drafter forward pass on `[B, T, H]` base
    /// embeddings and `[B, T, H]` base hidden states, returning predicted `[B, T, H]`
    /// next-token hidden states.
    pub fn forward_eagle_batched(&self, embed: Tensor<3>, h_prev: Tensor<3>) -> EagleBatchedOutput {
        let [_batch, seq_len, _h] = embed.dims();
        let hierarchy = Hierarchy::new(seq_len, &self.chunk_lens())
            .unwrap_or_else(|err| panic!("cannot build hierarchy for {seq_len} tokens: {err}"));

        let x0 = self.eagle_project_input_batched(embed, h_prev);
        let encoder_states = self.encode_features_batched(x0);
        let levels = self.config.levels();
        let mut x_hat = encoder_states[levels].clone();
        let mut reconstructions = vec![None; levels];
        for l in (1..=levels).rev() {
            let units = hierarchy.units(l);
            let prev = shift_right_batched(x_hat.clone(), &self.start_latents[l - 1], units);
            let target = encoder_states[l - 1].clone();
            x_hat = self.decoder[l - 1].forward_teacher_batched(prev, target);
            reconstructions[l - 1] = Some(x_hat.clone());
        }

        let out_head = self
            .eagle_out
            .as_ref()
            .expect("forward_eagle_batched requires config.eagle_hidden_dim");
        let predicted_hidden = out_head.forward_3d(x_hat);
        EagleBatchedOutput {
            predicted_hidden,
            reconstructions: reconstructions.into_iter().map(Option::unwrap).collect(),
            encoder_states,
            hierarchy,
        }
    }

    /// Run the full encoder/decoder hierarchy on `[T]` token ids.
    pub fn forward(&self, tokens: Tensor<1, Int>) -> PhotonOutput {
        self.forward_with_prefix(tokens, false)
    }

    /// Diagnostic forward that conditions each chunk on the true encoder-side
    /// latent instead of the reconstructed one.
    ///
    /// This is non-causal and must never be used for generation. It measures
    /// how much of the hierarchy's error comes from the converter/interface
    /// rather than the local decoder itself.
    pub fn forward_oracle(&self, tokens: Tensor<1, Int>) -> PhotonOutput {
        self.forward_with_prefix(tokens, true)
    }

    /// Run only the bottom-up encoder hierarchy on `[T]` token ids, returning
    /// `X^(l)` for `l = 0..=L` without running the decoder or `lm_head`.
    pub fn encode(&self, tokens: Tensor<1, Int>) -> Vec<Tensor<2>> {
        self.encode_with_cond(tokens, None)
    }

    /// Run only the bottom-up encoder hierarchy on `[T]` token ids with
    /// optional external conditioning states `[T, cond_dim]`.
    pub fn encode_with_cond(
        &self,
        tokens: Tensor<1, Int>,
        cond: Option<Tensor<2>>,
    ) -> Vec<Tensor<2>> {
        let seq_len = tokens.dims()[0];
        Hierarchy::new(seq_len, &self.chunk_lens())
            .unwrap_or_else(|err| panic!("cannot build hierarchy for {seq_len} tokens: {err}"));

        let mut x0 = self
            .embed
            .clone()
            .select(0, tokens.to_device(&self.embed.device()));
        if let (Some(proj), Some(h)) = (&self.cond_proj, cond) {
            let projected = proj.forward(h);
            let target_dev = x0.device();
            let projected = if projected.device() == target_dev {
                projected
            } else {
                projected.to_device(&target_dev)
            };
            x0 = x0.add(projected);
        }
        let mut encoder_states = vec![x0];
        for (i, level) in self.encoder.iter().enumerate() {
            let x = level.forward(encoder_states[i].clone());
            encoder_states.push(x);
        }
        encoder_states
    }

    fn forward_with_prefix(&self, tokens: Tensor<1, Int>, oracle_prefix: bool) -> PhotonOutput {
        let seq_len = tokens.dims()[0];
        let hierarchy = Hierarchy::new(seq_len, &self.chunk_lens())
            .unwrap_or_else(|err| panic!("cannot build hierarchy for {seq_len} tokens: {err}"));

        let encoder_states = self.encode(tokens.clone());
        let decoder_x0 = self.decoder_token_states(tokens);

        let levels = self.config.levels();
        let mut x_hat = encoder_states[levels].clone();
        let mut reconstructions = vec![None; levels];
        for l in (1..=levels).rev() {
            let units = hierarchy.units(l);
            let source = if oracle_prefix {
                encoder_states[l].clone()
            } else {
                x_hat.clone()
            };
            let prev = shift_right(source, &self.start_latents[l - 1], units);
            let target = if l == 1 {
                decoder_x0.clone()
            } else {
                encoder_states[l - 1].clone()
            };
            x_hat = self.decoder[l - 1].forward_teacher(prev, target);
            reconstructions[l - 1] = Some(x_hat.clone());
        }

        let reconstruction_logits = self.lm_head.forward(x_hat);
        PhotonOutput {
            reconstruction_logits,
            reconstructions: reconstructions.into_iter().map(Option::unwrap).collect(),
            encoder_states,
            hierarchy,
        }
    }

    /// Internal reconstruction logits: row `t` predicts token `t`.
    pub fn reconstruction_logits(&self, tokens: Tensor<1, Int>) -> Tensor<2> {
        self.forward(tokens).reconstruction_logits
    }

    /// Public causal-LM logits: row `t` predicts token `t + 1`.
    ///
    /// Rows before the last are the internal reconstruction rows shifted by
    /// one. The last row is the first step of the next chunk, which is the
    /// same computation generation uses for its first token.
    pub fn next_token_logits(&self, tokens: Tensor<1, Int>) -> Tensor<2> {
        let out = self.forward(tokens);
        let [seq, _vocab] = out.reconstruction_logits.dims();
        let last_parent = out.encoder_states[1]
            .clone()
            .narrow(0, out.encoder_states[1].dims()[0] - 1, 1)
            .squeeze_dim::<1>(0);
        let prefix = self.decoder[0]
            .converter
            .forward(last_parent.unsqueeze_dim::<2>(0))
            .squeeze_dim::<2>(0);
        let cache = self.decoder[0].local.start(&prefix);
        let final_logits = self.lm_head.forward(cache.last.unsqueeze_dim::<2>(0));
        if seq == 1 {
            return final_logits;
        }
        Tensor::cat(
            vec![
                out.reconstruction_logits.narrow(0, 1, seq - 1),
                final_logits,
            ],
            0,
        )
    }
}

/// Shift a level-`l` stream right by one, prepending the learned start latent.
fn shift_right(x: Tensor<2>, start: &Tensor<1>, units: usize) -> Tensor<2> {
    assert_eq!(x.dims()[0], units);
    let x = x.to_device(&start.device());
    let x = if x.dtype() == start.dtype() {
        x
    } else {
        x.cast(FloatDType::from(start.dtype()))
    };
    let start = start.clone().unsqueeze_dim::<2>(0);
    if units == 1 {
        return start;
    }
    let rest = x.narrow(0, 0, units - 1);
    Tensor::cat(vec![start, rest], 0)
}

/// Batched version of [`shift_right`]: `[B, units, D] -> [B, units, D]`.
fn shift_right_batched(x: Tensor<3>, start: &Tensor<1>, units: usize) -> Tensor<3> {
    let [batch, x_units, dim] = x.dims();
    assert_eq!(x_units, units);
    let x = x.to_device(&start.device());
    let x = if x.dtype() == start.dtype() {
        x
    } else {
        x.cast(FloatDType::from(start.dtype()))
    };
    let start = start.clone().reshape([1, 1, dim]).repeat_dim(0, batch);
    if units == 1 {
        return start;
    }
    let rest = x.narrow(1, 0, units - 1);
    Tensor::cat(vec![start, rest], 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device() -> Device {
        crate::test_device()
    }

    fn tokens(t: usize, vocab: usize, device: &Device) -> Tensor<1, Int> {
        let ids: Vec<i32> = (0..t).map(|i| (i % vocab) as i32).collect();
        Tensor::<1, Int>::from_ints(ids.as_slice(), device)
    }

    #[test]
    fn forward_shapes() {
        let device = device();
        let config = PhotonConfig::tiny();
        let model = Photon::new(config, &device);
        let out = model.forward(tokens(8, 64, &device));
        assert_eq!(out.reconstruction_logits.dims(), [8, 64]);
        assert_eq!(out.encoder_states[0].dims(), [8, 8]);
        assert_eq!(out.encoder_states[1].dims(), [4, 16]);
        assert_eq!(out.encoder_states[2].dims(), [2, 16]);
        assert_eq!(out.reconstructions[0].dims(), [8, 8]);
        assert_eq!(out.reconstructions[1].dims(), [4, 16]);
        assert_eq!(out.hierarchy.units(2), 2);
    }

    #[test]
    fn decoder_can_have_its_own_token_width() {
        let device = device();
        let mut config = PhotonConfig::tiny();
        config.decoder_d_model = Some(12);
        config.validate().unwrap();
        let model = Photon::new(config, &device);
        assert!(model.decoder_embed.is_some());
        assert_eq!(model.lm_head.weight.dims(), [12, 64]);
        let out = model.forward(tokens(8, 64, &device));
        assert_eq!(out.reconstructions[0].dims(), [8, 12]);
        assert_eq!(out.reconstruction_logits.dims(), [8, 64]);

        let bundle = model.to_bundle();
        let back = Photon::from_bundle(&bundle, &device).unwrap();
        assert_eq!(back.to_bundle(), bundle);
    }

    #[test]
    fn oracle_prefix_changes_only_lower_levels() {
        let device = device();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let prompt = tokens(8, 64, &device);
        let normal = model.forward(prompt.clone());
        let oracle = model.forward_oracle(prompt);

        let top = |out: &PhotonOutput| -> Vec<f32> {
            out.reconstructions[1]
                .clone()
                .into_data()
                .try_to_vec()
                .unwrap()
        };
        let fine = |out: &PhotonOutput| -> Vec<f32> {
            out.reconstructions[0]
                .clone()
                .into_data()
                .try_to_vec()
                .unwrap()
        };
        assert_eq!(top(&normal), top(&oracle));
        assert_ne!(fine(&normal), fine(&oracle));
    }

    #[test]
    fn next_token_logits_shift_and_final_step() {
        let device = device();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let prompt = tokens(4, 64, &device);
        let internal: Vec<f32> = model
            .forward(prompt.clone())
            .reconstruction_logits
            .into_data()
            .try_to_vec()
            .unwrap();
        let public: Vec<f32> = model
            .next_token_logits(prompt.clone())
            .into_data()
            .try_to_vec()
            .unwrap();
        let vocab = 64;
        for t in 0..3 {
            for d in 0..vocab {
                assert_eq!(public[t * vocab + d], internal[(t + 1) * vocab + d]);
            }
        }
        let final_row = &public[3 * vocab..4 * vocab];
        let expected = final_row
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as i32;
        let generated: Vec<i32> = model
            .generate_greedy(prompt, crate::generate::GenerateConfig::hierarchical(1))
            .into_data()
            .try_to_vec()
            .unwrap();
        assert_eq!(generated[4], expected);
    }

    #[test]
    fn forward_is_causal_across_chunks() {
        let device = device();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let base: Vec<i32> = (0..8).collect();
        let mut changed = base.clone();
        changed[5] += 7;

        let a = model
            .forward(Tensor::<1, Int>::from_ints(base.as_slice(), &device))
            .reconstruction_logits
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let b = model
            .forward(Tensor::<1, Int>::from_ints(changed.as_slice(), &device))
            .reconstruction_logits
            .into_data()
            .try_to_vec::<f32>()
            .unwrap();
        let vocab = 64;
        for pos in 0..5 {
            for d in 0..vocab {
                let i = pos * vocab + d;
                assert!(
                    (a[i] - b[i]).abs() < 1e-5,
                    "token 5 changed logits at position {pos}"
                );
            }
        }
    }

    #[test]
    fn bf16_and_f16_forward_and_loss_match_f32() {
        let device = device();
        let f32_model = Photon::new(PhotonConfig::tiny(), &device);
        let bundle = f32_model.to_bundle();
        let tokens = Tensor::<1, Int>::from_ints([1i32, 2, 3, 4, 5, 6, 7, 8], &device);

        let f32_out = f32_model.forward(tokens.clone());
        let f32_logits: Vec<f32> = f32_out
            .reconstruction_logits
            .clone()
            .into_data()
            .try_to_vec()
            .unwrap();
        let f32_loss = crate::loss::photon_loss(
            f32_out.reconstruction_logits,
            tokens.clone(),
            &f32_out.reconstructions,
            &f32_out.encoder_states,
            &f32_out.hierarchy,
            0.5,
        )
        .total
        .into_scalar::<f32>();

        for (dtype, tol) in [(FloatDType::BF16, 0.15f32), (FloatDType::F16, 0.05f32)] {
            let low = Photon::from_bundle_placed_dtype(bundle.clone(), &|_| device.clone(), dtype)
                .unwrap();
            assert_eq!(low.embed.dtype(), burn_tensor::DType::from(dtype));
            let out = low.forward(tokens.clone());
            assert_eq!(
                out.reconstruction_logits.dtype(),
                burn_tensor::DType::from(dtype)
            );
            let logits: Vec<f32> = out
                .reconstruction_logits
                .clone()
                .cast(FloatDType::F32)
                .into_data()
                .try_to_vec()
                .unwrap();
            let max_diff = f32_logits
                .iter()
                .zip(&logits)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < tol,
                "{dtype:?} max logit diff {max_diff} >= {tol}"
            );

            let loss = crate::loss::photon_loss(
                out.reconstruction_logits,
                tokens.clone(),
                &out.reconstructions,
                &out.encoder_states,
                &out.hierarchy,
                0.5,
            )
            .total
            .into_scalar::<f32>();
            assert!(
                (loss - f32_loss).abs() < tol,
                "{dtype:?} loss {loss} vs f32 {f32_loss}"
            );
        }
    }

    #[test]
    fn batched_forward_and_loss_match_unbatched() {
        let device = device();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let seq_a = [1i32, 2, 3, 4, 5, 6, 7, 8];
        let seq_b = [9i32, 10, 11, 12, 13, 14, 15, 16];

        let out_a = model.forward(Tensor::<1, Int>::from_ints(seq_a, &device));
        let out_b = model.forward(Tensor::<1, Int>::from_ints(seq_b, &device));

        let batch_tokens = Tensor::<2, Int>::from_ints([seq_a, seq_b], &device);
        let batched = model.forward_batched(batch_tokens.clone());
        assert_eq!(batched.reconstruction_logits.dims(), [2, 8, 64]);

        let got_a: Vec<f32> = batched
            .reconstruction_logits
            .clone()
            .narrow(0, 0, 1)
            .squeeze_dim::<2>(0)
            .into_data()
            .try_to_vec()
            .unwrap();
        let got_b: Vec<f32> = batched
            .reconstruction_logits
            .clone()
            .narrow(0, 1, 1)
            .squeeze_dim::<2>(0)
            .into_data()
            .try_to_vec()
            .unwrap();
        let exp_a: Vec<f32> = out_a
            .reconstruction_logits
            .clone()
            .into_data()
            .try_to_vec()
            .unwrap();
        let exp_b: Vec<f32> = out_b
            .reconstruction_logits
            .clone()
            .into_data()
            .try_to_vec()
            .unwrap();

        for (label, got, exp) in [("batch 0", &got_a, &exp_a), ("batch 1", &got_b, &exp_b)] {
            let max_diff = got
                .iter()
                .zip(exp)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "{label} max diff {max_diff}");
        }

        let loss_a = crate::loss::photon_loss(
            out_a.reconstruction_logits,
            Tensor::<1, Int>::from_ints(seq_a, &device),
            &out_a.reconstructions,
            &out_a.encoder_states,
            &out_a.hierarchy,
            0.5,
        )
        .total
        .into_scalar::<f32>();
        let loss_b = crate::loss::photon_loss(
            out_b.reconstruction_logits,
            Tensor::<1, Int>::from_ints(seq_b, &device),
            &out_b.reconstructions,
            &out_b.encoder_states,
            &out_b.hierarchy,
            0.5,
        )
        .total
        .into_scalar::<f32>();
        let loss_batched = crate::loss::photon_loss_batched(
            batched.reconstruction_logits,
            batch_tokens,
            &batched.reconstructions,
            &batched.encoder_states,
            &batched.hierarchy,
            0.5,
        )
        .total
        .into_scalar::<f32>();
        let mean_unbatched = 0.5 * (loss_a + loss_b);
        assert!(
            (loss_batched - mean_unbatched).abs() < 1e-4,
            "batched loss {loss_batched} vs mean {mean_unbatched}"
        );
    }

    #[test]
    fn cond_proj_round_trips_and_conditions_encoder() {
        let device = device();
        let mut config = PhotonConfig::tiny();
        config.cond_dim = Some(12);
        config.validate().unwrap();
        let model = Photon::new(config, &device);
        assert!(model.cond_proj.is_some());

        let bundle = model.to_bundle();
        let back = Photon::from_bundle(&bundle, &device).unwrap();
        assert_eq!(back.to_bundle(), bundle);
        let placed =
            Photon::from_bundle_placed_dtype(bundle.clone(), &|_| device.clone(), FloatDType::BF16)
                .unwrap();
        assert!(placed.cond_proj.is_some());

        let prompt = tokens(8, 64, &device);
        let cond = Tensor::<2>::ones([8, 12], &device);
        let enc_plain = model.encode(prompt.clone());
        let enc_cond = model.encode_with_cond(prompt.clone(), Some(cond.clone()));
        let plain_v: Vec<f32> = enc_plain[0].clone().into_data().try_to_vec().unwrap();
        let cond_v: Vec<f32> = enc_cond[0].clone().into_data().try_to_vec().unwrap();
        assert_ne!(plain_v, cond_v);

        let batch_tok = prompt.unsqueeze_dim::<2>(0);
        let batch_cond = cond.unsqueeze_dim::<3>(0);
        let out_plain = model.forward_batched(batch_tok.clone());
        let out_cond = model.forward_batched_with_cond(batch_tok, Some(batch_cond));
        let lp: Vec<f32> = out_plain
            .reconstruction_logits
            .into_data()
            .try_to_vec()
            .unwrap();
        let lc: Vec<f32> = out_cond
            .reconstruction_logits
            .into_data()
            .try_to_vec()
            .unwrap();
        assert_ne!(lp, lc);
    }

    #[test]
    fn eagle_mode_omits_vocab_tables_and_predicts_hidden_states() {
        let device = device();
        let mut config = PhotonConfig::tiny();
        config.vocab = 100_000;
        config.eagle_hidden_dim = Some(16);
        config.validate().unwrap();

        let model = Photon::new(config, &device);
        assert!(model.eagle_in.is_some());
        assert!(model.eagle_out.is_some());

        let bundle = model.to_bundle();
        assert!(
            !bundle
                .tensors
                .contains_key(crate::bundle::names::TOKEN_EMBED)
        );
        assert!(
            !bundle
                .tensors
                .contains_key(crate::bundle::names::LM_HEAD_WEIGHT)
        );
        assert!(
            bundle
                .tensors
                .contains_key(crate::bundle::names::EAGLE_IN_WEIGHT)
        );
        assert!(
            bundle
                .tensors
                .contains_key(crate::bundle::names::EAGLE_OUT_WEIGHT)
        );

        let back = Photon::from_bundle(&bundle, &device).unwrap();
        assert_eq!(back.to_bundle(), bundle);
        let placed =
            Photon::from_bundle_placed_dtype(bundle, &|_| device.clone(), FloatDType::BF16)
                .unwrap();
        assert!(placed.eagle_in.is_some());

        let embed = Tensor::<3>::ones([2, 8, 16], &device);
        let h_prev = Tensor::<3>::ones([2, 8, 16], &device);
        let out = model.forward_eagle_batched(embed, h_prev);
        assert_eq!(out.predicted_hidden.dims(), [2, 8, 16]);
    }
}
