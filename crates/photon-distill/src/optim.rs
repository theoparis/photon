//! Mixed-precision AdamW optimizer with F32 master weights for [`Photon`].

use photon_lm::{
    Photon,
    burn_tensor::{DType, FloatDType, Gradients, Tensor},
    encoder::Chunker,
};

/// AdamW hyperparameters.
#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// Global L2 gradient norm clip (`0.0` disables clipping).
    pub grad_clip: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.01,
            grad_clip: 1.0,
        }
    }
}

struct ParamSlot<const D: usize> {
    master: Tensor<D>,
    m: Tensor<D>,
    v: Tensor<D>,
    decay: bool,
}

impl<const D: usize> ParamSlot<D> {
    fn new(param: &Tensor<D>, decay: bool) -> Self {
        let inner = param.clone().inner();
        let master = if inner.dtype() == DType::F32 {
            inner
        } else {
            inner.cast(FloatDType::F32)
        };
        let device = master.device();
        let shape = master.dims();
        let m = Tensor::<D>::zeros(shape, (&device, DType::F32));
        let v = Tensor::<D>::zeros(shape, (&device, DType::F32));
        Self {
            master,
            m,
            v,
            decay,
        }
    }
}

fn make_leaf<const D: usize>(master: &Tensor<D>, compute_dtype: FloatDType) -> Tensor<D> {
    let t = if master.dtype() == DType::from(compute_dtype) {
        master.clone()
    } else {
        master.clone().cast(compute_dtype)
    };
    t.autodiff().require_grad()
}

fn make_frozen<const D: usize>(param: &Tensor<D>, compute_dtype: FloatDType) -> Tensor<D> {
    let inner = param.clone().inner();
    let t = if inner.dtype() == DType::from(compute_dtype) {
        inner
    } else {
        inner.cast(compute_dtype)
    };
    t.autodiff()
}

/// A [`Photon`] model paired with F32 master weights and AdamW optimizer state.
pub struct TrainablePhoton {
    pub model: Photon,
    pub compute_dtype: FloatDType,
    pub freeze_embed: bool,
    step_count: usize,
    slots_1d: Vec<ParamSlot<1>>,
    slots_2d: Vec<ParamSlot<2>>,
}

impl TrainablePhoton {
    /// Wrap `model` for autodiff training in `compute_dtype` (e.g. `BF16`, `F16`, or `F32`)
    /// with F32 master weights and AdamW moments.
    ///
    /// When `freeze_embed` is `true`, `embed`, `decoder_embed`, and `lm_head` stay frozen
    /// (no gradients or AdamW state allocated for them).
    pub fn new(mut model: Photon, compute_dtype: FloatDType, freeze_embed: bool) -> Self {
        let mut slots_1d = Vec::new();
        let mut slots_2d = Vec::new();

        if freeze_embed {
            model.embed = make_frozen(&model.embed, compute_dtype);
            if let Some(de) = &mut model.decoder_embed {
                *de = make_frozen(de, compute_dtype);
            }
            model.lm_head.weight = make_frozen(&model.lm_head.weight, compute_dtype);
            model.lm_head.bias = make_frozen(&model.lm_head.bias, compute_dtype);
        }

        for_each_trainable_param(&mut model, freeze_embed, &mut |param| match param {
            ParamRef::D1(p1) => {
                let slot = ParamSlot::new(p1, false);
                *p1 = make_leaf(&slot.master, compute_dtype);
                slots_1d.push(slot);
            }
            ParamRef::D2(p2) => {
                let slot = ParamSlot::new(p2, true);
                *p2 = make_leaf(&slot.master, compute_dtype);
                slots_2d.push(slot);
            }
        });

        // Ensure RoPE tables also live on the autodiff device in compute_dtype.
        for enc in &mut model.encoder {
            enc.rope = enc.rope.clone().cast(compute_dtype);
        }
        for dec in &mut model.decoder {
            dec.local.rope = dec.local.rope.clone().cast(compute_dtype);
        }

        Self {
            model,
            compute_dtype,
            freeze_embed,
            step_count: 0,
            slots_1d,
            slots_2d,
        }
    }

    /// Number of trainable scalar parameters.
    pub fn trainable_params(&self) -> usize {
        let n1: usize = self.slots_1d.iter().map(|s| s.master.dims()[0]).sum();
        let n2: usize = self
            .slots_2d
            .iter()
            .map(|s| s.master.dims()[0] * s.master.dims()[1])
            .sum();
        n1 + n2
    }

    /// Apply one AdamW optimizer step using `grads`, returning the pre-clip global L2 grad norm.
    pub fn step(&mut self, grads: &mut Gradients, lr: f32, cfg: &AdamWConfig) -> f32 {
        self.step_count += 1;
        let mut grads_1d: Vec<Option<Tensor<1>>> = Vec::with_capacity(self.slots_1d.len());
        let mut grads_2d: Vec<Option<Tensor<2>>> = Vec::with_capacity(self.slots_2d.len());
        let mut sq_norm = 0.0f64;

        for_each_trainable_param(
            &mut self.model,
            self.freeze_embed,
            &mut |param| match param {
                ParamRef::D1(p1) => {
                    let g = p1.grad_remove(grads).map(|g| {
                        let g32 = if g.dtype() == DType::F32 {
                            g
                        } else {
                            g.cast(FloatDType::F32)
                        };
                        sq_norm += g32.clone().powf_scalar(2.0).sum().into_scalar::<f32>() as f64;
                        g32
                    });
                    grads_1d.push(g);
                }
                ParamRef::D2(p2) => {
                    let g = p2.grad_remove(grads).map(|g| {
                        let g32 = if g.dtype() == DType::F32 {
                            g
                        } else {
                            g.cast(FloatDType::F32)
                        };
                        sq_norm += g32.clone().powf_scalar(2.0).sum().into_scalar::<f32>() as f64;
                        g32
                    });
                    grads_2d.push(g);
                }
            },
        );

        let gnorm = sq_norm.sqrt() as f32;
        let clip_scale = if cfg.grad_clip > 0.0 && gnorm > cfg.grad_clip {
            cfg.grad_clip / (gnorm + 1e-6)
        } else {
            1.0
        };

        let bc1 = 1.0 - cfg.beta1.powi(self.step_count as i32);
        let bc2 = 1.0 - cfg.beta2.powi(self.step_count as i32);
        let step_size = lr / bc1;

        let mut i1 = 0usize;
        let mut i2 = 0usize;
        let compute_dtype = self.compute_dtype;

        for_each_trainable_param(
            &mut self.model,
            self.freeze_embed,
            &mut |param| match param {
                ParamRef::D1(p1) => {
                    let slot = &mut self.slots_1d[i1];
                    if let Some(g) = grads_1d[i1].take() {
                        adamw_update(slot, g, clip_scale, lr, step_size, bc2, cfg);
                    }
                    *p1 = make_leaf(&slot.master, compute_dtype);
                    i1 += 1;
                }
                ParamRef::D2(p2) => {
                    let slot = &mut self.slots_2d[i2];
                    if let Some(g) = grads_2d[i2].take() {
                        adamw_update(slot, g, clip_scale, lr, step_size, bc2, cfg);
                    }
                    *p2 = make_leaf(&slot.master, compute_dtype);
                    i2 += 1;
                }
            },
        );

        gnorm
    }
}

fn adamw_update<const D: usize>(
    slot: &mut ParamSlot<D>,
    grad: Tensor<D>,
    clip_scale: f32,
    lr: f32,
    step_size: f32,
    bc2: f32,
    cfg: &AdamWConfig,
) {
    let g = if clip_scale < 1.0 {
        grad.mul_scalar(clip_scale)
    } else {
        grad
    };
    slot.m = slot
        .m
        .clone()
        .mul_scalar(cfg.beta1)
        .add(g.clone().mul_scalar(1.0 - cfg.beta1));
    slot.v = slot
        .v
        .clone()
        .mul_scalar(cfg.beta2)
        .add(g.clone().mul(g).mul_scalar(1.0 - cfg.beta2));
    let denom = slot.v.clone().div_scalar(bc2).sqrt().add_scalar(cfg.eps);
    let update = slot.m.clone().div(denom).mul_scalar(step_size);
    let mut master = slot.master.clone();
    if slot.decay && cfg.weight_decay > 0.0 {
        master = master.mul_scalar(1.0 - lr * cfg.weight_decay);
    }
    slot.master = master.sub(update);
}

enum ParamRef<'a> {
    D1(&'a mut Tensor<1>),
    D2(&'a mut Tensor<2>),
}

fn visit_linear(linear: &mut photon_lm::layers::Linear, f: &mut dyn FnMut(ParamRef<'_>)) {
    f(ParamRef::D2(&mut linear.weight));
    f(ParamRef::D1(&mut linear.bias));
}

fn visit_block(block: &mut photon_lm::block::TransformerBlock, f: &mut dyn FnMut(ParamRef<'_>)) {
    f(ParamRef::D1(&mut block.attn_norm.gamma));
    visit_linear(&mut block.attn.qkv, f);
    visit_linear(&mut block.attn.out, f);
    if let Some(qn) = &mut block.attn.q_norm {
        f(ParamRef::D1(&mut qn.gamma));
    }
    if let Some(kn) = &mut block.attn.k_norm {
        f(ParamRef::D1(&mut kn.gamma));
    }
    if let Some(gate) = &mut block.attn.gate {
        visit_linear(gate, f);
    }
    f(ParamRef::D1(&mut block.ffn_norm.gamma));
    visit_linear(&mut block.ffn.gate, f);
    visit_linear(&mut block.ffn.up, f);
    visit_linear(&mut block.ffn.down, f);
}

fn for_each_trainable_param(
    model: &mut Photon,
    freeze_embed: bool,
    f: &mut dyn FnMut(ParamRef<'_>),
) {
    if !freeze_embed && model.config.eagle_hidden_dim.is_none() {
        f(ParamRef::D2(&mut model.embed));
        if let Some(de) = &mut model.decoder_embed {
            f(ParamRef::D2(de));
        }
        visit_linear(&mut model.lm_head, f);
    }
    if let Some(proj) = &mut model.cond_proj {
        visit_linear(proj, f);
    }
    if let Some(ein) = &mut model.eagle_in {
        visit_linear(ein, f);
    }
    if let Some(eout) = &mut model.eagle_out {
        visit_linear(eout, f);
    }
    for s in &mut model.start_latents {
        f(ParamRef::D1(s));
    }
    for enc in &mut model.encoder {
        if let Chunker::Linear { linear, norm } = &mut enc.chunker {
            visit_linear(linear, f);
            f(ParamRef::D1(&mut norm.gamma));
        }
        for b in &mut enc.blocks {
            visit_block(b, f);
        }
    }
    for dec in &mut model.decoder {
        visit_linear(&mut dec.converter.linear, f);
        for b in &mut dec.local.blocks {
            visit_block(b, f);
        }
        visit_linear(&mut dec.local.out_proj, f);
    }
}
