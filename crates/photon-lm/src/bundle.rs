//! Named, flat weight bundles: the interchange format between the model and
//! the GGUF converter.
//!
//! A bundle is a [`PhotonConfig`] plus a map from canonical tensor names to
//! dense `f32` data. Names are defined in [`names`]. The mapping is total for a
//! fully materialized model, so `to_bundle`/`from_bundle` round-trip exactly.

use std::{collections::BTreeMap, fmt};

use burn_tensor::{DType, Device, FloatDType, Tensor, TensorData};
use serde::{Deserialize, Serialize};

use crate::{
    block::TransformerBlock,
    config::{ConfigError, PhotonConfig},
    decoder::DecoderLevel,
    encoder::{Chunker, EncoderLevel},
    layers::Linear,
    model::Photon,
};

/// Canonical tensor names.
pub mod names {
    /// `[vocab, D_0]` encoder token embedding.
    pub const TOKEN_EMBED: &str = "token_embd.weight";
    /// `[vocab, D_0^dec]` decoder token embedding when the widths differ.
    pub const DECODER_TOKEN_EMBED: &str = "decoder_token_embd.weight";
    /// `[cond_dim, D_0]` external hidden-state conditioning projection weight.
    pub const COND_PROJ_WEIGHT: &str = "cond_proj.weight";
    /// `[D_0]` external hidden-state conditioning projection bias.
    pub const COND_PROJ_BIAS: &str = "cond_proj.bias";
    /// `[2 * H, D_0]` EAGLE input fusion projection weight.
    pub const EAGLE_IN_WEIGHT: &str = "eagle_in.weight";
    /// `[D_0]` EAGLE input fusion projection bias.
    pub const EAGLE_IN_BIAS: &str = "eagle_in.bias";
    /// `[D_0^dec, H]` EAGLE output hidden-state head weight.
    pub const EAGLE_OUT_WEIGHT: &str = "eagle_out.weight";
    /// `[H]` EAGLE output hidden-state head bias.
    pub const EAGLE_OUT_BIAS: &str = "eagle_out.bias";
    /// `[D_0, vocab]` output projection.
    pub const LM_HEAD_WEIGHT: &str = "lm_head.weight";
    /// `[vocab]` output bias.
    pub const LM_HEAD_BIAS: &str = "lm_head.bias";

    /// Learned start latent at a 1-based level.
    pub fn start(level: usize) -> String {
        format!("level.{level}.start")
    }

    /// Encoder chunker projection (linear chunker only).
    pub fn enc_chunker_weight(level: usize) -> String {
        format!("level.{level}.enc.chunker.weight")
    }

    /// Encoder chunker bias (linear chunker only).
    pub fn enc_chunker_bias(level: usize) -> String {
        format!("level.{level}.enc.chunker.bias")
    }

    /// Encoder chunker RMSNorm scale (linear chunker only).
    pub fn enc_chunker_norm(level: usize) -> String {
        format!("level.{level}.enc.chunker.norm.gamma")
    }

    /// Converter projection.
    pub fn dec_converter_weight(level: usize) -> String {
        format!("level.{level}.dec.converter.weight")
    }

    /// Converter bias.
    pub fn dec_converter_bias(level: usize) -> String {
        format!("level.{level}.dec.converter.bias")
    }

    /// Local decoder output projection.
    pub fn dec_out_proj_weight(level: usize) -> String {
        format!("level.{level}.dec.out_proj.weight")
    }

    /// Local decoder output bias.
    pub fn dec_out_proj_bias(level: usize) -> String {
        format!("level.{level}.dec.out_proj.bias")
    }

    /// Prefix of a block inside a level, `level.{l}.{enc|dec}.blocks.{b}`.
    pub fn block(level: usize, side: &str, block: usize) -> String {
        format!("level.{level}.{side}.blocks.{block}")
    }
}

/// One named tensor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TensorEntry {
    /// Logical row-major shape (GGUF stores the reverse).
    pub shape: Vec<usize>,
    /// Row-major `f32` data, `shape.iter().product()` elements.
    pub data: Vec<f32>,
}

impl TensorEntry {
    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

/// A model configuration plus its named tensors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhotonBundle {
    /// Model configuration.
    pub config: PhotonConfig,
    /// Tensors by canonical name.
    pub tensors: BTreeMap<String, TensorEntry>,
}

/// Bundle conversion failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BundleError {
    /// The configuration is invalid.
    Config(ConfigError),
    /// A required tensor is absent.
    Missing(String),
    /// A tensor has the wrong shape or element count.
    Shape {
        /// Tensor name.
        name: String,
        /// Expected logical shape.
        expected: Vec<usize>,
        /// Actual logical shape.
        actual: Vec<usize>,
    },
    /// The binary bundle is malformed.
    Format(String),
}

impl fmt::Display for BundleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(err) => write!(f, "invalid config: {err}"),
            Self::Missing(name) => write!(f, "missing tensor {name}"),
            Self::Shape {
                name,
                expected,
                actual,
            } => write!(
                f,
                "tensor {name}: expected shape {expected:?}, got {actual:?}"
            ),
            Self::Format(msg) => write!(f, "bad bundle: {msg}"),
        }
    }
}

impl std::error::Error for BundleError {}

impl From<ConfigError> for BundleError {
    fn from(value: ConfigError) -> Self {
        Self::Config(value)
    }
}

fn put<const D: usize>(map: &mut BTreeMap<String, TensorEntry>, name: String, t: &Tensor<D>) {
    let f32_t = if t.dtype() == DType::F32 {
        t.clone()
    } else {
        t.clone().cast(FloatDType::F32)
    };
    map.insert(
        name,
        TensorEntry {
            shape: t.dims().to_vec(),
            data: f32_t.into_data().try_to_vec::<f32>().unwrap(),
        },
    );
}

fn get<const D: usize>(
    map: &BTreeMap<String, TensorEntry>,
    name: &str,
    expected: [usize; D],
    device: &Device,
) -> Result<Tensor<D>, BundleError> {
    let entry = map
        .get(name)
        .ok_or_else(|| BundleError::Missing(name.to_string()))?;
    if entry.shape != expected {
        return Err(BundleError::Shape {
            name: name.to_string(),
            expected: expected.to_vec(),
            actual: entry.shape.clone(),
        });
    }
    if entry.numel() != entry.data.len() {
        return Err(BundleError::Shape {
            name: name.to_string(),
            expected: entry.shape.clone(),
            actual: vec![entry.data.len()],
        });
    }
    Ok(Tensor::<D>::from_data(
        TensorData::new(entry.data.clone(), expected),
        device,
    ))
}

fn get_optional<const D: usize>(
    map: &BTreeMap<String, TensorEntry>,
    name: &str,
    expected: [usize; D],
    device: &Device,
) -> Result<Option<Tensor<D>>, BundleError> {
    if map.contains_key(name) {
        get(map, name, expected, device).map(Some)
    } else {
        Ok(None)
    }
}

fn take_tensor<const D: usize>(
    map: &mut BTreeMap<String, TensorEntry>,
    name: &str,
    expected: [usize; D],
    device: &Device,
    dtype: FloatDType,
) -> Result<Tensor<D>, BundleError> {
    let entry = map
        .remove(name)
        .ok_or_else(|| BundleError::Missing(name.to_string()))?;
    if entry.shape != expected {
        return Err(BundleError::Shape {
            name: name.to_string(),
            expected: expected.to_vec(),
            actual: entry.shape,
        });
    }
    if entry.numel() != entry.data.len() {
        return Err(BundleError::Shape {
            name: name.to_string(),
            expected: entry.shape.clone(),
            actual: vec![entry.data.len()],
        });
    }
    let data = TensorData::new(entry.data, expected).convert_dtype(DType::from(dtype));
    Ok(Tensor::<D>::from_data(data, (device, DType::from(dtype))))
}

fn put_block(map: &mut BTreeMap<String, TensorEntry>, prefix: &str, block: &TransformerBlock) {
    put(
        map,
        format!("{prefix}.attn_norm.gamma"),
        &block.attn_norm.gamma,
    );
    put(
        map,
        format!("{prefix}.attn.qkv.weight"),
        &block.attn.qkv.weight,
    );
    put(map, format!("{prefix}.attn.qkv.bias"), &block.attn.qkv.bias);
    put(
        map,
        format!("{prefix}.attn.out.weight"),
        &block.attn.out.weight,
    );
    put(map, format!("{prefix}.attn.out.bias"), &block.attn.out.bias);
    if let Some(norm) = &block.attn.q_norm {
        put(map, format!("{prefix}.attn.q_norm.gamma"), &norm.gamma);
    }
    if let Some(norm) = &block.attn.k_norm {
        put(map, format!("{prefix}.attn.k_norm.gamma"), &norm.gamma);
    }
    if let Some(gate) = &block.attn.gate {
        put(map, format!("{prefix}.attn.gate.weight"), &gate.weight);
        put(map, format!("{prefix}.attn.gate.bias"), &gate.bias);
    }
    put(
        map,
        format!("{prefix}.ffn_norm.gamma"),
        &block.ffn_norm.gamma,
    );
    put(
        map,
        format!("{prefix}.ffn.gate.weight"),
        &block.ffn.gate.weight,
    );
    put(map, format!("{prefix}.ffn.gate.bias"), &block.ffn.gate.bias);
    put(map, format!("{prefix}.ffn.up.weight"), &block.ffn.up.weight);
    put(map, format!("{prefix}.ffn.up.bias"), &block.ffn.up.bias);
    put(
        map,
        format!("{prefix}.ffn.down.weight"),
        &block.ffn.down.weight,
    );
    put(map, format!("{prefix}.ffn.down.bias"), &block.ffn.down.bias);
}

#[allow(clippy::too_many_arguments)]
fn take_block_dtype(
    map: &mut BTreeMap<String, TensorEntry>,
    prefix: &str,
    dim: usize,
    ffn: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    qk_norm: bool,
    attn_gate: bool,
    eps: f64,
    device: &Device,
    dtype: FloatDType,
) -> Result<TransformerBlock, BundleError> {
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let attn_norm = crate::layers::RmsNorm {
        gamma: take_tensor(
            map,
            &format!("{prefix}.attn_norm.gamma"),
            [dim],
            device,
            dtype,
        )?,
        eps,
    };
    let qkv = Linear::from_parts(
        take_tensor(
            map,
            &format!("{prefix}.attn.qkv.weight"),
            [dim, q_dim + 2 * kv_dim],
            device,
            dtype,
        )?,
        take_tensor(
            map,
            &format!("{prefix}.attn.qkv.bias"),
            [q_dim + 2 * kv_dim],
            device,
            dtype,
        )?,
    );
    let out = Linear::from_parts(
        take_tensor(
            map,
            &format!("{prefix}.attn.out.weight"),
            [q_dim, dim],
            device,
            dtype,
        )?,
        take_tensor(
            map,
            &format!("{prefix}.attn.out.bias"),
            [dim],
            device,
            dtype,
        )?,
    );
    let (q_norm, k_norm) = if qk_norm {
        (
            Some(crate::layers::RmsNorm {
                gamma: take_tensor(
                    map,
                    &format!("{prefix}.attn.q_norm.gamma"),
                    [head_dim],
                    device,
                    dtype,
                )?,
                eps,
            }),
            Some(crate::layers::RmsNorm {
                gamma: take_tensor(
                    map,
                    &format!("{prefix}.attn.k_norm.gamma"),
                    [head_dim],
                    device,
                    dtype,
                )?,
                eps,
            }),
        )
    } else {
        (None, None)
    };
    let gate = if attn_gate {
        Some(Linear::from_parts(
            take_tensor(
                map,
                &format!("{prefix}.attn.gate.weight"),
                [dim, q_dim],
                device,
                dtype,
            )?,
            take_tensor(
                map,
                &format!("{prefix}.attn.gate.bias"),
                [q_dim],
                device,
                dtype,
            )?,
        ))
    } else {
        None
    };
    let attn = crate::attention::MultiHeadAttention {
        qkv,
        out,
        heads,
        kv_heads,
        head_dim,
        q_norm,
        k_norm,
        gate,
    };
    let ffn_norm = crate::layers::RmsNorm {
        gamma: take_tensor(
            map,
            &format!("{prefix}.ffn_norm.gamma"),
            [dim],
            device,
            dtype,
        )?,
        eps,
    };
    let ffn = crate::layers::FeedForward {
        gate: Linear::from_parts(
            take_tensor(
                map,
                &format!("{prefix}.ffn.gate.weight"),
                [dim, ffn],
                device,
                dtype,
            )?,
            take_tensor(
                map,
                &format!("{prefix}.ffn.gate.bias"),
                [ffn],
                device,
                dtype,
            )?,
        ),
        up: Linear::from_parts(
            take_tensor(
                map,
                &format!("{prefix}.ffn.up.weight"),
                [dim, ffn],
                device,
                dtype,
            )?,
            take_tensor(map, &format!("{prefix}.ffn.up.bias"), [ffn], device, dtype)?,
        ),
        down: Linear::from_parts(
            take_tensor(
                map,
                &format!("{prefix}.ffn.down.weight"),
                [ffn, dim],
                device,
                dtype,
            )?,
            take_tensor(
                map,
                &format!("{prefix}.ffn.down.bias"),
                [dim],
                device,
                dtype,
            )?,
        ),
    };
    Ok(TransformerBlock {
        attn_norm,
        attn,
        ffn_norm,
        ffn,
    })
}

#[allow(clippy::too_many_arguments)]
fn load_block(
    map: &BTreeMap<String, TensorEntry>,
    prefix: &str,
    dim: usize,
    ffn: usize,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    qk_norm: bool,
    attn_gate: bool,
    eps: f64,
    device: &Device,
) -> Result<TransformerBlock, BundleError> {
    let need2 = |name: String, expected: [usize; 2]| -> Result<Tensor<2>, BundleError> {
        get_optional(map, &name, expected, device)?.ok_or(BundleError::Missing(name))
    };
    let need1 = |name: String, expected: [usize; 1]| -> Result<Tensor<1>, BundleError> {
        get_optional(map, &name, expected, device)?.ok_or(BundleError::Missing(name))
    };
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let mut block = TransformerBlock::with_gqa(dim, heads, kv_heads, head_dim, ffn, eps, device);
    block.attn_norm = crate::layers::RmsNorm {
        gamma: need1(format!("{prefix}.attn_norm.gamma"), [dim])?,
        eps,
    };
    block.attn.qkv = crate::layers::Linear::from_parts(
        need2(
            format!("{prefix}.attn.qkv.weight"),
            [dim, q_dim + 2 * kv_dim],
        )?,
        need1(format!("{prefix}.attn.qkv.bias"), [q_dim + 2 * kv_dim])?,
    );
    block.attn.out = crate::layers::Linear::from_parts(
        need2(format!("{prefix}.attn.out.weight"), [q_dim, dim])?,
        need1(format!("{prefix}.attn.out.bias"), [dim])?,
    );
    if qk_norm {
        block.attn.q_norm = Some(crate::layers::RmsNorm {
            gamma: need1(format!("{prefix}.attn.q_norm.gamma"), [head_dim])?,
            eps,
        });
        block.attn.k_norm = Some(crate::layers::RmsNorm {
            gamma: need1(format!("{prefix}.attn.k_norm.gamma"), [head_dim])?,
            eps,
        });
    }
    if attn_gate {
        block.attn.gate = Some(crate::layers::Linear::from_parts(
            need2(format!("{prefix}.attn.gate.weight"), [dim, q_dim])?,
            need1(format!("{prefix}.attn.gate.bias"), [q_dim])?,
        ));
    }
    block.ffn_norm = crate::layers::RmsNorm {
        gamma: need1(format!("{prefix}.ffn_norm.gamma"), [dim])?,
        eps,
    };
    block.ffn.gate = crate::layers::Linear::from_parts(
        need2(format!("{prefix}.ffn.gate.weight"), [dim, ffn])?,
        need1(format!("{prefix}.ffn.gate.bias"), [ffn])?,
    );
    block.ffn.up = crate::layers::Linear::from_parts(
        need2(format!("{prefix}.ffn.up.weight"), [dim, ffn])?,
        need1(format!("{prefix}.ffn.up.bias"), [ffn])?,
    );
    block.ffn.down = crate::layers::Linear::from_parts(
        need2(format!("{prefix}.ffn.down.weight"), [ffn, dim])?,
        need1(format!("{prefix}.ffn.down.bias"), [dim])?,
    );
    Ok(block)
}

impl Photon {
    /// Export every parameter under its canonical name.
    pub fn to_bundle(&self) -> PhotonBundle {
        let mut tensors = BTreeMap::new();
        if let (Some(eagle_in), Some(eagle_out)) = (&self.eagle_in, &self.eagle_out) {
            put(
                &mut tensors,
                names::EAGLE_IN_WEIGHT.to_string(),
                &eagle_in.weight,
            );
            put(
                &mut tensors,
                names::EAGLE_IN_BIAS.to_string(),
                &eagle_in.bias,
            );
            put(
                &mut tensors,
                names::EAGLE_OUT_WEIGHT.to_string(),
                &eagle_out.weight,
            );
            put(
                &mut tensors,
                names::EAGLE_OUT_BIAS.to_string(),
                &eagle_out.bias,
            );
        } else {
            put(&mut tensors, names::TOKEN_EMBED.to_string(), &self.embed);
            if let Some(decoder_embed) = &self.decoder_embed {
                put(
                    &mut tensors,
                    names::DECODER_TOKEN_EMBED.to_string(),
                    decoder_embed,
                );
            }
            put(
                &mut tensors,
                names::LM_HEAD_WEIGHT.to_string(),
                &self.lm_head.weight,
            );
            put(
                &mut tensors,
                names::LM_HEAD_BIAS.to_string(),
                &self.lm_head.bias,
            );
        }
        if let Some(cond_proj) = &self.cond_proj {
            put(
                &mut tensors,
                names::COND_PROJ_WEIGHT.to_string(),
                &cond_proj.weight,
            );
            put(
                &mut tensors,
                names::COND_PROJ_BIAS.to_string(),
                &cond_proj.bias,
            );
        }

        for l in 1..=self.config.levels() {
            put(&mut tensors, names::start(l), &self.start_latents[l - 1]);

            let enc = &self.encoder[l - 1];
            if let Chunker::Linear { linear, norm } = &enc.chunker {
                put(&mut tensors, names::enc_chunker_weight(l), &linear.weight);
                put(&mut tensors, names::enc_chunker_bias(l), &linear.bias);
                put(&mut tensors, names::enc_chunker_norm(l), &norm.gamma);
            }
            for (b, block) in enc.blocks.iter().enumerate() {
                put_block(&mut tensors, &names::block(l, "enc", b), block);
            }

            let dec = &self.decoder[l - 1];
            put(
                &mut tensors,
                names::dec_converter_weight(l),
                &dec.converter.linear.weight,
            );
            put(
                &mut tensors,
                names::dec_converter_bias(l),
                &dec.converter.linear.bias,
            );
            for (b, block) in dec.local.blocks.iter().enumerate() {
                put_block(&mut tensors, &names::block(l, "dec", b), block);
            }
            put(
                &mut tensors,
                names::dec_out_proj_weight(l),
                &dec.local.out_proj.weight,
            );
            put(
                &mut tensors,
                names::dec_out_proj_bias(l),
                &dec.local.out_proj.bias,
            );
        }

        PhotonBundle {
            config: self.config.clone(),
            tensors,
        }
    }

    /// Build a model from a bundle, requiring every canonical tensor.
    pub fn from_bundle(bundle: &PhotonBundle, device: &Device) -> Result<Self, BundleError> {
        Self::apply_bundle(bundle, device, true)
    }

    /// Overlay whatever tensors a bundle provides onto a fresh model.
    pub fn apply_bundle(
        bundle: &PhotonBundle,
        device: &Device,
        strict: bool,
    ) -> Result<Self, BundleError> {
        bundle.config.validate()?;
        let mut model = Photon::new(bundle.config.clone(), device);
        let map = &bundle.tensors;
        let levels = model.config.levels();

        let decoder_d_model = bundle.config.decoder_d_model();
        if let Some(h) = bundle.config.eagle_hidden_dim {
            let in_w = get_optional(
                map,
                names::EAGLE_IN_WEIGHT,
                [2 * h, bundle.config.d_model],
                device,
            )?;
            let in_b = get_optional(map, names::EAGLE_IN_BIAS, [bundle.config.d_model], device)?;
            match (in_w, in_b) {
                (Some(w), Some(b)) => model.eagle_in = Some(Linear::from_parts(w, b)),
                (None, _) if strict => {
                    return Err(BundleError::Missing(names::EAGLE_IN_WEIGHT.into()));
                }
                (_, None) if strict => {
                    return Err(BundleError::Missing(names::EAGLE_IN_BIAS.into()));
                }
                _ => {}
            }
            let out_w = get_optional(map, names::EAGLE_OUT_WEIGHT, [decoder_d_model, h], device)?;
            let out_b = get_optional(map, names::EAGLE_OUT_BIAS, [h], device)?;
            match (out_w, out_b) {
                (Some(w), Some(b)) => model.eagle_out = Some(Linear::from_parts(w, b)),
                (None, _) if strict => {
                    return Err(BundleError::Missing(names::EAGLE_OUT_WEIGHT.into()));
                }
                (_, None) if strict => {
                    return Err(BundleError::Missing(names::EAGLE_OUT_BIAS.into()));
                }
                _ => {}
            }
        } else {
            if let Some(v) = get_optional(
                map,
                names::TOKEN_EMBED,
                [bundle.config.vocab, bundle.config.d_model],
                device,
            )? {
                model.embed = v;
            } else if strict {
                return Err(BundleError::Missing(names::TOKEN_EMBED.into()));
            }
            if let Some(v) = get_optional(
                map,
                names::DECODER_TOKEN_EMBED,
                [bundle.config.vocab, decoder_d_model],
                device,
            )? {
                model.decoder_embed = Some(v);
            } else if strict && decoder_d_model != bundle.config.d_model {
                return Err(BundleError::Missing(names::DECODER_TOKEN_EMBED.into()));
            }
        }
        if let Some(cond_dim) = bundle.config.cond_dim {
            let w = get_optional(
                map,
                names::COND_PROJ_WEIGHT,
                [cond_dim, bundle.config.d_model],
                device,
            )?;
            let b = get_optional(map, names::COND_PROJ_BIAS, [bundle.config.d_model], device)?;
            match (w, b) {
                (Some(weight), Some(bias)) => {
                    model.cond_proj = Some(Linear::from_parts(weight, bias));
                }
                (None, _) if strict => {
                    return Err(BundleError::Missing(names::COND_PROJ_WEIGHT.into()));
                }
                (_, None) if strict => {
                    return Err(BundleError::Missing(names::COND_PROJ_BIAS.into()));
                }
                _ => {}
            }
        }
        if bundle.config.eagle_hidden_dim.is_none() {
            let head_w = [decoder_d_model, bundle.config.vocab];
            if let Some(v) = get_optional(map, names::LM_HEAD_WEIGHT, head_w, device)? {
                model.lm_head.weight = v;
            } else if strict {
                return Err(BundleError::Missing(names::LM_HEAD_WEIGHT.into()));
            }
            if let Some(v) = get_optional(map, names::LM_HEAD_BIAS, [bundle.config.vocab], device)?
            {
                model.lm_head.bias = v;
            } else if strict {
                return Err(BundleError::Missing(names::LM_HEAD_BIAS.into()));
            }
        }

        for l in 1..=levels {
            let prev = model.config.input_hidden(l);
            let dec_prev = model.config.decoder_input_hidden(l);
            let cfg = model.config.levels[l - 1].clone();

            if let Some(v) = get_optional(map, &names::start(l), [cfg.hidden], device)? {
                model.start_latents[l - 1] = v;
            } else if strict {
                return Err(BundleError::Missing(names::start(l)));
            }

            match &mut model.encoder[l - 1].chunker {
                Chunker::Linear { linear, norm } => {
                    let w = [cfg.chunk_len * prev, cfg.hidden];
                    if let Some(v) = get_optional(map, &names::enc_chunker_weight(l), w, device)? {
                        linear.weight = v;
                    } else if strict {
                        return Err(BundleError::Missing(names::enc_chunker_weight(l)));
                    }
                    if let Some(v) =
                        get_optional(map, &names::enc_chunker_bias(l), [cfg.hidden], device)?
                    {
                        linear.bias = v;
                    } else if strict {
                        return Err(BundleError::Missing(names::enc_chunker_bias(l)));
                    }
                    if let Some(v) = get_optional(
                        map,
                        &names::enc_chunker_norm(l),
                        [cfg.chunk_len * prev],
                        device,
                    )? {
                        norm.gamma = v;
                    } else if strict {
                        return Err(BundleError::Missing(names::enc_chunker_norm(l)));
                    }
                }
                Chunker::Concat => {}
            }

            for b in 0..model.encoder[l - 1].blocks.len() {
                let prefix = names::block(l, "enc", b);
                let dim = cfg.hidden;
                let ffn = cfg.ffn_hidden();
                if strict || has_block(map, &prefix) {
                    let block = load_block(
                        map,
                        &prefix,
                        dim,
                        ffn,
                        cfg.heads,
                        cfg.kv_heads(),
                        cfg.head_dim_for(dim),
                        cfg.qk_norm,
                        cfg.attn_gate,
                        model.config.norm_eps,
                        device,
                    )?;
                    model.encoder[l - 1].blocks[b] = block;
                }
            }

            let rank = cfg.converter_rank;
            let conv_w = [cfg.hidden, rank * dec_prev];
            let conv_b = [rank * dec_prev];
            if let Some(v) = get_optional(map, &names::dec_converter_weight(l), conv_w, device)? {
                model.decoder[l - 1].converter.linear.weight = v;
            } else if strict {
                return Err(BundleError::Missing(names::dec_converter_weight(l)));
            }
            if let Some(v) = get_optional(map, &names::dec_converter_bias(l), conv_b, device)? {
                model.decoder[l - 1].converter.linear.bias = v;
            } else if strict {
                return Err(BundleError::Missing(names::dec_converter_bias(l)));
            }

            for b in 0..model.decoder[l - 1].local.blocks.len() {
                let prefix = names::block(l, "dec", b);
                let dim = dec_prev;
                let ffn = cfg.decoder_ffn_hidden(dec_prev);
                if strict || has_block(map, &prefix) {
                    let block = load_block(
                        map,
                        &prefix,
                        dim,
                        ffn,
                        cfg.heads,
                        cfg.kv_heads(),
                        cfg.head_dim_for(dim),
                        cfg.qk_norm,
                        cfg.attn_gate,
                        model.config.norm_eps,
                        device,
                    )?;
                    model.decoder[l - 1].local.blocks[b] = block;
                }
            }

            if let Some(v) = get_optional(
                map,
                &names::dec_out_proj_weight(l),
                [dec_prev, dec_prev],
                device,
            )? {
                model.decoder[l - 1].local.out_proj.weight = v;
            } else if strict {
                return Err(BundleError::Missing(names::dec_out_proj_weight(l)));
            }
            if let Some(v) = get_optional(map, &names::dec_out_proj_bias(l), [dec_prev], device)? {
                model.decoder[l - 1].local.out_proj.bias = v;
            } else if strict {
                return Err(BundleError::Missing(names::dec_out_proj_bias(l)));
            }
        }
        Ok(model)
    }
    /// Build a model from a bundle, placing each tensor on the device `place`
    /// returns for its canonical name, consuming the bundle as it goes.
    ///
    /// Every tensor must be present. Place each component (a block, a level)
    /// on one device: forward moves activations between components only.
    pub fn from_bundle_placed(
        bundle: PhotonBundle,
        place: &dyn Fn(&str) -> Device,
    ) -> Result<Self, BundleError> {
        Self::from_bundle_placed_dtype(bundle, place, FloatDType::F32)
    }

    /// Build a model from a bundle with explicit per-tensor device placement
    /// and weight `dtype` (converting each tensor before uploading to its
    /// target device so `BF16`/`F16` weights never allocate full `F32` VRAM).
    pub fn from_bundle_placed_dtype(
        mut bundle: PhotonBundle,
        place: &dyn Fn(&str) -> Device,
        dtype: FloatDType,
    ) -> Result<Self, BundleError> {
        bundle.config.validate()?;
        let config = bundle.config.clone();
        let map = &mut bundle.tensors;
        let levels = config.levels();
        let decoder_d_model = config.decoder_d_model();

        let (embed, decoder_embed, eagle_in, eagle_out, root_device) =
            if let Some(h) = config.eagle_hidden_dim {
                let dev = place(names::EAGLE_IN_WEIGHT);
                let eagle_in = Linear::from_parts(
                    take_tensor(
                        map,
                        names::EAGLE_IN_WEIGHT,
                        [2 * h, config.d_model],
                        &dev,
                        dtype,
                    )?,
                    take_tensor(map, names::EAGLE_IN_BIAS, [config.d_model], &dev, dtype)?,
                );
                let out_dev = place(names::EAGLE_OUT_WEIGHT);
                let eagle_out = Linear::from_parts(
                    take_tensor(
                        map,
                        names::EAGLE_OUT_WEIGHT,
                        [decoder_d_model, h],
                        &out_dev,
                        dtype,
                    )?,
                    take_tensor(map, names::EAGLE_OUT_BIAS, [h], &out_dev, dtype)?,
                );
                (
                    Tensor::<2>::zeros([1, config.d_model], (&dev, DType::from(dtype))),
                    None,
                    Some(eagle_in),
                    Some(eagle_out),
                    dev,
                )
            } else {
                let embed_dev = place(names::TOKEN_EMBED);
                let embed = take_tensor(
                    map,
                    names::TOKEN_EMBED,
                    [config.vocab, config.d_model],
                    &embed_dev,
                    dtype,
                )?;
                let decoder_embed = if decoder_d_model != config.d_model
                    || map.contains_key(names::DECODER_TOKEN_EMBED)
                {
                    Some(take_tensor(
                        map,
                        names::DECODER_TOKEN_EMBED,
                        [config.vocab, decoder_d_model],
                        &place(names::DECODER_TOKEN_EMBED),
                        dtype,
                    )?)
                } else {
                    None
                };
                (embed, decoder_embed, None, None, embed_dev)
            };
        let cond_proj = if let Some(cond_dim) = config.cond_dim {
            Some(Linear::from_parts(
                take_tensor(
                    map,
                    names::COND_PROJ_WEIGHT,
                    [cond_dim, config.d_model],
                    &place(names::COND_PROJ_WEIGHT),
                    dtype,
                )?,
                take_tensor(
                    map,
                    names::COND_PROJ_BIAS,
                    [config.d_model],
                    &place(names::COND_PROJ_BIAS),
                    dtype,
                )?,
            ))
        } else {
            None
        };
        let lm_head = if config.eagle_hidden_dim.is_some() {
            Linear::from_parts(
                Tensor::<2>::zeros([1, 1], (&root_device, DType::from(dtype))),
                Tensor::<1>::zeros([1], (&root_device, DType::from(dtype))),
            )
        } else {
            Linear::from_parts(
                take_tensor(
                    map,
                    names::LM_HEAD_WEIGHT,
                    [decoder_d_model, config.vocab],
                    &place(names::LM_HEAD_WEIGHT),
                    dtype,
                )?,
                take_tensor(
                    map,
                    names::LM_HEAD_BIAS,
                    [config.vocab],
                    &place(names::LM_HEAD_BIAS),
                    dtype,
                )?,
            )
        };

        let mut encoder = Vec::with_capacity(levels);
        let mut decoder = Vec::with_capacity(levels);
        let mut start_latents = Vec::with_capacity(levels);
        for l in 1..=levels {
            let prev = config.input_hidden(l);
            let dec_prev = config.decoder_input_hidden(l);
            let cfg = config.levels[l - 1].clone();

            start_latents.push(take_tensor(
                map,
                &names::start(l),
                [cfg.hidden],
                &place(&names::start(l)),
                dtype,
            )?);

            let enc_dev = place(&names::enc_chunker_weight(l));
            let max_units = config.max_seq_len / config.cumulative_chunk(l - 1);
            let mut enc =
                EncoderLevel::new(&cfg, prev, max_units, config.norm_eps, &enc_dev).cast(dtype);
            if let Chunker::Linear { linear, norm } = &mut enc.chunker {
                linear.weight = take_tensor(
                    map,
                    &names::enc_chunker_weight(l),
                    [cfg.chunk_len * prev, cfg.hidden],
                    &place(&names::enc_chunker_weight(l)),
                    dtype,
                )?;
                linear.bias = take_tensor(
                    map,
                    &names::enc_chunker_bias(l),
                    [cfg.hidden],
                    &place(&names::enc_chunker_bias(l)),
                    dtype,
                )?;
                norm.gamma = take_tensor(
                    map,
                    &names::enc_chunker_norm(l),
                    [cfg.chunk_len * prev],
                    &place(&names::enc_chunker_norm(l)),
                    dtype,
                )?;
            }
            for b in 0..enc.blocks.len() {
                let prefix = names::block(l, "enc", b);
                let block_dev = place(&format!("{prefix}.attn_norm.gamma"));
                enc.blocks[b] = take_block_dtype(
                    map,
                    &prefix,
                    cfg.hidden,
                    cfg.ffn_hidden(),
                    cfg.heads,
                    cfg.kv_heads(),
                    cfg.head_dim_for(cfg.hidden),
                    cfg.qk_norm,
                    cfg.attn_gate,
                    config.norm_eps,
                    &block_dev,
                    dtype,
                )?;
            }
            encoder.push(enc);

            let dec_dev = place(&names::dec_converter_weight(l));
            let max_seq = cfg.converter_rank + cfg.chunk_len - 1;
            let mut dec =
                DecoderLevel::new(&cfg, dec_prev, max_seq, config.norm_eps, &dec_dev).cast(dtype);
            dec.converter.linear.weight = take_tensor(
                map,
                &names::dec_converter_weight(l),
                [cfg.hidden, cfg.converter_rank * dec_prev],
                &place(&names::dec_converter_weight(l)),
                dtype,
            )?;
            dec.converter.linear.bias = take_tensor(
                map,
                &names::dec_converter_bias(l),
                [cfg.converter_rank * dec_prev],
                &place(&names::dec_converter_bias(l)),
                dtype,
            )?;
            for b in 0..dec.local.blocks.len() {
                let prefix = names::block(l, "dec", b);
                let block_dev = place(&format!("{prefix}.attn_norm.gamma"));
                dec.local.blocks[b] = take_block_dtype(
                    map,
                    &prefix,
                    dec_prev,
                    cfg.decoder_ffn_hidden(dec_prev),
                    cfg.heads,
                    cfg.kv_heads(),
                    cfg.head_dim_for(dec_prev),
                    cfg.qk_norm,
                    cfg.attn_gate,
                    config.norm_eps,
                    &block_dev,
                    dtype,
                )?;
            }
            dec.local.out_proj.weight = take_tensor(
                map,
                &names::dec_out_proj_weight(l),
                [dec_prev, dec_prev],
                &place(&names::dec_out_proj_weight(l)),
                dtype,
            )?;
            dec.local.out_proj.bias = take_tensor(
                map,
                &names::dec_out_proj_bias(l),
                [dec_prev],
                &place(&names::dec_out_proj_bias(l)),
                dtype,
            )?;
            decoder.push(dec);
        }

        Ok(Self {
            config,
            device: root_device,
            embed,
            decoder_embed,
            cond_proj,
            eagle_in,
            eagle_out,
            encoder,
            decoder,
            lm_head,
            start_latents,
        })
    }
}

fn has_block(map: &BTreeMap<String, TensorEntry>, prefix: &str) -> bool {
    let prefix = format!("{prefix}.");
    map.keys().any(|k| k.starts_with(&prefix))
}

/// Magic bytes of the binary bundle format (version 1).
pub const BUNDLE_MAGIC: &[u8; 8] = b"PHOTONB1";

impl PhotonBundle {
    /// Serialize to the compact binary format.
    ///
    /// Layout (little-endian):
    /// `magic`, config JSON length + bytes, tensor count, then per tensor
    /// `name`, rank, dims, element count and raw `f32` data.
    pub fn to_bytes(&self) -> Vec<u8> {
        let config = serde_json::to_vec(&self.config).expect("config is serializable");
        let mut out = Vec::new();
        out.extend_from_slice(BUNDLE_MAGIC);
        out.extend_from_slice(&(config.len() as u64).to_le_bytes());
        out.extend_from_slice(&config);
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        for (name, entry) in &self.tensors {
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(entry.shape.len() as u32).to_le_bytes());
            for dim in &entry.shape {
                out.extend_from_slice(&(*dim as u64).to_le_bytes());
            }
            out.extend_from_slice(&(entry.data.len() as u64).to_le_bytes());
            for value in &entry.data {
                out.extend_from_slice(&value.to_le_bytes());
            }
        }
        out
    }

    /// Parse the compact binary format written by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BundleError> {
        let mut cursor = ByteCursor { bytes, pos: 0 };
        if cursor.take(8)? != BUNDLE_MAGIC {
            return Err(BundleError::Format("bad magic".into()));
        }
        let config_len = cursor.u64()? as usize;
        let config_bytes = cursor.take(config_len)?;
        let config: PhotonConfig = serde_json::from_slice(config_bytes)
            .map_err(|err| BundleError::Format(format!("config: {err}")))?;
        let count = cursor.u64()? as usize;
        let mut tensors = BTreeMap::new();
        for _ in 0..count {
            let name_len = cursor.u32()? as usize;
            let name = String::from_utf8(cursor.take(name_len)?.to_vec())
                .map_err(|err| BundleError::Format(format!("tensor name: {err}")))?;
            let rank = cursor.u32()? as usize;
            let mut shape = Vec::with_capacity(rank);
            for _ in 0..rank {
                shape.push(cursor.u64()? as usize);
            }
            let len = cursor.u64()? as usize;
            let mut data = Vec::with_capacity(len);
            for _ in 0..len {
                data.push(f32::from_le_bytes(cursor.take(4)?.try_into().unwrap()));
            }
            if shape.iter().product::<usize>() != data.len() {
                return Err(BundleError::Shape {
                    name,
                    expected: shape,
                    actual: vec![data.len()],
                });
            }
            tensors.insert(name, TensorEntry { shape, data });
        }
        if cursor.pos != bytes.len() {
            return Err(BundleError::Format("trailing bytes".into()));
        }
        Ok(Self { config, tensors })
    }
}

struct ByteCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], BundleError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| BundleError::Format("offset overflow".into()))?;
        if end > self.bytes.len() {
            return Err(BundleError::Format(format!(
                "unexpected end: need {n} bytes at {} of {}",
                self.pos,
                self.bytes.len()
            )));
        }
        let out = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    fn u32(&mut self) -> Result<u32, BundleError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, BundleError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PhotonConfig;

    #[test]
    fn bundle_round_trips_the_model() {
        let device = crate::test_device();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let bundle = model.to_bundle();
        let loaded = Photon::from_bundle(&bundle, &device).unwrap();
        let again = loaded.to_bundle();
        assert_eq!(bundle, again);
    }

    #[test]
    fn strict_load_rejects_missing_tensors() {
        let device = crate::test_device();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let mut bundle = model.to_bundle();
        bundle.tensors.remove(names::TOKEN_EMBED);
        let err = Photon::from_bundle(&bundle, &device).unwrap_err();
        assert_eq!(err, BundleError::Missing(names::TOKEN_EMBED.into()));
    }

    #[test]
    fn lenient_load_accepts_partial_bundles() {
        let device = crate::test_device();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let mut bundle = model.to_bundle();
        bundle.tensors.retain(|k, _| k == names::TOKEN_EMBED);
        let loaded = Photon::apply_bundle(&bundle, &device, false).unwrap();
        let embed: Vec<f32> = loaded.embed.into_data().try_to_vec().unwrap();
        let expected: Vec<f32> = model.embed.into_data().try_to_vec().unwrap();
        assert_eq!(embed, expected);
    }

    #[test]
    fn binary_bundle_round_trips() {
        let device = crate::test_device();
        let bundle = Photon::new(PhotonConfig::tiny(), &device).to_bundle();
        let bytes = bundle.to_bytes();
        assert!(bytes.starts_with(BUNDLE_MAGIC));
        let back = PhotonBundle::from_bytes(&bytes).unwrap();
        assert_eq!(bundle, back);
    }

    #[test]
    fn binary_bundle_rejects_bad_magic_and_truncation() {
        let device = crate::test_device();
        let bundle = Photon::new(PhotonConfig::tiny(), &device).to_bundle();
        let mut bytes = bundle.to_bytes();
        bytes[0] = b'X';
        assert!(matches!(
            PhotonBundle::from_bytes(&bytes),
            Err(BundleError::Format(_))
        ));

        let bytes = bundle.to_bytes();
        let cut = bytes.len() - 4;
        assert!(matches!(
            PhotonBundle::from_bytes(&bytes[..cut]),
            Err(BundleError::Format(_))
        ));
    }
}
