//! Tiny GGUF -> PHOTON converter built on `model-loader` from `burn-vllm`.
//!
//! The PHOTON GGUF schema is defined in [`schema`]: `general.architecture` is
//! `"photon"`, the model configuration lives in `photon.*` metadata, and every
//! tensor uses the canonical names from `photon_lm::bundle::names`.
//!
//! The converter is read-only and produces a [`PhotonBundle`]: a config plus
//! dense `f32` tensors. Bundles can be written as JSON or as the compact
//! `PHOTONB1` binary format, and tokenizer metadata is exported alongside them.

use std::collections::BTreeMap;

use anyhow::{Context, bail, ensure};
use lm_loader::{Gguf, Value};
use photon_lm::{
    LevelConfig, PhotonConfig,
    bundle::{PhotonBundle, TensorEntry, names},
    config::ChunkerKind,
};
use serde::{Deserialize, Serialize};

/// Metadata and tensor naming for the PHOTON GGUF schema.
pub mod schema {
    /// `general.architecture`.
    pub const ARCHITECTURE: &str = "general.architecture";
    /// Architecture value written by PHOTON exporters.
    pub const ARCH: &str = "photon";
    /// Vocabulary size.
    pub const VOCAB: &str = "photon.vocab_size";
    /// Encoder token embedding width `D_0`.
    pub const D_MODEL: &str = "photon.d_model";
    /// Optional decoder-side token width.
    pub const DECODER_D_MODEL: &str = "photon.decoder_d_model";
    /// Maximum token context.
    pub const MAX_SEQ_LEN: &str = "photon.max_seq_len";
    /// Recursive loss weight `beta`.
    pub const RECURSIVE_WEIGHT: &str = "photon.recursive_weight";
    /// RMSNorm epsilon.
    pub const NORM_EPS: &str = "photon.norm_eps";
    /// Number of hierarchy levels `L`.
    pub const LEVEL_COUNT: &str = "photon.level_count";

    /// Metadata key for a per-level field, e.g. `photon.level.1.hidden`.
    pub fn level(level: usize, field: &str) -> String {
        format!("photon.level.{level}.{field}")
    }

    /// All per-level field names.
    pub const LEVEL_FIELDS: &[&str] = &[
        "chunk_len",
        "hidden",
        "heads",
        "kv_heads",
        "head_dim",
        "rope_dim",
        "qk_norm",
        "attn_gate",
        "converter_rank",
        "encoder_layers",
        "decoder_layers",
        "ffn_mult",
        "ffn_width",
        "chunker",
        "rope_theta",
    ];
}

/// Human-readable inventory of a GGUF file.
#[derive(Debug, Clone)]
pub struct GgufSummary {
    /// GGUF format version.
    pub version: u32,
    /// Declared architecture, if any.
    pub architecture: Option<String>,
    /// Metadata, sorted by key.
    pub metadata: Vec<(String, String)>,
    /// Tensors, sorted by name: `(name, logical shape, dtype, bytes)`.
    pub tensors: Vec<(String, Vec<usize>, String, usize)>,
}

impl GgufSummary {
    /// Collect the summary from a parsed file.
    pub fn from_gguf(gguf: &Gguf) -> Self {
        let architecture = gguf.architecture().ok().map(str::to_string);
        let mut metadata: Vec<(String, String)> = gguf
            .meta
            .iter()
            .map(|(k, v)| (k.clone(), format_value(v)))
            .collect();
        metadata.sort_by(|a, b| a.0.cmp(&b.0));
        let mut tensors: Vec<(String, Vec<usize>, String, usize)> = gguf
            .tensors
            .iter()
            .map(|(name, info)| {
                (
                    name.clone(),
                    logical_shape(&info.dims),
                    info.ty.as_str().to_string(),
                    info.nbytes,
                )
            })
            .collect();
        tensors.sort_by(|a, b| a.0.cmp(&b.0));
        Self {
            version: gguf.version(),
            architecture,
            metadata,
            tensors,
        }
    }

    /// Render as plain text for the CLI.
    pub fn to_text(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("GGUF v{}\n", self.version));
        out.push_str(&format!(
            "architecture: {}\n",
            self.architecture.as_deref().unwrap_or("<none>")
        ));
        out.push_str(&format!("metadata ({} entries):\n", self.metadata.len()));
        for (k, v) in &self.metadata {
            out.push_str(&format!("  {k} = {v}\n"));
        }
        out.push_str(&format!("tensors ({} entries):\n", self.tensors.len()));
        for (name, shape, dtype, bytes) in &self.tensors {
            let elems: usize = shape.iter().product();
            out.push_str(&format!(
                "  {name}: {shape:?} {dtype} ({elems} elements, {bytes} bytes)\n"
            ));
        }
        out
    }
}

fn format_value(value: &Value) -> String {
    match value {
        Value::U8(v) => v.to_string(),
        Value::I8(v) => v.to_string(),
        Value::U16(v) => v.to_string(),
        Value::I16(v) => v.to_string(),
        Value::U32(v) => v.to_string(),
        Value::I32(v) => v.to_string(),
        Value::U64(v) => v.to_string(),
        Value::I64(v) => v.to_string(),
        Value::F32(v) => v.to_string(),
        Value::F64(v) => v.to_string(),
        Value::Bool(v) => v.to_string(),
        Value::Str(v) => format!("\"{v}\""),
        Value::Array(items) => {
            let inner: Vec<String> = items.iter().take(8).map(format_value).collect();
            let suffix = if items.len() > 8 { ", ..." } else { "" };
            format!("[{}{}]", inner.join(", "), suffix)
        }
    }
}

/// GGUF stores `dims[0]` contiguous; logical row-major shape is the reverse.
pub fn logical_shape(dims: &[u64]) -> Vec<usize> {
    dims.iter().rev().map(|d| *d as usize).collect()
}

/// Read a [`PhotonConfig`] from `photon.*` metadata.
pub fn config_from_gguf(gguf: &Gguf) -> anyhow::Result<PhotonConfig> {
    let architecture = gguf
        .architecture()
        .context("GGUF has no general.architecture")?;
    ensure!(
        architecture == schema::ARCH,
        "unsupported architecture {architecture:?}; expected {:?}",
        schema::ARCH
    );

    let level_count = gguf
        .meta_usize(schema::LEVEL_COUNT)
        .context("reading photon.level_count")?;
    ensure!(level_count > 0, "photon.level_count must be non-zero");

    let mut levels = Vec::with_capacity(level_count);
    for l in 1..=level_count {
        let field = |name: &str| schema::level(l, name);
        let chunker = match gguf.meta_str(&field("chunker"))? {
            "concat" => ChunkerKind::Concat,
            "linear" => ChunkerKind::Linear,
            other => bail!("level {l}: unknown chunker {other:?}"),
        };
        let mut level = LevelConfig::new(
            gguf.meta_usize(&field("chunk_len"))?,
            gguf.meta_usize(&field("hidden"))?,
            gguf.meta_usize(&field("heads"))?,
            gguf.meta_usize(&field("converter_rank"))?,
            chunker,
        );
        level.encoder_layers = gguf.meta_usize(&field("encoder_layers"))?;
        level.decoder_layers = gguf.meta_usize(&field("decoder_layers"))?;
        level.ffn_mult = gguf.meta_usize(&field("ffn_mult"))?;
        level.ffn_width = gguf.meta_usize(&field("ffn_width")).ok();
        level.rope_theta = gguf.meta_f64(&field("rope_theta"))? as f32;
        level.kv_heads = gguf.meta_usize(&field("kv_heads")).ok();
        level.qk_head_dim = gguf.meta_usize(&field("head_dim")).ok();
        level.rope_dim = gguf.meta_usize(&field("rope_dim")).ok();
        level.qk_norm = gguf
            .meta_usize(&field("qk_norm"))
            .map(|v| v != 0)
            .unwrap_or(false);
        level.attn_gate = gguf
            .meta_usize(&field("attn_gate"))
            .map(|v| v != 0)
            .unwrap_or(false);
        levels.push(level);
    }

    let config = PhotonConfig {
        vocab: gguf.meta_usize(schema::VOCAB)?,
        d_model: gguf.meta_usize(schema::D_MODEL)?,
        decoder_d_model: gguf.meta_usize(schema::DECODER_D_MODEL).ok(),
        cond_dim: None,
        eagle_hidden_dim: None,
        max_seq_len: gguf.meta_usize(schema::MAX_SEQ_LEN)?,
        levels,
        recursive_weight: gguf.meta_f64(schema::RECURSIVE_WEIGHT)?,
        norm_eps: gguf.meta_f64(schema::NORM_EPS)?,
    };
    config.validate()?;
    Ok(config)
}

/// Read every tensor of a PHOTON GGUF into a bundle.
pub fn bundle_from_gguf(gguf: &Gguf) -> anyhow::Result<PhotonBundle> {
    Ok(convert_gguf(gguf)?.bundle)
}

/// Exported tokenizer description.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenizerExport {
    /// GGUF tokenizer family (`llama`, `gpt2`, ...).
    pub model: String,
    /// Vocabulary tokens.
    pub tokens: Vec<String>,
    /// SentencePiece/BPE scores, when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scores: Option<Vec<f32>>,
    /// GGUF token types, when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_types: Option<Vec<i32>>,
    /// BPE merges, when present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub merges: Option<Vec<String>>,
    /// Beginning-of-sequence id.
    pub bos_token_id: Option<u32>,
    /// End-of-sequence id.
    pub eos_token_id: Option<u32>,
    /// Padding id.
    pub pad_token_id: Option<u32>,
    /// Whether the model expects a BOS token.
    pub add_bos_token: Option<bool>,
}

/// Result of converting one GGUF file.
#[derive(Debug, Clone)]
pub struct Conversion {
    /// Converted configuration and tensors.
    pub bundle: PhotonBundle,
    /// Tensor names imported from the source.
    pub imported: Vec<String>,
    /// Source tensors with no PHOTON counterpart.
    pub skipped: Vec<String>,
    /// Whether every PHOTON tensor is present in the bundle.
    pub complete: bool,
    /// Exported tokenizer, when the source carries one.
    pub tokenizer: Option<TokenizerExport>,
}

impl Conversion {
    /// Whether some source tensors were not imported.
    pub fn is_partial(&self) -> bool {
        !self.skipped.is_empty()
    }
}

/// Convert a GGUF file: complete for `photon`, partial for dense decoders.
///
/// `llama` and `qwen35` files contribute their token embedding and output
/// head; the hierarchical encoder/decoder weights have no counterpart and are
/// left for random initialization.
pub fn convert_gguf(gguf: &Gguf) -> anyhow::Result<Conversion> {
    let architecture = gguf
        .architecture()
        .context("GGUF has no general.architecture")?;
    let mut conversion = match architecture {
        schema::ARCH => photon_conversion(gguf)?,
        "llama" => llama_conversion(gguf)?,
        "qwen35" => qwen35_conversion(gguf)?,
        other => bail!(
            "unsupported architecture {other:?}; expected {:?}, \"llama\" or \"qwen35\"",
            schema::ARCH
        ),
    };
    conversion.tokenizer = tokenizer_from_gguf(gguf)?;
    Ok(conversion)
}

fn photon_conversion(gguf: &Gguf) -> anyhow::Result<Conversion> {
    let config = config_from_gguf(gguf)?;
    let mut tensors = BTreeMap::new();
    for (name, info) in &gguf.tensors {
        tensors.insert(name.clone(), tensor_entry(gguf, info)?);
    }
    let imported = tensors.keys().cloned().collect();
    Ok(Conversion {
        bundle: PhotonBundle { config, tensors },
        imported,
        skipped: Vec::new(),
        complete: true,
        tokenizer: None,
    })
}

fn llama_conversion(gguf: &Gguf) -> anyhow::Result<Conversion> {
    let config = dense_config(gguf, "llama", false)?;
    dense_conversion(gguf, config, "llama")
}

fn qwen35_conversion(gguf: &Gguf) -> anyhow::Result<Conversion> {
    let config = dense_config(gguf, "qwen35", true)?;
    let layers = qwen_attention_layers(gguf);
    if layers.is_empty() {
        return dense_conversion(gguf, config, "qwen35");
    }
    qwen35_warm_conversion(gguf, config, &layers)
}

/// Import the tensors a dense decoder shares with PHOTON.
///
/// The token embedding is copied as-is and the output head is transposed from
/// `[vocab, d_model]` to `[d_model, vocab]`; when the source ties the head to
/// the embedding, it is derived from the embedding.
fn dense_conversion(gguf: &Gguf, config: PhotonConfig, arch: &str) -> anyhow::Result<Conversion> {
    let mut tensors = BTreeMap::new();
    let mut imported = Vec::new();
    let mut consumed = Vec::new();

    if let Some(info) = gguf.tensors.get(names::TOKEN_EMBED) {
        let entry = tensor_entry(gguf, info)?;
        ensure!(
            entry.shape == [config.vocab, config.d_model],
            "{arch}: token_embd.weight expected [{}, {}], got {:?}",
            config.vocab,
            config.d_model,
            entry.shape
        );
        tensors.insert(names::TOKEN_EMBED.to_string(), entry);
        imported.push(names::TOKEN_EMBED.to_string());
        consumed.push(names::TOKEN_EMBED);
    }

    let output = gguf
        .tensors
        .get("output.weight")
        .map(|info| tensor_entry(gguf, info))
        .transpose()?;
    let head = match output {
        Some(entry) => {
            consumed.push("output.weight");
            transpose_2d(&entry)?
        }
        None => {
            let embed = tensors.get(names::TOKEN_EMBED).with_context(|| {
                format!("{arch} GGUF has neither output.weight nor token_embd.weight")
            })?;
            transpose_2d(embed)?
        }
    };
    ensure!(
        head.shape == [config.d_model, config.vocab],
        "{arch}: lm head expected [{}, {}], got {:?}",
        config.d_model,
        config.vocab,
        head.shape
    );
    tensors.insert(names::LM_HEAD_WEIGHT.to_string(), head);
    imported.push(names::LM_HEAD_WEIGHT.to_string());

    let skipped = gguf
        .tensors
        .keys()
        .filter(|name| !consumed.contains(&name.as_str()))
        .cloned()
        .collect();
    Ok(Conversion {
        bundle: PhotonBundle { config, tensors },
        imported,
        skipped,
        complete: false,
        tokenizer: None,
    })
}

fn dense_config(gguf: &Gguf, arch: &str, match_source_width: bool) -> anyhow::Result<PhotonConfig> {
    let d_model = gguf
        .meta_usize(&format!("{arch}.embedding_length"))
        .with_context(|| format!("{arch}.embedding_length"))?;
    let n_head = gguf
        .meta_usize(&format!("{arch}.attention.head_count"))
        .unwrap_or(1);
    let context = gguf
        .meta_usize(&format!("{arch}.context_length"))
        .unwrap_or(2048);
    let rope_theta = gguf
        .meta_f64(&format!("{arch}.rope.freq_base"))
        .unwrap_or(10_000.0) as f32;
    let vocab = gguf
        .meta
        .get(&format!("{arch}.vocab_size"))
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .or_else(|| {
            // ggml order: [hidden, vocab]
            gguf.tensors
                .get(names::TOKEN_EMBED)
                .and_then(|info| info.dims.get(1))
                .map(|d| *d as usize)
        })
        .context("cannot determine the vocabulary size")?;

    let (c1, c2) = (4usize, 4usize);
    let compression = c1 * c2;
    ensure!(
        context >= compression,
        "context length {context} is smaller than the {compression}-token meta-context"
    );
    let max_seq_len = context / compression * compression;

    let (mut level1, mut level2) = if match_source_width {
        // Keep every hierarchical block at the source model's width so its
        // transformer weights can be reused.
        let heads = if d_model.is_multiple_of(n_head) && (d_model / n_head).is_multiple_of(2) {
            n_head
        } else {
            1
        };
        (
            LevelConfig::new(c1, d_model, heads, c1, ChunkerKind::Linear),
            LevelConfig::new(c2, d_model, heads, c2, ChunkerKind::Linear),
        )
    } else {
        let heads1 = if (c1 * d_model).is_multiple_of(n_head)
            && ((c1 * d_model) / n_head).is_multiple_of(2)
        {
            n_head
        } else {
            1
        };
        let heads2 = if d_model.is_multiple_of(n_head) && (d_model / n_head).is_multiple_of(2) {
            n_head
        } else {
            1
        };
        (
            LevelConfig::new(c1, c1 * d_model, heads1, c1, ChunkerKind::Concat),
            LevelConfig::new(c2, d_model, heads2, c2, ChunkerKind::Linear),
        )
    };
    level1.rope_theta = rope_theta;
    level2.rope_theta = rope_theta;

    if match_source_width {
        let kv_heads = gguf
            .meta_usize(&format!("{arch}.attention.head_count_kv"))
            .ok();
        let head_dim = gguf
            .meta_usize(&format!("{arch}.attention.key_length"))
            .ok();
        let rope_dim = gguf
            .meta_usize(&format!("{arch}.rope.dimension_count"))
            .ok();
        for level in [&mut level1, &mut level2] {
            level.kv_heads = kv_heads;
            level.qk_head_dim = head_dim;
            level.rope_dim = rope_dim;
        }
    }

    let mut config = PhotonConfig::new(vocab, d_model, max_seq_len, vec![level1, level2]);
    if let Ok(eps) = gguf.meta_f64(&format!("{arch}.attention.layer_norm_rms_epsilon")) {
        config.norm_eps = eps;
    }
    config.validate()?;
    Ok(config)
}

/// Indices of Qwen blocks that carry a full-attention path.
fn qwen_attention_layers(gguf: &Gguf) -> Vec<usize> {
    let blocks = gguf.meta_usize("qwen35.block_count").unwrap_or(0);
    (0..blocks)
        .filter(|i| {
            [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
            ]
            .iter()
            .all(|suffix| gguf.tensors.contains_key(&format!("blk.{i}.{suffix}")))
        })
        .collect()
}

fn source_tensor(gguf: &Gguf, name: &str) -> anyhow::Result<TensorEntry> {
    let info = gguf
        .tensors
        .get(name)
        .with_context(|| format!("missing tensor {name}"))?;
    tensor_entry(gguf, info)
}

fn zeros_entry(shape: Vec<usize>) -> TensorEntry {
    let len = shape.iter().product();
    TensorEntry {
        shape,
        data: vec![0.0; len],
    }
}

/// Mean of every embedding column.
fn mean_rows(entry: &TensorEntry) -> Vec<f32> {
    let [rows, cols] = [entry.shape[0], entry.shape[1]];
    let mut mean = vec![0.0f32; cols];
    for row in entry.data.chunks_exact(cols) {
        for (m, v) in mean.iter_mut().zip(row) {
            *m += *v;
        }
    }
    let scale = 1.0 / rows.max(1) as f32;
    for m in &mut mean {
        *m *= scale;
    }
    mean
}

fn fit_vec(src: &[f32], len: usize) -> Vec<f32> {
    let mut out = vec![0.0; len];
    let n = src.len().min(len);
    out[..n].copy_from_slice(&src[..n]);
    out
}

/// Chunker that averages each chunk, `[chunk_len * in_dim, out_dim]`.
fn average_chunker_entry(chunk_len: usize, in_dim: usize, out_dim: usize) -> TensorEntry {
    let mut data = vec![0.0f32; chunk_len * in_dim * out_dim];
    let scale = 1.0 / chunk_len.max(1) as f32;
    for j in 0..chunk_len {
        for i in 0..in_dim.min(out_dim) {
            data[(j * in_dim + i) * out_dim + i] = scale;
        }
    }
    TensorEntry {
        shape: vec![chunk_len * in_dim, out_dim],
        data,
    }
}

/// Converter that copies the latent into each prefix slot.
fn converter_entry(hidden: usize, rank: usize, out_dim: usize) -> TensorEntry {
    let cols = rank * out_dim;
    let mut data = vec![0.0f32; hidden * cols];
    for r in 0..rank {
        for i in 0..hidden.min(out_dim) {
            data[i * cols + r * out_dim + i] = 1.0;
        }
    }
    TensorEntry {
        shape: vec![hidden, cols],
        data,
    }
}

fn identity_entry(dim: usize) -> TensorEntry {
    let mut data = vec![0.0f32; dim * dim];
    for i in 0..dim {
        data[i * dim + i] = 1.0;
    }
    TensorEntry {
        shape: vec![dim, dim],
        data,
    }
}

/// Best-effort warm start for a Qwen3.5 dense decoder.
///
/// Norms and the SwiGLU feed-forward map directly (the FFN is zero-padded to
/// PHOTON's width, which preserves its function). Attention keeps Qwen's
/// grouped-query layout and partial RoPE; the interleaved q/gate projection
/// contributes only its q half. Encoder levels take the earliest source
/// layers, then decoder levels take the latest ones top-down. The chunker,
/// converter and output projection have no source counterpart and get
/// structured averaging/copy initializers. This is an initialization, not a
/// trained PHOTON checkpoint.
fn qwen35_warm_conversion(
    gguf: &Gguf,
    mut config: PhotonConfig,
    layers: &[usize],
) -> anyhow::Result<Conversion> {
    let has_qk_norm = layers.iter().any(|l| {
        gguf.tensors
            .contains_key(&format!("blk.{l}.attn_q_norm.weight"))
    });
    for level in &mut config.levels {
        level.qk_norm = has_qk_norm;
        level.attn_gate = true;
    }

    let mut tensors = BTreeMap::new();
    let mut consumed = Vec::new();

    let embed = source_tensor(gguf, names::TOKEN_EMBED)?;
    ensure!(
        embed.shape == [config.vocab, config.d_model],
        "qwen35: token_embd.weight expected [{}, {}], got {:?}",
        config.vocab,
        config.d_model,
        embed.shape
    );
    let mean = mean_rows(&embed);
    tensors.insert(names::LM_HEAD_WEIGHT.to_string(), transpose_2d(&embed)?);
    tensors.insert(
        names::LM_HEAD_BIAS.to_string(),
        zeros_entry(vec![config.vocab]),
    );
    tensors.insert(names::TOKEN_EMBED.to_string(), embed);
    consumed.push(names::TOKEN_EMBED.to_string());

    // Early layers feed the bottom-up encoder; later layers feed the top-down
    // decoder, starting at the coarsest level.
    let mut block_layers = BTreeMap::new();
    let mut slot = 0usize;
    for l in 1..=config.levels() {
        for b in 0..config.levels[l - 1].encoder_layers {
            block_layers.insert((l, "enc", b), layers[slot % layers.len()]);
            slot += 1;
        }
    }
    for l in (1..=config.levels()).rev() {
        for b in 0..config.levels[l - 1].decoder_layers {
            block_layers.insert((l, "dec", b), layers[slot % layers.len()]);
            slot += 1;
        }
    }

    for l in 1..=config.levels() {
        let cfg = config.levels[l - 1].clone();
        let prev = config.input_hidden(l);

        tensors.insert(
            names::start(l),
            TensorEntry {
                shape: vec![cfg.hidden],
                data: fit_vec(&mean, cfg.hidden),
            },
        );

        if cfg.chunker == ChunkerKind::Linear {
            tensors.insert(
                names::enc_chunker_weight(l),
                average_chunker_entry(cfg.chunk_len, prev, cfg.hidden),
            );
            tensors.insert(names::enc_chunker_bias(l), zeros_entry(vec![cfg.hidden]));
            tensors.insert(
                names::enc_chunker_norm(l),
                TensorEntry {
                    shape: vec![cfg.chunk_len * prev],
                    data: vec![1.0; cfg.chunk_len * prev],
                },
            );
        }

        for b in 0..cfg.encoder_layers {
            let layer = block_layers[&(l, "enc", b)];
            map_qwen_block(
                gguf,
                layer,
                &names::block(l, "enc", b),
                cfg.hidden,
                cfg.ffn_hidden(),
                cfg.heads,
                cfg.kv_heads(),
                cfg.head_dim_for(cfg.hidden),
                cfg.qk_norm,
                cfg.attn_gate,
                &mut tensors,
                &mut consumed,
            )?;
        }

        tensors.insert(
            names::dec_converter_weight(l),
            converter_entry(cfg.hidden, cfg.converter_rank, prev),
        );
        tensors.insert(
            names::dec_converter_bias(l),
            zeros_entry(vec![cfg.converter_rank * prev]),
        );

        for b in 0..cfg.decoder_layers {
            let layer = block_layers[&(l, "dec", b)];
            map_qwen_block(
                gguf,
                layer,
                &names::block(l, "dec", b),
                prev,
                cfg.ffn_mult * prev,
                cfg.heads,
                cfg.kv_heads(),
                cfg.head_dim_for(prev),
                cfg.qk_norm,
                cfg.attn_gate,
                &mut tensors,
                &mut consumed,
            )?;
        }

        tensors.insert(names::dec_out_proj_weight(l), identity_entry(prev));
        tensors.insert(names::dec_out_proj_bias(l), zeros_entry(vec![prev]));
    }

    let imported = tensors.keys().cloned().collect();
    let skipped = gguf
        .tensors
        .keys()
        .filter(|name| !consumed.contains(name))
        .cloned()
        .collect();
    Ok(Conversion {
        bundle: PhotonBundle { config, tensors },
        imported,
        skipped,
        complete: true,
        tokenizer: None,
    })
}

#[allow(clippy::too_many_arguments)]
fn map_qwen_block(
    gguf: &Gguf,
    layer: usize,
    prefix: &str,
    dim: usize,
    ffn: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    qk_norm: bool,
    attn_gate: bool,
    tensors: &mut BTreeMap<String, TensorEntry>,
    consumed: &mut Vec<String>,
) -> anyhow::Result<()> {
    ensure!(
        q_heads > 0 && kv_heads > 0 && q_heads.is_multiple_of(kv_heads),
        "invalid query/key-value head counts"
    );
    let q_dim = q_heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let mut source = |suffix: &str| {
        let name = format!("blk.{layer}.{suffix}");
        consumed.push(name.clone());
        source_tensor(gguf, &name)
    };

    let attn_norm = source("attn_norm.weight")?;
    ensure!(
        attn_norm.shape == [dim],
        "attn_norm shape {:?}",
        attn_norm.shape
    );
    tensors.insert(format!("{prefix}.attn_norm.gamma"), attn_norm);

    let q = source("attn_q.weight")?;
    let k = source("attn_k.weight")?;
    let v = source("attn_v.weight")?;
    let out = source("attn_output.weight")?;
    ensure!(
        q.shape.len() == 2 && q.shape[1] == dim,
        "attn_q shape {:?}",
        q.shape
    );
    ensure!(
        k.shape.len() == 2 && k.shape[1] == dim,
        "attn_k shape {:?}",
        k.shape
    );
    ensure!(v.shape == k.shape, "attn_v shape {:?}", v.shape);
    ensure!(out.shape[0] == dim, "attn_output shape {:?}", out.shape);

    let src_kv_heads = gguf
        .meta_usize("qwen35.attention.head_count_kv")
        .unwrap_or(1)
        .max(1);
    let src_head_dim = k.shape[0] / src_kv_heads;
    ensure!(src_head_dim > 0, "cannot infer the source head width");
    let src_heads = q.shape[0] / (2 * src_head_dim);
    ensure!(src_heads > 0, "cannot infer the source head count");

    if qk_norm {
        for (suffix, target) in [
            ("attn_q_norm.weight", format!("{prefix}.attn.q_norm.gamma")),
            ("attn_k_norm.weight", format!("{prefix}.attn.k_norm.gamma")),
        ] {
            let norm = source(suffix)?;
            ensure!(
                norm.shape == [src_head_dim],
                "{suffix} shape {:?}",
                norm.shape
            );
            tensors.insert(
                target,
                TensorEntry {
                    shape: vec![head_dim],
                    data: fit_vec(&norm.data, head_dim),
                },
            );
        }
    }

    let qkv_cols = q_dim + 2 * kv_dim;
    let mut qkv = vec![0.0f32; dim * qkv_cols];
    for i in 0..dim {
        for h in 0..q_heads {
            let src_q_head = h % src_heads;
            for d in 0..head_dim.min(src_head_dim) {
                // Qwen interleaves q and gate per head.
                let q_row = src_q_head * (2 * src_head_dim) + d;
                qkv[i * qkv_cols + h * head_dim + d] = q.data[q_row * dim + i];
            }
        }
        for h in 0..kv_heads {
            let src_kv_head = h % src_kv_heads;
            for d in 0..head_dim.min(src_head_dim) {
                let src_row = src_kv_head * src_head_dim + d;
                let k_col = q_dim + h * head_dim + d;
                qkv[i * qkv_cols + k_col] = k.data[src_row * dim + i];
                let v_col = q_dim + kv_dim + h * head_dim + d;
                qkv[i * qkv_cols + v_col] = v.data[src_row * dim + i];
            }
        }
    }
    tensors.insert(
        format!("{prefix}.attn.qkv.weight"),
        TensorEntry {
            shape: vec![dim, qkv_cols],
            data: qkv,
        },
    );
    tensors.insert(
        format!("{prefix}.attn.qkv.bias"),
        zeros_entry(vec![qkv_cols]),
    );

    if attn_gate {
        let mut gate = vec![0.0f32; dim * q_dim];
        for i in 0..dim {
            for h in 0..q_heads {
                let src_q_head = h % src_heads;
                for d in 0..head_dim.min(src_head_dim) {
                    let gate_row = src_q_head * (2 * src_head_dim) + src_head_dim + d;
                    gate[i * q_dim + h * head_dim + d] = q.data[gate_row * dim + i];
                }
            }
        }
        tensors.insert(
            format!("{prefix}.attn.gate.weight"),
            TensorEntry {
                shape: vec![dim, q_dim],
                data: gate,
            },
        );
        tensors.insert(format!("{prefix}.attn.gate.bias"), zeros_entry(vec![q_dim]));
    }

    let src_ctx = out.shape[1];
    let mut out_data = vec![0.0f32; q_dim * dim];
    for h in 0..q_heads {
        let src_q_head = h % src_heads;
        for d in 0..head_dim.min(src_head_dim) {
            let src_col = src_q_head * src_head_dim + d;
            let dst_row = h * head_dim + d;
            for o in 0..dim {
                out_data[dst_row * dim + o] = out.data[o * src_ctx + src_col];
            }
        }
    }
    tensors.insert(
        format!("{prefix}.attn.out.weight"),
        TensorEntry {
            shape: vec![q_dim, dim],
            data: out_data,
        },
    );
    tensors.insert(format!("{prefix}.attn.out.bias"), zeros_entry(vec![dim]));

    let ffn_norm = source("post_attention_norm.weight")?;
    ensure!(
        ffn_norm.shape == [dim],
        "ffn norm shape {:?}",
        ffn_norm.shape
    );
    tensors.insert(format!("{prefix}.ffn_norm.gamma"), ffn_norm);

    let gate = source("ffn_gate.weight")?;
    let up = source("ffn_up.weight")?;
    let down = source("ffn_down.weight")?;
    ensure!(
        gate.shape.len() == 2 && gate.shape[1] == dim,
        "ffn_gate shape {:?}",
        gate.shape
    );
    ensure!(up.shape == gate.shape, "ffn_up shape {:?}", up.shape);
    ensure!(
        down.shape.len() == 2 && down.shape[0] == dim && down.shape[1] == gate.shape[0],
        "ffn_down shape {:?}",
        down.shape
    );
    let src_ffn = gate.shape[0];
    let mut gate_data = vec![0.0f32; dim * ffn];
    let mut up_data = vec![0.0f32; dim * ffn];
    let mut down_data = vec![0.0f32; ffn * dim];
    for i in 0..dim {
        for j in 0..ffn.min(src_ffn) {
            gate_data[i * ffn + j] = gate.data[j * dim + i];
            up_data[i * ffn + j] = up.data[j * dim + i];
            down_data[j * dim + i] = down.data[i * src_ffn + j];
        }
    }
    tensors.insert(
        format!("{prefix}.ffn.gate.weight"),
        TensorEntry {
            shape: vec![dim, ffn],
            data: gate_data,
        },
    );
    tensors.insert(format!("{prefix}.ffn.gate.bias"), zeros_entry(vec![ffn]));
    tensors.insert(
        format!("{prefix}.ffn.up.weight"),
        TensorEntry {
            shape: vec![dim, ffn],
            data: up_data,
        },
    );
    tensors.insert(format!("{prefix}.ffn.up.bias"), zeros_entry(vec![ffn]));
    tensors.insert(
        format!("{prefix}.ffn.down.weight"),
        TensorEntry {
            shape: vec![ffn, dim],
            data: down_data,
        },
    );
    tensors.insert(format!("{prefix}.ffn.down.bias"), zeros_entry(vec![dim]));
    Ok(())
}

fn tensor_entry(gguf: &Gguf, info: &lm_loader::TensorInfo) -> anyhow::Result<TensorEntry> {
    let data = gguf
        .dequant_tensor(info)
        .with_context(|| format!("dequantizing tensor {}", info.name))?;
    let shape = logical_shape(&info.dims);
    let numel: usize = shape.iter().product();
    ensure!(
        data.len() == numel,
        "tensor {}: {} values for {numel} elements",
        info.name,
        data.len()
    );
    Ok(TensorEntry { shape, data })
}

/// Transpose a row-major rank-2 tensor.
pub fn transpose_2d(entry: &TensorEntry) -> anyhow::Result<TensorEntry> {
    ensure!(
        entry.shape.len() == 2,
        "transpose needs a rank-2 tensor, got {:?}",
        entry.shape
    );
    let [rows, cols] = [entry.shape[0], entry.shape[1]];
    ensure!(
        entry.data.len() == rows * cols,
        "tensor data length mismatch"
    );
    let mut data = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            data[c * rows + r] = entry.data[r * cols + c];
        }
    }
    Ok(TensorEntry {
        shape: vec![cols, rows],
        data,
    })
}

/// Export tokenizer metadata, if the file has any.
pub fn tokenizer_from_gguf(gguf: &Gguf) -> anyhow::Result<Option<TokenizerExport>> {
    let Some(tokens) = array_str(gguf, "tokenizer.ggml.tokens")? else {
        return Ok(None);
    };
    let id = |key: &str| gguf.meta.get(key).and_then(Value::as_u64).map(|v| v as u32);
    Ok(Some(TokenizerExport {
        model: gguf
            .meta
            .get("tokenizer.ggml.model")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string(),
        tokens,
        scores: array_f32(gguf, "tokenizer.ggml.scores")?,
        token_types: array_i32(gguf, "tokenizer.ggml.token_type")?,
        merges: array_str(gguf, "tokenizer.ggml.merges")?,
        bos_token_id: id("tokenizer.ggml.bos_token_id"),
        eos_token_id: id("tokenizer.ggml.eos_token_id"),
        pad_token_id: id("tokenizer.ggml.padding_token_id"),
        add_bos_token: gguf
            .meta
            .get("tokenizer.ggml.add_bos_token")
            .and_then(Value::as_bool),
    }))
}

fn array_items<'a>(gguf: &'a Gguf, key: &str) -> anyhow::Result<Option<&'a [Value]>> {
    match gguf.meta.get(key) {
        None => Ok(None),
        Some(Value::Array(items)) => Ok(Some(items)),
        Some(other) => bail!("{key}: expected array, got {:?}", other.kind()),
    }
}

fn array_str(gguf: &Gguf, key: &str) -> anyhow::Result<Option<Vec<String>>> {
    array_items(gguf, key)?
        .map(|items| {
            items
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(str::to_string)
                        .with_context(|| format!("{key}: expected strings"))
                })
                .collect()
        })
        .transpose()
}

fn array_f32(gguf: &Gguf, key: &str) -> anyhow::Result<Option<Vec<f32>>> {
    array_items(gguf, key)?
        .map(|items| {
            items
                .iter()
                .map(|v| {
                    v.as_f64()
                        .map(|v| v as f32)
                        .with_context(|| format!("{key}: expected numbers"))
                })
                .collect()
        })
        .transpose()
}

fn array_i32(gguf: &Gguf, key: &str) -> anyhow::Result<Option<Vec<i32>>> {
    array_items(gguf, key)?
        .map(|items| {
            items
                .iter()
                .map(|v| {
                    v.as_i64()
                        .map(|v| v as i32)
                        .with_context(|| format!("{key}: expected integers"))
                })
                .collect()
        })
        .transpose()
}

/// Serialize a bundle to JSON.
pub fn bundle_to_json(bundle: &PhotonBundle) -> anyhow::Result<String> {
    Ok(serde_json::to_string(bundle)?)
}

/// Parse a bundle from JSON.
pub fn bundle_from_json(json: &str) -> anyhow::Result<PhotonBundle> {
    Ok(serde_json::from_str(json)?)
}

/// Render a bundle's config and tensor inventory as text.
pub fn bundle_summary(bundle: &PhotonBundle) -> String {
    let mut out = String::new();
    out.push_str("PHOTON bundle\n");
    out.push_str(&format!(
        "vocab={} d_model={} decoder_d_model={} max_seq_len={} levels={} beta={} eps={}\n",
        bundle.config.vocab,
        bundle.config.d_model,
        bundle.config.decoder_d_model(),
        bundle.config.max_seq_len,
        bundle.config.levels(),
        bundle.config.recursive_weight,
        bundle.config.norm_eps
    ));
    out.push_str(&format!("tensors ({} entries):\n", bundle.tensors.len()));
    for (name, entry) in &bundle.tensors {
        out.push_str(&format!("  {name}: {:?} f32\n", entry.shape));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_tensor::Device;
    use photon_lm::{Photon, bundle::names};

    // --- minimal GGUF v3 writer for fixtures -----------------------------

    type TensorRecord = (Vec<u8>, Vec<u64>, u32, u64, Vec<u8>);

    struct GgufBuilder {
        meta: Vec<(Vec<u8>, u32, Vec<u8>)>,
        tensors: Vec<TensorRecord>,
        alignment: usize,
    }

    impl GgufBuilder {
        fn new() -> Self {
            Self {
                meta: Vec::new(),
                tensors: Vec::new(),
                alignment: 32,
            }
        }

        fn push_str(buf: &mut Vec<u8>, s: &[u8]) {
            buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
            buf.extend_from_slice(s);
        }

        fn meta_str(&mut self, key: &str, value: &str) {
            let mut payload = Vec::new();
            Self::push_str(&mut payload, value.as_bytes());
            self.meta.push((key.as_bytes().to_vec(), 8, payload));
        }

        fn meta_u32(&mut self, key: &str, value: u32) {
            self.meta
                .push((key.as_bytes().to_vec(), 4, value.to_le_bytes().to_vec()));
        }

        fn meta_f32(&mut self, key: &str, value: f32) {
            self.meta
                .push((key.as_bytes().to_vec(), 6, value.to_le_bytes().to_vec()));
        }

        fn meta_f64(&mut self, key: &str, value: f64) {
            self.meta
                .push((key.as_bytes().to_vec(), 12, value.to_le_bytes().to_vec()));
        }

        fn meta_array_str(&mut self, key: &str, values: &[&str]) {
            let mut payload = Vec::new();
            payload.extend_from_slice(&8u32.to_le_bytes());
            payload.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                Self::push_str(&mut payload, value.as_bytes());
            }
            self.meta.push((key.as_bytes().to_vec(), 9, payload));
        }

        fn meta_array_f32(&mut self, key: &str, values: &[f32]) {
            let mut payload = Vec::new();
            payload.extend_from_slice(&6u32.to_le_bytes());
            payload.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                payload.extend_from_slice(&value.to_le_bytes());
            }
            self.meta.push((key.as_bytes().to_vec(), 9, payload));
        }

        fn meta_array_i32(&mut self, key: &str, values: &[i32]) {
            let mut payload = Vec::new();
            payload.extend_from_slice(&5u32.to_le_bytes());
            payload.extend_from_slice(&(values.len() as u64).to_le_bytes());
            for value in values {
                payload.extend_from_slice(&value.to_le_bytes());
            }
            self.meta.push((key.as_bytes().to_vec(), 9, payload));
        }

        fn tensor_f32(&mut self, name: &str, logical_shape: &[usize], data: &[f32]) {
            let dims: Vec<u64> = logical_shape.iter().rev().map(|d| *d as u64).collect();
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            let align = self.alignment;
            let offset = self
                .tensors
                .last()
                .map(|(_, _, _, off, prev)| {
                    let end = (*off as usize) + prev.len();
                    let rem = end % align;
                    (if rem == 0 { end } else { end + (align - rem) }) as u64
                })
                .unwrap_or(0);
            self.tensors
                .push((name.as_bytes().to_vec(), dims, 0, offset, bytes));
        }

        fn build(self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&(self.meta.len() as u64).to_le_bytes());
            for (k, tag, payload) in &self.meta {
                Self::push_str(&mut out, k);
                out.extend_from_slice(&tag.to_le_bytes());
                out.extend_from_slice(payload);
            }
            for (name, dims, ty, off, _) in &self.tensors {
                Self::push_str(&mut out, name);
                out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for d in dims {
                    out.extend_from_slice(&d.to_le_bytes());
                }
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(&off.to_le_bytes());
            }
            let align = self.alignment;
            let data_start = out.len().div_ceil(align) * align;
            out.resize(data_start, 0);
            for (_, _, _, off, data) in self.tensors {
                let start = data_start + off as usize;
                if start + data.len() > out.len() {
                    out.resize(start + data.len(), 0);
                }
                out[start..start + data.len()].copy_from_slice(&data);
            }
            out
        }
    }

    fn write_config_meta(b: &mut GgufBuilder, config: &PhotonConfig) {
        b.meta_str(schema::ARCHITECTURE, schema::ARCH);
        b.meta_u32(schema::VOCAB, config.vocab as u32);
        b.meta_u32(schema::D_MODEL, config.d_model as u32);
        if let Some(decoder_d_model) = config.decoder_d_model {
            b.meta_u32(schema::DECODER_D_MODEL, decoder_d_model as u32);
        }
        b.meta_u32(schema::MAX_SEQ_LEN, config.max_seq_len as u32);
        b.meta_f64(schema::RECURSIVE_WEIGHT, config.recursive_weight);
        b.meta_f64(schema::NORM_EPS, config.norm_eps);
        b.meta_u32(schema::LEVEL_COUNT, config.levels.len() as u32);
        for (i, level) in config.levels.iter().enumerate() {
            let l = i + 1;
            let field = |name: &str| schema::level(l, name);
            b.meta_u32(&field("chunk_len"), level.chunk_len as u32);
            b.meta_u32(&field("hidden"), level.hidden as u32);
            b.meta_u32(&field("heads"), level.heads as u32);
            if let Some(kv_heads) = level.kv_heads {
                b.meta_u32(&field("kv_heads"), kv_heads as u32);
            }
            if let Some(head_dim) = level.qk_head_dim {
                b.meta_u32(&field("head_dim"), head_dim as u32);
            }
            if let Some(rope_dim) = level.rope_dim {
                b.meta_u32(&field("rope_dim"), rope_dim as u32);
            }
            b.meta_u32(&field("qk_norm"), level.qk_norm as u32);
            b.meta_u32(&field("attn_gate"), level.attn_gate as u32);
            b.meta_u32(&field("converter_rank"), level.converter_rank as u32);
            b.meta_u32(&field("encoder_layers"), level.encoder_layers as u32);
            b.meta_u32(&field("decoder_layers"), level.decoder_layers as u32);
            b.meta_u32(&field("ffn_mult"), level.ffn_mult as u32);
            if let Some(ffn_width) = level.ffn_width {
                b.meta_u32(&field("ffn_width"), ffn_width as u32);
            }
            b.meta_str(
                &field("chunker"),
                match level.chunker {
                    ChunkerKind::Concat => "concat",
                    ChunkerKind::Linear => "linear",
                },
            );
            b.meta_f32(&field("rope_theta"), level.rope_theta);
        }
    }

    #[test]
    fn gguf_round_trips_into_photon() {
        let device = Device::flex();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let bundle = model.to_bundle();

        let mut builder = GgufBuilder::new();
        write_config_meta(&mut builder, &bundle.config);
        for (name, entry) in &bundle.tensors {
            builder.tensor_f32(name, &entry.shape, &entry.data);
        }
        let gguf = Gguf::from_bytes(builder.build()).unwrap();

        let summary = GgufSummary::from_gguf(&gguf);
        assert_eq!(summary.architecture.as_deref(), Some("photon"));
        assert_eq!(summary.tensors.len(), bundle.tensors.len());

        let converted = bundle_from_gguf(&gguf).unwrap();
        assert_eq!(converted.config, bundle.config);
        assert_eq!(converted.tensors.len(), bundle.tensors.len());
        for (name, entry) in &bundle.tensors {
            assert_eq!(converted.tensors.get(name), Some(entry), "tensor {name}");
        }

        let loaded = Photon::from_bundle(&converted, &device).unwrap();
        assert_eq!(loaded.to_bundle(), bundle);
    }

    #[test]
    fn json_bundle_round_trips() {
        let device = Device::flex();
        let bundle = Photon::new(PhotonConfig::tiny(), &device).to_bundle();
        let json = bundle_to_json(&bundle).unwrap();
        let back = bundle_from_json(&json).unwrap();
        assert_eq!(bundle, back);
    }

    #[test]
    fn rejects_non_photon_architectures() {
        let mut builder = GgufBuilder::new();
        builder.meta_str(schema::ARCHITECTURE, "mistral");
        let gguf = Gguf::from_bytes(builder.build()).unwrap();
        let err = bundle_from_gguf(&gguf).unwrap_err().to_string();
        assert!(err.contains("unsupported architecture"), "{err}");
    }

    #[test]
    fn tensor_names_follow_the_bundle_schema() {
        let device = Device::flex();
        let bundle = Photon::new(PhotonConfig::tiny(), &device).to_bundle();
        assert!(bundle.tensors.contains_key(names::TOKEN_EMBED));
        assert!(
            bundle
                .tensors
                .contains_key(&(names::block(1, "enc", 0) + ".attn.qkv.weight"))
        );
        assert!(bundle.tensors.contains_key(&names::dec_converter_weight(2)));
    }

    #[test]
    fn llama_gguf_imports_embedding_and_head() {
        let mut b = GgufBuilder::new();
        b.meta_str("general.architecture", "llama");
        b.meta_u32("llama.embedding_length", 4);
        b.meta_u32("llama.block_count", 2);
        b.meta_u32("llama.attention.head_count", 2);
        b.meta_u32("llama.context_length", 32);
        b.meta_f32("llama.rope.freq_base", 10_000.0);
        b.meta_u32("llama.vocab_size", 5);

        let embed: Vec<f32> = (0..20).map(|i| i as f32).collect();
        let output: Vec<f32> = (0..20).map(|i| i as f32 * 0.5).collect();
        b.tensor_f32("token_embd.weight", &[5, 4], &embed);
        b.tensor_f32("output.weight", &[5, 4], &output);
        b.tensor_f32("blk.0.attn_q.weight", &[4, 4], &[0.0; 16]);

        let gguf = Gguf::from_bytes(b.build()).unwrap();
        let conversion = convert_gguf(&gguf).unwrap();
        assert_eq!(conversion.bundle.config.d_model, 4);
        assert_eq!(conversion.bundle.config.vocab, 5);
        assert_eq!(conversion.bundle.config.levels(), 2);
        assert_eq!(conversion.bundle.config.max_seq_len, 32);
        assert_eq!(conversion.bundle.tensors.len(), 2);
        assert_eq!(conversion.skipped, vec!["blk.0.attn_q.weight"]);

        let emb = conversion.bundle.tensors.get(names::TOKEN_EMBED).unwrap();
        assert_eq!(emb.shape, [5, 4]);
        assert_eq!(emb.data, embed);

        let head = conversion
            .bundle
            .tensors
            .get(names::LM_HEAD_WEIGHT)
            .unwrap();
        assert_eq!(head.shape, [4, 5]);
        for r in 0..4 {
            for c in 0..5 {
                assert_eq!(head.data[r * 5 + c], output[c * 4 + r]);
            }
        }

        let device = Device::flex();
        let model = Photon::apply_bundle(&conversion.bundle, &device, false).unwrap();
        assert_eq!(model.embed.dims(), [5, 4]);
    }

    #[test]
    fn qwen35_gguf_imports_tied_embedding() {
        let mut b = GgufBuilder::new();
        b.meta_str("general.architecture", "qwen35");
        b.meta_u32("qwen35.embedding_length", 4);
        b.meta_u32("qwen35.attention.head_count", 2);
        b.meta_u32("qwen35.context_length", 32);
        b.meta_f32("qwen35.rope.freq_base", 10_000.0);
        b.meta_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6);

        let embed: Vec<f32> = (0..20).map(|i| i as f32).collect();
        b.tensor_f32("token_embd.weight", &[5, 4], &embed);
        b.tensor_f32("output_norm.weight", &[4], &[1.0; 4]);

        let gguf = Gguf::from_bytes(b.build()).unwrap();
        let conversion = convert_gguf(&gguf).unwrap();
        assert_eq!(conversion.bundle.config.d_model, 4);
        assert_eq!(conversion.bundle.config.vocab, 5);
        assert_eq!(conversion.bundle.config.max_seq_len, 32);
        assert!((conversion.bundle.config.norm_eps - 1e-6).abs() < 1e-12);
        assert_eq!(conversion.bundle.tensors.len(), 2);
        assert_eq!(conversion.skipped, vec!["output_norm.weight"]);

        let head = conversion
            .bundle
            .tensors
            .get(names::LM_HEAD_WEIGHT)
            .unwrap();
        assert_eq!(head.shape, [4, 5]);
        for r in 0..4 {
            for c in 0..5 {
                assert_eq!(head.data[r * 5 + c], embed[c * 4 + r]);
            }
        }
    }

    #[test]
    fn qwen35_warm_start_fills_every_photon_tensor() {
        let mut b = GgufBuilder::new();
        b.meta_str("general.architecture", "qwen35");
        b.meta_u32("qwen35.embedding_length", 4);
        b.meta_u32("qwen35.attention.head_count", 2);
        b.meta_u32("qwen35.attention.head_count_kv", 1);
        b.meta_u32("qwen35.attention.key_length", 2);
        b.meta_u32("qwen35.rope.dimension_count", 2);
        b.meta_u32("qwen35.block_count", 1);
        b.meta_u32("qwen35.context_length", 32);
        b.meta_f32("qwen35.rope.freq_base", 10_000.0);
        b.meta_f32("qwen35.attention.layer_norm_rms_epsilon", 1e-6);

        let embed: Vec<f32> = (0..20).map(|i| i as f32 / 20.0).collect();
        b.tensor_f32("token_embd.weight", &[5, 4], &embed);
        b.tensor_f32("output_norm.weight", &[4], &[1.0; 4]);

        b.tensor_f32("blk.0.attn_norm.weight", &[4], &[1.0; 4]);
        b.tensor_f32("blk.0.post_attention_norm.weight", &[4], &[1.0; 4]);
        b.tensor_f32("blk.0.attn_q_norm.weight", &[2], &[1.0; 2]);
        b.tensor_f32("blk.0.attn_k_norm.weight", &[2], &[1.0; 2]);
        b.tensor_f32(
            "blk.0.attn_q.weight",
            &[8, 4],
            &(0..32).map(|i| i as f32 / 32.0).collect::<Vec<_>>(),
        );
        b.tensor_f32(
            "blk.0.attn_k.weight",
            &[2, 4],
            &(0..8).map(|i| i as f32 / 8.0).collect::<Vec<_>>(),
        );
        b.tensor_f32(
            "blk.0.attn_v.weight",
            &[2, 4],
            &(0..8).map(|i| -(i as f32) / 8.0).collect::<Vec<_>>(),
        );
        b.tensor_f32(
            "blk.0.attn_output.weight",
            &[4, 4],
            &(0..16).map(|i| i as f32 / 16.0).collect::<Vec<_>>(),
        );
        b.tensor_f32(
            "blk.0.ffn_gate.weight",
            &[8, 4],
            &(0..32).map(|i| i as f32 / 32.0).collect::<Vec<_>>(),
        );
        b.tensor_f32(
            "blk.0.ffn_up.weight",
            &[8, 4],
            &(0..32).map(|i| -(i as f32) / 32.0).collect::<Vec<_>>(),
        );
        b.tensor_f32(
            "blk.0.ffn_down.weight",
            &[4, 8],
            &(0..32).map(|i| i as f32 / 64.0).collect::<Vec<_>>(),
        );

        let gguf = Gguf::from_bytes(b.build()).unwrap();
        let conversion = convert_gguf(&gguf).unwrap();
        assert!(conversion.complete);
        let level = &conversion.bundle.config.levels[0];
        assert_eq!(level.kv_heads, Some(1));
        assert_eq!(level.qk_head_dim, Some(2));
        assert_eq!(level.rope_dim, Some(2));
        assert!(level.qk_norm);
        assert!(level.attn_gate);

        let device = Device::flex();
        let expected = Photon::new(conversion.bundle.config.clone(), &device).to_bundle();
        assert_eq!(conversion.bundle.tensors.len(), expected.tensors.len());
        for name in expected.tensors.keys() {
            assert!(
                conversion.bundle.tensors.contains_key(name),
                "missing {name}"
            );
        }

        let loaded = Photon::from_bundle(&conversion.bundle, &device).unwrap();
        assert_eq!(loaded.embed.dims(), [5, 4]);
    }

    #[test]
    fn tokenizer_metadata_is_exported() {
        let mut b = GgufBuilder::new();
        b.meta_str("tokenizer.ggml.model", "gpt2");
        b.meta_array_str("tokenizer.ggml.tokens", &["a", "b", "c"]);
        b.meta_array_f32("tokenizer.ggml.scores", &[0.0, -1.0, -2.0]);
        b.meta_array_i32("tokenizer.ggml.token_type", &[1, 1, 2]);
        b.meta_array_str("tokenizer.ggml.merges", &["a b"]);
        b.meta_u32("tokenizer.ggml.bos_token_id", 1);
        b.meta_u32("tokenizer.ggml.eos_token_id", 2);

        let gguf = Gguf::from_bytes(b.build()).unwrap();
        let tokenizer = tokenizer_from_gguf(&gguf).unwrap().unwrap();
        assert_eq!(tokenizer.model, "gpt2");
        assert_eq!(tokenizer.tokens, vec!["a", "b", "c"]);
        assert_eq!(tokenizer.scores, Some(vec![0.0, -1.0, -2.0]));
        assert_eq!(tokenizer.token_types, Some(vec![1, 1, 2]));
        assert_eq!(tokenizer.merges, Some(vec!["a b".to_string()]));
        assert_eq!(tokenizer.bos_token_id, Some(1));
        assert_eq!(tokenizer.eos_token_id, Some(2));
    }
}
