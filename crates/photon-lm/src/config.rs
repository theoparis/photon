//! Model configuration and validation.

use std::fmt;

use serde::{Deserialize, Serialize};

/// Default RoPE base used by LLaMA-style models.
pub const DEFAULT_ROPE_THETA: f32 = 10_000.0;
/// Default RMSNorm epsilon.
pub const DEFAULT_NORM_EPS: f64 = 1e-5;

/// A configuration error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConfigError(pub String);

impl ConfigError {
    fn new(msg: impl Into<String>) -> Self {
        Self(msg.into())
    }
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

/// How a level's context chunker maps `C_l` fine states into one summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChunkerKind {
    /// Concatenate the chunk and keep the result (`D_l = C_l * D_{l-1}`).
    Concat,
    /// Concatenate the chunk and project it (`D_l` is free).
    Linear,
}

/// Per-level architecture knobs. `levels[i]` is the paper's level `l = i + 1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LevelConfig {
    /// `C_l`: how many level-`l-1` units make one level-`l` unit.
    pub chunk_len: usize,
    /// `D_l`: hidden width of the level-`l` encoder/decoder.
    pub hidden: usize,
    /// Number of query attention heads used inside this level.
    pub heads: usize,
    /// Number of key/value heads (`heads` when absent). Allows grouped-query
    /// attention when smaller than `heads`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_heads: Option<usize>,
    /// Width of each query/key/value head (`hidden / heads` when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub qk_head_dim: Option<usize>,
    /// Number of rotary dimensions per head (`head_dim` when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_dim: Option<usize>,
    /// Apply per-head RMSNorm to queries and keys before RoPE.
    #[serde(default)]
    pub qk_norm: bool,
    /// Apply a sigmoid gate to the attention context before the output
    /// projection.
    #[serde(default)]
    pub attn_gate: bool,
    /// `R_l`: conditioning vectors produced by the converter.
    pub converter_rank: usize,
    /// Transformer blocks in the context encoder `F^(l)`.
    pub encoder_layers: usize,
    /// Transformer blocks in the local decoder `G^(l)`.
    pub decoder_layers: usize,
    /// SwiGLU feed-forward expansion factor, used when `ffn_width` is absent.
    pub ffn_mult: usize,
    /// Explicit SwiGLU hidden width (the paper uses explicit widths rather
    /// than a ratio rule).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ffn_width: Option<usize>,
    /// Chunker instantiation.
    pub chunker: ChunkerKind,
    /// RoPE base.
    pub rope_theta: f32,
}

impl LevelConfig {
    /// A level with sensible defaults (`ffn_mult = 4`, RoPE base 10k).
    pub fn new(
        chunk_len: usize,
        hidden: usize,
        heads: usize,
        converter_rank: usize,
        chunker: ChunkerKind,
    ) -> Self {
        Self {
            chunk_len,
            hidden,
            heads,
            kv_heads: None,
            qk_head_dim: None,
            rope_dim: None,
            qk_norm: false,
            attn_gate: false,
            converter_rank,
            encoder_layers: 1,
            decoder_layers: 1,
            ffn_mult: 4,
            ffn_width: None,
            chunker,
            rope_theta: DEFAULT_ROPE_THETA,
        }
    }

    /// Number of key/value heads.
    pub fn kv_heads(&self) -> usize {
        self.kv_heads.unwrap_or(self.heads)
    }

    /// Head width for a tensor of residual `width`.
    pub fn head_dim_for(&self, width: usize) -> usize {
        self.qk_head_dim.unwrap_or(width / self.heads)
    }

    /// Encoder head width, `D_l / heads` by default.
    pub fn head_dim(&self) -> usize {
        self.head_dim_for(self.hidden)
    }

    /// Rotary width for a head of `head_dim` dimensions.
    pub fn rope_dim_for(&self, head_dim: usize) -> usize {
        self.rope_dim.unwrap_or(head_dim)
    }

    /// Hidden width of the encoder-side SwiGLU feed-forward.
    pub fn ffn_hidden(&self) -> usize {
        self.ffn_width.unwrap_or(self.ffn_mult * self.hidden)
    }

    /// Hidden width of a decoder-side SwiGLU feed-forward of residual
    /// `out_dim`.
    pub fn decoder_ffn_hidden(&self, out_dim: usize) -> usize {
        self.ffn_width.unwrap_or(self.ffn_mult * out_dim)
    }
}

/// Whole-model configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhotonConfig {
    /// Vocabulary size.
    pub vocab: usize,
    /// `D_0`: encoder-side token embedding width.
    pub d_model: usize,
    /// Decoder-side token width when it differs from the encoder's (the
    /// paper's separate "Embedder"); defaults to `d_model`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoder_d_model: Option<usize>,
    /// Optional external conditioning hidden width (e.g. base-model hidden
    /// state for EAGLE/MTP-style speculative drafter adapters). When set, a
    /// learned `cond_proj: Linear(cond_dim -> d_model)` is added to token
    /// embeddings at encoder input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cond_dim: Option<usize>,
    /// When set, the model is an EAGLE-style hidden-state drafter reusing a
    /// base model's frozen `embed` and `lm_head` of width `H`: it stores
    /// `eagle_in: Linear(2*H -> d_model)` and `eagle_out: Linear(decoder_d_model -> H)`
    /// instead of vocab-sized `embed` / `lm_head` tables.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eagle_hidden_dim: Option<usize>,
    /// Longest supported token sequence.
    pub max_seq_len: usize,
    /// Levels, bottom (level 1) first.
    pub levels: Vec<LevelConfig>,
    /// `beta`: weight of the recursive consistency loss.
    pub recursive_weight: f64,
    /// RMSNorm epsilon.
    pub norm_eps: f64,
}

impl PhotonConfig {
    /// Build a config with `recursive_weight = 0.0` (the paper's main
    /// setting) and the default epsilon.
    pub fn new(vocab: usize, d_model: usize, max_seq_len: usize, levels: Vec<LevelConfig>) -> Self {
        Self {
            vocab,
            d_model,
            decoder_d_model: None,
            cond_dim: None,
            eagle_hidden_dim: None,
            max_seq_len,
            levels,
            recursive_weight: 0.0,
            norm_eps: DEFAULT_NORM_EPS,
        }
    }

    /// Shape of the paper's 600M preset (ACL Table 16): encoder token width
    /// 416, decoder token width 1664, level width 1664, FFN 4096, four
    /// layers per encoder/decoder, `C = [4, 4]` and `R = [2, 2]`.
    pub fn paper_600m() -> Self {
        let mut level1 = LevelConfig::new(4, 1664, 32, 2, ChunkerKind::Concat);
        level1.encoder_layers = 4;
        level1.decoder_layers = 4;
        level1.ffn_width = Some(4096);

        let mut level2 = LevelConfig::new(4, 1664, 32, 2, ChunkerKind::Linear);
        level2.encoder_layers = 4;
        level2.decoder_layers = 4;
        level2.ffn_width = Some(4096);

        let mut config = Self::new(32_000, 416, 2048, vec![level1, level2]);
        config.decoder_d_model = Some(1664);
        config
    }

    /// Number of hierarchy levels, `L`.
    pub fn levels(&self) -> usize {
        self.levels.len()
    }

    /// Hidden width entering level `l` (1-based): `D_{l-1}`.
    pub fn input_hidden(&self, level: usize) -> usize {
        if level <= 1 {
            self.d_model
        } else {
            self.levels[level - 2].hidden
        }
    }

    /// Decoder-side token width.
    pub fn decoder_d_model(&self) -> usize {
        self.decoder_d_model.unwrap_or(self.d_model)
    }

    /// Width entering decoder level `l`: the decoder token width at level 1,
    /// then the shared latent widths above it.
    pub fn decoder_input_hidden(&self, level: usize) -> usize {
        if level <= 1 {
            self.decoder_d_model()
        } else {
            self.input_hidden(level)
        }
    }

    /// Cumulative compression `Ĉ_l` (1-based level).
    pub fn cumulative_chunk(&self, level: usize) -> usize {
        self.levels[..level].iter().map(|l| l.chunk_len).product()
    }

    /// Validate structural invariants.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.vocab == 0 {
            return Err(ConfigError::new("vocab must be non-zero"));
        }
        if self.d_model == 0 {
            return Err(ConfigError::new("d_model must be non-zero"));
        }
        if self.decoder_d_model() == 0 {
            return Err(ConfigError::new("decoder_d_model must be non-zero"));
        }
        if matches!(self.cond_dim, Some(0)) {
            return Err(ConfigError::new("cond_dim must be non-zero when set"));
        }
        if matches!(self.eagle_hidden_dim, Some(0)) {
            return Err(ConfigError::new(
                "eagle_hidden_dim must be non-zero when set",
            ));
        }
        if self.levels.is_empty() {
            return Err(ConfigError::new("at least one level is required"));
        }
        if self.max_seq_len == 0 {
            return Err(ConfigError::new("max_seq_len must be non-zero"));
        }
        if !self.recursive_weight.is_finite() || self.recursive_weight < 0.0 {
            return Err(ConfigError::new("recursive_weight must be finite and >= 0"));
        }
        if !(self.norm_eps.is_finite() && self.norm_eps > 0.0) {
            return Err(ConfigError::new("norm_eps must be finite and > 0"));
        }

        for (i, level) in self.levels.iter().enumerate() {
            let l = i + 1;
            let prev = self.input_hidden(l);
            let dec_prev = self.decoder_input_hidden(l);
            if level.chunk_len == 0 {
                return Err(ConfigError::new(format!(
                    "level {l}: chunk_len must be non-zero"
                )));
            }
            if level.hidden == 0 || level.heads == 0 || level.converter_rank == 0 {
                return Err(ConfigError::new(format!(
                    "level {l}: hidden, heads and converter_rank must be non-zero"
                )));
            }
            if level.qk_head_dim.is_none()
                && (!level.hidden.is_multiple_of(level.heads)
                    || !prev.is_multiple_of(level.heads)
                    || !dec_prev.is_multiple_of(level.heads))
            {
                return Err(ConfigError::new(format!(
                    "level {l}: hidden ({}) and input widths ({prev}, {dec_prev}) must be divisible by heads ({}) when head_dim is not set",
                    level.hidden, level.heads
                )));
            }
            let kv_heads = level.kv_heads();
            if kv_heads == 0 || kv_heads > level.heads || level.heads % kv_heads != 0 {
                return Err(ConfigError::new(format!(
                    "level {l}: kv_heads ({kv_heads}) must divide heads ({})",
                    level.heads
                )));
            }
            let enc_head = level.head_dim_for(level.hidden);
            let dec_head = level.head_dim_for(dec_prev);
            if enc_head == 0 || dec_head == 0 || enc_head % 2 != 0 || dec_head % 2 != 0 {
                return Err(ConfigError::new(format!(
                    "level {l}: head widths ({enc_head}, {dec_head}) must be non-zero and even for RoPE"
                )));
            }
            if let Some(rope) = level.rope_dim
                && (rope == 0 || rope % 2 != 0 || rope > enc_head || rope > dec_head)
            {
                return Err(ConfigError::new(format!(
                    "level {l}: rope_dim ({rope}) must be even and at most the head widths ({enc_head}, {dec_head})"
                )));
            }
            if level.encoder_layers == 0 || level.decoder_layers == 0 {
                return Err(ConfigError::new(format!(
                    "level {l}: encoder_layers and decoder_layers must be non-zero"
                )));
            }
            if level.ffn_width == Some(0) || (level.ffn_width.is_none() && level.ffn_mult == 0) {
                return Err(ConfigError::new(format!(
                    "level {l}: FFN width must be non-zero"
                )));
            }
            if !(level.rope_theta.is_finite() && level.rope_theta > 0.0) {
                return Err(ConfigError::new(format!(
                    "level {l}: rope_theta must be finite and > 0"
                )));
            }
            if level.chunker == ChunkerKind::Concat && level.hidden != level.chunk_len * prev {
                return Err(ConfigError::new(format!(
                    "level {l}: concat chunker needs hidden = chunk_len * input_hidden = {} * {} = {}",
                    level.chunk_len,
                    prev,
                    level.chunk_len * prev
                )));
            }
        }

        let total = self.cumulative_chunk(self.levels());
        if !self.max_seq_len.is_multiple_of(total) {
            return Err(ConfigError::new(format!(
                "max_seq_len ({}) must be divisible by the top-level compression ({total})",
                self.max_seq_len
            )));
        }
        Ok(())
    }

    /// A tiny two-level config used by tests and the demo binary.
    pub fn tiny() -> Self {
        let mut first = LevelConfig::new(2, 16, 2, 2, ChunkerKind::Concat);
        first.ffn_mult = 2;
        let mut second = LevelConfig::new(2, 16, 2, 2, ChunkerKind::Linear);
        second.ffn_mult = 2;
        let config = Self::new(64, 8, 16, vec![first, second]);
        debug_assert!(config.validate().is_ok());
        config
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiny_is_valid() {
        let config = PhotonConfig::tiny();
        config.validate().unwrap();
        assert_eq!(config.levels(), 2);
        assert_eq!(config.cumulative_chunk(1), 2);
        assert_eq!(config.cumulative_chunk(2), 4);
    }

    #[test]
    fn concat_chunker_must_match_width() {
        let mut config = PhotonConfig::tiny();
        config.levels[0].hidden = 15;
        assert!(config.validate().is_err());
    }

    #[test]
    fn max_seq_len_must_be_divisible() {
        let mut config = PhotonConfig::tiny();
        config.max_seq_len = 15;
        assert!(config.validate().is_err());
    }

    #[test]
    fn heads_must_divide_hidden() {
        let mut config = PhotonConfig::tiny();
        config.levels[0].heads = 3;
        assert!(config.validate().is_err());
    }

    #[test]
    fn paper_preset_is_valid() {
        let config = PhotonConfig::paper_600m();
        config.validate().unwrap();
        assert_eq!(config.decoder_d_model(), 1664);
        assert_eq!(config.levels[0].ffn_hidden(), 4096);
        assert_eq!(config.levels[1].ffn_hidden(), 4096);
    }

    #[test]
    fn explicit_ffn_width_wins() {
        let mut config = PhotonConfig::tiny();
        config.levels[0].ffn_width = Some(10);
        assert_eq!(config.levels[0].ffn_hidden(), 10);
        config.validate().unwrap();
    }

    #[test]
    fn gqa_and_partial_rope_are_valid() {
        let mut config = PhotonConfig::tiny();
        config.levels[0].kv_heads = Some(1);
        config.levels[0].qk_head_dim = Some(8);
        config.levels[0].rope_dim = Some(4);
        config.validate().unwrap();

        config.levels[0].kv_heads = Some(3);
        assert!(config.validate().is_err());
    }

    #[test]
    fn json_round_trip() {
        let config = PhotonConfig::tiny();
        let json = serde_json::to_string(&config).unwrap();
        let back: PhotonConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(config, back);
    }
}
