//! Token datasets and sparse top-K teacher logit shards (`KLOGITS1`).

use anyhow::{Context, Result, bail, ensure};
use photon_lm::burn_tensor::{Device, Int, Tensor, TensorData};
use std::{fs::File, io::Write, path::Path};

/// Magic bytes for a sparse top-K teacher logit shard (v1: tokens + top-K logits).
pub const KLOGITS_MAGIC: &[u8; 8] = b"KLOGITS1";
/// Magic bytes for a sparse top-K teacher logit + BF16 hidden-state shard (v2).
pub const KLOGITS2_MAGIC: &[u8; 8] = b"KLOGITS2";
/// Magic bytes for an EAGLE hidden-state + token-embedding shard (`EAGLE1`).
pub const EAGLE_MAGIC: &[u8; 8] = b"EAGLE1\0\0";

/// Round an `f32` to IEEE-754 `bf16` raw bits (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Expand raw `bf16` bits back to `f32`.
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Flat stream of token IDs (`u32`) sampled into `[batch, seq_len]` windows.
pub struct TokenDataset {
    tokens: Vec<u32>,
}

impl TokenDataset {
    /// Load a binary file of little-endian `u32` token IDs.
    pub fn from_u32_bin(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: read-only file mapping, copied immediately into `tokens`.
        let bytes = unsafe { memmap2::Mmap::map(&file) }
            .with_context(|| format!("mapping {}", path.display()))?;
        ensure!(
            bytes.len().is_multiple_of(4),
            "{}: byte length {} is not a multiple of 4",
            path.display(),
            bytes.len()
        );
        let tokens: Vec<u32> = bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        ensure!(
            !tokens.is_empty(),
            "{}: empty token dataset",
            path.display()
        );
        Ok(Self { tokens })
    }

    /// Build a deterministic synthetic dataset of repeating structured patterns
    /// for local smoke tests (loss should drop close to zero quickly).
    pub fn synthetic(vocab: usize, len: usize) -> Self {
        let period = (vocab / 2).clamp(4, 16);
        let tokens = (0..len)
            .map(|i| ((i % period) + ((i / period) % 3)) as u32 % vocab as u32)
            .collect();
        Self { tokens }
    }

    /// Total number of tokens in the dataset.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether the dataset is empty.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Sample a `[batch, seq_len]` batch of token IDs starting at deterministic
    /// offsets derived from `step`.
    pub fn batch(
        &self,
        step: usize,
        batch: usize,
        seq_len: usize,
        device: &Device,
    ) -> Tensor<2, Int> {
        let n = self.tokens.len();
        assert!(
            n >= seq_len,
            "dataset length {n} is shorter than seq_len {seq_len}"
        );
        let max_start = (n - seq_len).max(1);
        let mut flat = Vec::with_capacity(batch * seq_len);
        for b in 0..batch {
            // Simple stride/LCG-style offset so every step sees varied windows.
            let start = (step
                .wrapping_mul(batch)
                .wrapping_add(b)
                .wrapping_mul(seq_len.max(1)))
                % max_start;
            for t in 0..seq_len {
                flat.push(self.tokens[start + t] as i32);
            }
        }
        Tensor::<2, Int>::from_data(TensorData::new(flat, [batch, seq_len]), device)
    }
}

/// Sparse top-K teacher logits aligned 1-to-1 with a token sequence, with
/// optional BF16 base-model hidden states (`KLOGITS2`).
///
/// Binary layout (`KLOGITS1`, little-endian):
/// - `magic`: `[u8; 8]` = `b"KLOGITS1"`
/// - `seq_len`: `u64` (number of token positions)
/// - `top_k`: `u32` (candidates per position)
/// - `tokens`: `[u32; seq_len]` (the input token IDs)
/// - `ids`: `[u32; seq_len * top_k]` (top-K teacher token IDs per position)
/// - `logits`: `[f32; seq_len * top_k]` (top-K teacher logits per position)
///
/// Binary layout (`KLOGITS2`, little-endian):
/// - `magic`: `[u8; 8]` = `b"KLOGITS2"`
/// - `seq_len`: `u64`
/// - `top_k`: `u32`
/// - `hidden_dim`: `u32` (0 if absent)
/// - `tokens`, `ids`, `logits` as above
/// - `hidden_bf16`: `[u16; seq_len * hidden_dim]` (BF16 `h_prev` per position)
pub struct TopKTeacherShard {
    pub seq_len: usize,
    pub top_k: usize,
    pub hidden_dim: usize,
    pub tokens: Vec<u32>,
    pub ids: Vec<u32>,
    pub logits: Vec<f32>,
    pub hidden_bf16: Vec<u16>,
}

impl TopKTeacherShard {
    /// Read a `KLOGITS1` or `KLOGITS2` shard from disk.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: read-only mapping dropped before returning.
        let bytes = unsafe { memmap2::Mmap::map(&file) }
            .with_context(|| format!("mapping {}", path.display()))?;
        if bytes.len() < 20 {
            bail!("{}: truncated teacher shard", path.display());
        }
        let is_v2 = if &bytes[..8] == KLOGITS_MAGIC {
            false
        } else if &bytes[..8] == KLOGITS2_MAGIC {
            true
        } else {
            bail!("{}: not a KLOGITS1/KLOGITS2 teacher shard", path.display());
        };
        let header_len = if is_v2 { 24 } else { 20 };
        ensure!(
            bytes.len() >= header_len,
            "{}: truncated KLOGITS header",
            path.display()
        );
        let seq_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let top_k = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let hidden_dim = if is_v2 {
            u32::from_le_bytes(bytes[20..24].try_into().unwrap()) as usize
        } else {
            0
        };
        ensure!(seq_len > 0 && top_k > 0, "empty KLOGITS shard");

        let tokens_bytes = seq_len * 4;
        let entries = seq_len * top_k;
        let ids_bytes = entries * 4;
        let logits_bytes = entries * 4;
        let hidden_bytes = seq_len * hidden_dim * 2;
        let expected = header_len + tokens_bytes + ids_bytes + logits_bytes + hidden_bytes;
        ensure!(
            bytes.len() == expected,
            "{}: expected {expected} bytes, got {}",
            path.display(),
            bytes.len()
        );

        let mut off = header_len;
        let tokens: Vec<u32> = bytes[off..off + tokens_bytes]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        off += tokens_bytes;
        let ids: Vec<u32> = bytes[off..off + ids_bytes]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        off += ids_bytes;
        let logits: Vec<f32> = bytes[off..off + logits_bytes]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        off += logits_bytes;
        let hidden_bf16: Vec<u16> = if hidden_dim > 0 {
            bytes[off..off + hidden_bytes]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                .collect()
        } else {
            Vec::new()
        };

        Ok(Self {
            seq_len,
            top_k,
            hidden_dim,
            tokens,
            ids,
            logits,
            hidden_bf16,
        })
    }

    /// Write a `KLOGITS1` (when `hidden_dim == 0`) or `KLOGITS2` shard to disk.
    pub fn write(&self, path: &Path) -> Result<()> {
        ensure!(self.tokens.len() == self.seq_len);
        ensure!(self.ids.len() == self.seq_len * self.top_k);
        ensure!(self.logits.len() == self.seq_len * self.top_k);
        ensure!(self.hidden_bf16.len() == self.seq_len * self.hidden_dim);
        let mut f = std::io::BufWriter::with_capacity(
            4 * 1024 * 1024,
            File::create(path).with_context(|| format!("creating {}", path.display()))?,
        );
        if self.hidden_dim > 0 {
            f.write_all(KLOGITS2_MAGIC)?;
            f.write_all(&(self.seq_len as u64).to_le_bytes())?;
            f.write_all(&(self.top_k as u32).to_le_bytes())?;
            f.write_all(&(self.hidden_dim as u32).to_le_bytes())?;
        } else {
            f.write_all(KLOGITS_MAGIC)?;
            f.write_all(&(self.seq_len as u64).to_le_bytes())?;
            f.write_all(&(self.top_k as u32).to_le_bytes())?;
        }
        for &t in &self.tokens {
            f.write_all(&t.to_le_bytes())?;
        }
        for &id in &self.ids {
            f.write_all(&id.to_le_bytes())?;
        }
        for &v in &self.logits {
            f.write_all(&v.to_le_bytes())?;
        }
        for &h in &self.hidden_bf16 {
            f.write_all(&h.to_le_bytes())?;
        }
        Ok(())
    }

    /// Sample a `[batch, seq_len]` window of `(tokens, teacher_ids, teacher_logits, cond_hidden)`.
    pub fn batch(
        &self,
        step: usize,
        batch: usize,
        seq_len: usize,
        device: &Device,
    ) -> (Tensor<2, Int>, Tensor<3, Int>, Tensor<3>, Option<Tensor<3>>) {
        assert!(
            self.seq_len >= seq_len,
            "teacher shard length {} < seq_len {seq_len}",
            self.seq_len
        );
        let max_start = (self.seq_len - seq_len).max(1);
        let k = self.top_k;
        let hdim = self.hidden_dim;
        let mut flat_tok = Vec::with_capacity(batch * seq_len);
        let mut flat_ids = Vec::with_capacity(batch * seq_len * k);
        let mut flat_logits = Vec::with_capacity(batch * seq_len * k);
        let mut flat_hidden = if hdim > 0 {
            Vec::with_capacity(batch * seq_len * hdim)
        } else {
            Vec::new()
        };
        for b in 0..batch {
            let start = (step
                .wrapping_mul(batch)
                .wrapping_add(b)
                .wrapping_mul(seq_len.max(1)))
                % max_start;
            for t in 0..seq_len {
                let pos = start + t;
                flat_tok.push(self.tokens[pos] as i32);
                let base = pos * k;
                for j in 0..k {
                    flat_ids.push(self.ids[base + j] as i32);
                    flat_logits.push(self.logits[base + j]);
                }
                if hdim > 0 {
                    let hbase = pos * hdim;
                    for j in 0..hdim {
                        flat_hidden.push(bf16_bits_to_f32(self.hidden_bf16[hbase + j]));
                    }
                }
            }
        }
        let tokens =
            Tensor::<2, Int>::from_data(TensorData::new(flat_tok, [batch, seq_len]), device);
        let ids =
            Tensor::<3, Int>::from_data(TensorData::new(flat_ids, [batch, seq_len, k]), device);
        let logits =
            Tensor::<3>::from_data(TensorData::new(flat_logits, [batch, seq_len, k]), device);
        let cond = (hdim > 0).then(|| {
            Tensor::<3>::from_data(TensorData::new(flat_hidden, [batch, seq_len, hdim]), device)
        });
        (tokens, ids, logits, cond)
    }
}

/// EAGLE-style hidden-state training shard (`EAGLE1`): stores base-model BF16
/// token embeddings `e[t]` and aligned normed hidden states `h_prev[t] = h[t - 1]`.
///
/// Binary layout (`EAGLE1\0\0`, little-endian):
/// - `magic`: `[u8; 8]` = `b"EAGLE1\0\0"`
/// - `seq_len`: `u64`
/// - `hidden_dim`: `u32`
/// - `tokens`: `[u32; seq_len]`
/// - `embed_bf16`: `[u16; seq_len * hidden_dim]`
/// - `hidden_bf16`: `[u16; seq_len * hidden_dim]`
pub struct EagleShard {
    pub seq_len: usize,
    pub hidden_dim: usize,
    pub tokens: Vec<u32>,
    pub embed_bf16: Vec<u16>,
    pub hidden_bf16: Vec<u16>,
}

impl EagleShard {
    /// Read an `EAGLE1` shard from disk.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: read-only mapping dropped before returning.
        let bytes = unsafe { memmap2::Mmap::map(&file) }
            .with_context(|| format!("mapping {}", path.display()))?;
        if bytes.len() < 20 || &bytes[..8] != EAGLE_MAGIC {
            bail!("{}: not an EAGLE1 shard", path.display());
        }
        let seq_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let hidden_dim = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        ensure!(seq_len > 0 && hidden_dim > 0, "empty EAGLE1 shard");

        let tokens_bytes = seq_len * 4;
        let feat_bytes = seq_len * hidden_dim * 2;
        let expected = 20 + tokens_bytes + feat_bytes * 2;
        ensure!(
            bytes.len() == expected,
            "{}: expected {expected} bytes, got {}",
            path.display(),
            bytes.len()
        );

        let mut off = 20;
        let tokens: Vec<u32> = bytes[off..off + tokens_bytes]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        off += tokens_bytes;
        let embed_bf16: Vec<u16> = bytes[off..off + feat_bytes]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();
        off += feat_bytes;
        let hidden_bf16: Vec<u16> = bytes[off..off + feat_bytes]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
            .collect();

        Ok(Self {
            seq_len,
            hidden_dim,
            tokens,
            embed_bf16,
            hidden_bf16,
        })
    }

    /// Write an `EAGLE1` shard to disk.
    pub fn write(&self, path: &Path) -> Result<()> {
        ensure!(self.tokens.len() == self.seq_len);
        ensure!(self.embed_bf16.len() == self.seq_len * self.hidden_dim);
        ensure!(self.hidden_bf16.len() == self.seq_len * self.hidden_dim);
        let mut f = std::io::BufWriter::with_capacity(
            4 * 1024 * 1024,
            File::create(path).with_context(|| format!("creating {}", path.display()))?,
        );
        f.write_all(EAGLE_MAGIC)?;
        f.write_all(&(self.seq_len as u64).to_le_bytes())?;
        f.write_all(&(self.hidden_dim as u32).to_le_bytes())?;
        for &t in &self.tokens {
            f.write_all(&t.to_le_bytes())?;
        }
        for &e in &self.embed_bf16 {
            f.write_all(&e.to_le_bytes())?;
        }
        for &h in &self.hidden_bf16 {
            f.write_all(&h.to_le_bytes())?;
        }
        f.flush()?;
        Ok(())
    }

    /// Sample a `[batch, seq_len, hidden_dim]` pair of `(embed, h_prev)` tensors.
    pub fn batch(
        &self,
        step: usize,
        batch: usize,
        seq_len: usize,
        device: &Device,
    ) -> (Tensor<3>, Tensor<3>) {
        assert!(
            self.seq_len >= seq_len,
            "EAGLE shard length {} < seq_len {seq_len}",
            self.seq_len
        );
        let max_start = (self.seq_len - seq_len).max(1);
        let hdim = self.hidden_dim;
        let mut flat_e = Vec::with_capacity(batch * seq_len * hdim);
        let mut flat_h = Vec::with_capacity(batch * seq_len * hdim);
        for b in 0..batch {
            let start = (step
                .wrapping_mul(batch)
                .wrapping_add(b)
                .wrapping_mul(seq_len.max(1)))
                % max_start;
            for t in 0..seq_len {
                let base = (start + t) * hdim;
                for j in 0..hdim {
                    flat_e.push(bf16_bits_to_f32(self.embed_bf16[base + j]));
                    flat_h.push(bf16_bits_to_f32(self.hidden_bf16[base + j]));
                }
            }
        }
        let embed = Tensor::<3>::from_data(TensorData::new(flat_e, [batch, seq_len, hdim]), device);
        let h_prev =
            Tensor::<3>::from_data(TensorData::new(flat_h, [batch, seq_len, hdim]), device);
        (embed, h_prev)
    }
}
