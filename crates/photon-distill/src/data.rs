//! Token datasets and sparse top-K teacher logit shards (`KLOGITS1`).

use anyhow::{Context, Result, bail, ensure};
use photon_lm::burn_tensor::{Device, Int, Tensor, TensorData};
use std::{fs::File, io::Write, path::Path};

/// Magic bytes for a sparse top-K teacher logit shard.
pub const KLOGITS_MAGIC: &[u8; 8] = b"KLOGITS1";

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

/// Sparse top-K teacher logits aligned 1-to-1 with a token sequence.
///
/// Binary layout (`KLOGITS1`, little-endian):
/// - `magic`: `[u8; 8]` = `b"KLOGITS1"`
/// - `seq_len`: `u64` (number of token positions)
/// - `top_k`: `u32` (candidates per position)
/// - `tokens`: `[u32; seq_len]` (the input token IDs)
/// - `ids`: `[u32; seq_len * top_k]` (top-K teacher token IDs per position)
/// - `logits`: `[f32; seq_len * top_k]` (top-K teacher logits per position)
pub struct TopKTeacherShard {
    pub seq_len: usize,
    pub top_k: usize,
    pub tokens: Vec<u32>,
    pub ids: Vec<u32>,
    pub logits: Vec<f32>,
}

impl TopKTeacherShard {
    /// Read a `KLOGITS1` shard from disk.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        // SAFETY: read-only mapping dropped before returning.
        let bytes = unsafe { memmap2::Mmap::map(&file) }
            .with_context(|| format!("mapping {}", path.display()))?;
        if bytes.len() < 20 || &bytes[..8] != KLOGITS_MAGIC {
            bail!("{}: not a KLOGITS1 teacher shard", path.display());
        }
        let seq_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let top_k = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        ensure!(seq_len > 0 && top_k > 0, "empty KLOGITS1 shard");

        let tokens_bytes = seq_len * 4;
        let entries = seq_len * top_k;
        let ids_bytes = entries * 4;
        let logits_bytes = entries * 4;
        let expected = 20 + tokens_bytes + ids_bytes + logits_bytes;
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
        let ids: Vec<u32> = bytes[off..off + ids_bytes]
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        off += ids_bytes;
        let logits: Vec<f32> = bytes[off..off + logits_bytes]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();

        Ok(Self {
            seq_len,
            top_k,
            tokens,
            ids,
            logits,
        })
    }

    /// Write a `KLOGITS1` shard to disk.
    pub fn write(&self, path: &Path) -> Result<()> {
        ensure!(self.tokens.len() == self.seq_len);
        ensure!(self.ids.len() == self.seq_len * self.top_k);
        ensure!(self.logits.len() == self.seq_len * self.top_k);
        let mut f = File::create(path).with_context(|| format!("creating {}", path.display()))?;
        f.write_all(KLOGITS_MAGIC)?;
        f.write_all(&(self.seq_len as u64).to_le_bytes())?;
        f.write_all(&(self.top_k as u32).to_le_bytes())?;
        for &t in &self.tokens {
            f.write_all(&t.to_le_bytes())?;
        }
        for &id in &self.ids {
            f.write_all(&id.to_le_bytes())?;
        }
        for &v in &self.logits {
            f.write_all(&v.to_le_bytes())?;
        }
        Ok(())
    }

    /// Sample a `[batch, seq_len]` window of `(tokens, teacher_ids, teacher_logits)`.
    pub fn batch(
        &self,
        step: usize,
        batch: usize,
        seq_len: usize,
        device: &Device,
    ) -> (Tensor<2, Int>, Tensor<3, Int>, Tensor<3>) {
        assert!(
            self.seq_len >= seq_len,
            "teacher shard length {} < seq_len {seq_len}",
            self.seq_len
        );
        let max_start = (self.seq_len - seq_len).max(1);
        let k = self.top_k;
        let mut flat_tok = Vec::with_capacity(batch * seq_len);
        let mut flat_ids = Vec::with_capacity(batch * seq_len * k);
        let mut flat_logits = Vec::with_capacity(batch * seq_len * k);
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
            }
        }
        let tokens =
            Tensor::<2, Int>::from_data(TensorData::new(flat_tok, [batch, seq_len]), device);
        let ids =
            Tensor::<3, Int>::from_data(TensorData::new(flat_ids, [batch, seq_len, k]), device);
        let logits =
            Tensor::<3>::from_data(TensorData::new(flat_logits, [batch, seq_len, k]), device);
        (tokens, ids, logits)
    }
}
