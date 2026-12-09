//! CLI for Burn autodiff training and top-K logit distillation of PHOTON models.

use anyhow::{Context, Result, bail};
use photon_distill::{
    DataSource, TrainConfig,
    base_head::BaseHead,
    data::{EagleShard, TokenDataset, TopKTeacherShard},
    load_bundle,
    optim::{AdamWConfig, TrainablePhoton},
    parse_dtype, train,
};
use photon_lm::{LevelConfig, Photon, PhotonConfig, burn_tensor::Device, config::ChunkerKind};
use std::{env, path::PathBuf};

const USAGE: &str = "\
usage: photon-distill [--bundle <in.photon|in.json> | --tiny | --drafter --vocab V]
                      [--d-model N] [--chunk-len N] [--cond-dim N]
                      [--enc-layers N] [--dec-layers N]
                      [--out <out.photon>] [--data <tokens.bin>]
                      [--teacher <logits.klogits>] [--eagle <shard.eagle>]
                      [--base-gguf <model.gguf>]
                      [--backend flex|cuda|wgpu|cpu] [--dtype f32|bf16|f16]
                      [--batch N] [--seq-len N] [--steps N]
                      [--lr F] [--warmup N] [--weight-decay F] [--beta F]
                      [--kd-weight F] [--kd-temp F] [--grad-clip F]
                      [--freeze-embed] [--log-every N] [--save-every N]
";

fn drafter_config(
    vocab: usize,
    d_model: usize,
    chunk_len: usize,
    enc_layers: usize,
    dec_layers: usize,
    cond_dim: Option<usize>,
    eagle_hidden_dim: Option<usize>,
) -> PhotonConfig {
    let heads = (d_model / 64).max(2);
    let mut level1 = LevelConfig::new(chunk_len, d_model, heads, 2, ChunkerKind::Linear);
    level1.encoder_layers = enc_layers;
    level1.decoder_layers = dec_layers;
    level1.ffn_mult = 2;
    PhotonConfig {
        vocab,
        d_model,
        decoder_d_model: None,
        cond_dim,
        eagle_hidden_dim,
        max_seq_len: 1024,
        levels: vec![level1],
        recursive_weight: 0.5,
        norm_eps: 1e-5,
    }
}

fn resolve_device(backend: Option<&str>) -> Result<Device> {
    match backend {
        Some("flex") => Ok(Device::flex()),
        #[cfg(feature = "cuda")]
        Some("cuda") | None => Ok(Device::cuda(0)),
        #[cfg(feature = "wgpu")]
        Some("wgpu") => Ok(Device::wgpu(Default::default())),
        #[cfg(all(feature = "wgpu", not(feature = "cuda")))]
        None => Ok(Device::wgpu(Default::default())),
        #[cfg(feature = "cpu")]
        Some("cpu") => Ok(Device::cpu()),
        #[cfg(not(any(feature = "cuda", feature = "wgpu", feature = "cpu")))]
        None => Ok(Device::flex()),
        #[cfg(not(feature = "cpu"))]
        Some("cpu") => Ok(Device::flex()),
        Some(other) => bail!("backend {other} not enabled in this build"),
    }
}

fn main() -> Result<()> {
    let mut bundle_path: Option<PathBuf> = None;
    let mut tiny = false;
    let mut drafter = false;
    let mut drafter_vocab: Option<usize> = None;
    let mut drafter_d_model = 256usize;
    let mut drafter_chunk_len = 4usize;
    let mut drafter_enc_layers = 2usize;
    let mut drafter_dec_layers = 2usize;
    let mut drafter_cond_dim: Option<usize> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut data_path: Option<PathBuf> = None;
    let mut teacher_path: Option<PathBuf> = None;
    let mut eagle_path: Option<PathBuf> = None;
    let mut base_gguf_path: Option<PathBuf> = None;
    let mut backend: Option<String> = None;
    let mut dtype_str = String::from("bf16");
    let mut batch_size = 4usize;
    let mut seq_len: Option<usize> = None;
    let mut steps = 100usize;
    let mut lr = 3e-4f32;
    let mut warmup_steps = 10usize;
    let mut weight_decay = 0.01f32;
    let mut beta = 0.5f64;
    let mut kd_weight = 1.0f32;
    let mut kd_temp = 2.0f32;
    let mut grad_clip = 1.0f32;
    let mut freeze_embed = false;
    let mut log_every = 10usize;
    let mut save_every = 0usize;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{USAGE}");
                return Ok(());
            }
            "--bundle" => bundle_path = Some(PathBuf::from(args.next().context("--bundle")?)),
            "--tiny" => tiny = true,
            "--drafter" => drafter = true,
            "--vocab" => drafter_vocab = Some(args.next().context("--vocab")?.parse()?),
            "--d-model" => drafter_d_model = args.next().context("--d-model")?.parse()?,
            "--chunk-len" => drafter_chunk_len = args.next().context("--chunk-len")?.parse()?,
            "--enc-layers" => drafter_enc_layers = args.next().context("--enc-layers")?.parse()?,
            "--dec-layers" => drafter_dec_layers = args.next().context("--dec-layers")?.parse()?,
            "--cond-dim" => drafter_cond_dim = Some(args.next().context("--cond-dim")?.parse()?),
            "--out" => out_path = Some(PathBuf::from(args.next().context("--out")?)),
            "--data" => data_path = Some(PathBuf::from(args.next().context("--data")?)),
            "--teacher" => teacher_path = Some(PathBuf::from(args.next().context("--teacher")?)),
            "--eagle" => eagle_path = Some(PathBuf::from(args.next().context("--eagle")?)),
            "--base-gguf" => {
                base_gguf_path = Some(PathBuf::from(args.next().context("--base-gguf")?))
            }
            "--backend" => backend = Some(args.next().context("--backend")?),
            "--dtype" => dtype_str = args.next().context("--dtype")?,
            "--batch" => batch_size = args.next().context("--batch")?.parse()?,
            "--seq-len" => seq_len = Some(args.next().context("--seq-len")?.parse()?),
            "--steps" => steps = args.next().context("--steps")?.parse()?,
            "--lr" => lr = args.next().context("--lr")?.parse()?,
            "--warmup" => warmup_steps = args.next().context("--warmup")?.parse()?,
            "--weight-decay" => weight_decay = args.next().context("--weight-decay")?.parse()?,
            "--beta" => beta = args.next().context("--beta")?.parse()?,
            "--kd-weight" => kd_weight = args.next().context("--kd-weight")?.parse()?,
            "--kd-temp" => kd_temp = args.next().context("--kd-temp")?.parse()?,
            "--grad-clip" => grad_clip = args.next().context("--grad-clip")?.parse()?,
            "--freeze-embed" => freeze_embed = true,
            "--log-every" => log_every = args.next().context("--log-every")?.parse()?,
            "--save-every" => save_every = args.next().context("--save-every")?.parse()?,
            other => bail!("unknown argument {other:?}\n{USAGE}"),
        }
    }

    let device = resolve_device(backend.as_deref())?;
    let dtype = parse_dtype(&dtype_str)?;

    let base_head = base_gguf_path
        .as_deref()
        .map(|p| BaseHead::from_gguf(p, &device, dtype))
        .transpose()?;
    let eagle_shard = eagle_path.as_deref().map(EagleShard::open).transpose()?;
    let teacher_shard = teacher_path
        .as_deref()
        .map(TopKTeacherShard::open)
        .transpose()?;
    let inferred_cond_dim = teacher_shard
        .as_ref()
        .and_then(|s| (s.hidden_dim > 0).then_some(s.hidden_dim));
    let inferred_eagle_dim = eagle_shard
        .as_ref()
        .map(|s| s.hidden_dim)
        .or_else(|| base_head.as_ref().map(|b| b.hidden));

    let model = match (bundle_path, tiny, drafter) {
        (Some(path), false, false) => {
            let bundle = load_bundle(&path)?;
            Photon::from_bundle_placed_dtype(bundle, &|_| device.clone(), dtype)
                .context("loading bundle")?
        }
        (None, true, false) => Photon::new(PhotonConfig::tiny(), &device).cast(dtype),
        (None, false, true) => {
            let vocab = drafter_vocab
                .or_else(|| base_head.as_ref().map(|b| b.vocab))
                .unwrap_or(1);
            if inferred_eagle_dim.is_none() && drafter_vocab.is_none() {
                bail!("--drafter requires --vocab <V> (unless --eagle or --base-gguf is provided)");
            }
            let cond_dim = if inferred_eagle_dim.is_some() {
                None
            } else {
                drafter_cond_dim.or(inferred_cond_dim)
            };
            let cfg = drafter_config(
                vocab,
                drafter_d_model,
                drafter_chunk_len,
                drafter_enc_layers,
                drafter_dec_layers,
                cond_dim,
                inferred_eagle_dim,
            );
            Photon::new(cfg, &device).cast(dtype)
        }
        (None, false, false) => {
            bail!("pass --bundle <path>, --tiny, or --drafter --vocab <V>\n{USAGE}")
        }
        _ => bail!("pass only one of --bundle, --tiny, or --drafter"),
    };

    let vocab = model.config.vocab;
    let compression = model.config.cumulative_chunk(model.config.levels());
    let seq_len = seq_len.unwrap_or(compression * 2);

    let source = match (teacher_shard, base_head, eagle_shard) {
        (Some(shard), Some(base), _) => {
            anyhow::ensure!(
                shard.hidden_dim == base.hidden,
                "KLOGITS2 hidden_dim {} != base GGUF hidden {}",
                shard.hidden_dim,
                base.hidden
            );
            DataSource::EagleKl { shard, base }
        }
        (_, _, Some(shard)) => DataSource::Eagle(shard),
        (Some(shard), None, None) => DataSource::Teacher(shard),
        (None, _, None) => {
            if let Some(path) = data_path {
                DataSource::Tokens(TokenDataset::from_u32_bin(&path)?)
            } else {
                eprintln!(
                    "no --data, --teacher, or --eagle supplied; using synthetic pattern dataset"
                );
                DataSource::Tokens(TokenDataset::synthetic(
                    vocab,
                    (seq_len * batch_size * 8).max(1024),
                ))
            }
        }
    };

    let mut trainable = TrainablePhoton::new(model, dtype, freeze_embed);
    eprintln!(
        "photon-distill: vocab={vocab}, compression={compression}, cond_dim={:?}, eagle_hidden_dim={:?}, trainable_params={}, dtype={dtype_str}, freeze_embed={freeze_embed}",
        trainable.model.config.cond_dim,
        trainable.model.config.eagle_hidden_dim,
        trainable.trainable_params(),
    );

    let cfg = TrainConfig {
        batch_size,
        seq_len,
        steps,
        lr,
        warmup_steps,
        adamw: AdamWConfig {
            weight_decay,
            grad_clip,
            ..AdamWConfig::default()
        },
        beta,
        kd_weight,
        kd_temp,
        log_every,
        save_every,
        out_path,
    };

    let summary = train(&mut trainable, &source, &cfg, &device)?;
    eprintln!(
        "done: {} steps, loss {:.4} -> {:.4}",
        summary.steps, summary.initial_loss, summary.final_loss
    );
    Ok(())
}
