//! CLI for Burn autodiff training and top-K logit distillation of PHOTON models.

use anyhow::{Context, Result, bail};
use photon_distill::{
    DataSource, TrainConfig,
    data::{TokenDataset, TopKTeacherShard},
    load_bundle,
    optim::{AdamWConfig, TrainablePhoton},
    parse_dtype, train,
};
use photon_lm::{Photon, PhotonConfig, burn_tensor::Device};
use std::{env, path::PathBuf};

const USAGE: &str = "\
usage: photon-distill [--bundle <in.photon|in.json> | --tiny]
                      [--out <out.photon>] [--data <tokens.bin>]
                      [--teacher <logits.klogits>]
                      [--backend flex|cuda|wgpu|cpu] [--dtype f32|bf16|f16]
                      [--batch N] [--seq-len N] [--steps N]
                      [--lr F] [--warmup N] [--weight-decay F] [--beta F]
                      [--kd-weight F] [--kd-temp F] [--grad-clip F]
                      [--freeze-embed] [--log-every N] [--save-every N]
";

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
    let mut out_path: Option<PathBuf> = None;
    let mut data_path: Option<PathBuf> = None;
    let mut teacher_path: Option<PathBuf> = None;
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
            "--out" => out_path = Some(PathBuf::from(args.next().context("--out")?)),
            "--data" => data_path = Some(PathBuf::from(args.next().context("--data")?)),
            "--teacher" => teacher_path = Some(PathBuf::from(args.next().context("--teacher")?)),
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

    let model = match (bundle_path, tiny) {
        (Some(path), false) => {
            let bundle = load_bundle(&path)?;
            Photon::from_bundle_placed_dtype(bundle, &|_| device.clone(), dtype)
                .context("loading bundle")?
        }
        (None, true) => Photon::new(PhotonConfig::tiny(), &device).cast(dtype),
        (Some(_), true) => bail!("pass either --bundle or --tiny, not both"),
        (None, false) => bail!("pass --bundle <path> or --tiny\n{USAGE}"),
    };

    let vocab = model.config.vocab;
    let compression = model.config.cumulative_chunk(model.config.levels());
    let seq_len = seq_len.unwrap_or(compression * 2);

    let source = if let Some(path) = teacher_path {
        DataSource::Teacher(TopKTeacherShard::open(&path)?)
    } else if let Some(path) = data_path {
        DataSource::Tokens(TokenDataset::from_u32_bin(&path)?)
    } else {
        eprintln!("no --data or --teacher supplied; using synthetic pattern dataset");
        DataSource::Tokens(TokenDataset::synthetic(
            vocab,
            (seq_len * batch_size * 8).max(1024),
        ))
    };

    let mut trainable = TrainablePhoton::new(model, dtype, freeze_embed);
    eprintln!(
        "photon-distill: vocab={vocab}, compression={compression}, trainable_params={}, dtype={dtype_str}, freeze_embed={freeze_embed}",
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
