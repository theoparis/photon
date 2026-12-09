# photon

A draft Rust reference implementation of **PHOTON** (*Parallel Hierarchical
Operation for TOp-down Networks*), a hierarchical autoregressive language
model that replaces horizontal token-by-token scanning with vertical,
multi-resolution context scanning.

Paper: Ichikawa et al., *PHOTON: Hierarchical Autoregressive Modeling for
Lightspeed and Memory-Efficient Language Generation*, ACL 2026, pp. 38365-38383,
<https://aclanthology.org/2026.acl-long.1778/>.

## What is implemented

- exact chunking/index bookkeeping for the hierarchy,
- the bottom-up context encoder (chunker + causal Transformer),
- the top-down decoder (converter + bounded local causal decoder),
- the recursive consistency loss,
- HierGen and RecGen greedy generation,
- KV-cached decoding for the top-level encoder and local decoders,
- named JSON and compact `PHOTONB1` weight bundles,
- a GGUF converter with PHOTON, LLaMA-family and Qwen3.5 import paths,
- optional grouped-query attention and partial RoPE.

Incidental experiments, including the parked Qwen3.5 warm start, are documented
in `docs/experiments.md`.

## Layout

```text
docs/design.md        architecture notes, decisions and milestones
docs/experiments.md   incidental experiments and their measurements
docs/paper-fidelity.md comparison with an independent paper verification
docs/photon2-review.md review of the IPC-PHOTON cache engine
crates/photon-lm    config, chunking, encoder/decoder, losses, generation, bundles
crates/photon-cli     tiny demo binary
crates/photon-convert GGUF -> PHOTON bundle converter
```

## Build and test

The default feature is Burn's pure-Rust `flex` CPU backend, so everything runs
without a GPU or LLVM:

```sh
cargo test --workspace
cargo run -p photon-cli
```

CubeCL runtimes are opt-in: `--features cpu` (CubeCL CPU), `--features cuda`,
`--features wgpu`.

On aarch64 hosts, Burn's `gemm-f16` dependency needs the `fp16` target feature;
if your CPU supports it, build with:

```sh
RUSTFLAGS='-C target-feature=+fp16' cargo test --workspace
```

## Converter

```sh
# inventory of a GGUF file
cargo run -p photon-convert -- inspect model.gguf

# write a PHOTON bundle (JSON or compact binary)
cargo run -p photon-convert -- convert model.gguf model.photon

# read a bundle back
cargo run -p photon-convert -- bundle model.photon
```

PHOTON-architecture GGUFs convert completely. Dense decoder GGUFs (LLaMA-family
and Qwen3.5) import the embedding and output head. Qwen3.5 also has an
experimental warm start, documented in `docs/experiments.md`.

## Roadmap

- ~~M0: workspace, design notes, config/indexing~~
- ~~M1: hierarchical forward pass, masks, recursive loss~~
- ~~M2: HierGen/RecGen schedules and equivalence tests~~
- ~~M3: KV cache for the top-level encoder and local decoders~~
- ~~M4: GGUF converter~~
- training/distillation for a quality-preserving PHOTON model
- batched and multi-query decoding, performance work

## License

This workspace is licensed under either of:

- Apache License, Version 2.0 (`LICENSE-APACHE`)
- MIT License (`LICENSE-MIT`)

at your option.

`model-loader` comes from
[burn-vllm](https://github.com/theoparis/burn-vllm) under the MIT license,
consumed by path dependency until it is published to crates.io.
