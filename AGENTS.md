# For coding agents

`docs/design.md` is the implementation contract: the hierarchy, tensor shapes,
schedules, bundle format and the decisions made where the paper is silent. Read
it before changing model behavior, and update it in the same change when a
design decision moves. `README.md` is the shorter user-facing version.

This repository is an independent implementation of the published PHOTON
paper. Do not import code, tests or format definitions from other PHOTON
implementations; work from the paper and this tree.

## Slop warning

This tree was largely written with an agent. Be skeptical of existing code,
comments and docs: a pattern being there does not make it correct. Numerical
claims need a test or a recorded measurement. The Qwen warm start in
`docs/experiments.md` in particular is an approximate initialization, not a
faithful conversion; do not describe it as quality-preserving.

## Working here

- Keep `master` linear: use rebase or cherry-pick, never merge commits.
- `Cargo.lock` is committed. Do not drop it or regenerate it for unrelated
  reasons.
- Do not bump versions or publish without the user's go-ahead.
- `model-loader` lives in the sibling `burn-vllm` checkout and is consumed
  by path until it is published to crates.io; a fresh clone needs that
  checkout (or the published crate) to build `photon-convert`.
- Keep local changes to `model-loader` minimal; it is MIT-licensed code
  owned by burn-vllm (its `LICENSE` lives there now).
- Agent-assisted commits end with `Assisted-by: <agent>:<model>` naming the
  agent that did the work. Never add `Co-Authored-By` or `Signed-off-by`; the
  sign-off is the human's.
- Do not push or force-push unless the user asked.
- `cargo run -p photon-cli` prints the demo configuration. The converter is
  `cargo run -p photon-convert -- <inspect|convert|bundle> ...`.

## Unslop rules

**Comments**
- Default to no comment. Add one only when the *why* is non-obvious: a hidden
  constraint, a workaround, or an invariant a reader would break without
  warning.
- One sentence beats a paragraph. Never restate what the names say.
- Never reference a task, commit, PR, issue or session; that belongs in the
  commit message.
- No commented-out code and no `// removed: ...` markers; git is the history.
- Hard limits: no comment line over **150 characters**, no paragraph over
  **5 lines** (3 is better). Longer justification belongs in the commit message
  or `docs/design.md`.

**Dead weight**
- No speculative abstraction for a single call site: no knob, trait or feature
  flag without a second caller that needs it today.
- No validation for a case the caller's own guarantees rule out.
- `#[allow(dead_code)]` does not keep something "just in case": delete it.
- Do not leave an empty module or seam behind; fill it only when the work it
  stands for is asked for.

**Dependencies**
- Declare every external or in-tree dependency once in root
  `[workspace.dependencies]`. Crates use `name.workspace = true` and add only
  `optional` or `features`, never their own version, path or git source.
  The `model-loader` path dependency above is the exception: it keeps its own manifest.
- Prefer the existing Burn/CubeCL stack over adding a second tensor or math
  dependency.

**Tests exercise PHOTON, not the standard library**
- No test whose assertions would hold for any correct implementation of the
  primitive underneath.
- One test at a real decision point (a shape boundary, a mask edge, a cache
  equivalence, a conversion round-trip) beats tests added so that "added a
  function, added a test" is true.
- Numerical changes need a before/after measurement, not just a green test.

**Scope: stay inside what you were asked for**
- When work surfaces a different, deeper subsystem, stop and report before
  editing it. Agreement that an idea has merit is not authorization.
- A signature change that cascades through many call sites is a point to
  confirm the shape before the mechanical part.
- A change that was reverted once needs fresh, explicit confirmation to try
  again.

## Settled

- There is one token embedding `D_0`; every level reconstructs the width below
  it, so the recursive loss is well-defined at every level.
- Chunks are contiguous. The converter conditions chunk `g` on the previous
  level-`l` latent, shifted right with a learned start.
- `heads`, `kv_heads`, `head_dim` and `rope_dim` are configurable; their
  defaults reproduce the paper's uniform MHA and full-width RoPE. `qk_norm`
  and `attn_gate` are optional exact Qwen features, not paper defaults.
- The default backend is Burn `flex`. CubeCL CPU/CUDA/WGPU are opt-in; do not
  assume a GPU exists.
- JSON is the canonical bundle interchange. `PHOTONB1` is our compact binary
  container, not a format defined by the paper.
- `PhotonConfig::paper_600m()` is the paper-shape reference preset. It is not a
  quality claim.
- `GenerationMode::Hierarchical` and `HierarchicalAppend` are the paper's two
  HierGen senses; `Recursive` is RecGen.
- The Qwen warm start is a parked experiment (`docs/experiments.md`), not a
  conversion path. It is not a replacement for training or distillation.
- `model-loader` is burn-vllm's MIT GGUF loader, consumed by path until
  published; its architecture-specific `models` module comes with it.
