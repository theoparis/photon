//! PHOTON losses: token cross-entropy plus recursive consistency.

use burn_tensor::{DType, FloatDType, Int, Tensor, activation};

fn to_f32<const D: usize>(x: Tensor<D>) -> Tensor<D> {
    if x.dtype() == DType::F32 {
        x
    } else {
        x.cast(FloatDType::F32)
    }
}

use crate::index::Hierarchy;

/// The individual loss terms, kept for logging and tests.
#[derive(Debug)]
pub struct LossParts {
    /// Next-token cross-entropy.
    pub token: Tensor<1>,
    /// Recursive consistency term (cosine distance, summed over levels).
    pub recursive: Tensor<1>,
    /// `token + beta * recursive`.
    pub total: Tensor<1>,
}

/// Mean next-token negative log-likelihood (computed in f32 for bf16/f16 stability).
pub fn token_cross_entropy(logits: Tensor<2>, targets: Tensor<1, Int>) -> Tensor<1> {
    let logits = to_f32(logits);
    let targets = targets.to_device(&logits.device());
    let log_probs = activation::log_softmax(logits, 1);
    let index = targets.unsqueeze_dim::<2>(1);
    log_probs.gather(1, index).neg().mean()
}

/// Per-position cosine similarity along the feature dimension (computed in f32).
pub fn cosine_similarity(a: Tensor<2>, b: Tensor<2>) -> Tensor<2> {
    let a = to_f32(a);
    let b = to_f32(b.to_device(&a.device()));
    let eps = 1e-8;
    let dot = a.clone().mul(b.clone()).sum_dim(1);
    let norm_a = a.powf_scalar(2.0).sum_dim(1).add_scalar(eps).sqrt();
    let norm_b = b.powf_scalar(2.0).sum_dim(1).add_scalar(eps).sqrt();
    dot.div(norm_a.mul(norm_b))
}

/// Recursive consistency loss.
///
/// `reconstructions[l-1]` is `X̂^(l-1)` and `encoder_states[l-1]` is `X^(l-1)`,
/// both `[M_{l-1}, D_{l-1}]`. Returns `Σ_l mean_g D(·, ·)` with cosine
/// distance `D`.
pub fn recursive_loss(
    reconstructions: &[Tensor<2>],
    encoder_states: &[Tensor<2>],
    hierarchy: &Hierarchy,
) -> Tensor<1> {
    let levels = hierarchy.levels();
    assert_eq!(reconstructions.len(), levels);
    assert!(
        encoder_states.len() >= levels,
        "need at least one encoder state per level"
    );
    let mut total: Option<Tensor<1>> = None;
    for l in 1..=levels {
        let recon = reconstructions[l - 1].clone();
        let target = encoder_states[l - 1].clone();
        assert_eq!(
            recon.dims(),
            target.dims(),
            "level {l}: reconstruction and encoder state shapes differ"
        );
        let distance = cosine_similarity(recon, target)
            .mean()
            .neg()
            .add_scalar(1.0);
        total = Some(match total {
            None => distance,
            Some(acc) => acc.add(distance),
        });
    }
    total.expect("at least one level")
}

/// Combine the token and recursive losses.
pub fn photon_loss(
    logits: Tensor<2>,
    targets: Tensor<1, Int>,
    reconstructions: &[Tensor<2>],
    encoder_states: &[Tensor<2>],
    hierarchy: &Hierarchy,
    beta: f64,
) -> LossParts {
    let token = token_cross_entropy(logits, targets);
    let recursive = recursive_loss(reconstructions, encoder_states, hierarchy);
    let total = token.clone().add(recursive.clone().mul_scalar(beta as f32));
    LossParts {
        token,
        recursive,
        total,
    }
}

/// Batched version of [`photon_loss`] over `[B, T, vocab]` logits and `[B, T]` targets.
pub fn photon_loss_batched(
    logits: Tensor<3>,
    targets: Tensor<2, Int>,
    reconstructions: &[Tensor<3>],
    encoder_states: &[Tensor<3>],
    hierarchy: &Hierarchy,
    beta: f64,
) -> LossParts {
    let [batch, seq_len, vocab] = logits.dims();
    let token = token_cross_entropy(
        logits.reshape([batch * seq_len, vocab]),
        targets.reshape([batch * seq_len]),
    );
    let levels = hierarchy.levels();
    assert_eq!(reconstructions.len(), levels);
    assert!(
        encoder_states.len() >= levels,
        "need at least one encoder state per level"
    );
    let mut rec_total: Option<Tensor<1>> = None;
    for l in 1..=levels {
        let [rb, rm, rd] = reconstructions[l - 1].dims();
        let [eb, em, ed] = encoder_states[l - 1].dims();
        assert_eq!(
            [rb, rm, rd],
            [eb, em, ed],
            "level {l}: batched reconstruction and encoder state shapes differ"
        );
        let distance = cosine_similarity(
            reconstructions[l - 1].clone().reshape([rb * rm, rd]),
            encoder_states[l - 1].clone().reshape([eb * em, ed]),
        )
        .mean()
        .neg()
        .add_scalar(1.0);
        rec_total = Some(match rec_total {
            None => distance,
            Some(acc) => acc.add(distance),
        });
    }
    let recursive = rec_total.expect("at least one level");
    let total = token.clone().add(recursive.clone().mul_scalar(beta as f32));
    LossParts {
        token,
        recursive,
        total,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::PhotonConfig;

    fn hierarchy() -> Hierarchy {
        Hierarchy::new(8, &[2, 2]).unwrap()
    }

    #[test]
    fn uniform_logits_give_ln_vocab() {
        let device = crate::test_device();
        let logits = Tensor::<2>::zeros([3, 5], &device);
        let targets = Tensor::<1, Int>::from_ints([0, 3, 4], &device);
        let loss: f32 = token_cross_entropy(logits, targets).into_scalar::<f32>();
        assert!((loss - (5.0f32).ln()).abs() < 1e-6);
    }

    #[test]
    fn identical_states_have_zero_recursive_loss() {
        let device = crate::test_device();
        let config = PhotonConfig::tiny();
        let h = hierarchy();
        // X^(0): [8, 8], X^(1): [4, 16].
        let x0 = Tensor::<2>::random([8, 8], burn_tensor::Distribution::Default, &device);
        let x1 = Tensor::<2>::random([4, 16], burn_tensor::Distribution::Default, &device);
        let loss: f32 =
            recursive_loss(&[x0.clone(), x1.clone()], &[x0, x1], &h).into_scalar::<f32>();
        assert!(loss.abs() < 1e-5, "loss = {loss}");
        let _ = config;
    }

    #[test]
    fn orthogonal_states_have_max_distance() {
        let device = crate::test_device();
        let h = Hierarchy::new(4, &[2]).unwrap();
        let a = Tensor::<2>::from_floats([[1.0, 0.0], [0.0, 1.0]], &device);
        let b = Tensor::<2>::from_floats([[0.0, 1.0], [1.0, 0.0]], &device);
        let loss: f32 = recursive_loss(&[a], &[b], &h).into_scalar::<f32>();
        assert!((loss - 1.0).abs() < 1e-5, "loss = {loss}");
    }

    #[test]
    fn total_combines_terms() {
        let device = crate::test_device();
        let h = Hierarchy::new(4, &[2]).unwrap();
        let logits = Tensor::<2>::zeros([4, 3], &device);
        let targets = Tensor::<1, Int>::from_ints([0, 1, 2, 0], &device);
        let state = Tensor::<2>::ones([4, 2], &device);
        let recon = state.clone();
        let parts = photon_loss(logits, targets, &[recon], &[state], &h, 0.3);
        let token: f32 = parts.token.clone().into_scalar();
        let rec: f32 = parts.recursive.clone().into_scalar();
        let total: f32 = parts.total.into_scalar();
        assert!((total - (token + 0.3 * rec)).abs() < 1e-5);
    }
}
