//! Knowledge distillation loss over sparse top-K teacher logits.

use photon_lm::burn_tensor::{DType, FloatDType, Int, Tensor, activation};

/// Mean KL divergence `KL(P_teacher || P_student) * T^2` over the teacher's top-K
/// candidate token IDs per position.
///
/// - `student_logits`: `[B, T, V]`
/// - `teacher_ids`: `[B, T, K]`
/// - `teacher_logits`: `[B, T, K]`
///
/// Computed in `F32` for numerical stability when the student runs in `BF16`/`F16`.
pub fn top_k_kl_loss(
    student_logits: Tensor<3>,
    teacher_ids: Tensor<3, Int>,
    teacher_logits: Tensor<3>,
    temperature: f32,
) -> Tensor<1> {
    let [batch, seq_len, vocab] = student_logits.dims();
    let [tb, ts, k] = teacher_ids.dims();
    assert_eq!([batch, seq_len], [tb, ts]);
    assert_eq!(teacher_logits.dims(), [batch, seq_len, k]);

    let device = student_logits.device();
    let s_f32 = if student_logits.dtype() == DType::F32 {
        student_logits
    } else {
        student_logits.cast(FloatDType::F32)
    };
    let s_flat = s_f32
        .reshape([batch * seq_len, vocab])
        .div_scalar(temperature);
    let log_q_all = activation::log_softmax(s_flat, 1);

    let ids_flat = teacher_ids.to_device(&device).reshape([batch * seq_len, k]);
    let log_q = log_q_all.gather(1, ids_flat);

    let t_flat = teacher_logits
        .to_device(&device)
        .reshape([batch * seq_len, k])
        .div_scalar(temperature);
    let log_p = activation::log_softmax(t_flat.clone(), 1);
    let p = activation::softmax(t_flat, 1);

    // KL(p || q) = sum_k p_k * (log p_k - log q_k), averaged over B * T.
    let kl_per_pos = p.mul(log_p.sub(log_q)).sum_dim(1);
    kl_per_pos.mean().mul_scalar(temperature * temperature)
}

/// Combined MSE + cosine distance loss for EAGLE hidden-state regression (`[B, T, H]`).
///
/// Drops position `t = 0` when `T > 1` so window-start zero hidden states do not
/// distort the learned start latent. Computed in `F32` for stability.
pub fn eagle_hidden_loss(pred: Tensor<3>, target: Tensor<3>) -> Tensor<1> {
    let [batch, seq_len, hidden] = pred.dims();
    assert_eq!(target.dims(), [batch, seq_len, hidden]);
    let device = pred.device();
    let pred_f32 = if pred.dtype() == DType::F32 {
        pred
    } else {
        pred.cast(FloatDType::F32)
    };
    let target_f32 = {
        let t = target.to_device(&device);
        if t.dtype() == DType::F32 {
            t
        } else {
            t.cast(FloatDType::F32)
        }
    };
    let (p, t, rows) = if seq_len > 1 {
        (
            pred_f32.narrow(1, 1, seq_len - 1),
            target_f32.narrow(1, 1, seq_len - 1),
            batch * (seq_len - 1),
        )
    } else {
        (pred_f32, target_f32, batch * seq_len)
    };
    let p_flat = p.reshape([rows, hidden]);
    let t_flat = t.reshape([rows, hidden]);
    let mse = p_flat.clone().sub(t_flat.clone()).powf_scalar(2.0).mean();

    let dot = p_flat.clone().mul(t_flat.clone()).sum_dim(1);
    let p_norm = p_flat.powf_scalar(2.0).sum_dim(1).add_scalar(1e-8).sqrt();
    let t_norm = t_flat.powf_scalar(2.0).sum_dim(1).add_scalar(1e-8).sqrt();
    let cos_dist = dot.div(p_norm.mul(t_norm)).neg().add_scalar(1.0).mean();
    mse.add(cos_dist)
}
