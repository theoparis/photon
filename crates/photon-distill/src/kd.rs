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
