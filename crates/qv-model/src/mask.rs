use burn::prelude::*;

/// Attention mask [B, 1, T, T]; `true` = masked. Keys past an item's length are masked, and with
/// `chunk = Some((size, left))` a query sees its own chunk and `left` chunks before it.
pub fn chunk_mask(lens: &[usize], t: usize, chunk: Option<(usize, usize)>, device: &Device) -> Tensor<4, Bool> {
    let b = lens.len();
    let mut m = vec![false; b * t * t];
    for (bi, &len) in lens.iter().enumerate() {
        for q in 0..t {
            for k in 0..t {
                let mut masked = k >= len;
                if let Some((size, left)) = chunk {
                    let (cq, ck) = (q / size, k / size);
                    masked |= ck > cq || cq - ck > left;
                }
                m[(bi * t + q) * t + k] = masked;
            }
        }
    }
    Tensor::<1, Bool>::from_data(TensorData::new(m, [b * t * t]), device).reshape([b, 1, t, t])
}
