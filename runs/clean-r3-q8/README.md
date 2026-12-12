# clean-r3, 8-bit: the weights Quick al-Qur'an ships as "Quick voice"

`model.q8` (sha256 01ce5fe92f086f90cf0f118188db6ef679ea4a60d3dcd0f06fda641af2d1afa4, 11.2 MB) is byte for byte the file the app serves (`/voice/model.bpk`),
made from clean-r3's `model.bpk` by qv-frames 53166f8 `crates/qv-engine/examples/q8.rs`.

- Weight-only int8, symmetric, per output column of each matrix (W stored [in][out]):
  `scale[c] = max_r |W[r][c]| / 127` (floored at f32::MIN_POSITIVE), `q = clamp(round(W / scale[c]), -127, 127)`, no zero point.
- Run: dequantised to f32 panel by panel (`q * scale[c]`), f32 matmul and bias; activations stay f32.
- 8-bit: proj; per block ff1.w1/w2, qkv, attn out, conv pw1, pw2, ff2.w1/w2; merge.
- f32: conv1, conv2 (frontend), head, all biases, every LayerNorm, depthwise conv weights and bias.
- File: "QVQ8", then little-endian sizes and f32 arrays (see crates/qv-model/src/q8.rs, fast.rs).
- Decoding as shipped: page prior 0.9, young frames 2.
