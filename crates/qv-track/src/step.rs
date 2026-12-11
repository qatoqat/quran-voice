//! The forward step's hot loops: the flow into every position, and the global jump landing with the sum
//! that normalises alpha. Each produces exactly the bits of the per-position code it replaced, because the
//! pointer thresholds these sums; the tests run them against that code, kept verbatim in reference.rs.
use super::C;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Which compilation of the loops runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Isa {
    /// Compiled for the build target (simd128 on wasm32; the target-cpu features on x86_64).
    Portable,
    /// Written for AVX-512F.
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

impl Isa {
    pub(crate) fn detect() -> Isa {
        #[cfg(target_arch = "x86_64")]
        if avx512() {
            return Isa::Avx512;
        }
        Isa::Portable
    }
}

#[cfg(target_arch = "x86_64")]
fn avx512() -> bool {
    is_x86_feature_detected!("avx512f")
}

/// One frame's weights for `dense`: the advance, the skips of two and three positions (by deletion, or over
/// optional units), of four (over optional units only), and what the jumps leave.
#[derive(Clone, Copy)]
pub(crate) struct Step {
    pub(crate) q: f32,
    pub(crate) blank: f32,
    pub(crate) eps: f32,
    pub(crate) w_stay: f32,
    pub(crate) adv: f32,
    pub(crate) skip2: [f32; 2],
    pub(crate) skip3: [f32; 2],
    pub(crate) skip4: f32,
    pub(crate) keep: f32,
}

/// The flow into positions 4.. (`out[i]` is position i + 4) wherever only the position's class and the
/// optional units before it matter: `push`'s per-position arithmetic in the same order, so the same bits.
pub(crate) fn dense(isa: Isa, out: &mut [f32], alpha: &[f32], cls: &[u8], em: &[f32; 64], k: &Step) {
    let (ts, tm) = class_factors(em, k);
    match isa {
        // SAFETY: avx512() has just confirmed the feature dense_avx512 is compiled for.
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 if avx512() => unsafe { dense_avx512(out, alpha, cls, &ts, &tm, k) },
        _ => dense_portable(out, alpha, cls, &ts, &tm, k),
    }
}

/// Per class, the factors on what stays, `temper(stay) * w_stay`, and on what moves in, `temper(m)`: the
/// leading products of `push`'s expressions, so a lookup rounds as working them out does. Once a frame for
/// 64 classes, not per position: on wasm32 the stay alone took half the portable loop, its `max` (NaN-aware)
/// split into scalar operations lane by lane.
fn class_factors(em: &[f32; 64], k: &Step) -> ([f32; 64], [f32; 64]) {
    let Step { q, blank, eps, w_stay, .. } = *k;
    let floor = (1.0 - q) / C as f32;
    let (mut ts, mut tm) = ([0f32; 64], [0f32; 64]);
    for c in 0..64 {
        let m = em[c];
        let stay = blank + m + eps * (1.0 - blank - m).max(0.0);
        ts[c] = (q * stay + floor) * w_stay;
        tm[c] = q * m + floor;
    }
    (ts, tm)
}

/// Out of line, over slices and with the weights in locals, so the compiler vectorises it: inlined into
/// `push` it could not rule out `out` aliasing what it reads, and weights read through `k` became gathers.
#[inline(never)]
fn dense_portable(out: &mut [f32], alpha: &[f32], cls: &[u8], ts: &[f32; 64], tm: &[f32; 64], k: &Step) {
    let Step { adv, skip2: [del2, opt2], skip3: [del3, opt3], skip4, keep, .. } = *k;
    let len = out.len();
    let cls = &cls[..len];
    let (a0, a1, a2, a3, a4) = (&alpha[4..][..len], &alpha[3..][..len], &alpha[2..][..len], &alpha[1..][..len], &alpha[..len]);
    for i in 0..len {
        let c = (cls[i] & 63) as usize;
        let run = cls[i] >> 6;
        let s2 = if run >= 1 { opt2 } else { del2 };
        let s3 = if run >= 2 { opt3 } else { del3 };
        let s4 = if run >= 3 { skip4 } else { 0.0 };
        out[i] = (ts[c] * a0[i] + tm[c] * ((adv * a1[i] + s2 * a2[i]) + (s3 * a3[i] + s4 * a4[i]))) * keep;
    }
}

/// `dense_portable` 16 positions at a time, the same expression lane for lane: the per-class factors and
/// the per-run skips come from tables in registers by permutes, where the compiled loop gathers them.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn dense_avx512(out: &mut [f32], alpha: &[f32], cls: &[u8], ts: &[f32; 64], tm: &[f32; 64], k: &Step) {
    let len = out.len();
    assert!(alpha.len() >= len + 4 && cls.len() >= len);
    let Step { adv, skip2: [del2, opt2], skip3: [del3, opt3], skip4, keep, .. } = *k;
    // The skips by the run of optional units before a position (lanes 0..=3), as `dense_portable` picks them.
    let mut sk = [[0f32; 16]; 3];
    sk[0][..4].copy_from_slice(&[del2, opt2, opt2, opt2]);
    sk[1][..4].copy_from_slice(&[del3, del3, opt3, opt3]);
    sk[2][..4].copy_from_slice(&[0.0, 0.0, 0.0, skip4]);
    let (vs, vm) = (load64(ts), load64(tm));
    let (k2, k3, k4) = (load16(&sk[0]), load16(&sk[1]), load16(&sk[2]));
    let (adv, keep) = (_mm512_set1_ps(adv), _mm512_set1_ps(keep));
    let whole = len / 16 * 16;
    for i in (0..whole).step_by(16) {
        // SAFETY: i + 16 <= len, so cls[i..i+16], out[i..i+16] and alpha[i..i+20] (alpha.len() >= len + 4) are in bounds.
        unsafe {
            let c = _mm512_cvtepu8_epi32(_mm_loadu_si128(cls.as_ptr().add(i).cast()));
            let run = _mm512_srli_epi32::<6>(c);
            let ap = alpha.as_ptr();
            let (a0, a1, a2, a3, a4) = (_mm512_loadu_ps(ap.add(i + 4)), _mm512_loadu_ps(ap.add(i + 3)), _mm512_loadu_ps(ap.add(i + 2)), _mm512_loadu_ps(ap.add(i + 1)), _mm512_loadu_ps(ap.add(i)));
            let near = _mm512_add_ps(_mm512_mul_ps(adv, a1), _mm512_mul_ps(_mm512_permutexvar_ps(run, k2), a2));
            let far = _mm512_add_ps(_mm512_mul_ps(_mm512_permutexvar_ps(run, k3), a3), _mm512_mul_ps(_mm512_permutexvar_ps(run, k4), a4));
            let v = _mm512_mul_ps(_mm512_add_ps(_mm512_mul_ps(pick(&vs, c), a0), _mm512_mul_ps(pick(&vm, c), _mm512_add_ps(near, far))), keep);
            _mm512_storeu_ps(out.as_mut_ptr().add(i), v);
        }
    }
    dense_portable(&mut out[whole..], &alpha[whole..], &cls[whole..], ts, tm, k);
}

/// Where words start, per 16 positions: a bit per position, and the first word starting in or after them
/// (the k-th set bit is word first + k).
pub(crate) struct WordStarts {
    pub(crate) bits: Vec<u16>,
    pub(crate) first: Vec<u32>,
}

impl WordStarts {
    pub(crate) fn new(word_start: &[u32], n: usize) -> WordStarts {
        assert!(word_start.windows(2).all(|w| w[0] < w[1]) && word_start.last().is_none_or(|&s| (s as usize) < n), "every word has units of its own");
        let blocks = n.div_ceil(16);
        let (mut bits, mut first) = (vec![0u16; blocks], vec![0u32; blocks]);
        let mut w = 0;
        for b in 0..blocks {
            first[b] = w as u32;
            while w < word_start.len() && (word_start[w] as usize) < 16 * (b + 1) {
                bits[b] |= 1 << (word_start[w] as usize - 16 * b);
                w += 1;
            }
        }
        WordStarts { bits, first }
    }
}

/// The global jump landing of one frame: at the start of word w, `gk[class] * global[w]`, the per-class
/// factor being `land(pos) * lt * 0.05` as `push` forms it.
pub(crate) struct Landing<'a> {
    pub(crate) gk: &'a [f32; 64],
    pub(crate) cls: &'a [u8],
    pub(crate) starts: &'a WordStarts,
    pub(crate) global: &'a [f32],
}

/// Adds the landing (when given) at every word start and returns the sum of `next` after it: the same bits
/// as the old loop over words followed by `next.iter().sum()`. The sum must stay that in-order f32 sum: a
/// reordered one differs by up to ~1.5e-3 relative on real frames (the in-order sum drops diffuse mass far
/// from the mode), which moves `Pointer::confidence` and the thresholds on alpha.
pub(crate) fn land_and_sum(isa: Isa, next: &mut [f32], landing: Option<&Landing>) -> f32 {
    match isa {
        // SAFETY: avx512() has just confirmed the feature land_and_sum_avx512 is compiled for.
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 if avx512() => unsafe { land_and_sum_avx512(next, landing) },
        _ => land_and_sum_from(next, 0, landing, -0.0), // core's float Sum also folds from -0.0
    }
}

/// `land_and_sum` from block `b0` (`next` starts at position 16 * b0), the running sum being `s`.
fn land_and_sum_from(next: &mut [f32], b0: usize, landing: Option<&Landing>, mut s: f32) -> f32 {
    for (i, block) in next.chunks_mut(16).enumerate() {
        let b = b0 + i;
        if let Some(l) = landing {
            let (mut bits, mut w) = (l.starts.bits[b], l.starts.first[b] as usize);
            while bits != 0 {
                let at = bits.trailing_zeros() as usize;
                block[at] += l.gk[(l.cls[16 * b + at] & 63) as usize] * l.global[w];
                bits &= bits - 1;
                w += 1;
            }
        }
        // A block of values below half an ulp of the running sum leaves it as it is.
        if block.iter().fold(0, |m, v| m.max(v.to_bits())) >= half_ulp_bits(s) {
            for &v in block.iter() {
                s += v;
            }
        }
    }
    s
}

/// Half the spacing above `s`, as bits: adding any x in [+0, that) leaves `s` as it is, and non-negative
/// floats order as their bits do (negatives, inf and NaN lie above). 0, skipping nothing, where `s` is
/// negative, zero, tiny or not finite.
fn half_ulp_bits(s: f32) -> u32 {
    let e = s.to_bits() >> 23; // the sign bit puts a negative sum's e at 256 or more
    if (26..255).contains(&e) { (e - 24) << 23 } else { 0 }
}

/// The running sum while it stays in its binade [2^E, 2^(E+1)) (E in -100..=126), as a count of its spacing
/// u = 2^(E-23): adding x in [0, 2^(E+1)) rounds onto that grid, so it adds round(x/u) to the count exactly,
/// unless x/u is a tie (rounding to even then depends on the count) or the count leaves the binade (>= 2^24).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Grid {
    count: i32,
    exp: u32,
    inv_u: f32,
    top: u32,
}

#[cfg(target_arch = "x86_64")]
impl Grid {
    fn of(s: f32) -> Option<Grid> {
        let b = s.to_bits();
        let e = b >> 23; // negative sums give e >= 256
        (27..=253).contains(&e).then(|| Grid { count: ((b & 0x7f_ffff) | 0x80_0000) as i32, exp: e, inv_u: f32::from_bits((277 - e) << 23), top: (e + 1) << 23 })
    }

    fn sum(&self) -> f32 {
        f32::from_bits(self.exp << 23 | (self.count as u32 - 0x80_0000))
    }
}

/// `land_and_sum` 16 positions at a time: the landing by an expand of the block's words, and the sum by
/// whole blocks on the grid of its binade while one fits there, so in integers, with no chain of float adds.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn land_and_sum_avx512(next: &mut [f32], landing: Option<&Landing>) -> f32 {
    let whole = next.len() / 16;
    let gk = match landing {
        Some(l) => load64(l.gk),
        None => [_mm512_setzero_ps(); 4],
    };
    let (mut s, mut thr, mut grid) = (-0.0f32, 0u32, None::<Grid>);
    for (b, block) in next.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let mut v = load16(block);
        if let Some(l) = landing {
            let bits = l.starts.bits[b];
            if bits != 0 {
                let w = l.starts.first[b] as usize;
                let words = &l.global[w..w + bits.count_ones() as usize]; // the words starting in this block
                let c = class_bytes(l.cls[16 * b..16 * b + 16].try_into().unwrap());
                // SAFETY: the masked load reads only the first words.len() floats, all inside `words`.
                let packed = unsafe { _mm512_maskz_loadu_ps(((1u32 << words.len()) - 1) as u16, words.as_ptr()) };
                let g = _mm512_maskz_expand_ps(bits, packed);
                v = _mm512_mask_add_ps(v, bits, v, _mm512_mul_ps(pick(&gk, c), g));
                store16(block, v);
            }
        }
        let vb = _mm512_castps_si512(v);
        if _mm512_cmplt_epu32_mask(vb, _mm512_set1_epi32(thr as i32)) == 0xFFFF {
            continue; // all below half an ulp
        }
        if let Some(g) = &mut grid {
            if _mm512_cmplt_epu32_mask(vb, _mm512_set1_epi32(g.top as i32)) == 0xFFFF {
                // All in [+0, 2^(E+1)).
                let r = _mm512_mul_ps(v, _mm512_set1_ps(g.inv_u)); // exact: a power of two
                let k = _mm512_cvt_roundps_epi32::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(r);
                let off = _mm512_abs_ps(_mm512_sub_ps(r, _mm512_cvtepi32_ps(k)));
                if _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(off, _mm512_set1_ps(0.5)) == 0 {
                    // No tie.
                    let count = g.count + _mm512_reduce_add_epi32(k);
                    if count < 1 << 24 {
                        g.count = count;
                        continue;
                    }
                }
            }
            s = g.sum();
        }
        for &y in block.iter() {
            s += y; // in order, as Sum
        }
        thr = half_ulp_bits(s);
        grid = Grid::of(s);
    }
    if let Some(g) = grid {
        s = g.sum();
    }
    land_and_sum_from(&mut next[16 * whole..], whole, landing, s)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
fn load16(x: &[f32; 16]) -> __m512 {
    // SAFETY: an unaligned load of the array's 16 floats.
    unsafe { _mm512_loadu_ps(x.as_ptr()) }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
fn store16(x: &mut [f32; 16], v: __m512) {
    // SAFETY: an unaligned store of the array's 16 floats.
    unsafe { _mm512_storeu_ps(x.as_mut_ptr(), v) }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
fn load64(t: &[f32; 64]) -> [__m512; 4] {
    let (q, _) = t.as_chunks::<16>();
    [load16(&q[0]), load16(&q[1]), load16(&q[2]), load16(&q[3])]
}

/// A block's 16 class bytes, one per lane.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
fn class_bytes(c: &[u8; 16]) -> __m512i {
    // SAFETY: an unaligned load of the array's 16 bytes.
    _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(c.as_ptr().cast()) })
}

/// Each lane's entry of a 64-entry table by the low six bits of its class byte (permutex2var reads index
/// bits 0..4; bit 5 picks the half; the run bits are ignored).
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
fn pick(t: &[__m512; 4], c: __m512i) -> __m512 {
    let hi = _mm512_test_epi32_mask(c, _mm512_set1_epi32(32));
    _mm512_mask_blend_ps(hi, _mm512_permutex2var_ps(t[0], c, t[1]), _mm512_permutex2var_ps(t[2], c, t[3]))
}
