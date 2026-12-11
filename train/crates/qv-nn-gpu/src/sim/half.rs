//! IEEE binary16 conversions: f32 → f16 rounds to nearest even (as `cvt.rn.f16.f32`), with
//! subnormals, infinities and NaN; f16 → f32 is exact.

pub fn from_f32(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let man = b & 0x7F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if man != 0 { 0x200 | (man >> 13) as u16 } else { 0 };
    }
    let e = exp - 112;
    if e >= 31 {
        return sign | 0x7C00;
    }
    let (kept, rem, half) = if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        (m >> shift, m & ((1 << shift) - 1), 1 << (shift - 1))
    } else {
        (((e as u32) << 10) | (man >> 13), man & 0x1FFF, 0x1000)
    };
    let r = if rem > half || (rem == half && kept & 1 == 1) { kept + 1 } else { kept };
    sign | r as u16
}

pub fn to_f32(h: u16) -> f32 {
    let neg = h & 0x8000 != 0;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;
    let mag = match exp {
        0 => man as f32 * (1.0 / (1u32 << 24) as f32),
        31 => f32::from_bits(0x7F80_0000 | (man << 13)),
        _ => f32::from_bits(((exp + 112) << 23) | (man << 13)),
    };
    if neg { -mag } else { mag }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_values_and_round_trips() {
        let cases = [
            (1.0f32, 0x3C00u16),
            (-2.0, 0xC000),
            (65504.0, 0x7BFF),
            (65519.0, 0x7BFF),
            (65520.0, 0x7C00),
            (1.0 / 3.0, 0x3555),
            (5.960_464_5e-8, 0x0001),
            (2.980_232_2e-8, 0x0000),
            (6.103_515_6e-5, 0x0400),
            (f32::INFINITY, 0x7C00),
            (0.0, 0),
        ];
        for (x, h) in cases {
            assert_eq!(from_f32(x), h, "{x}");
        }
        assert_eq!(from_f32(1.0 + 1.0 / 2048.0), 0x3C00, "tie to even");
        assert_eq!(from_f32(1.0 + 3.0 / 2048.0), 0x3C02, "tie to even, up");
        assert!(to_f32(from_f32(f32::NAN)).is_nan());
        for h in 0..0x7C00u16 {
            assert_eq!(from_f32(to_f32(h)), h);
            assert_eq!(from_f32(to_f32(h | 0x8000)), h | 0x8000);
        }
    }
}
