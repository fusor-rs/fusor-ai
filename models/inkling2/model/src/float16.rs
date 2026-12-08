//! Pure-stdlib IEEE 754 BF16 and FP16 bit conversions (round-to-nearest-even).

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
pub fn f32_to_bf16(value: f32) -> u16 {
    let bits = value.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    bits.wrapping_add(0x7FFF + lsb).wrapping_shr(16) as u16
}

#[inline]
pub fn f32_to_f16(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00 | ((mant >> 13) as u16);
        }
        return sign | 0x7C00;
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -24 {
        return sign;
    }
    if unbiased < -14 {
        let shift = (-14 - unbiased) as u32;
        let sub = (mant | 0x0080_0000) >> (shift + 13);
        return sign | (sub as u16);
    }
    let h_exp = ((unbiased + 15) as u16) << 10;
    let round_bit = (mant >> 12) & 1;
    let sticky = u32::from((mant & 0x0FFF) != 0);
    let h_mant = (mant >> 13) + (round_bit & (sticky | ((mant >> 13) & 1)));
    sign | (h_exp + h_mant as u16)
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let val = (mant as f32) * 2.0f32.powi(-24);
        return if sign != 0 { -val } else { val };
    }
    if exp == 31 {
        let f_mant = if mant != 0 {
            (mant << 13) | 0x0040_0000
        } else {
            0
        };
        return f32::from_bits(sign | 0x7F80_0000 | f_mant);
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}
