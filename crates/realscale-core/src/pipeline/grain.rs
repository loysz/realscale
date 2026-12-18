use image::RgbaImage;
use rayon::prelude::*;

/// Fast deterministic SplitMix64 hash.
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Convert 64 random bits into a zero-mean triangular/bell-shaped variate in `[-1.0, 1.0]`
/// by summing three independent 21-bit uniform samples.
#[inline]
fn noise_from_coords(x: u32, y: u32, seed: u64) -> f32 {
    let key = ((y as u64) << 32) | (x as u64);
    let h = splitmix64(key ^ seed);
    let u1 = (h & 0x1F_FFFF) as f32 / (0x1F_FFFF as f32);
    let u2 = ((h >> 21) & 0x1F_FFFF) as f32 / (0x1F_FFFF as f32);
    let u3 = ((h >> 42) & 0x1F_FFFF) as f32 / (0x1F_FFFF as f32);
    // Sum in [0, 3], centered at 1.5 -> [-1.0, 1.0].
    ((u1 + u2 + u3) - 1.5) / 1.5
}

/// Apply subtle, deterministic luminance-weighted monochrome film grain.
///
/// - `strength_percent`: `0.0..=10.0` (recommended `0.5..=2.5` for natural photography).
/// - Identical delta is applied to R, G, and B channels (true monochrome silver-halide grain).
/// - Midtone envelope naturally tapers grain in deep shadows and clipped highlights.
pub fn apply_monochrome_grain(img: &RgbaImage, strength_percent: f32, seed: u64) -> RgbaImage {
    let strength = strength_percent.clamp(0.0, 10.0);
    if strength <= 0.0 {
        return img.clone();
    }

    let (w, h) = img.dimensions();
    let w_usize = w as usize;
    let raw = img.as_raw();
    let mut out = raw.clone();

    // At 1.5% strength, midtone peak perturbation is ~1-2 levels (organic film texture, never noisy).
    // At 10.0% strength, peak perturbation is ~6.4 levels.
    let amplitude = (strength / 100.0) * 64.0;

    out.par_chunks_exact_mut(w_usize * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let y_u32 = y as u32;
            for x in 0..w_usize {
                let idx = x * 4;
                let r = row[idx] as f32;
                let g = row[idx + 1] as f32;
                let b = row[idx + 2] as f32;

                let lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0;
                let midtone_bell = 4.0 * lum * (1.0 - lum);
                let weight = (0.25 + 0.75 * midtone_bell).clamp(0.0, 1.0);

                let noise = noise_from_coords(x as u32, y_u32, seed);
                let delta = (noise * amplitude * weight).round();

                row[idx] = (r + delta).clamp(0.0, 255.0) as u8;
                row[idx + 1] = (g + delta).clamp(0.0, 255.0) as u8;
                row[idx + 2] = (b + delta).clamp(0.0, 255.0) as u8;
            }
        });

    RgbaImage::from_raw(w, h, out).expect("grain buffer size matches dimensions")
}
