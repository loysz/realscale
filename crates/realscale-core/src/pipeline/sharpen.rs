use image::RgbaImage;
use rayon::prelude::*;

/// Gentle unsharp mask for subtle micro-contrast recovery after blending.
///
/// `amount_percent` in `0.0..=100.0`. At `0.0`, returns an exact clone.
pub fn apply_unsharp_mask(img: &RgbaImage, amount_percent: f32) -> RgbaImage {
    let pct = amount_percent.clamp(0.0, 100.0);
    if pct <= 0.0 {
        return img.clone();
    }

    let (w, h) = img.dimensions();
    if w < 2 || h < 2 {
        return img.clone();
    }

    let w_usize = w as usize;
    let h_usize = h as usize;
    let raw = img.as_raw();

    // Horizontal 5-tap Gaussian pass: [1, 4, 6, 4, 1] / 16.
    let mut temp = vec![0.0f32; w_usize * h_usize * 3];
    temp.par_chunks_exact_mut(w_usize * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &raw[y * w_usize * 4..(y + 1) * w_usize * 4];
            for x in 0..w_usize {
                let x_m2 = x.saturating_sub(2);
                let x_m1 = x.saturating_sub(1);
                let x_p1 = (x + 1).min(w_usize - 1);
                let x_p2 = (x + 2).min(w_usize - 1);

                for c in 0..3 {
                    let sum = src_row[x_m2 * 4 + c] as f32
                        + 4.0 * src_row[x_m1 * 4 + c] as f32
                        + 6.0 * src_row[x * 4 + c] as f32
                        + 4.0 * src_row[x_p1 * 4 + c] as f32
                        + src_row[x_p2 * 4 + c] as f32;
                    dst_row[x * 3 + c] = sum * (1.0 / 16.0);
                }
            }
        });

    // Vertical 5-tap Gaussian pass + thresholded unsharp blend.
    let strength = (pct / 100.0) * 1.15;
    let threshold = 2.0f32;
    let mut out = raw.clone();

    out.par_chunks_exact_mut(w_usize * 4)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let y_m2 = y.saturating_sub(2);
            let y_m1 = y.saturating_sub(1);
            let y_p1 = (y + 1).min(h_usize - 1);
            let y_p2 = (y + 2).min(h_usize - 1);

            for x in 0..w_usize {
                let idx = x * 3;
                for c in 0..3 {
                    let blurred = (temp[y_m2 * w_usize * 3 + idx + c]
                        + 4.0 * temp[y_m1 * w_usize * 3 + idx + c]
                        + 6.0 * temp[y * w_usize * 3 + idx + c]
                        + 4.0 * temp[y_p1 * w_usize * 3 + idx + c]
                        + temp[y_p2 * w_usize * 3 + idx + c])
                        * (1.0 / 16.0);

                    let orig = dst_row[x * 4 + c] as f32;
                    let diff = orig - blurred;
                    if diff.abs() > threshold {
                        dst_row[x * 4 + c] =
                            (orig + strength * diff).round().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        });

    RgbaImage::from_raw(w, h, out).expect("unsharp buffer size matches dimensions")
}
