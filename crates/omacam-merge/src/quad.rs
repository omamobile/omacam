//! Quad-Bayer stills: a sensor's unbinned mode that reads its 2x2 groups of
//! same-color pixels as they sit (Komodo's main camera at 8160x6144, a
//! "Tetra" pattern), so every 4x4 tile is
//!
//! ```text
//! G G R R
//! G G R R
//! B B G G
//! B B G G
//! ```
//!
//! for a GRBG sensor. The software ISP debayers 2x2 patterns, and on this it
//! gives a gray picture. [`develop_quad_bayer`] turns the window it is
//! asked for into an ordinary Bayer picture by moving five pairs of pixels
//! in each tile (each to a neighbor of the same color, one pixel or one
//! diagonal away), then finishes it as the ISP would ([`crate::raw`]).
//! Moving pixels shifts some samples by a pixel, which shows as faint
//! zippering on sharp edges at full size; it costs nothing and needs no
//! white balance, which a sensor's own remosaic does.

use rayon::prelude::*;

use crate::raw::{self, RawError};
use crate::{RawFinish, RgbImage};

/// Where each pixel of a 4x4 tile of the Bayer picture comes from in the
/// quad tile: (row, column). Five swaps; the other six pixels stay.
const SOURCE: [[(usize, usize); 4]; 4] = [
    [(0, 0), (0, 2), (0, 1), (0, 3)],
    [(2, 0), (1, 1), (2, 1), (2, 3)],
    [(1, 0), (1, 2), (2, 2), (1, 3)],
    [(3, 0), (3, 2), (3, 1), (3, 3)],
];

/// Context kept around the window so the debayer and the post-filter see
/// real neighbors at its edges, in pixels (a multiple of 4).
const MARGIN: usize = 8;

/// Remosaic a quad-Bayer picture of whole 4x4 tiles (`width` and `height`
/// multiples of 4, the tiles aligned with the sensor's) into Bayer.
pub fn remosaic(quad: &[u16], width: usize, height: usize) -> Vec<u16> {
    debug_assert!(width.is_multiple_of(4) && height.is_multiple_of(4));
    let mut out = vec![0u16; width * height];
    out.par_chunks_mut(4 * width)
        .enumerate()
        .for_each(|(ty, rows)| {
            for (r, row) in rows.chunks_exact_mut(width).enumerate() {
                for (x, o) in row.iter_mut().enumerate() {
                    let (sy, sx) = SOURCE[r][x % 4];
                    *o = quad[(4 * ty + sy) * width + x - x % 4 + sx];
                }
            }
        });
    out
}

/// Unpack the window `x0..x1` x `y0..y1` (multiples of 4) of a CSI-2
/// packed 10-bit frame.
fn unpack_window(
    bytes: &[u8],
    stride: usize,
    (x0, y0, x1, y1): (usize, usize, usize, usize),
) -> Vec<u16> {
    let w = x1 - x0;
    let mut out = vec![0u16; w * (y1 - y0)];
    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let src = &bytes[(y0 + y) * stride + x0 / 4 * 5..];
        for (g, o) in row.chunks_exact_mut(4).enumerate() {
            let b = &src[g * 5..g * 5 + 5];
            for i in 0..4 {
                o[i] = (b[i] as u16) << 2 | (b[4] as u16 >> (2 * i)) & 3;
            }
        }
    });
    out
}

/// Develop the window `rect` (x, y, width, height in pixels) of a CSI-2
/// packed 10-bit quad-Bayer frame of `width` x `height`: remosaic it with
/// a margin of context, finish it as the ISP would, and return exactly
/// `rect`.
pub fn develop_quad_bayer(
    bytes: &[u8],
    width: usize,
    height: usize,
    stride: usize,
    rect: (usize, usize, usize, usize),
    finish: &RawFinish,
) -> Result<RgbImage, RawError> {
    if !width.is_multiple_of(4) || !height.is_multiple_of(4) {
        return Err(RawError::OddSize(width, height));
    }
    let need = stride * (height - 1) + width / 4 * 5;
    if bytes.len() < need || stride < width / 4 * 5 {
        return Err(RawError::Short(width, height, stride, need, bytes.len()));
    }
    let (rx, ry, rw, rh) = rect;
    let (rx, ry) = (rx.min(width - 1), ry.min(height - 1));
    let (rw, rh) = (rw.clamp(1, width - rx), rh.clamp(1, height - ry));
    let down = |v: usize| v.saturating_sub(MARGIN) / 4 * 4;
    let up = |v: usize, max: usize| (v + MARGIN).div_ceil(4).saturating_mul(4).min(max);
    let win = (down(rx), down(ry), up(rx + rw, width), up(ry + rh, height));
    let (ww, wh) = (win.2 - win.0, win.3 - win.1);

    let bayer = remosaic(&unpack_window(bytes, stride, win), ww, wh);
    // As 2x2 quads on the 10-bit scale, the layout the merge leaves.
    let (qw, qh) = (ww / 2, wh / 2);
    let mut quads = vec![0.0f32; qw * qh * 4];
    quads
        .par_chunks_mut(qw * 4)
        .enumerate()
        .for_each(|(qy, out)| {
            for half in 0..2 {
                let row = &bayer[(2 * qy + half) * ww..][..ww];
                for (x, &v) in row.iter().enumerate() {
                    out[(x / 2) * 4 + half * 2 + x % 2] = v as f32;
                }
            }
        });
    // The window's shading is its place in the frame's.
    let mut isp = finish.isp.clone();
    if let Some(s) = &mut isp.shading {
        s.origin = (win.0, win.1);
        s.frame = (width, height);
    }
    let rgb = raw::finish(&quads, qw, qh, &isp, finish.first_red, finish.gain);
    drop(quads);

    let (ox, oy) = (rx - win.0, ry - win.1);
    let mut image = RgbImage::new(rw, rh);
    image
        .data
        .par_chunks_exact_mut(rw * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let src = &rgb[((oy + y) * ww + ox) * 3..][..rw * 3];
            for (o, s) in row.iter_mut().zip(src) {
                *o = s.round().clamp(0.0, 255.0) as u8;
            }
        });
    Ok(image)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The color of a GRBG Bayer pixel: 0 red, 1 green, 2 blue.
    fn bayer_color(x: usize, y: usize) -> usize {
        match (x % 2, y % 2) {
            (1, 0) => 0,
            (0, 1) => 2,
            _ => 1,
        }
    }

    /// The same sensor read as quad-Bayer: each 2x2 group one color.
    fn quad_color(x: usize, y: usize) -> usize {
        bayer_color(x / 2, y / 2)
    }

    #[test]
    fn every_pixel_lands_on_its_own_color() {
        let (w, h) = (8, 8);
        // Each sample says its color and where it was.
        let quad: Vec<u16> = (0..w * h)
            .map(|i| (quad_color(i % w, i / w) * 100 + i) as u16)
            .collect();
        let bayer = remosaic(&quad, w, h);
        let mut seen = vec![false; w * h];
        for y in 0..h {
            for x in 0..w {
                let v = bayer[y * w + x] as usize;
                assert_eq!(v / 100, bayer_color(x, y), "({x}, {y})");
                let from = v - v / 100 * 100;
                // From its own tile, at most one pixel away on each axis.
                assert_eq!((from % w / 4, from / w / 4), (x / 4, y / 4));
                assert!((from % w).abs_diff(x) <= 1 && (from / w).abs_diff(y) <= 1);
                seen[from] = true;
            }
        }
        assert!(seen.iter().all(|&s| s), "a permutation");
    }

    /// Pack 10-bit samples as CSI-2 packed 10-bit.
    fn pack(samples: &[u16], w: usize, h: usize, stride: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; stride * h];
        for y in 0..h {
            for g in 0..w / 4 {
                let mut low = 0u8;
                for i in 0..4 {
                    let v = samples[y * w + g * 4 + i];
                    bytes[y * stride + g * 5 + i] = (v >> 2) as u8;
                    low |= ((v & 3) as u8) << (2 * i);
                }
                bytes[y * stride + g * 5 + 4] = low;
            }
        }
        bytes
    }

    fn finish() -> RawFinish {
        RawFinish {
            isp: crate::IspParams {
                black: 64.0 / 1020.0,
                awb: [1.0; 3],
                ccm: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
                gamma: 1.0 / 2.2,
                contrast_exp: 1.0,
                look: crate::isp::Look::default(),
                detail: crate::isp::Detail::default(),
                shading: None,
            },
            first_red: (1, 0),
            gain: 1.0,
        }
    }

    #[test]
    fn a_flat_quad_frame_develops_flat_and_colored() {
        // Red twice as bright as green, blue half: after the remosaic a
        // window anywhere comes out one even color.
        let (w, h, stride) = (64, 48, 96);
        let level = [600u16, 300, 150];
        let samples: Vec<u16> = (0..w * h)
            .map(|i| level[quad_color(i % w, i / w)])
            .collect();
        let bytes = pack(&samples, w, h, stride);
        let finish = finish();
        let img = develop_quad_bayer(&bytes, w, h, stride, (13, 9, 30, 22), &finish).unwrap();
        assert_eq!((img.width, img.height), (30, 22));
        let first = [img.data[0], img.data[1], img.data[2]];
        assert!(first[0] > first[1] && first[1] > first[2], "{first:?}");
        for p in img.data.chunks_exact(3) {
            for c in 0..3 {
                assert!(p[c].abs_diff(first[c]) <= 1, "{p:?} vs {first:?}");
            }
        }
    }

    #[test]
    fn a_short_frame_is_an_error() {
        let finish = finish();
        assert!(develop_quad_bayer(&[0; 10], 8, 8, 10, (0, 0, 8, 8), &finish).is_err());
        assert!(develop_quad_bayer(&[0; 100], 6, 8, 10, (0, 0, 6, 8), &finish).is_err());
    }
}
