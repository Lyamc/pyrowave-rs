//! Forward CDF 9/7 matching `reference/pyrowave/shaders/dwt.comp` at precision 1:
//! fp32 lifting, fp16 shared-memory stores, 32x32 tiles with a 4-texel apron.
//! Lifting steps run as `std::simd` pairs, the same two-wide vectors the shader packs.

use std::simd::Simd;

use crate::simd_dwt::{ALPHA, BETA, DELTA, GAMMA, INV_K, K};

const APRON: i32 = 4;
const APRON_HALF: i32 = 2;
const BLOCK: i32 = 32;
const BLOCK_HALF: i32 = 16;
const ROWS: usize = 20;
const COLS: usize = 41;

type V2 = Simd<f32, 2>;

pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;
    if exp == 255 {
        if mant == 0 {
            return sign | 0x7c00;
        }
        let mut nan = (mant >> 13) as u16;
        if nan == 0 {
            nan = 1;
        }
        return sign | 0x7c00 | nan;
    }
    if exp == 0 {
        return sign;
    }
    let mut e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let mut h = m >> shift;
        let rem = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (h & 1) == 1) {
            h += 1;
        }
        return sign | (h as u16);
    }
    let mut h = (mant >> 13) as u16;
    let round = (mant >> 12) & 1;
    let sticky = mant & 0x0fff;
    if round == 1 && (sticky != 0 || (h & 1) == 1) {
        h += 1;
        if h == 0x400 {
            h = 0;
            e += 1;
            if e >= 31 {
                return sign | 0x7c00;
            }
        }
    }
    sign | ((e as u16) << 10) | h
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 15 + 1;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

#[cfg(target_arch = "x86_64")]
fn f16c_cached() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static FLAG: AtomicU8 = AtomicU8::new(0);
    match FLAG.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::is_x86_feature_detected!("f16c");
            FLAG.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
    }
}

#[inline(always)]
fn pack_pair_scalar(a: V2, b: V2) -> (u32, u32) {
    let a = a.to_array();
    let b = b.to_array();
    (
        u32::from(f32_to_f16(a[0])) | (u32::from(f32_to_f16(a[1])) << 16),
        u32::from(f32_to_f16(b[0])) | (u32::from(f32_to_f16(b[1])) << 16),
    )
}

#[inline(always)]
fn unpack_pair_scalar(lo: u32, hi: u32) -> (V2, V2) {
    (
        V2::from_array([f16_to_f32(lo as u16), f16_to_f32((lo >> 16) as u16)]),
        V2::from_array([f16_to_f32(hi as u16), f16_to_f32((hi >> 16) as u16)]),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
#[inline]
unsafe fn pack_pair_f16c(a: V2, b: V2) -> (u32, u32) {
    use std::arch::x86_64::{_mm_cvtps_ph, _mm_cvtsi128_si64, _mm_set_ps};
    let a = a.to_array();
    let b = b.to_array();
    // `_mm_set_ps` is (w, z, y, x). The low lanes are the pair each cell stores.
    let packed = _mm_cvtps_ph(_mm_set_ps(b[1], b[0], a[1], a[0]), 0);
    let bits = _mm_cvtsi128_si64(packed) as u64;
    (bits as u32, (bits >> 32) as u32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
#[inline]
unsafe fn unpack_pair_f16c(lo: u32, hi: u32) -> (V2, V2) {
    use std::arch::x86_64::{_mm_cvtph_ps, _mm_cvtsi64_si128, _mm_storeu_ps};
    let bits = ((hi as u64) << 32) | lo as u64;
    let f = _mm_cvtph_ps(_mm_cvtsi64_si128(bits as i64));
    let mut out = [0.0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), f);
    (V2::from_array([out[0], out[1]]), V2::from_array([out[2], out[3]]))
}

/// Round an f32 through fp16 and back, matching `f16_to_f32(f32_to_f16(v))`.
#[inline]
pub fn round16_f32(v: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if f16c_cached() {
        return unsafe { round16_f16c(v) };
    }
    f16_to_f32(f32_to_f16(v))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn round16_f16c(v: f32) -> f32 {
    use std::arch::x86_64::{_mm_cvtph_ps, _mm_cvtps_ph, _mm_cvtss_f32, _mm_set_ss};
    let h = _mm_cvtps_ph(_mm_set_ss(v), 0);
    _mm_cvtss_f32(_mm_cvtph_ps(h))
}

/// Integer texel where `textureGather` starts, before the sampler wraps it.
/// `generate_mirror_uv` (`dwt.comp:28-37`) then `u = s * size`, `i0 = floor(u - 0.5)`
/// (Vulkan spec 20.3.8 and 20.4.1). Mirrored-repeat is applied to that integer, not
/// to the normalized coordinate: folding `s` first swaps the apron pair.
fn gather_raw(coord: i32, resolution: i32, aligned: i32) -> i32 {
    let mut c = coord;
    if c < 0 {
        c -= 1;
    }
    c += 1;
    let end = 2 * aligned - resolution;
    let past = c + 2 * (resolution - aligned) + 1;
    let mapped = if c >= end { past } else { c.min(resolution) };
    let inv = 1.0f32 / resolution as f32;
    let u = (mapped as f32) * inv * (resolution as f32);
    (u - 0.5).floor() as i32
}

fn wrap_mirror(mut i: i32, size: i32) -> i32 {
    if size <= 1 {
        return 0;
    }
    let n = size * 2;
    i %= n;
    if i < 0 {
        i += n;
    }
    if i >= size {
        i = n - 1 - i;
    }
    i
}

fn fma(coef: V2, factor: V2, acc: V2) -> V2 {
    let c = coef.to_array();
    let f = factor.to_array();
    let a = acc.to_array();
    // f32::mul_add is a single rounding, matching a contracted GLSL mad.
    V2::from_array([c[0].mul_add(f[0], a[0]), c[1].mul_add(f[1], a[1])])
}

fn lift(values: &mut [V2]) {
    let n = values.len() as i32;
    let alpha = V2::splat(ALPHA);
    let beta = V2::splat(BETA);
    let gamma = V2::splat(GAMMA);
    let delta = V2::splat(DELTA);
    // The GLSL lift is not `precise`, so the NVIDIA compiler contracts the
    // multiply-add. Match that fma; a separate mul then add flips f16 codes.
    let mut i = 1;
    while i < n - 1 {
        let sum = values[(i - 1) as usize] + values[(i + 1) as usize];
        values[i as usize] = fma(alpha, sum, values[i as usize]);
        i += 2;
    }
    i = 2;
    while i < n - 2 {
        let sum = values[(i - 1) as usize] + values[(i + 1) as usize];
        values[i as usize] = fma(beta, sum, values[i as usize]);
        i += 2;
    }
    i = 3;
    while i < n - 3 {
        let sum = values[(i - 1) as usize] + values[(i + 1) as usize];
        values[i as usize] = fma(gamma, sum, values[i as usize]);
        i += 2;
    }
    i = 4;
    while i < n - 4 {
        let sum = values[(i - 1) as usize] + values[(i + 1) as usize];
        values[i as usize] = fma(delta, sum, values[i as usize]);
        i += 2;
    }
}

fn level_maps(res_w: i32, res_h: i32, aligned_w: i32, aligned_h: i32) -> (Vec<usize>, Vec<usize>) {
    let groups_x = (aligned_w + 31) / 32;
    let groups_y = (aligned_h + 31) / 32;
    let x_len = (groups_x * 32 + 8) as usize;
    let mut xmap = Vec::with_capacity(x_len);
    for i in 0..x_len {
        let coord = i as i32 - APRON;
        xmap.push(wrap_mirror(gather_raw(coord, res_w, aligned_w), res_w) as usize);
    }
    let y_len = (groups_y * 32 + 8) as usize;
    let mut ymap = Vec::with_capacity(y_len);
    let stride = res_w as usize;
    for i in 0..y_len {
        let coord = i as i32 - APRON;
        let row = wrap_mirror(gather_raw(coord, res_h, aligned_h), res_h) as usize;
        ymap.push(row * stride);
    }
    (xmap, ymap)
}

macro_rules! dwt_engine {
    ($modname:ident, $pack:ident, $unpack:ident $($attr:tt)*) => {
        mod $modname {
            use super::*;

            struct Shared {
                cells: [[u32; COLS]; ROWS],
            }

            impl Shared {
                #[inline]
                fn new() -> Self {
                    Self { cells: [[0; COLS]; ROWS] }
                }
            }

            $($attr)*
            #[inline]
            unsafe fn load_apron(
                shared: &mut Shared,
                src: &[f32],
                xmap: &[usize],
                ymap: &[usize],
                dc: bool,
                rounded: bool,
                gx: i32,
                gy: i32,
            ) {
                let xbase = (gx * BLOCK) as usize;
                let ybase = (gy * BLOCK) as usize;
                let mut sy = 0usize;
                while sy < ROWS {
                    let row0 = ymap[ybase + 2 * sy];
                    let row1 = ymap[ybase + 2 * sy + 1];
                    let mut x = 0usize;
                    while x < 40 {
                        let xx0 = xmap[xbase + x];
                        let xx1 = xmap[xbase + x + 1];
                        let mut a0 = src[row0 + xx0];
                        let mut b0 = src[row1 + xx0];
                        let mut a1 = src[row0 + xx1];
                        let mut b1 = src[row1 + xx1];
                        if !rounded {
                            a0 = round16_f32(a0);
                            b0 = round16_f32(b0);
                            a1 = round16_f32(a1);
                            b1 = round16_f32(b1);
                        }
                        if dc {
                            a0 -= 0.5;
                            b0 -= 0.5;
                            a1 -= 0.5;
                            b1 -= 0.5;
                        }
                        let (lo, hi) = $pack(
                            V2::from_array([a0, b0]),
                            V2::from_array([a1, b1]),
                        );
                        shared.cells[sy][x] = lo;
                        shared.cells[sy][x + 1] = hi;
                        x += 2;
                    }
                    sy += 1;
                }
            }

            /// Outputs overwrite cells that other lanes of the same xform still read,
            /// so each pass computes into a small fixed buffer before writing back.
            $($attr)*
            #[inline]
            unsafe fn xform8(shared: &mut Shared) {
                let inv_k = V2::splat(INV_K);
                let k = V2::splat(K);
                let mut out = [0u32; 16 * 32];
                for local in 0..64u32 {
                    let local_coord_x = 8 * (local % 4) as i32;
                    let local_coord_y = (local / 4) as i32;
                    let row = &shared.cells[local_coord_y as usize];
                    let mut values = [V2::splat(0.0); 16];
                    let mut i = 0usize;
                    while i < 16 {
                        let x = local_coord_x as usize + i;
                        let (a, b) = $unpack(row[x], row[x + 1]);
                        values[i] = a;
                        values[i + 1] = b;
                        i += 2;
                    }
                    lift(&mut values);
                    let mut i = APRON_HALF;
                    while i < 8 - APRON_HALF {
                        let a = values[(2 * i) as usize] * inv_k;
                        let b = values[(2 * i + 1) as usize] * k;
                        let a = a.to_array();
                        let b = b.to_array();
                        let t0 = V2::from_array([a[0], b[0]]);
                        let t1 = V2::from_array([a[1], b[1]]);
                        let y_coord = (local_coord_x >> 1) + (i - APRON_HALF);
                        let row = (y_coord * 32) as usize;
                        let x_coord = (2 * local_coord_y) as usize;
                        let (lo, hi) = $pack(t0, t1);
                        out[row + x_coord] = lo;
                        out[row + x_coord + 1] = hi;
                        i += 1;
                    }
                }
                for y in 0..16usize {
                    shared.cells[y][..32].copy_from_slice(&out[y * 32..y * 32 + 32]);
                }
            }

            $($attr)*
            #[inline]
            unsafe fn xform4(shared: &mut Shared) {
                let inv_k = V2::splat(INV_K);
                let k = V2::splat(K);
                let mut out = [0u32; 16 * 8];
                for local in 0..32u32 {
                    let local_coord_x = 4 * (local % 8) as i32;
                    let local_coord_y = (local / 8) as i32 + BLOCK_HALF;
                    let row = &shared.cells[local_coord_y as usize];
                    let mut values = [V2::splat(0.0); 12];
                    let mut i = 0usize;
                    while i < 12 {
                        let x = local_coord_x as usize + i;
                        let (a, b) = $unpack(row[x], row[x + 1]);
                        values[i] = a;
                        values[i + 1] = b;
                        i += 2;
                    }
                    lift(&mut values);
                    let mut i = APRON_HALF;
                    while i < 6 - APRON_HALF {
                        let a = values[(2 * i) as usize] * inv_k;
                        let b = values[(2 * i + 1) as usize] * k;
                        let a = a.to_array();
                        let b = b.to_array();
                        let t0 = V2::from_array([a[0], b[0]]);
                        let t1 = V2::from_array([a[1], b[1]]);
                        let y_coord = (local_coord_x >> 1) + (i - APRON_HALF);
                        let row = (y_coord * 8) as usize;
                        let x_coord = (2 * local_coord_y - 32) as usize;
                        let (lo, hi) = $pack(t0, t1);
                        out[row + x_coord] = lo;
                        out[row + x_coord + 1] = hi;
                        i += 1;
                    }
                }
                for y in 0..16usize {
                    shared.cells[y][32..40].copy_from_slice(&out[y * 8..y * 8 + 8]);
                }
            }

            $($attr)*
            pub(super) unsafe fn run_tiles(
                src: &[f32],
                xmap: &[usize],
                ymap: &[usize],
                dc: bool,
                rounded: bool,
                groups_x: i32,
                groups_y: i32,
                ow: i32,
                oh: i32,
                bands: &mut [Vec<f32>; 4],
            ) {
                for gy in 0..groups_y {
                    for gx in 0..groups_x {
                        let mut shared = Shared::new();
                        load_apron(&mut shared, src, xmap, ymap, dc, rounded, gx, gy);
                        xform8(&mut shared);
                        xform4(&mut shared);
                        xform8(&mut shared);
                        let base_x = gx * BLOCK_HALF;
                        let base_y = gy * BLOCK_HALF;
                        let x_count = (ow - base_x).clamp(0, 16) as usize;
                        let y_count = (oh - base_y).clamp(0, 16) as usize;
                        for y in 0..y_count as i32 {
                            let img_y = base_y + y;
                            let row_index = (img_y * ow + base_x) as usize;
                            let cells = &shared.cells[y as usize];
                            for ix in 0..x_count {
                                let (v0, v1) = $unpack(cells[2 * ix], cells[2 * ix + 1]);
                                let v0 = v0.to_array();
                                let v1 = v1.to_array();
                                let at = row_index + ix;
                                bands[0][at] = v0[0];
                                bands[2][at] = v0[1];
                                bands[1][at] = v1[0];
                                bands[3][at] = v1[1];
                            }
                        }
                    }
                }
            }
        }
    };
}

dwt_engine!(scalar, pack_pair_scalar, unpack_pair_scalar);

#[cfg(target_arch = "x86_64")]
dwt_engine!(f16c, pack_pair_f16c, unpack_pair_f16c #[target_feature(enable = "f16c")]);

/// One forward level. `src` is `res_w * res_h` samples (UNORM 0..1, or a previous LL).
/// Output bands are `aligned/2` on each axis: layer 0 LL, 1 HL, 2 LH, 3 HH.
#[cfg(test)]
pub fn forward_level(src: &[f32], res_w: i32, res_h: i32, aligned_w: i32, aligned_h: i32, dc: bool) -> [Vec<f32>; 4] {
    let mut bands = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    forward_level_into(src, res_w, res_h, aligned_w, aligned_h, dc, &mut bands);
    bands
}

/// Same transform as [`forward_level`], writing into `bands` so the caller can keep the allocation.
#[allow(dead_code)]
pub fn forward_level_into(
    src: &[f32],
    res_w: i32,
    res_h: i32,
    aligned_w: i32,
    aligned_h: i32,
    dc: bool,
    bands: &mut [Vec<f32>; 4],
) {
    forward_level_into_impl(src, res_w, res_h, aligned_w, aligned_h, dc, false, bands)
}

/// Like [`forward_level_into`] when `src` is already fp16-exact (for example a
/// pre-rounded byte plane or a previous level's bands).
pub fn forward_level_into_rounded(
    src: &[f32],
    res_w: i32,
    res_h: i32,
    aligned_w: i32,
    aligned_h: i32,
    dc: bool,
    bands: &mut [Vec<f32>; 4],
) {
    forward_level_into_impl(src, res_w, res_h, aligned_w, aligned_h, dc, true, bands)
}

#[allow(clippy::too_many_arguments)]
unsafe fn run_tiles(
    src: &[f32],
    xmap: &[usize],
    ymap: &[usize],
    dc: bool,
    rounded: bool,
    groups_x: i32,
    groups_y: i32,
    ow: i32,
    oh: i32,
    bands: &mut [Vec<f32>; 4],
) {
    #[cfg(target_arch = "x86_64")]
    if f16c_cached() {
        f16c::run_tiles(src, xmap, ymap, dc, rounded, groups_x, groups_y, ow, oh, bands);
        return;
    }
    scalar::run_tiles(src, xmap, ymap, dc, rounded, groups_x, groups_y, ow, oh, bands);
}

fn forward_level_into_impl(
    src: &[f32],
    res_w: i32,
    res_h: i32,
    aligned_w: i32,
    aligned_h: i32,
    dc: bool,
    rounded: bool,
    bands: &mut [Vec<f32>; 4],
) {
    let ow = aligned_w / 2;
    let oh = aligned_h / 2;
    let n = (ow * oh) as usize;
    for b in bands.iter_mut() {
        b.clear();
        b.resize(n, 0.0);
    }
    let groups_x = (aligned_w + 31) / 32;
    let groups_y = (aligned_h + 31) / 32;
    let (xmap, ymap) = level_maps(res_w, res_h, aligned_w, aligned_h);
    unsafe {
        run_tiles(
            src, &xmap, &ymap, dc, rounded, groups_x, groups_y, ow, oh, bands,
        );
    }
    note_level("cpu", bands);
}

pub(crate) fn note_level(tag: &str, bands: &[Vec<f32>; 4]) {
    if std::env::var_os("PYRO_DWT_STAT").is_none() {
        return;
    }
    static SEEN: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let i = SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if i > 1 {
        return;
    }
    let ll = &bands[0];
    let n = ll.len();
    let at = |idx: usize| ll.get(idx).copied().unwrap_or(0.0).to_bits();
    let mid = n / 2;
    let mut xor = 0u32;
    for band in bands {
        for v in band {
            xor ^= v.to_bits();
        }
    }
    let mut row = String::new();
    for k in 0..32 {
        row.push_str(&format!("{:08x}", at(k)));
        if k + 1 != 32 {
            row.push(' ');
        }
    }
    eprintln!(
        "STAT {tag} i={i} n={n} first={:08x} mid={:08x} at100={:08x} xor={xor:08x}",
        at(0),
        at(mid),
        at(100),
    );
    eprintln!("ROW {tag} i={i} {row}");
    if i <= 1 {
        if let Ok(dir) = std::env::var("PYRO_DWT_DUMP") {
            let mut bytes = Vec::new();
            for band in bands {
                for v in band {
                    bytes.extend_from_slice(&v.to_bits().to_le_bytes());
                }
            }
            let path = format!("{dir}-{tag}-{i}.bin");
            eprintln!("DUMP {path} bytes={}", bytes.len());
            let _ = std::fs::write(&path, bytes);
        }
    }
}

/// Convert 8-bit samples to the fp16-rounded f32 values the DWT sees before
/// the DC shift. `n` is the number of bytes to read from `bytes`.
pub fn plane_from_u8_into_rounded(bytes: &[u8], n: usize, out: &mut Vec<f32>) {
    let mut lut = [0.0f32; 256];
    let mut k = 0usize;
    while k < 256 {
        let v = f16_to_f32(f32_to_f16(k as f32 / 255.0));
        lut[k] = v;
        k += 1;
    }
    out.resize(n, 0.0);
    let dst = out.as_mut_slice();
    let mut i = 0usize;
    while i < n {
        dst[i] = lut[bytes[i] as usize];
        i += 1;
    }
}

#[allow(dead_code)]
pub fn plane_from_u8_into(bytes: &[u8], n: usize, out: &mut Vec<f32>) {
    out.resize(n, 0.0);
    let denom = Simd::<f32, 8>::splat(255.0);
    let mut i = 0usize;
    while i + 8 <= n {
        let mut nums = [0.0f32; 8];
        for lane in 0..8 {
            nums[lane] = f32::from(bytes[i + lane]);
        }
        let scaled = Simd::<f32, 8>::from_array(nums) / denom;
        out[i..i + 8].copy_from_slice(&scaled.to_array());
        i += 8;
    }
    while i < n {
        out[i] = f32::from(bytes[i]) / 255.0;
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_bytes_match_scalar_div() {
        let mut bytes = [0u8; 256];
        for (i, byte) in bytes.iter_mut().enumerate() {
            *byte = i as u8;
        }
        let mut out = Vec::new();
        plane_from_u8_into(&bytes, 256, &mut out);
        for (i, byte) in bytes.iter().enumerate() {
            assert_eq!(out[i], f32::from(*byte) / 255.0, "byte {byte}");
        }
        plane_from_u8_into(&bytes, 3, &mut out);
        assert_eq!(out.len(), 3);
        for i in 0..3 {
            assert_eq!(out[i], f32::from(bytes[i]) / 255.0);
        }
    }

    #[test]
    fn pack_pair_matches_scalar_halves() {
        let samples = [
            0.0f32, -0.0, 1.0, -1.0, 0.5, -2.0, 0.1, -0.1, 1.0 / 255.0, 200.0 / 255.0 - 0.5, 1.0e-8,
        ];
        for &a in &samples {
            for &b in &samples {
                let (lo, hi) = pack_pair_scalar(V2::from_array([a, b]), V2::from_array([b, a]));
                assert_eq!(lo as u16, f32_to_f16(a), "low {a}");
                assert_eq!((lo >> 16) as u16, f32_to_f16(b), "high {b}");
                assert_eq!(hi as u16, f32_to_f16(b), "low {b}");
                assert_eq!((hi >> 16) as u16, f32_to_f16(a), "high {a}");
                let (ua, ub) = unpack_pair_scalar(lo, hi);
                assert_eq!(ua.to_array(), [f16_to_f32(f32_to_f16(a)), f16_to_f32(f32_to_f16(b))]);
                assert_eq!(ub.to_array(), [f16_to_f32(f32_to_f16(b)), f16_to_f32(f32_to_f16(a))]);
                #[cfg(target_arch = "x86_64")]
                if f16c_cached() {
                    let hw = unsafe { pack_pair_f16c(V2::from_array([a, b]), V2::from_array([b, a])) };
                    assert_eq!(hw, (lo, hi), "f16c pack {a} {b}");
                    let (hua, hub) = unsafe { unpack_pair_f16c(lo, hi) };
                    assert_eq!(hua.to_array(), ua.to_array(), "f16c unpack {a} {b}");
                    assert_eq!(hub.to_array(), ub.to_array(), "f16c unpack {a} {b}");
                    assert_eq!(round16_f32(a), f16_to_f32(f32_to_f16(a)), "round16 {a}");
                }
            }
        }
    }

    #[test]
    fn half_roundtrip_ones() {
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert!((f16_to_f32(f32_to_f16(0.1)) - 0.1).abs() < 1e-4);
    }

    #[test]
    fn half_matches_f16c_rne() {
        if !std::is_x86_feature_detected!("f16c") {
            return;
        }
        let samples = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            0.5,
            -2.0,
            65504.0,
            65520.0,
            1.0 / 255.0,
            128.0 / 255.0,
            200.0 / 255.0 - 0.5,
            1.0e-8,
            2.0f32.powi(-25),
            0.1,
            -0.1,
            1024.5,
        ];
        for &v in &samples {
            let hw = unsafe {
                let packed = std::arch::x86_64::_mm_cvtps_ph(std::arch::x86_64::_mm_set_ss(v), 0);
                std::arch::x86_64::_mm_extract_epi16(packed, 0) as u16
            };
            assert_eq!(f32_to_f16(v), hw, "f16 bits differ for {v}");
        }
        let mut mismatches = 0u32;
        for bits in 0..65536u32 {
            let v = f32::from_bits(bits.wrapping_mul(0x9E37_79B9));
            if !v.is_finite() {
                continue;
            }
            let hw = unsafe {
                let packed = std::arch::x86_64::_mm_cvtps_ph(std::arch::x86_64::_mm_set_ss(v), 0);
                std::arch::x86_64::_mm_extract_epi16(packed, 0) as u16
            };
            if f32_to_f16(v) != hw {
                mismatches += 1;
                if mismatches <= 8 {
                    eprintln!("f16 mismatch bits={:08x} soft={:04x} hw={:04x}", v.to_bits(), f32_to_f16(v), hw);
                }
            }
        }
        for k in 0..256u32 {
            let v = k as f32 / 255.0;
            let hw = unsafe {
                let packed = std::arch::x86_64::_mm_cvtps_ph(std::arch::x86_64::_mm_set_ss(v), 0);
                std::arch::x86_64::_mm_extract_epi16(packed, 0) as u16
            };
            assert_eq!(f32_to_f16(v), hw, "unorm {k}");
        }
        assert_eq!(mismatches, 0);
    }

    #[test]
    fn constant_high_bands_stay_small() {
        let w = 64i32;
        let h = 64i32;
        let src = vec![128.0f32 / 255.0; (w * h) as usize];
        let bands = forward_level(&src, w, h, 128, 128, true);
        let mut peak = 0.0f32;
        for b in 1..4 {
            for v in &bands[b] {
                peak = peak.max(v.abs());
            }
        }
        assert!(peak < 1.0e-3, "high-band peak {peak}");
    }

    #[test]
    fn mirror_formulas_on_apron() {
        fn mapped(mut c: i32, resolution: i32, aligned: i32) -> i32 {
            if c < 0 {
                c -= 1;
            }
            c += 1;
            let end = 2 * aligned - resolution;
            let past = c + 2 * (resolution - aligned) + 1;
            if c >= end { past } else { c.min(resolution) }
        }
        fn vk_wrap(i: i32, size: i32) -> i32 {
            let m = i.rem_euclid(size * 2);
            let t = m - size;
            let mirrored = if t >= 0 { t } else { -(1 + t) };
            (size - 1) - mirrored
        }
        let mut differ = 0u32;
        for &(res, aligned) in &[(64, 128), (720, 736), (1280, 1280), (32, 64), (360, 368)] {
            for c in -8..aligned + 8 {
                let m = mapped(c, res, aligned);
                let inv = 1.0f32 / res as f32;
                let u = (m as f32) * inv * (res as f32);
                let i0_raw = (u - 0.5).floor() as i32;
                let spec = [vk_wrap(i0_raw, res), vk_wrap(i0_raw + 1, res)];
                let rust = {
                    let i0 = gather_raw(c, res, aligned);
                    [wrap_mirror(i0, res), wrap_mirror(i0 + 1, res)]
                };
                if spec != rust {
                    differ += 1;
                    if differ <= 12 {
                        eprintln!("res={res} c={c} mapped={m} i0_raw={i0_raw} spec={spec:?} rust={rust:?}");
                    }
                }
            }
        }
        eprintln!("differ={differ}");
        assert_eq!(differ, 0);
    }
}
