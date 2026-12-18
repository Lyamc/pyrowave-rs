//! Shared CPU-side plan for the full-GPU D3D11 and OpenGL pipelines.
//! Mirrors the Vulkan full pipeline tables so packet bytes stay identical.

use crate::jobs::coding_layout;
use crate::packet::PackedBlocks;
use crate::rdo_scale::distortion_scale;

pub const PAYLOAD_STRIDE_BYTES: usize = 512;
pub const PAYLOAD_STRIDE_WORDS: usize = PAYLOAD_STRIDE_BYTES / 4;
pub const MAX_PACKET_WORDS: usize = 1024;
pub const SAVINGS_WORDS: usize = 2052;

pub struct Plan {
    pub width: u32,
    pub height: u32,
    pub chroma_444: bool,
    pub count32: usize,
    pub total8: usize,
    pub per_sub: usize,
    pub shamt: u32,
    pub aligned: u32,
    pub in_bytes: usize,
    pub total_floats: usize,
    pub band_info_bytes: Vec<u8>,
    pub block_bytes: Vec<u8>,
    pub cluster_bytes: Vec<u8>,
    pub lut_bytes: Vec<u8>,
    pub dwt_job_bytes: Vec<u8>,
    pub dwt_grids: [(u32, u32); 5],
    pub meta_words: usize,
    pub meta_bytes: usize,
    pub ops_entries: usize,
    pub bitstream_words: usize,
}

fn quant_resolution(level: i32, component: i32, band: i32) -> f32 {
    let mut bits = 8;
    if band == 0 {
        bits += 2;
    } else if band < 3 {
        bits += 1;
    }
    bits += level;
    if component != 0 {
        bits -= 1;
    }
    ((1u32 << bits) as f32).min(4096.0)
}

fn encode_quant(scale: f32) -> u8 {
    let v = scale.to_bits();
    let mut e = ((v >> 23) & 0xff) as i32 - 127 - 4;
    let m = ((v >> 20) & 7) as i32;
    e = -e;
    ((e as u8) << 3) | (m as u8)
}

fn decode_quant(code: u8) -> f32 {
    let e = 4 - ((code >> 3) as i32);
    let m = (code & 7) as i32;
    let shifted = (8 + m) * (1 << (20 + e));
    (1.0 / (8.0 * 1024.0 * 1024.0)) * (shifted as f32)
}

fn pushed_quant_resolution(level: i32, component: i32, band: i32) -> f32 {
    let q = quant_resolution(level, component, band);
    1.0 / decode_quant(encode_quant(1.0 / q))
}

fn per_subdivision(num_blocks: usize) -> usize {
    let aligned = (num_blocks + 15) & !15;
    let per = (aligned / 16).next_power_of_two();
    per.max(1)
}

fn put_i32(v: &mut Vec<u8>, x: i32) {
    v.extend_from_slice(&x.to_ne_bytes());
}

fn put_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_ne_bytes());
}

fn put_f32(v: &mut Vec<u8>, x: f32) {
    v.extend_from_slice(&x.to_bits().to_ne_bytes());
}

pub fn build_plan(
    width: u32,
    height: u32,
    chroma_444: bool,
    cw: u32,
    ch: u32,
) -> Result<Plan, String> {
    let layout = coding_layout(width, height, chroma_444);
    if layout.jobs.is_empty() {
        return Err("no band jobs".into());
    }
    let aw = layout.aligned_w;
    let ah = layout.aligned_h;
    let count32 = layout.total32 as usize;
    let total8 = layout.total8 as usize;
    if count32 == 0 || total8 == 0 {
        return Err("frame has no coding blocks".into());
    }
    let per_sub = per_subdivision(count32);
    let shamt = per_sub.trailing_zeros();
    let aligned = (per_sub * 16) as u32;

    let mut comp_level_off = [[0i32; 5]; 3];
    let mut total_floats = 0i32;
    for comp in 0..3usize {
        let start = if !chroma_444 && comp > 0 { 1 } else { 0 };
        for level in start..5usize {
            let span = (aw >> (level as i32 + 1)) * (ah >> (level as i32 + 1));
            comp_level_off[comp][level] = total_floats;
            total_floats += 4 * span;
        }
    }

    let mut band_info_bytes = Vec::with_capacity(layout.jobs.len() * 64);
    for job in &layout.jobs {
        let level = job.level as i32;
        let comp = job.component as i32;
        let band = job.band as i32;
        let w = job.width;
        let h = job.height;
        let n8x = (w + 7) / 8;
        let n8y = (h + 7) / 8;
        let n32x = (w + 31) / 32;
        let n32y = (h + 31) / 32;
        let span = w * h;
        let pix_off = comp_level_off[job.component as usize][job.level as usize]
            + job.band as i32 * span;
        put_i32(&mut band_info_bytes, w);
        put_i32(&mut band_info_bytes, h);
        put_f32(&mut band_info_bytes, pushed_quant_resolution(level, comp, band));
        put_f32(
            &mut band_info_bytes,
            distortion_scale(!chroma_444, job.level as usize, job.component as usize, job.band as usize),
        );
        put_i32(&mut band_info_bytes, job.off8);
        put_i32(&mut band_info_bytes, job.stride8);
        put_i32(&mut band_info_bytes, n8x);
        put_i32(&mut band_info_bytes, n8y);
        put_i32(&mut band_info_bytes, job.off32);
        put_i32(&mut band_info_bytes, job.stride32);
        put_i32(&mut band_info_bytes, n32x);
        put_i32(&mut band_info_bytes, n32y);
        put_i32(&mut band_info_bytes, pix_off);
        put_u32(
            &mut band_info_bytes,
            encode_quant(1.0 / quant_resolution(level, comp, band)) as u32,
        );
        put_i32(&mut band_info_bytes, 0);
        put_i32(&mut band_info_bytes, 0);
    }

    let mut block_bytes = Vec::with_capacity(count32 * 16);
    for (band_idx, job) in layout.jobs.iter().enumerate() {
        let n32x = (job.width + 31) / 32;
        let n32y = (job.height + 31) / 32;
        for by in 0..n32y {
            for bx in 0..n32x {
                put_i32(&mut block_bytes, band_idx as i32);
                put_i32(&mut block_bytes, bx);
                put_i32(&mut block_bytes, by);
                put_i32(&mut block_bytes, 0);
            }
        }
    }
    if block_bytes.len() != count32 * 16 {
        return Err("block table does not match coding layout".into());
    }

    let mut cluster_bytes = Vec::with_capacity(total8 * 16);
    for (band_idx, job) in layout.jobs.iter().enumerate() {
        let n8x = (job.width + 7) / 8;
        let n8y = (job.height + 7) / 8;
        for by in 0..n8y {
            for bx in 0..n8x {
                put_i32(&mut cluster_bytes, band_idx as i32);
                put_i32(&mut cluster_bytes, bx);
                put_i32(&mut cluster_bytes, by);
                put_i32(&mut cluster_bytes, 0);
            }
        }
    }
    if cluster_bytes.len() != total8 * 16 {
        return Err("cluster table does not match coding layout".into());
    }

    let yb = (width as usize) * (height as usize);
    let cb = (cw as usize) * (ch as usize);
    let in_bytes = (yb + 2 * cb + 15) & !15;
    let mut dwt_job_bytes = vec![0u8; 15 * 32];
    let mut dwt_grids = [(0u32, 0u32); 5];
    for level in 0..5usize {
        for comp in 0..3usize {
            if comp != 0 && !chroma_444 && level == 0 {
                continue;
            }
            let (src_kind, res_w, res_h, alw, alh, dc, src_off) = if level == 0 {
                let off = match comp {
                    0 => 0usize,
                    1 => yb,
                    _ => yb + cb,
                };
                (0i32, width as i32, height as i32, aw, ah, 1i32, off as u32)
            } else if comp != 0 && !chroma_444 && level == 1 {
                let off = if comp == 1 { yb } else { yb + cb };
                (
                    0i32,
                    (width / 2) as i32,
                    (height / 2) as i32,
                    aw >> 1,
                    ah >> 1,
                    1i32,
                    off as u32,
                )
            } else {
                let pw = aw >> level;
                let ph = ah >> level;
                (
                    1i32,
                    pw,
                    ph,
                    pw,
                    ph,
                    0i32,
                    comp_level_off[comp][level - 1] as u32,
                )
            };
            let dst_off = comp_level_off[comp][level] as u32;
            let gx = ((alw + 31) / 32) as u32;
            let gy = ((alh + 31) / 32) as u32;
            let at = (level * 3 + comp) * 32;
            let mut b = Vec::with_capacity(32);
            put_i32(&mut b, res_w);
            put_i32(&mut b, res_h);
            put_i32(&mut b, alw);
            put_i32(&mut b, alh);
            put_i32(&mut b, dc);
            put_i32(&mut b, src_kind);
            put_u32(&mut b, src_off);
            put_u32(&mut b, dst_off);
            dwt_job_bytes[at..at + 32].copy_from_slice(&b);
            if comp == 0 {
                dwt_grids[level] = (gx, gy);
            }
        }
    }

    let mut lut_words = vec![0u32; 1040 + 64];
    for k in 0..256u32 {
        let v = k as f32 / 255.0;
        let r = crate::rdo_dwt::f16_to_f32(crate::rdo_dwt::f32_to_f16(v));
        lut_words[k as usize] = r.to_bits();
    }
    let qs_bits: [u32; 16] = [
        0x40800000, 0x402aaaab, 0x40000000, 0x3fcccccd,
        0x3faaaaab, 0x3f924925, 0x3f800000, 0x3f638e39,
        0x3f4ccccd, 0x3f3a2e8c, 0x3f2aaaab, 0x3f1d89d9,
        0x3f124925, 0x3f088889, 0x3f000000, 0x3ef0f0f1,
    ];
    for (i, bits) in qs_bits.iter().enumerate() {
        lut_words[256 + i] = *bits;
    }
    for (band_idx, job) in layout.jobs.iter().enumerate() {
        let level = job.level as i32;
        let comp = job.component as i32;
        let band = job.band as i32;
        let qr = pushed_quant_resolution(level, comp, band);
        for code in 0..16u32 {
            let qs = 1.0f32 / ((code as f32) / 8.0 + 0.25);
            let overall = qr * qs;
            let inv_q = 1.0f32 / overall;
            lut_words[272 + band_idx * 16 + code as usize] = inv_q.to_bits();
        }
    }
    for e in 0..64u32 {
        let pow2 = f32::from_bits((127 + e) << 23);
        let target = pow2 - 0.25;
        lut_words[1040 + e as usize] = (1.0f32 / target).to_bits();
    }
    let lut_bytes: Vec<u8> = lut_words.iter().flat_map(|w| w.to_le_bytes()).collect();

    let meta_words = count32 * 2 + 1;
    let meta_bytes = (meta_words * 4 + 15) & !15;
    let ops_entries = 2048usize * per_sub;
    let bitstream_words = count32 * MAX_PACKET_WORDS;

    Ok(Plan {
        width,
        height,
        chroma_444,
        count32,
        total8,
        per_sub,
        shamt,
        aligned,
        in_bytes,
        total_floats: total_floats as usize,
        band_info_bytes,
        block_bytes,
        cluster_bytes,
        lut_bytes,
        dwt_job_bytes,
        dwt_grids,
        meta_words,
        meta_bytes,
        ops_entries,
        bitstream_words,
    })
}

/// Gather the pack stage's block records into the packed block list used by
/// `packetize`. `meta` holds `count32 * 2` offset/word pairs.
pub fn gather_packed(
    count32: usize,
    meta: &[u32],
    raw_bits: &[u8],
) -> Result<PackedBlocks, String> {
    if meta.len() < count32 * 2 {
        return Err("pack metadata is short".into());
    }
    let mut lens = vec![0u32; count32];
    let mut total_bytes = 0usize;
    for bi in 0..count32 {
        let off = meta[bi * 2] as usize;
        let words = meta[bi * 2 + 1] as usize;
        if words == 0 {
            continue;
        }
        let bytes = words.saturating_mul(4);
        let end = off.saturating_mul(4).saturating_add(bytes);
        if end > raw_bits.len() {
            return Err("GPU pack wrote past the bitstream buffer".into());
        }
        lens[bi] = bytes as u32;
        total_bytes += bytes;
    }
    let mut bytes = Vec::with_capacity(total_bytes);
    for bi in 0..count32 {
        let n = lens[bi] as usize;
        if n == 0 {
            continue;
        }
        let off = meta[bi * 2] as usize * 4;
        let len = bytes.len();
        bytes.extend_from_slice(&raw_bits[off..off + n]);
        debug_assert_eq!(bytes.len(), len + n);
    }
    Ok(PackedBlocks { bytes, lens })
}

/// Maximum packed bitstream byte extent referenced by `meta` (for readback).
pub fn packed_extent(count32: usize, meta: &[u32]) -> usize {
    let mut max_end = 0usize;
    for bi in 0..count32 {
        let off = meta[bi * 2] as usize;
        let words = meta[bi * 2 + 1] as usize;
        if words != 0 {
            max_end = max_end.max((off + words).saturating_mul(4));
        }
    }
    max_end
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_tables_have_expected_shapes() {
        let p = build_plan(1280, 720, false, 640, 360).unwrap();
        assert_eq!(p.band_info_bytes.len() % 64, 0);
        assert!(!p.band_info_bytes.is_empty());
        assert_eq!(p.block_bytes.len(), p.count32 * 16);
        assert_eq!(p.cluster_bytes.len(), p.total8 * 16);
        assert_eq!(p.lut_bytes.len(), (1040 + 64) * 4);
        assert_eq!(p.dwt_job_bytes.len(), 15 * 32);
    }
}
