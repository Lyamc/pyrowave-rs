//! Committed multi-backend parity check.
//!
//! CPU is the bitstream oracle. Every GPU backend that initializes must match
//! CPU packet bytes, packet counts, multiple frames, target changes, resolution
//! changes, chroma modes, and `encode_pair`. Unavailable backends are skipped
//! unless `PYRO_REQUIRE_BACKENDS=1` is set.

use pyrowave_rs::{parse_sequence_header, Backend, Chroma, CreateInfo, Encoder, YuvFrame};

fn plane(w: usize, h: usize, seed: u32, style: u32) -> Vec<u8> {
    let mut p = vec![0u8; w * h];
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(12345);
    for y in 0..h {
        for x in 0..w {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = match style {
                0 => {
                    128.0
                        + 60.0 * ((x as f32) * 0.031 + seed as f32).sin() * ((y as f32) * 0.017).cos()
                        + 0.15 * (x as f32 - w as f32 / 2.0)
                        + if ((x / 37) + (y / 23)) & 1 == 1 { 25.0 } else { -25.0 }
                        + ((s >> 27) as i32 as f32)
                        - 16.0
                }
                1 => ((s >> 24) & 0xff) as f32,
                2 => {
                    if ((x / 7) + (y / 5)) & 1 == 1 {
                        230.0
                    } else {
                        20.0
                    }
                }
                _ => {
                    let dx = x as f32 - w as f32 * 0.5;
                    let dy = y as f32 - h as f32 * 0.5;
                    128.0
                        + 100.0 * (dx * 0.05).sin()
                        + 40.0 * (dy * 0.07).cos()
                        + ((s >> 27) as i32 as f32) * 0.5
                }
            };
            p[y * w + x] = v.clamp(0.0, 255.0) as u8;
        }
    }
    p
}

fn frame_data(w: u32, h: u32, chroma: Chroma, seed: u32, style: u32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (cw, ch) = if chroma == Chroma::Yuv444 {
        (w, h)
    } else {
        (w / 2, h / 2)
    };
    (
        plane(w as usize, h as usize, seed, style),
        plane(cw as usize, ch as usize, seed + 11, style),
        plane(cw as usize, ch as usize, seed + 23, style),
    )
}

fn packetize_record(enc: &Encoder, target: u32) -> Vec<u8> {
    let boundary = (1usize << 20).max(target as usize).max(65536);
    let n = enc.compute_num_packets(boundary).expect("compute_num_packets");
    let mut bits = vec![0u8; boundary];
    let packets = enc.packetize(boundary, &mut bits).expect("packetize");
    assert_eq!(packets.len(), n, "packet count differs from compute_num_packets");
    let end = packets.last().map_or(0, |p| p.offset + p.size);
    let (w, h, _) = parse_sequence_header(&bits[..end]).expect("sequence header");
    assert!(w > 0 && h > 0);
    bits.truncate(end);
    bits
}

fn create_backend(backend: Backend) -> Result<Encoder, String> {
    match Encoder::create(CreateInfo { backend, allow_software: false }) {
        Ok(enc) => Ok(enc),
        Err(first) => Encoder::create(CreateInfo { backend, allow_software: true }).map_err(|_| first),
    }
}

fn check_backend(backend: Backend, cpu: &mut Encoder) {
    let required = std::env::var_os("PYRO_REQUIRE_BACKENDS").is_some();
    let mut gpu = match create_backend(backend) {
        Ok(enc) => enc,
        Err(err) => {
            if required {
                panic!("required backend {backend:?} failed to initialize: {err}");
            }
            eprintln!("SKIP {backend:?}: {err}");
            return;
        }
    };
    eprintln!("PARITY {backend:?} device={}", gpu.device_name);

    // Repeated in one encoder: resolution/chroma changes, target changes,
    // multi-frame sequences, and a mix of smooth/noisy/checkerboard content.
    let cases: &[(u32, u32, Chroma, u32, u32, usize)] = &[
        (64, 64, Chroma::Yuv420, 32768, 0, 3),
        (64, 64, Chroma::Yuv420, 32768, 1, 2),
        (70, 42, Chroma::Yuv420, 32768, 2, 2),
        (2, 2, Chroma::Yuv420, 32768, 3, 2),
        (32, 18, Chroma::Yuv420, 4096, 1, 2),
        (130, 66, Chroma::Yuv420, 32768, 3, 2),
        (64, 64, Chroma::Yuv444, 32768, 1, 2),
        (70, 42, Chroma::Yuv444, 32768, 2, 2),
        (128, 96, Chroma::Yuv444, 32768, 3, 2),
        (64, 64, Chroma::Yuv420, 1 << 20, 1, 1),
        (320, 180, Chroma::Yuv420, 32768, 0, 1),
        (1280, 720, Chroma::Yuv420, 172800, 0, 1),
    ];
    for &(w, h, chroma, target, style, frames) in cases {
        for frame_idx in 0..frames {
            let (y, u, v) = frame_data(w, h, chroma, 1 + frame_idx as u32, style);
            let frame = YuvFrame { width: w, height: h, chroma, y: &y, u: &u, v: &v };
            cpu.encode_target(&frame, target).expect("cpu encode_target");
            gpu.encode_target(&frame, target).expect("gpu encode_target");
            let want = packetize_record(cpu, target);
            let got = packetize_record(&gpu, target);
            assert_eq!(
                got, want,
                "packet bytes differ: backend={backend:?} size={w}x{h} chroma={chroma:?} target={target} style={style} frame={frame_idx}"
            );
        }
    }

    // encode_pair must match two independent CPU encode_target calls, with the
    // same sequence numbers, including on an encoder that has already coded
    // several frames and changed sizes.
    let (w, h, chroma, target) = (130u32, 66u32, Chroma::Yuv444, 32768u32);
    let (y0, u0, v0) = frame_data(w, h, chroma, 31, 0);
    let (y1, u1, v1) = frame_data(w, h, chroma, 47, 1);
    let f0 = YuvFrame { width: w, height: h, chroma, y: &y0, u: &u0, v: &v0 };
    let f1 = YuvFrame { width: w, height: h, chroma, y: &y1, u: &u1, v: &v1 };
    cpu.encode_pair(&f0, &f1, target).expect("cpu pair");
    gpu.encode_pair(&f0, &f1, target).expect("gpu pair");
    let boundary = 1usize << 20;
    let mut want0 = vec![0u8; boundary];
    let mut want1 = vec![0u8; boundary];
    let mut got0 = vec![0u8; boundary];
    let mut got1 = vec![0u8; boundary];
    let cp0 = cpu.packetize_previous(boundary, &mut want0).expect("cpu previous");
    let cp1 = cpu.packetize(boundary, &mut want1).expect("cpu second");
    let gp0 = gpu.packetize_previous(boundary, &mut got0).expect("gpu previous");
    let gp1 = gpu.packetize(boundary, &mut got1).expect("gpu second");
    let ce0 = cp0.last().map_or(0, |p| p.offset + p.size);
    let ce1 = cp1.last().map_or(0, |p| p.offset + p.size);
    let ge0 = gp0.last().map_or(0, |p| p.offset + p.size);
    let ge1 = gp1.last().map_or(0, |p| p.offset + p.size);
    assert_eq!(&got0[..ge0], &want0[..ce0], "encode_pair first frame differs on {backend:?}");
    assert_eq!(&got1[..ge1], &want1[..ce1], "encode_pair second frame differs on {backend:?}");
    eprintln!("PARITY {backend:?} OK (paired bytes {ge0} + {ge1})");
}

#[test]
fn every_available_gpu_backend_matches_cpu_bit_exactly() {
    let mut cpu = Encoder::create(CreateInfo { backend: Backend::Cpu, allow_software: false })
        .expect("cpu encoder");
    for backend in [Backend::Vulkan, Backend::D3d11, Backend::OpenGl] {
        check_backend(backend, &mut cpu);
    }
}
