# pyrowave-rs

This is a Rust rewrite of [PyroWave](https://github.com/Themaister/pyrowave). PyroWave is an intra-only wavelet codec for high-bitrate, very low latency video. The upstream encoder is Vulkan compute.

This crate encodes 8-bit YUV the same way: a CDF 9/7 wavelet, then a hard byte budget. It keeps a Vulkan backend and adds three more, so the wavelet can run on GPUs that do not meet upstream's Vulkan requirements.

- CPU (`std::simd`)
- OpenGL 4.3 compute
- Direct3D 11, shader model 5.0 (`cs_5_0`)
- Vulkan

OpenGL 4.3 and Direct3D 11 are the backends for older GPUs. Quantization, rate control, and the final pack run on the CPU for every backend. Upstream does that work on the GPU. That split is what the times below measure.

## Performance

Measured on 3 November 2026. Release builds, one synthetic 4:2:0 frame, budget `width * height * 3 / 16`. The number is the average wall time for encode, packet count, and packetize. Each run warms up, then continues until it has both 200 frames and 5 seconds, and stops at 60 seconds. GPU runs burn in for a few hundred milliseconds first. Software renderers were left off. The timed GPU is the NVIDIA card.

### This Linux machine

Intel Core i5-14400, GeForce RTX 2060 SUPER. Direct3D 11 does not run here.

| Encoder | 1280×720 | 1920×1080 |
| --- | ---: | ---: |
| PyroWave, Vulkan | 0.48 ms | 0.91 ms |
| pyrowave-rs, Vulkan | 78.4 ms | 167.9 ms |
| pyrowave-rs, OpenGL 4.3 | 114.2 ms | 232.6 ms |
| pyrowave-rs, CPU | 147.7 ms | 320.9 ms |

### HYTE

Windows, Intel Core i9-13900K, GeForce RTX 3060.

| Encoder | 1280×720 | 1920×1080 |
| --- | ---: | ---: |
| PyroWave, Vulkan | 0.56 ms | 0.94 ms |
| pyrowave-rs, Vulkan | 96.3 ms | 208.8 ms |
| pyrowave-rs, OpenGL 4.3 | 128.9 ms | 252.7 ms |
| pyrowave-rs, Direct3D 11 | 170.9 ms | 303.0 ms |
| pyrowave-rs, CPU | 175.8 ms | 382.5 ms |

Upstream stays under a millisecond because the encode is a GPU dispatch. In this crate the wavelet is the GPU part, and on these cards that is the smaller part of the frame. Vulkan is the fastest Rust backend on both machines, then OpenGL, then Direct3D 11, then the CPU. The four Rust backends wrote the same packet size for a given resolution: 172,760 bytes at 720p and 388,676 bytes at 1080p.

The 1080p CPU runs, and HYTE's 1080p Direct3D 11 run, hit the 60 second cap a few frames short of 200. HYTE's 720p upstream sample is 8,000 frames in 4.5 seconds, which is where that tool stops. On the Linux machine the CPU and Vulkan samples stayed close to the average. HYTE moved more: Vulkan at 1080p ran from 105 ms to 381 ms.

## Using it

Nightly Rust (`portable_simd`). No third-party crates.

```sh
cargo build --release
cargo test
cargo run --release --example perf -- vulkan 1920 1080
```

`perf` is the benchmark above. It also takes `cpu`, `opengl`, or `d3d11`, then width and height.

On NixOS, `nix-shell` puts the Vulkan loader and libglvnd on the library path. The encoder picks an NVIDIA device when that driver is visible.

The `pyrowave` binary reads raw 4:2:0 and writes a PWV1 file, or the other way around. Raw frames are Y, then U, then V. `encode` uses the default budget, at least 32,768 bytes.

```sh
pyrowave encode <cpu|d3d11|opengl|vulkan> <in.i420> <width> <height> <fps_num> <fps_den> <out.pwv>
pyrowave decode <in.pwv> <out.i420>
```

From Rust:

```rust
use pyrowave_rs::{Backend, Chroma, CreateInfo, Encoder, YuvFrame};

let mut enc = Encoder::create(CreateInfo {
    backend: Backend::Vulkan,
    allow_software: false,
})?;
let target = Encoder::default_target(width, height);
enc.encode_target(
    &YuvFrame { width, height, chroma: Chroma::Yuv420, y, u, v },
    target,
)?;
```

`cargo build --release` also writes `libpyrowave_rs.so` and `libpyrowave_rs.a`. A Windows build writes `pyrowave_rs.dll`. The C header is `include/pyrowave_rs.h`. Link with `-lpyrowave_rs`. `pyrowave_rs_last_error` is thread-local. One encoder handle is for one thread.

`clip_raw` encodes a raw file from the command line. `same_rdo` checks that the Rust backends packetize one frame the same way.

## Disclaimer

The table is frame time for one synthetic picture on two desktop machines. It says nothing about image quality, decode, or a live stream. The upstream rows are PyroWave's own Vulkan encoder on the NVIDIA GPU. The Rust GPU rows include the CPU rate-control work, which is the gap with upstream. OpenGL 4.3 and Direct3D 11 are there for older GPUs; the cards timed here are a 2060 SUPER and a 3060. MIT license.
