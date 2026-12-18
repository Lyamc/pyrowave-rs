# pyrowave-rs

This is a Rust rewrite of [PyroWave](https://github.com/Themaister/pyrowave). PyroWave is an intra-only wavelet codec for high-bitrate, very low latency video. The upstream encoder is Vulkan compute.

This crate encodes 8-bit YUV the same way: a CDF 9/7 wavelet, then a hard byte budget. It keeps a Vulkan backend and adds three more, so the wavelet can run on GPUs that do not meet upstream's Vulkan requirements.

- CPU (`std::simd`)
- OpenGL 4.3 compute
- Direct3D 11, shader model 5.0 (`cs_5_0`)
- Vulkan

OpenGL 4.3 and Direct3D 11 are the backends for older GPUs. Vulkan, OpenGL 4.3, and Direct3D 11 run the full DWT, quantization, rate-control, and pack pipeline on the GPU, like upstream. The CPU backend runs the same pipeline on the host.

## Performance

Measured on 18 December 2026 on HYTE (Windows), and 3 November 2026 on the Linux machine (historical; before the full-GPU and deterministic-arithmetic rewrite). Release builds, one synthetic 4:2:0 frame, budget `width * height * 3 / 16`. Each `LAT_MS` sample is wall time for encode, packet count, and packetize. `perf` now prints a `BUILD` line (version, profile, architecture, OS, FMA, shader-manifest hash), a `RUN_LAT_MS` line per run with min/p50/avg/p95/max, and an aggregate `LAT_MS` line with p50/p95. The HYTE table below is the average over 3 runs (`PWCMP_RUNS=3 PWCMP_BURN_MS=200 PWCMP_MIN_SEC=2 PWCMP_MIN_FRAMES=200`); the build used `-C target-feature=+fma` and shader manifest `82fe6c59cade7361`. Software renderers were left off.

### This Linux machine

Intel Core i5-14400, GeForce RTX 2060 SUPER. Direct3D 11 does not run here. This table predates the full-GPU Vulkan pipeline; it was measured on 3 November 2026.

| Encoder | 1280×720 | 1920×1080 |
| --- | ---: | ---: |
| PyroWave, Vulkan | 0.48 ms | 0.91 ms |
| pyrowave-rs, Vulkan | 78.4 ms | 167.9 ms |
| pyrowave-rs, OpenGL 4.3 | 114.2 ms | 232.6 ms |
| pyrowave-rs, CPU | 147.7 ms | 320.9 ms |

### HYTE

Windows, Intel Core i9-13900K, GeForce RTX 3060.

| Encoder | 1280×720 avg | 1920×1080 avg |
| --- | ---: | ---: |
| PyroWave, Vulkan | 0.56 ms | 0.94 ms |
| pyrowave-rs, Vulkan | 0.64 ms | 1.18 ms |
| pyrowave-rs, Direct3D 11 | 0.71 ms | 1.23 ms |
| pyrowave-rs, OpenGL 4.3 | 1.04 ms | 2.07 ms |
| pyrowave-rs, CPU | 14.5 ms | 31.6 ms |

Per-frame distribution from the same three HYTE runs (min / p50 / p95, ms):

| Encoder | 1280×720 | 1920×1080 |
| --- | --- | --- |
| pyrowave-rs, Vulkan | 0.60 / 0.62 / 0.69 | 1.08 / 1.16 / 1.35 |
| pyrowave-rs, Direct3D 11 | 0.62 / 0.68 / 0.84 | 1.10 / 1.19 / 1.45 |
| pyrowave-rs, OpenGL 4.3 | 0.96 / 1.01 / 1.16 | 1.92 / 2.04 / 2.26 |
| pyrowave-rs, CPU | 14.1 / 14.5 / 14.8 | 30.9 / 31.5 / 32.5 |

Upstream stays under a millisecond because the encode is a GPU dispatch. pyrowave-rs runs the full DWT, quantization, rate-control, and pack pipeline on the GPU for Vulkan, OpenGL 4.3, and Direct3D 11. The deterministic software fp16/log2 arithmetic used for exact cross-backend parity costs a little GPU time compared with the earlier hardware-approximate shaders; on HYTE Direct3D 11 trails Vulkan by roughly 0.05–0.1 ms and OpenGL 4.3 by roughly 0.4–0.9 ms. The CPU backend runs the pipeline on the host. All four Rust backends wrote the same packet size for a given resolution: 172,760 bytes at 720p and 388,676 bytes at 1080p.

All four Rust backends reached 200 frames before the 60 second cap in the HYTE runs. The three-run aggregate for Vulkan was 9,400 frames at 720p and 5,066 at 1080p; Direct3D 11 ran 8,472 and 4,879 frames, and OpenGL 4.3 ran 5,765 and 2,899 frames. HYTE's 720p upstream sample is 8,000 frames in 4.5 seconds, which is where that tool stops. On the older Linux run the CPU and Vulkan samples stayed close to their averages; the old Vulkan path at 1080p moved from 105 ms to 381 ms.

## Exactness contract and shader artifacts

- CPU (`src/rdo.rs`) is the bitstream oracle. Every available GPU backend must
  match CPU packet bytes, packet counts, multiple frames, target/size changes,
  chroma modes, and `encode_pair`.
- The lift order in `rdo_dwt::forward_level_into` is intentionally fixed:
  `f32x2` pairs, fp16 rounding at shared stores, and contracted FMA. Do not
  widen or reorder it. CPU fast paths use runtime-detected F16C pair
  conversion and AVX 8-wide quant error accumulation while preserving the
  scalar per-lane operation order and falling back to scalar code on hosts
  without those features; the quant payload uses an equivalent 8x8 bit
  transpose. Tests cover the conversions, quant error path, and bit packer.
- `f32_to_f16` is deterministic round-to-nearest-even in every DWT and quant
  shader; `f16_to_f32` is exact. Vulkan and OpenGL use software fp16 code; the
  AMD Direct3D path uses hardware `f32tof16` with a deterministic RNE fix and
  fallback. `analyze` uses the shared deterministic polynomial `log2_det` on
  CPU, GLSL, and HLSL instead of the GPU transcendental `log2`. Ratio division
  uses the same corrected operations as the CPU reference. Input plane buffers
  are padded to 16 bytes and zero-filled so byte-addressed SSBO loads stay in
  bounds on every backend.
- Canonical GLSL is `shaders/vk_*.comp`; `shaders/gl_full_*.comp` is generated
  from it, and `shaders/d3d_full_*.hlsl` is the D3D11 counterpart. Embedded
  binaries are `src/vk_*.spv` and `src/full_*.dxbc`.
- Rebuild and verify artifacts with:

```sh
python tools/build_shaders.py
python tools/build_shaders.py --check
```

`shaders/manifest.txt` records SHA-256 hashes for every source and embedded
binary. `tests/shader_artifacts.rs` checks the manifest, checks that generated
OpenGL sources match the canonical transform, checks SPIR-V/DXBC magic, and
(when Python plus `glslangValidator`/`fxc` are available) recompiles everything
and compares byte-for-byte.

## Compatibility and fallbacks

- Vulkan: Vulkan 1.0 compute, no optional extensions or subgroups. On the
  AN515 target there is no hardware Vulkan ICD; lavapipe is its Vulkan device
  (`allow_software` is accepted for Vulkan by `clip_raw`).
- Direct3D 11: feature level 11_0 / `cs_5_0`, eight UAV slots, structured
  buffers. Non-AMD adapters load embedded DXBC; AMD compiles the HLSL source
  with the `PYRO_AMD` fallback define. The TeraScale 2 path avoids its broken
  32-bit integer multiply, variable shifts, and groupshared packed fp16 stores
  with float-exact small products, branch byte packing, and a UAV DWT scratch.
- OpenGL 4.3: compute shaders require at least 14 shader-storage-buffer binding
  points. Device creation checks `GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS`; a
  context with fewer bindings gets a safe fallback to the bit-exact CPU
  pipeline inside `encode`/`encode_pair` instead of failing shader linking.
  The AN515 Radeon HD 6670 reports 8 bindings and uses this fallback.

## Using it

Nightly Rust (`portable_simd`). No third-party crates.

```sh
cargo build --release
cargo test
cargo run --release --example perf -- vulkan 1920 1080
PWCMP_RUNS=3 cargo run --release --example perf -- vulkan 1920 1080
PYRO_REQUIRE_BACKENDS=1 cargo test --release --test backend_parity
```

`perf` is the benchmark above. It also takes `cpu`, `opengl`, or `d3d11`, then
width and height. `PYRO_REQUIRE_BACKENDS=1` makes the backend parity test fail
instead of skipping a backend that cannot initialize. Verified on the AN515
target (Windows, Radeon HD 6670): Vulkan via lavapipe, Direct3D 11 on the GPU,
and OpenGL through its CPU fallback all matched CPU packet bytes, including
`encode_pair` (`PARITY ... OK (paired bytes 32768 + 32764)`).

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

The table is frame time for one synthetic picture on two desktop machines. It says nothing about image quality, decode, or a live stream. The upstream rows are PyroWave's own Vulkan encoder on the NVIDIA GPU. The Vulkan, Direct3D 11, and OpenGL rows run the full encode pipeline on the GPU; the CPU row runs it on the host. The Linux table is a historical 3 November 2026 snapshot and was not re-measured here. OpenGL 4.3 and Direct3D 11 are there for older GPUs; the cards timed here are a 2060 SUPER and a 3060. MIT license.
