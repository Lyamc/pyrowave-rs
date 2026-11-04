# pyrowave-rs

This is a Rust rewrite of [PyroWave](https://github.com/Themaister/pyrowave), with added OpenGL and DirectX backends for ancient GPUs.

CPU (`std::simd`), Direct3D 11 `cs_5_0`, OpenGL 4.3 compute, and Vulkan share one packetizer. GPU backends dispatch the wavelet. Quant, analyze, resolve, and RDO pack stay on the CPU path in `src/rdo.rs`.

Packet bytes match across those backends. `Encoder::encode_pair` matches two `Encoder::encode_target` calls, including sequence numbers.

No third-party crates. Requires nightly Rust (`portable_simd`). MIT. `publish = false`.

`cargo build --release` writes three artifacts:

| File | Role |
| --- | --- |
| `target/release/libpyrowave_rs.so` | Shared library (`pyrowave_rs.dll` on Windows). |
| `target/release/libpyrowave_rs.a` | Static archive. |
| `target/release/pyrowave` | Example encoder/decoder. |

The C API is `include/pyrowave_rs.h`. Link with `-lpyrowave_rs`. `pyrowave_rs_last_error` is thread-local. One encoder handle is not safe to use from two threads at once. The decoder reads a packetized frame on the CPU and writes 8-bit planes.

```sh
pyrowave encode <cpu|d3d11|opengl|vulkan> <in.i420> <width> <height> <fps_num> <fps_den> <out.pwv>
pyrowave decode <in.pwv> <out.i420>
```

`encode` reads planar 8-bit 4:2:0 and writes a PWV1 file. `decode` writes planar 8-bit 4:2:0. `dist/` holds the Linux x86_64 release copies: `libpyrowave_rs.so`, `libpyrowave_rs.a`, `pyrowave`, and `pyrowave_rs.h`.

## Build

```sh
cargo test
cargo run --release --example clip_raw -- cpu clip.i420 1920 1080 72 24 1 out.raw
cargo run --release --example perf -- cpu 1280 720
```

On NixOS, `nix-shell` puts `vulkan-loader` and `libglvnd` on the library path. The encoder prefers an NVIDIA device when that ICD is visible. Lavapipe stays available when `VK_DRIVER_FILES` is unset, because the crate publishes `/run/opengl-driver/share/vulkan/icd.d`.

```sh
nix-shell
# lavapipe only:
# VK_DRIVER_FILES=/run/opengl-driver/share/vulkan/icd.d/lvp_icd.x86_64.json
```

## Encode

Input is 8-bit planar YUV, `Chroma::Yuv420` or `Chroma::Yuv444`. Width and height are even and non-zero for 4:2:0.

```rust
use pyrowave_rs::{Backend, Chroma, CreateInfo, Encoder, YuvFrame};

let mut enc = Encoder::create(CreateInfo {
    backend: Backend::Cpu,
    allow_software: false,
})?;
let target = Encoder::default_target(width, height);
enc.encode_target(
    &YuvFrame { width, height, chroma: Chroma::Yuv420, y, u, v },
    target,
)?;
let mut bits = vec![0u8; target as usize];
let packets = enc.packetize(bits.len(), &mut bits)?;
```

`default_target` is `W * H * 3 / 16`, at least 32768, rounded down to a multiple of 4. That budget includes the 8-byte sequence header. `encode` uses it. `encode_target` takes a caller-chosen budget. A zero budget returns an error.

`encode_pair` fills the next frame in the other scratch slot. On a GPU backend it submits that frame's first wavelet level, packs the current frame, then finishes the pyramid and packs the next frame. `packetize_previous` writes the first frame. `packetize` writes the second. `encode_target` still returns the frame it was given.

`allow_software` lets D3D11 accept WARP and OpenGL accept llvmpipe, softpipe, and SwiftShader. Default devices stay on hardware. Vulkan can use lavapipe when software devices are allowed. `Encoder::device_name` is the renderer or adapter name. It is empty on CPU.

## PWV1 file

`clip_raw` writes one 24-byte `PWV1` header (`pwv1_header`: limited-range BT.709 4:2:0, left chroma siting, 8-bit), then each frame as a little-endian byte count and one packetized frame. `pwv1_one_frame` builds the same layout for a single frame.

```text
clip_raw <cpu|d3d11|opengl|vulkan> <i420> <width> <height> <frames> <fps_num> <fps_den> <out.raw>
```

The raw input is planar 4:2:0: `Y` (`W*H`), then `U` and `V` (`W*H/4` each). Pairs of frames go through `encode_pair`. A trailing frame uses `encode_target`.

## Examples

| Example | What it does |
| --- | --- |
| `clip_raw` | Encode a raw 4:2:0 file to a PWV1 sequence. |
| `perf` | Wall time for encode, packet count, and packetize. Synthetic I420, 20 warmup frames, then at least 200 frames and 5 seconds. |
| `same_rdo` | Packet-compare every Rust backend on one synthetic 4:2:0 frame. On Windows it can also compare the original `libpyrowave-shared-1.dll`. |

`perf` takes `cpu`, `d3d11`, `opengl`, or `vulkan`, then width and height. Default size is 1280×720.

## Tests

`cargo test` covers CPU encode, the SIMD wavelet, RDO, D3D11 submission, backend selection, and packet match across backends. Vulkan matches the CPU packet or returns the loader error. D3D11 and OpenGL call the real device constructors.
