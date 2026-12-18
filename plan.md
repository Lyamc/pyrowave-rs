# pyrowave-rs

One bit-exact PyroWave encoder with four backends: CPU (`src/rdo.rs`), Direct3D 11
feature level 11_0 `cs_5_0`, OpenGL 4.3 compute, and Vulkan 1.0 compute. No
third-party crates.

## Current architecture

- `src/full.rs` builds the shared CPU-side plan and GPU tables (band layout,
  clusters, blocks, quant LUT, DWT jobs) used by every GPU backend.
- Vulkan, Direct3D 11, and OpenGL run the complete pipeline on the GPU:
  DWT -> quant -> analyze -> finalize -> resolve -> pack.
- `src/rdo.rs` is the CPU reference pipeline and the OpenGL fallback when a
  context exposes fewer than 14 shader-storage-buffer bindings.
- Shader sources are `shaders/vk_*.comp` (canonical GLSL), generated
  `shaders/gl_full_*.comp`, and `shaders/d3d_full_*.hlsl`. Embedded binaries are
  `src/vk_*.spv` and `src/full_*.dxbc`.

## Exactness contract

- Packet bytes are bit-identical across CPU and every available GPU backend.
- `rdo_dwt::forward_level_into` keeps the shipped lift order: `f32x2` pairs,
  fp16 rounding at the shared store, and contracted `f32::mul_add`/FMA. Do not
  widen or reorder that lift. Runtime-detected F16C pair conversion and AVX
  8-wide quant error accumulation are guarded fast paths with scalar fallbacks;
  they preserve the same per-lane operation order, and the SWAR quant payload
  bit transpose matches the scalar bit loop. Unit tests cover those paths.
- `f32_to_f16` is deterministic round-to-nearest-even in every DWT and quant
  shader; `f16_to_f32` is exact on both sides. Vulkan and OpenGL use software
  fp16 code; AMD Direct3D uses hardware `f32tof16` with a deterministic RNE
  fix/fallback. `analyze` uses the deterministic polynomial `log2_det` shared
  by CPU, GLSL, and HLSL; it does not call the GPU transcendental `log2`.
  Division in the quant/analyze/ratio paths uses the same corrected operations
  as the CPU path. Input plane buffers are padded to 16 bytes and zero-filled
  so byte-addressed SSBO word loads stay in bounds on every backend.
- `tests/backend_parity.rs` compares CPU packet bytes, packet counts,
  multi-frame sequences, target/size changes, chroma modes, and `encode_pair`
  against every GPU backend that initializes on the machine.
- `tests/shader_artifacts.rs` validates the shader manifest, generated OpenGL
  sources, and embedded SPIR-V/DXBC blobs; with Python plus
  `glslangValidator`/`fxc` it also checks a clean recompile byte-for-byte.

## Shader build

Rebuild all generated OpenGL sources and embedded binaries with:

```sh
python tools/build_shaders.py
python tools/build_shaders.py --check
```

The script uses `glslangValidator` for Vulkan SPIR-V and `fxc` for `cs_5_0`
DXBC, and updates `shaders/manifest.txt`. Do not edit generated `gl_full_*.comp`
files by hand; edit the canonical `vk_*.comp` source instead.

## Hardware and fallbacks

- Vulkan: Vulkan 1.0 compute, no optional extensions.
- Direct3D 11: feature level 11_0, `cs_5_0`, 8 UAV slots, structured buffers.
  AMD compiles HLSL with `PYRO_AMD`; on TeraScale 2 it uses float-exact small
  integer products, branch byte packing, and a UAV DWT scratch to avoid broken
  integer multiply, variable shifts, and groupshared packed fp16 stores.
- OpenGL 4.3: compute shaders and at least 14 SSBO binding points; capability is
  checked at device creation. Fewer bindings selects the CPU fallback inside
  the OpenGL backend instead of failing shader linking. The AN515 Radeon HD
  6670 reports 8 bindings, so OpenGL uses that fallback there.
- AN515 verification (Windows, Radeon HD 6670, no hardware Vulkan ICD): Vulkan
  runs on lavapipe, Direct3D 11 runs the full GPU pipeline, and OpenGL uses the
  CPU fallback. All three pass `PYRO_REQUIRE_BACKENDS=1 cargo test --release
  --test backend_parity`, including `encode_pair`.
