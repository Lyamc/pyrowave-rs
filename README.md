# pyrowave-rs

A Rust reimplementation of the existing (and very good) [PyroWave](https://github.com/Themaister/pyrowave) encoder.

This was not just a "write it in Rust" exercise. It also targets a crappy machine with a crappy GPU that cannot run what the Vulkan version needs, but can still use the Direct3D 11 and OpenGL backends here.

## Benchmarks

Synthetic 4:2:0 frame, release builds with `-C target-feature=+fma`, 200+ frames per run. Latency is average frame time in ms. CPU/RAM/GPU/VRAM columns are at 1920x1080: CPU % is total-machine process CPU usage (all logical cores = 100%), RAM is peak process memory, GPU % is average busy utilization, and VRAM is peak dedicated GPU memory.

### Great machine: HYTE (i9-13900K, 32 threads, RTX 3060)

| Backend | 720p ms | 1080p ms | CPU % | RAM MB | GPU % | VRAM MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyroWave (upstream Vulkan) | 0.48 | 0.79 | 1.1 | 194.1 | 24.5 | 86.1 |
| Vulkan | 1.11 | 1.52 | 3.1 | 79.6 | 48.1 | 60.8 |
| Direct3D 11 | 1.16 | 1.56 | 3.6 | 68.5 | 48.0 | 98.2 |
| OpenGL 4.3 | 2.05 | 2.48 | 5.9 | 192.0 | 49.1 | 72.4 |
| CPU | 14.45 | 32.44 | 3.1 | 51.0 | 0 | 0 |

### Good machine: nixos-o11d (i5-14400, 16 threads, RTX 2060 SUPER)

| Backend | 720p ms | 1080p ms | CPU % | RAM MB | GPU % | VRAM MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyroWave (upstream Vulkan) | 0.51 | 0.95 | 2.0 | 286.9 | 68.5 | 67.0 |
| Vulkan | 0.80 | 1.51 | 6.1 | 197.2 | 76.3 | 60.0 |
| OpenGL 4.3 | 1.00 | 1.81 | 6.2 | 305.5 | 76.5 | 71.0 |
| CPU | 16.72 | 36.85 | 6.2 | 46.8 | 0 | 0 |

### Poor machine: NITRO-AN515-53 (Ryzen 9 5950X, 32 threads, Radeon HD 6670)

| Backend | 720p ms | 1080p ms | CPU % | RAM MB | GPU % | VRAM MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PyroWave (upstream Vulkan) | n/a | n/a | n/a | n/a | n/a | n/a |
| Direct3D 11 | 15.42 | 32.95 | 0.04 | 71.7 | n/a | n/a |
| OpenGL 4.3 | 33.75 | 76.96 | 3.1 | 70.1 | 0 | 0 |
| CPU | 33.80 | 76.99 | 3.1 | 49.3 | 0 | 0 |

- GPU backends synchronize per frame, so they still use about one CPU core (OpenGL's driver uses up to about two); the poor machine's legacy Direct3D 11 driver sleeps instead (0.04%). Also, HYTE GPU numbers were measured as-is while ComfyUI was using about 98% of the GPU.
- PyroWave rows are the upstream Themaister/pyrowave `a0d2e71` Vulkan build; it cannot run on the poor machine's GPU.
- The poor machine's legacy WDDM 1.3 driver exposes no GPU performance counters and ADL Overdrive is unsupported, so its Direct3D GPU usage/VRAM are unavailable. Its OpenGL driver exposes only 8 SSBO bindings, so OpenGL uses the CPU fallback.
