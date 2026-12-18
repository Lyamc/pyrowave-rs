//! Shader sources, generated OpenGL sources, and embedded SPIR-V/DXBC blobs are
//! checked against `shaders/manifest.txt` and the canonical `vk_*.comp` files.
//! If Python plus glslangValidator/fxc are available, a clean recompilation is
//! also compared byte-for-byte with the checked-in artifacts.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;

const STAGES: [&str; 6] = ["dwt", "quant", "analyze", "finalize", "resolve", "pack"];

fn sha256(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut a = h;
        for i in 0..64 {
            let s1 = a[4].rotate_right(6) ^ a[4].rotate_right(11) ^ a[4].rotate_right(25);
            let ch = (a[4] & a[5]) ^ (!a[4] & a[6]);
            let t1 = a[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a[0].rotate_right(2) ^ a[0].rotate_right(13) ^ a[0].rotate_right(22);
            let maj = (a[0] & a[1]) ^ (a[0] & a[2]) ^ (a[1] & a[2]);
            let t2 = s0.wrapping_add(maj);
            a[7] = a[6];
            a[6] = a[5];
            a[5] = a[4];
            a[4] = a[3].wrapping_add(t1);
            a[3] = a[2];
            a[2] = a[1];
            a[1] = a[0];
            a[0] = t1.wrapping_add(t2);
        }
        for i in 0..8 {
            h[i] = h[i].wrapping_add(a[i]);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

fn transform_glsl(src: &str) -> String {
    let mut out = String::new();
    for (i, line) in src.lines().enumerate() {
        let line = if i == 0 {
            line.replacen("#version 450", "#version 430", 1)
        } else if let Some(rest) = line.strip_prefix("layout(set = 0, binding = ") {
            if let Some(open) = rest.find(')') {
                let num = &rest[..open];
                let after = &rest[open + 1..];
                if after.starts_with(" readonly buffer") {
                    format!("layout(std430, binding = {num}){after}")
                } else if after.starts_with(" buffer") {
                    format!("layout(std430, binding = {num}){after}")
                } else {
                    line.to_string()
                }
            } else {
                line.to_string()
            }
        } else if let Some(rest) = line.strip_prefix("layout(push_constant) uniform") {
            format!("layout(std140, binding = 0) uniform{rest}")
        } else {
            line.to_string()
        };
        out.push_str(&line);
        out.push('\n');
    }
    out
}

#[test]
fn shader_sources_artifacts_and_manifest_are_reproducible() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest = fs::read_to_string(root.join("shaders/manifest.txt")).expect("shader manifest");
    let mut entries = BTreeMap::new();
    for line in manifest.lines() {
        let mut parts = line.split_whitespace();
        let hash = parts.next().expect("manifest hash").to_string();
        let path = parts.next().expect("manifest path").to_string();
        entries.insert(path, hash);
    }
    for stage in STAGES {
        let vk_path = format!("shaders/vk_{stage}.comp");
        let gl_path = format!("shaders/gl_full_{stage}.comp");
        let hlsl_path = format!("shaders/d3d_full_{stage}.hlsl");
        let spv_path = format!("src/vk_{stage}.spv");
        let dxbc_path = format!("src/full_{stage}.dxbc");
        for path in [&vk_path, &gl_path, &hlsl_path, &spv_path, &dxbc_path] {
            let want = entries.get(path).unwrap_or_else(|| panic!("manifest missing {path}"));
            let bytes = fs::read(root.join(path)).unwrap_or_else(|e| panic!("missing {path}: {e}"));
            let got = sha256(&bytes);
            assert_eq!(&got, want, "shader drift for {path}; run tools/build_shaders.py");
        }
        let vk = fs::read_to_string(root.join(&vk_path)).unwrap();
        let gl = fs::read_to_string(root.join(&gl_path)).unwrap();
        assert_eq!(
            transform_glsl(&vk),
            gl,
            "{gl_path} is not generated from {vk_path}; run tools/build_shaders.py"
        );
        let spv = fs::read(root.join(&spv_path)).unwrap();
        assert_eq!(&spv[..4], &[0x03, 0x02, 0x23, 0x07], "{spv_path} is not SPIR-V");
        let dxbc = fs::read(root.join(&dxbc_path)).unwrap();
        assert_eq!(&dxbc[..4], b"DXBC", "{dxbc_path} is not DXBC");
    }

    // Optional full compiler reproduction check. Missing Python or a shader
    // compiler is an environment skip; a compiler mismatch or stale output fails.
    let script = root.join("tools/build_shaders.py");
    for program in ["python", "python3"] {
        match Command::new(program).arg(&script).arg("--check").output() {
            Ok(output) => {
                if output.status.success() {
                    eprintln!("{}", String::from_utf8_lossy(&output.stdout).trim());
                    return;
                }
                let stderr = String::from_utf8_lossy(&output.stderr);
                if stderr.contains("not found") {
                    eprintln!("SKIP shader recompile check: {stderr}");
                    return;
                }
                panic!("shader recompile check failed:\n{stderr}");
            }
            Err(_) => continue,
        }
    }
    eprintln!("SKIP shader recompile check: no python");
}
