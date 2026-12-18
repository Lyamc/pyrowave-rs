#!/usr/bin/env python3
"""Generate OpenGL shader sources and rebuild embedded Shader artifacts.

Canonical GLSL sources live in shaders/vk_*.comp. OpenGL sources are derived
mechanically into shaders/gl_full_*.comp so the algorithm cannot drift between
the Vulkan and OpenGL paths. D3D11 HLSL is compiled to DXBC with fxc.

Usage:
  tools/build_shaders.py          rebuild gl sources, spv/dxbc and manifest
  tools/build_shaders.py --check  verify everything matches without writing
"""
from __future__ import annotations

import hashlib
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHADERS = ROOT / "shaders"
SRC = ROOT / "src"
MANIFEST = SHADERS / "manifest.txt"

VK_STAGES = ["dwt", "quant", "analyze", "finalize", "resolve", "pack"]
D3D_STAGES = ["dwt", "quant", "analyze", "finalize", "resolve", "pack"]


def find_tool(env: str, names: list[str], extra: list[str] | None = None) -> str:
    value = os.environ.get(env)
    if value and pathlib.Path(value).is_file():
        return value
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    for path in extra or []:
        if pathlib.Path(path).is_file():
            return path
    # Windows SDK fxc locations
    kits = pathlib.Path(r"C:\Program Files (x86)\Windows Kits\10\bin")
    if kits.is_dir():
        for version in sorted((p for p in kits.iterdir() if p.is_dir()), reverse=True):
            for arch in ("x64", "x86", "arm64"):
                candidate = version / arch / "fxc.exe"
                if candidate.is_file():
                    return str(candidate)
    return ""


def transform_glsl(src: str) -> str:
    src = src.replace("#version 450", "#version 430", 1)
    src = re.sub(
        r"layout\(set = 0, binding = (\d+)\) readonly buffer",
        r"layout(std430, binding = \1) readonly buffer",
        src,
    )
    src = re.sub(
        r"layout\(set = 0, binding = (\d+)\) buffer",
        r"layout(std430, binding = \1) buffer",
        src,
    )
    src = src.replace("layout(push_constant) uniform", "layout(std140, binding = 0) uniform")
    if "layout(set =" in src or "push_constant" in src:
        raise RuntimeError("unconverted Vulkan layout syntax remains")
    return src


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compile_to_bytes(cmd: list[str], out_path: pathlib.Path, cwd: pathlib.Path) -> bytes:
    if out_path.exists():
        out_path.unlink()
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stdout}\n{proc.stderr}")
    if not out_path.is_file():
        raise RuntimeError(f"compiler did not write {out_path}")
    data = out_path.read_bytes()
    out_path.unlink()
    return data


def main() -> int:
    check = "--check" in sys.argv[1:]
    glslang = find_tool(
        "GLSLANG_VALIDATOR",
        ["glslangValidator", "glslangValidator.exe"],
        [
            r"C:\msys64\mingw64\bin\glslangValidator.exe",
            r"C:\msys64\clang64\bin\glslangValidator.exe",
            "/usr/bin/glslangValidator",
        ],
    )
    fxc = find_tool(
        "FXC",
        ["fxc", "fxc.exe"],
        [r"C:\msys64\mingw64\bin\fxc.exe"],
    )
    if not glslang:
        raise RuntimeError("glslangValidator not found (set GLSLANG_VALIDATOR)")
    if not fxc:
        raise RuntimeError("fxc not found (set FXC)")

    errors: list[str] = []

    # 1. Regenerate GLSL from canonical Vulkan sources.
    for stage in VK_STAGES:
        src_path = SHADERS / f"vk_{stage}.comp"
        dst_path = SHADERS / f"gl_full_{stage}.comp"
        expected = transform_glsl(src_path.read_text(encoding="utf-8")).encode("utf-8")
        actual = dst_path.read_bytes() if dst_path.exists() else None
        if actual != expected:
            if check:
                errors.append(f"{dst_path.relative_to(ROOT)} is stale; run tools/build_shaders.py")
            else:
                dst_path.write_bytes(expected)

    # 2. Rebuild embedded artifacts.
    files: dict[pathlib.Path, bytes] = {}
    for stage in VK_STAGES:
        src_path = SHADERS / f"vk_{stage}.comp"
        dst_path = SRC / f"vk_{stage}.spv"
        cmd = [
            glslang,
            "-V",
            "--target-env",
            "vulkan1.0",
            f"shaders/vk_{stage}.comp",
            "-o",
            str(pathlib.Path(tempfile.gettempdir()) / f"pw_{stage}.spv"),
        ]
        out = pathlib.Path(tempfile.gettempdir()) / f"pw_{stage}.spv"
        data = compile_to_bytes(cmd, out, ROOT)
        actual = dst_path.read_bytes() if dst_path.exists() else None
        if actual != data:
            if check:
                errors.append(f"{dst_path.relative_to(ROOT)} does not match source")
            else:
                dst_path.write_bytes(data)
        files[src_path.relative_to(ROOT)] = src_path.read_bytes()
        files[dst_path.relative_to(ROOT)] = data

    for stage in D3D_STAGES:
        src_path = SHADERS / f"d3d_full_{stage}.hlsl"
        dst_path = SRC / f"full_{stage}.dxbc"
        out = pathlib.Path(tempfile.gettempdir()) / f"pw_full_{stage}.dxbc"
        cmd = [
            fxc,
            "/nologo",
            "/T",
            "cs_5_0",
            "/E",
            "main",
            "/O3",
            "/Ges",
            "/Gis",
            "/WX",
            f"shaders/d3d_full_{stage}.hlsl",
            "/Fo",
            str(out),
        ]
        data = compile_to_bytes(cmd, out, ROOT)
        actual = dst_path.read_bytes() if dst_path.exists() else None
        if actual != data:
            if check:
                errors.append(f"{dst_path.relative_to(ROOT)} does not match source")
            else:
                dst_path.write_bytes(data)
        files[src_path.relative_to(ROOT)] = src_path.read_bytes()
        files[dst_path.relative_to(ROOT)] = data

    # Generated GLSL sources belong in the manifest too.
    for stage in VK_STAGES:
        path = SHADERS / f"gl_full_{stage}.comp"
        files[path.relative_to(ROOT)] = path.read_bytes()

    manifest_lines = []
    for path in sorted(files):
        manifest_lines.append(f"{sha256(files[path])}  {path.as_posix()}")
    manifest_data = ("\n".join(manifest_lines) + "\n").encode("utf-8")
    if MANIFEST.exists():
        actual_manifest = MANIFEST.read_bytes()
    else:
        actual_manifest = None
    if actual_manifest != manifest_data:
        if check:
            errors.append("shaders/manifest.txt is stale; run tools/build_shaders.py")
        else:
            MANIFEST.write_bytes(manifest_data)

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"shaders: {len(VK_STAGES)} SPIR-V, {len(D3D_STAGES)} DXBC, {len(files)} files verified")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
