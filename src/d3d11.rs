//! Direct3D 11 backend. Device creation loads `d3d11.dll` and calls
//! `D3D11CreateDevice` with feature level 11_0 only. The full encode pipeline
//! runs on the GPU as subgroup-free `cs_5_0` shaders (precompiled DXBC for
//! non-AMD adapters, compiled from HLSL with the AMD fallback define on AMD).
//! WARP (vendor 0x1414 device 0x008C, or a name containing "warp" / "basic")
//! is rejected unless `allow_software` is set.

use crate::packet::FrameBits;
use crate::Chroma;

use std::ffi::CString;
use std::os::raw::{c_char, c_void};

/// `D3D_FEATURE_LEVEL_11_0`.
pub const FEATURE_LEVEL_11_0: u32 = 0xb000;
pub const SHADER_TARGET: &str = "cs_5_0";

const FULL_DWT_HLSL: &str = include_str!("../shaders/d3d_full_dwt.hlsl");
const FULL_QUANT_HLSL: &str = include_str!("../shaders/d3d_full_quant.hlsl");
const FULL_ANALYZE_HLSL: &str = include_str!("../shaders/d3d_full_analyze.hlsl");
const FULL_FINALIZE_HLSL: &str = include_str!("../shaders/d3d_full_finalize.hlsl");
const FULL_RESOLVE_HLSL: &str = include_str!("../shaders/d3d_full_resolve.hlsl");
const FULL_PACK_HLSL: &str = include_str!("../shaders/d3d_full_pack.hlsl");
const FULL_DWT_DXBC: &[u8] = include_bytes!("full_dwt.dxbc");
const FULL_QUANT_DXBC: &[u8] = include_bytes!("full_quant.dxbc");
const FULL_ANALYZE_DXBC: &[u8] = include_bytes!("full_analyze.dxbc");
const FULL_FINALIZE_DXBC: &[u8] = include_bytes!("full_finalize.dxbc");
const FULL_RESOLVE_DXBC: &[u8] = include_bytes!("full_resolve.dxbc");
const FULL_PACK_DXBC: &[u8] = include_bytes!("full_pack.dxbc");
const FULL_STAGE_DWT: usize = 0;
const FULL_STAGE_QUANT: usize = 1;
const FULL_STAGE_ANALYZE: usize = 2;
const FULL_STAGE_FINALIZE: usize = 3;
const FULL_STAGE_RESOLVE: usize = 4;
const FULL_STAGE_PACK: usize = 5;
const MISC_STRUCTURED: u32 = 0x40;

const D3D11_SDK_VERSION: u32 = 7;
const D3D_DRIVER_TYPE_UNKNOWN: u32 = 0;
const D3D_DRIVER_TYPE_HARDWARE: u32 = 1;
const D3DCOMPILE_ENABLE_STRICTNESS: u32 = 1 << 11;
const D3DCOMPILE_IEEE_STRICTNESS: u32 = 1 << 13;
const D3DCOMPILE_OPTIMIZATION_LEVEL3: u32 = 1 << 15;
const D3DCOMPILE_WARNINGS_ARE_ERRORS: u32 = 1 << 18;

pub fn embedded_shader_targets() -> &'static [&'static str] {
    const TARGETS: [&str; 6] = [SHADER_TARGET; 6];
    &TARGETS
}

pub fn is_warp_adapter(vendor_id: u32, device_id: u32, name: &str) -> bool {
    if vendor_id == 0x1414 && device_id == 0x008c {
        return true;
    }
    let lower = name.to_ascii_lowercase();
    lower.contains("warp") || lower.contains("basic")
}

/// True when this adapter must be skipped. WARP is accepted only with the flag.
pub fn warp_rejected(vendor_id: u32, device_id: u32, name: &str, allow_software: bool) -> bool {
    is_warp_adapter(vendor_id, device_id, name) && !allow_software
}

pub fn shader_sources_are_cs5() -> bool {
    let sources = [
        FULL_DWT_HLSL,
        FULL_QUANT_HLSL,
        FULL_ANALYZE_HLSL,
        FULL_FINALIZE_HLSL,
        FULL_RESOLVE_HLSL,
        FULL_PACK_HLSL,
    ];
    embedded_shader_targets().iter().all(|target| *target == SHADER_TARGET)
        && sources.iter().all(|src| src.contains("// cs_5_0") && !src.contains("cs_6_0"))
}

/// The embedded full-pipeline programs share one storage-buffer layout.
pub fn shader_layout_matches_ports() -> bool {
    FULL_DWT_HLSL.contains("ByteAddressBuffer planes_in : register(t0)")
        && FULL_DWT_HLSL.contains("RWStructuredBuffer<float> bands : register(u1)")
        && FULL_DWT_HLSL.contains("StructuredBuffer<DwtJob> jobs : register(t13)")
        && FULL_QUANT_HLSL.contains("RWStructuredBuffer<Sub> subs_buf : register(u3)")
        && FULL_QUANT_HLSL.contains("RWStructuredBuffer<uint> payload : register(u4)")
        && FULL_ANALYZE_HLSL.contains("RWStructuredBuffer<uint> savings : register(u5)")
        && FULL_ANALYZE_HLSL.contains("RWStructuredBuffer<RdoOp> ops_buf : register(u6)")
        && FULL_PACK_HLSL.contains("RWStructuredBuffer<uint> bitstream : register(u0)")
        && FULL_PACK_HLSL.contains("RWStructuredBuffer<uint> meta_out : register(u1)")
}

#[repr(C)]
struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

// IDXGIDevice
const IID_IDXGI_DEVICE: Guid = Guid {
    data1: 0x54ec77fa,
    data2: 0x1377,
    data3: 0x44e6,
    data4: [0x8c, 0x32, 0x88, 0xfd, 0x5f, 0x44, 0xc8, 0x4c],
};

struct Live {
    name: String,
    d3d11: *mut c_void,
    compiler: *mut c_void,
    device: *mut c_void,
    context: *mut c_void,
    full_shaders: [*mut c_void; 6],
}

pub struct Device {
    live: Box<Live>,
    full: std::cell::RefCell<Option<DxFull>>,
}

unsafe impl Send for Device {}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            if let Some(full) = self.full.borrow_mut().take() {
                free_dx_full(&full);
            }
            for shader in self.live.full_shaders {
                release(shader);
            }
            release(self.live.context);
            release(self.live.device);
            free_library(self.live.compiler);
            free_library(self.live.d3d11);
        }
    }
}

pub fn device_name(device: &Device) -> &str {
    &device.live.name
}

/// Load `d3d11.dll`, create a feature-level 11_0 device, and compile the
/// embedded DWT, quant, and pack shaders as `cs_5_0`.
pub fn create_device(allow_software: bool) -> Result<Device, String> {
    let levels = [FEATURE_LEVEL_11_0];
    unsafe { create_device_inner(allow_software, &levels) }
}

unsafe fn create_device_inner(allow_software: bool, levels: &[u32]) -> Result<Device, String> {
    let d3d11 = open_library("d3d11.dll").map_err(|detail| {
        format!(
            "D3D11 device create failed: {detail}; requested feature level {:#x} ({SHADER_TARGET})",
            levels[0]
        )
    })?;
    let create: CreateDevice = match lib_sym(d3d11, "D3D11CreateDevice") {
        Ok(f) => f,
        Err(err) => {
            free_library(d3d11);
            return Err(format!("D3D11 device create failed: {err}"));
        }
    };

    let mut device = std::ptr::null_mut();
    let mut context = std::ptr::null_mut();
    let mut got = 0u32;
    let adapter = preferred_adapter();
    let driver = if adapter.is_null() { D3D_DRIVER_TYPE_HARDWARE } else { D3D_DRIVER_TYPE_UNKNOWN };
    let hr = create(
        adapter,
        driver,
        std::ptr::null_mut(),
        // D3D11_CREATE_DEVICE_SINGLETHREADED. The encoder calls the device on one thread.
        1,
        levels.as_ptr(),
        levels.len() as u32,
        D3D11_SDK_VERSION,
        &mut device,
        &mut got,
        &mut context,
    );
    release(adapter);
    if hr < 0 || device.is_null() || context.is_null() || got < FEATURE_LEVEL_11_0 {
        release(context);
        release(device);
        free_library(d3d11);
        return Err(format!(
            "D3D11CreateDevice failed: hr={hr:#x} feature level {got:#x}, requested {:#x}",
            levels[0]
        ));
    }
    let _ = D3D_DRIVER_TYPE_UNKNOWN;

    let (vendor, device_id, name) = match adapter_identity(device) {
        Ok(v) => v,
        Err(err) => {
            release(context);
            release(device);
            free_library(d3d11);
            return Err(err);
        }
    };
    if warp_rejected(vendor, device_id, &name, allow_software) {
        release(context);
        release(device);
        free_library(d3d11);
        return Err(format!("D3D11 device create failed: WARP adapter rejected: {name}"));
    }

    let compiler = match open_library("d3dcompiler_47.dll") {
        Ok(h) => h,
        Err(err) => {
            release(context);
            release(device);
            free_library(d3d11);
            return Err(format!("D3D11 device create failed: {err}"));
        }
    };
    let compile: CompileFn = match lib_sym(compiler, "D3DCompile") {
        Ok(f) => f,
        Err(err) => {
            free_library(compiler);
            release(context);
            release(device);
            free_library(d3d11);
            return Err(format!("D3D11 device create failed: {err}"));
        }
    };
    let full_sources = [
        ("full_dwt", FULL_DWT_HLSL, FULL_DWT_DXBC),
        ("full_quant", FULL_QUANT_HLSL, FULL_QUANT_DXBC),
        ("full_analyze", FULL_ANALYZE_HLSL, FULL_ANALYZE_DXBC),
        ("full_finalize", FULL_FINALIZE_HLSL, FULL_FINALIZE_DXBC),
        ("full_resolve", FULL_RESOLVE_HLSL, FULL_RESOLVE_DXBC),
        ("full_pack", FULL_PACK_HLSL, FULL_PACK_DXBC),
    ];
    let mut full_shaders = [std::ptr::null_mut(); 6];
    for (i, (name, src, bytes)) in full_sources.iter().enumerate() {
        let built = if vendor == 0x1002 {
            let source = format!("#define PYRO_AMD 1\n{src}");
            compile_cs5(device, compile, name, &source)
        } else {
            create_cs_bytes(device, name, bytes)
        };
        match built {
            Ok(shader) => full_shaders[i] = shader,
            Err(err) => {
                for shader in full_shaders {
                    release(shader);
                }
                free_library(compiler);
                release(context);
                release(device);
                free_library(d3d11);
                return Err(format!("D3D11 device create failed: {err}"));
            }
        }
    }

    Ok(Device {
        live: Box::new(Live {
            name,
            d3d11,
            compiler,
            device,
            context,
            full_shaders,
        }),
        full: std::cell::RefCell::new(None),
    })
}

unsafe fn preferred_adapter() -> *mut c_void {
    let dxgi = match open_library("dxgi.dll") {
        Ok(handle) => handle,
        Err(_) => return std::ptr::null_mut(),
    };
    type CreateFactory = unsafe extern "system" fn(*const Guid, *mut *mut c_void) -> i32;
    let create: CreateFactory = match lib_sym(dxgi, "CreateDXGIFactory1") {
        Ok(f) => f,
        Err(_) => return std::ptr::null_mut(),
    };
    let iid = Guid {
        data1: 0x770a_ae78,
        data2: 0xf26f,
        data3: 0x4dba,
        data4: [0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87],
    };
    let mut factory = std::ptr::null_mut();
    if create(&iid, &mut factory) < 0 || factory.is_null() {
        return std::ptr::null_mut();
    }
    type EnumAdapters = unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32;
    type GetDesc = unsafe extern "system" fn(*mut c_void, *mut AdDesc) -> i32;
    let enum_adapters: EnumAdapters = vslot(factory, 7);
    let mut chosen = std::ptr::null_mut();
    let mut index = 0u32;
    loop {
        let mut adapter = std::ptr::null_mut();
        if enum_adapters(factory, index, &mut adapter) < 0 || adapter.is_null() {
            break;
        }
        let get_desc: GetDesc = vslot(adapter, 8);
        let mut desc = std::mem::zeroed::<AdDesc>();
        let hr = get_desc(adapter, &mut desc);
        if hr >= 0 && desc.vendor == 0x10de {
            chosen = adapter;
            break;
        }
        release(adapter);
        index += 1;
        if index > 16 {
            break;
        }
    }
    release(factory);
    let _ = dxgi;
    chosen
}

#[repr(C)]
struct AdDesc {
    description: [u16; 128],
    vendor: u32,
    device: u32,
    subsys: u32,
    revision: u32,
    dedicated_video: usize,
    dedicated_system: usize,
    shared_system: usize,
    luid_low: u32,
    luid_high: i32,
}

/// Dispatch the full cs_5_0 pipeline on this device.
pub fn encode(
    device: &Device,
    _scratch: &mut crate::rdo::Scratch,
    y: &[u8],
    u: &[u8],
    v: &[u8],
    width: u32,
    height: u32,
    chroma: Chroma,
    target: u32,
    sequence: u32,
) -> Result<FrameBits, String> {
    unsafe { encode_full_dx(device, y, u, v, width, height, chroma, target, sequence) }
        .map_err(|err| format!("D3D11 encode failed: {err}"))
}

pub fn encode_pair(
    device: &Device,
    _slot0: &mut crate::rdo::Scratch,
    _slot1: &mut crate::rdo::Scratch,
    y0: &[u8],
    u0: &[u8],
    v0: &[u8],
    y1: &[u8],
    u1: &[u8],
    v1: &[u8],
    width: u32,
    height: u32,
    chroma: Chroma,
    target: u32,
    seq0: u32,
    seq1: u32,
) -> Result<(FrameBits, FrameBits), String> {
    let first = unsafe { encode_full_dx(device, y0, u0, v0, width, height, chroma, target, seq0) }
        .map_err(|err| format!("D3D11 encode failed: {err}"))?;
    let second = unsafe { encode_full_dx(device, y1, u1, v1, width, height, chroma, target, seq1) }
        .map_err(|err| format!("D3D11 encode failed: {err}"))?;
    Ok((first, second))
}

struct DxFull {
    plan: crate::full::Plan,
    planes: GpuBuf,
    bands: GpuBuf,
    band_infos: GpuBuf,
    subs: GpuBuf,
    payload: GpuBuf,
    savings: GpuBuf,
    ops: GpuBuf,
    quant: GpuBuf,
    blocks: GpuBuf,
    bitstream: GpuBuf,
    meta: GpuBuf,
    byte_lut: GpuBuf,
    clusters: GpuBuf,
    dwt_jobs: GpuBuf,
    dwt_scratch: GpuBuf,
    planes_up: *mut c_void,
    meta_stage: *mut c_void,
    dwt_cbs: Vec<GpuBuf>,
    quant_cb: GpuBuf,
    analyze_cb: GpuBuf,
    resolve_cb: GpuBuf,
    pack_cb: GpuBuf,
    zero_buf: Vec<u8>,
    meta_bytes_buf: Vec<u8>,
    meta_words_buf: Vec<u32>,
}

#[repr(C)]
struct DxFullDwtPush {
    level: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
struct DxFullQuantPush {
    stride_words: u32,
    total8: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
struct DxFullAnalyzePush {
    count32: u32,
    per_sub: u32,
    shamt: u32,
    aligned: u32,
    epoch: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
struct DxFullResolvePush {
    target_words: i32,
    per_sub: u32,
    count32: u32,
    epoch: u32,
}

#[repr(C)]
struct DxFullPackPush {
    sequence: u32,
    count32: u32,
    payload_bytes: u32,
    max_words: u32,
}

unsafe fn destroy_gpu_buf_ref(b: &GpuBuf) {
    release(b.uav);
    release(b.srv);
    release(b.staging);
    release(b.buffer);
}

unsafe fn free_dx_full(full: &DxFull) {
    release(full.planes_up);
    release(full.meta_stage);
    for b in [
        &full.planes, &full.bands, &full.band_infos, &full.subs, &full.payload,
        &full.savings, &full.ops, &full.quant, &full.blocks, &full.bitstream,
        &full.meta, &full.byte_lut, &full.clusters, &full.dwt_jobs, &full.dwt_scratch,
        &full.quant_cb, &full.analyze_cb, &full.resolve_cb, &full.pack_cb,
    ] {
        destroy_gpu_buf_ref(b);
    }
    for b in &full.dwt_cbs {
        destroy_gpu_buf_ref(b);
    }
}

unsafe fn make_struct_srv(device: *mut c_void, resource: *mut c_void, elems: u32) -> Result<*mut c_void, String> {
    let desc = SrvDesc {
        format: 0,
        dimension: SRV_DIM_BUFFER,
        a: 0,
        b: elems,
        c: 0,
        d: 0,
    };
    make_srv(device, resource, &desc)
}

unsafe fn make_struct_uav(device: *mut c_void, resource: *mut c_void, elems: u32) -> Result<*mut c_void, String> {
    let desc = UavDesc {
        format: 0,
        dimension: UAV_DIM_BUFFER,
        a: 0,
        b: elems,
        c: 0,
    };
    make_uav(device, resource, &desc)
}

unsafe fn make_struct_buf(
    device: *mut c_void,
    ctx: *mut c_void,
    bytes: usize,
    elem: usize,
    want_srv: bool,
    want_uav: bool,
    data: Option<&[u8]>,
) -> Result<GpuBuf, String> {
    let size = align16(bytes);
    let elems = (size / elem) as u32;
    let mut bind = 0u32;
    if want_srv {
        bind |= BIND_SHADER_RESOURCE;
    }
    if want_uav {
        bind |= BIND_UNORDERED_ACCESS;
    }
    let buffer = create_buffer_strided(device, size, USAGE_DEFAULT, bind, 0, MISC_STRUCTURED, elem as u32)?;
    if let Some(bytes) = data {
        let mut padded = bytes.to_vec();
        padded.resize(size, 0);
        update_whole(ctx, buffer, &padded);
    }
    let mut srv = std::ptr::null_mut();
    if want_srv {
        match make_struct_srv(device, buffer, elems) {
            Ok(v) => srv = v,
            Err(err) => {
                release(buffer);
                return Err(err);
            }
        }
    }
    let mut uav = std::ptr::null_mut();
    if want_uav {
        match make_struct_uav(device, buffer, elems) {
            Ok(v) => uav = v,
            Err(err) => {
                release(srv);
                release(buffer);
                return Err(err);
            }
        }
    }
    Ok(GpuBuf { buffer, uav, srv, bytes: size, staging: std::ptr::null_mut() })
}

unsafe fn make_raw_planes_buf(device: *mut c_void, bytes: usize) -> Result<GpuBuf, String> {
    let size = align16(bytes);
    let buffer = create_buffer(device, size, USAGE_DEFAULT, BIND_SHADER_RESOURCE, 0, MISC_RAW)?;
    let srv = match make_srv_raw(device, buffer, (size / 4) as u32) {
        Ok(v) => v,
        Err(err) => {
            release(buffer);
            return Err(err);
        }
    };
    Ok(GpuBuf { buffer, uav: std::ptr::null_mut(), srv, bytes: size, staging: std::ptr::null_mut() })
}

unsafe fn make_zero_cb(device: *mut c_void, ctx: *mut c_void, bytes: usize) -> Result<GpuBuf, String> {
    let size = align16(bytes);
    let zeros = vec![0u8; size];
    let cb = create_cb_bytes(device, &zeros)?;
    update_whole(ctx, cb.buffer, &zeros);
    Ok(cb)
}

unsafe fn update_cb<T>(ctx: *mut c_void, cb: &GpuBuf, value: &T) {
    let bytes = std::slice::from_raw_parts(value as *const T as *const u8, std::mem::size_of::<T>());
    update_whole(ctx, cb.buffer, bytes);
}

unsafe fn prepare_dx_full(
    device: &Device,
    width: u32,
    height: u32,
    chroma_444: bool,
    cw: u32,
    ch: u32,
) -> Result<DxFull, String> {
    let dev = device.live.device;
    let ctx = device.live.context;
    let plan = crate::full::build_plan(width, height, chroma_444, cw, ch)?;
    let savings_bytes = crate::full::SAVINGS_WORDS * 4;
    let quant_bytes = plan.count32 * 4;
    let ops_bytes = plan.ops_entries * 8;
    let payload_bytes = plan.total8 * crate::full::PAYLOAD_STRIDE_BYTES;
    let bands_bytes = plan.total_floats * 4;
    let bitstream_bytes = plan.bitstream_words * 4;

    let planes = make_raw_planes_buf(dev, plan.in_bytes)?;
    let planes_up = create_upload(dev, planes.bytes)?;
    let bands = make_struct_buf(dev, ctx, bands_bytes, 4, true, true, None)?;
    let band_infos = make_struct_buf(dev, ctx, plan.band_info_bytes.len(), 64, true, false, Some(&plan.band_info_bytes))?;
    let subs = make_struct_buf(dev, ctx, plan.total8 * 144, 144, true, true, None)?;
    let payload = make_struct_buf(dev, ctx, payload_bytes, 4, true, true, None)?;
    let savings = make_struct_buf(dev, ctx, savings_bytes, 4, true, true, None)?;
    let ops = make_struct_buf(dev, ctx, ops_bytes, 8, true, true, None)?;
    let ops_zeros = vec![0u8; align16(ops_bytes)];
    update_whole(ctx, ops.buffer, &ops_zeros);
    let quant = make_struct_buf(dev, ctx, quant_bytes, 4, true, true, None)?;
    let blocks = make_struct_buf(dev, ctx, plan.block_bytes.len(), 16, true, false, Some(&plan.block_bytes))?;
    let bitstream = make_struct_buf(dev, ctx, bitstream_bytes, 4, false, true, None)?;
    let meta = make_struct_buf(dev, ctx, plan.meta_bytes, 4, false, true, None)?;
    let byte_lut = make_struct_buf(dev, ctx, plan.lut_bytes.len(), 4, true, false, Some(&plan.lut_bytes))?;
    let clusters = make_struct_buf(dev, ctx, plan.cluster_bytes.len(), 16, true, false, Some(&plan.cluster_bytes))?;
    let dwt_jobs = make_struct_buf(dev, ctx, plan.dwt_job_bytes.len(), 32, true, false, Some(&plan.dwt_job_bytes))?;
    let (gx0, gy0) = plan.dwt_grids[0];
    let dwt_scratch_words = 3usize * gx0 as usize * gy0 as usize * 820;
    let dwt_scratch = match make_struct_buf(dev, ctx, dwt_scratch_words * 4, 4, false, true, None) {
        Ok(v) => v,
        Err(err) => {
            for b in [&planes, &bands, &band_infos, &subs, &payload, &savings, &ops, &quant, &blocks, &bitstream, &meta, &byte_lut, &clusters, &dwt_jobs] {
                destroy_gpu_buf_ref(b);
            }
            release(planes_up);
            return Err(err);
        }
    };
    let meta_stage = match create_staging(dev, meta.bytes + bitstream.bytes) {
        Ok(v) => v,
        Err(err) => {
            for b in [&planes, &bands, &band_infos, &subs, &payload, &savings, &ops, &quant, &blocks, &bitstream, &meta, &byte_lut, &clusters, &dwt_jobs, &dwt_scratch] {
                destroy_gpu_buf_ref(b);
            }
            release(planes_up);
            return Err(err);
        }
    };
    let mut dwt_cbs = Vec::with_capacity(5);
    for level in 0..5u32 {
        let cb = make_zero_cb(dev, ctx, 16)?;
        let (gx, gy) = plan.dwt_grids[level as usize];
        let push = DxFullDwtPush { level, pad0: gx, pad1: gy, pad2: 0 };
        update_cb(ctx, &cb, &push);
        dwt_cbs.push(cb);
    }
    let quant_cb = make_zero_cb(dev, ctx, 16)?;
    let qpush = DxFullQuantPush {
        stride_words: crate::full::PAYLOAD_STRIDE_WORDS as u32,
        total8: plan.total8 as u32,
        pad0: 0,
        pad1: 0,
    };
    update_cb(ctx, &quant_cb, &qpush);
    let analyze_cb = make_zero_cb(dev, ctx, 32)?;
    let resolve_cb = make_zero_cb(dev, ctx, 16)?;
    let pack_cb = make_zero_cb(dev, ctx, 16)?;
    let zero_len = align16(savings_bytes).max(align16(quant_bytes)).max(plan.meta_bytes).max(16);
    let mut meta_words_buf = vec![0u32; plan.meta_words];
    meta_words_buf.shrink_to_fit();
    let zero_buf = vec![0u8; zero_len];
    let meta_bytes_buf = vec![0u8; plan.meta_bytes];
    Ok(DxFull {
        plan,
        planes,
        bands,
        band_infos,
        subs,
        payload,
        savings,
        ops,
        quant,
        blocks,
        bitstream,
        meta,
        byte_lut,
        clusters,
        dwt_jobs,
        dwt_scratch,
        planes_up,
        meta_stage,
        dwt_cbs,
        quant_cb,
        analyze_cb,
        resolve_cb,
        pack_cb,
        zero_buf,
        meta_bytes_buf,
        meta_words_buf,
    })
}

unsafe fn map_buffer(ctx: *mut c_void, resource: *mut c_void, flags: u32) -> Result<*mut c_void, String> {
    type Map = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, u32, *mut Mapped) -> i32;
    let map: Map = vslot(ctx, 14);
    let mut mapped = Mapped { data: std::ptr::null_mut(), row: 0, depth: 0 };
    let hr = map(ctx, resource, 0, flags, 0, &mut mapped);
    if hr < 0 || mapped.data.is_null() {
        return Err(format!("D3D11 Map failed: hr={hr:#x}"));
    }
    Ok(mapped.data)
}

unsafe fn unmap_buffer(ctx: *mut c_void, resource: *mut c_void) {
    type Unmap = unsafe extern "system" fn(*mut c_void, *mut c_void, u32);
    let unmap: Unmap = vslot(ctx, 15);
    unmap(ctx, resource, 0);
}

unsafe fn copy_box_bytes(ctx: *mut c_void, dst: *mut c_void, dst_off: u32, src: *mut c_void, bytes: u32) {
    #[repr(C)]
    struct BoxRegion {
        left: u32,
        top: u32,
        front: u32,
        right: u32,
        bottom: u32,
        back: u32,
    }
    type CopyBox = unsafe extern "system" fn(
        *mut c_void,
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        u32,
        *const BoxRegion,
    );
    let copy: CopyBox = vslot(ctx, 46);
    let region = BoxRegion { left: 0, top: 0, front: 0, right: bytes, bottom: 1, back: 1 };
    copy(ctx, dst, 0, dst_off, 0, 0, src, 0, &region);
}

unsafe fn encode_full_dx(
    device: &Device,
    y: &[u8],
    u: &[u8],
    v: &[u8],
    width: u32,
    height: u32,
    chroma: Chroma,
    target: u32,
    sequence: u32,
) -> Result<FrameBits, String> {
    if width < 2 || height < 2 || width % 2 != 0 || height % 2 != 0 {
        return Err("width and height must be even and at least 2".into());
    }
    let chroma_444 = chroma == Chroma::Yuv444;
    let (cw, ch) = if chroma_444 { (width, height) } else { (width / 2, height / 2) };
    let yb = (width as usize) * (height as usize);
    let cb = (cw as usize) * (ch as usize);
    if y.len() < yb || u.len() < cb || v.len() < cb {
        return Err("plane is short".into());
    }
    let ctx = device.live.context;
    let mut slot = device.full.borrow_mut();
    let reuse = slot.as_ref().is_some_and(|f| {
        f.plan.width == width && f.plan.height == height && f.plan.chroma_444 == chroma_444
    });
    if !reuse {
        if let Some(old) = slot.take() {
            free_dx_full(&old);
        }
        *slot = Some(prepare_dx_full(device, width, height, chroma_444, cw, ch)?);
    }
    let full = slot.as_mut().unwrap();
    let count32 = full.plan.count32;
    let total8 = full.plan.total8;
    const NULL8: [*mut c_void; 8] = [std::ptr::null_mut(); 8];
    const NULL14: [*mut c_void; 14] = [std::ptr::null_mut(); 14];
    cs_set_srvs(ctx, 0, &NULL14);
    cs_set_uavs(ctx, 0, &NULL8);

    {
        let dst = map_buffer(ctx, full.planes_up, 2)? as *mut u8;
        copy_nt(y.as_ptr(), dst, yb);
        copy_nt(u.as_ptr(), dst.add(yb), cb);
        copy_nt(v.as_ptr(), dst.add(yb + cb), cb);
        let used = yb + 2 * cb;
        if full.plan.in_bytes > used {
            std::ptr::write_bytes(dst.add(used), 0, full.plan.in_bytes - used);
        }
        unmap_buffer(ctx, full.planes_up);
        copy_resource(ctx, full.planes.buffer, full.planes_up);
    }
    update_whole(ctx, full.savings.buffer, &full.zero_buf[..full.savings.bytes]);
    update_whole(ctx, full.quant.buffer, &full.zero_buf[..full.quant.bytes]);
    update_whole(ctx, full.meta.buffer, &full.zero_buf[..full.meta.bytes]);

    cs_set_shader(ctx, device.live.full_shaders[FULL_STAGE_DWT]);
    for level in 0..5usize {
        let comps = if level == 0 && !chroma_444 { 1 } else { 3 };
        let (gx, gy) = full.plan.dwt_grids[level];
        cs_set_cb(ctx, full.dwt_cbs[level].buffer);
        cs_set_srvs(ctx, 0, &[full.planes.srv]);
        cs_set_srvs(ctx, 11, &[full.byte_lut.srv]);
        cs_set_srvs(ctx, 13, &[full.dwt_jobs.srv]);
        cs_set_uavs(ctx, 0, &[std::ptr::null_mut(), full.bands.uav, full.dwt_scratch.uav]);
        dispatch(ctx, gx, gy, comps);
        cs_set_uavs(ctx, 0, &NULL8);
    }
    cs_set_srvs(ctx, 0, &[std::ptr::null_mut()]);
    cs_set_srvs(ctx, 11, &[std::ptr::null_mut()]);
    cs_set_srvs(ctx, 13, &[std::ptr::null_mut()]);

    cs_set_shader(ctx, device.live.full_shaders[FULL_STAGE_QUANT]);
    cs_set_cb(ctx, full.quant_cb.buffer);
    cs_set_srvs(ctx, 1, &[full.bands.srv]);
    cs_set_srvs(ctx, 2, &[full.band_infos.srv]);
    cs_set_srvs(ctx, 11, &[full.byte_lut.srv]);
    cs_set_srvs(ctx, 12, &[full.clusters.srv]);
    cs_set_uavs(ctx, 3, &[full.subs.uav]);
    cs_set_uavs(ctx, 4, &[full.payload.uav]);
    dispatch(ctx, ((total8 as u32) + 63) / 64, 1, 1);
    cs_set_uavs(ctx, 0, &NULL8);

    let epoch = {
        use std::sync::atomic::{AtomicU32, Ordering};
        static EPOCH: AtomicU32 = AtomicU32::new(0);
        let v = (EPOCH.fetch_add(1, Ordering::Relaxed).wrapping_add(1)) & 0x0fff_ffff;
        if v == 0 { 1 } else { v }
    };
    let analyze = DxFullAnalyzePush {
        count32: count32 as u32,
        per_sub: full.plan.per_sub as u32,
        shamt: full.plan.shamt,
        aligned: full.plan.aligned,
        epoch,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    update_cb(ctx, &full.analyze_cb, &analyze);
    cs_set_shader(ctx, device.live.full_shaders[FULL_STAGE_ANALYZE]);
    cs_set_cb(ctx, full.analyze_cb.buffer);
    cs_set_srvs(ctx, 3, &[full.subs.srv]);
    cs_set_srvs(ctx, 8, &[full.blocks.srv]);
    cs_set_uavs(ctx, 5, &[full.savings.uav]);
    cs_set_uavs(ctx, 6, &[full.ops.uav]);
    dispatch(ctx, ((count32 as u32) + 1) / 2, 1, 1);
    cs_set_uavs(ctx, 0, &NULL8);

    cs_set_shader(ctx, device.live.full_shaders[FULL_STAGE_FINALIZE]);
    cs_set_uavs(ctx, 5, &[full.savings.uav]);
    dispatch(ctx, 1, 1, 1);
    cs_set_uavs(ctx, 0, &NULL8);

    let mut words_budget = target;
    if words_budget >= 8 {
        words_budget -= 8;
    }
    let resolve = DxFullResolvePush {
        target_words: (words_budget / 4) as i32,
        per_sub: full.plan.per_sub as u32,
        count32: count32 as u32,
        epoch,
    };
    update_cb(ctx, &full.resolve_cb, &resolve);
    cs_set_shader(ctx, device.live.full_shaders[FULL_STAGE_RESOLVE]);
    cs_set_cb(ctx, full.resolve_cb.buffer);
    cs_set_srvs(ctx, 5, &[full.savings.srv]);
    cs_set_srvs(ctx, 6, &[full.ops.srv]);
    cs_set_uavs(ctx, 7, &[full.quant.uav]);
    dispatch(ctx, 32, 1, 1);
    cs_set_uavs(ctx, 0, &NULL8);

    let pack = DxFullPackPush {
        sequence: sequence & 7,
        count32: count32 as u32,
        payload_bytes: (total8 * crate::full::PAYLOAD_STRIDE_BYTES) as u32,
        max_words: crate::full::MAX_PACKET_WORDS as u32,
    };
    update_cb(ctx, &full.pack_cb, &pack);
    cs_set_shader(ctx, device.live.full_shaders[FULL_STAGE_PACK]);
    cs_set_cb(ctx, full.pack_cb.buffer);
    cs_set_srvs(ctx, 2, &[full.band_infos.srv]);
    cs_set_srvs(ctx, 3, &[full.subs.srv]);
    cs_set_srvs(ctx, 4, &[full.payload.srv]);
    cs_set_srvs(ctx, 7, &[full.quant.srv]);
    cs_set_srvs(ctx, 8, &[full.blocks.srv]);
    cs_set_uavs(ctx, 0, &[full.bitstream.uav, full.meta.uav]);
    dispatch(ctx, count32 as u32, 1, 1);
    cs_set_uavs(ctx, 0, &NULL8);
    cs_set_srvs(ctx, 0, &NULL14);
    cs_set_shader(ctx, std::ptr::null_mut());
    let bit_cap = (target as usize)
        .max(16)
        .min(full.plan.bitstream_words * 4);
    copy_box_bytes(ctx, full.meta_stage, 0, full.meta.buffer, full.meta.bytes as u32);
    copy_box_bytes(ctx, full.meta_stage, full.meta.bytes as u32, full.bitstream.buffer, bit_cap as u32);
    let stage_ptr = map_buffer(ctx, full.meta_stage, MAP_READ)? as *const u8;
    let mut meta_bytes = std::mem::take(&mut full.meta_bytes_buf);
    std::ptr::copy_nonoverlapping(stage_ptr, meta_bytes.as_mut_ptr(), meta_bytes.len());
    let meta_words_n = full.plan.meta_words;
    let mut meta_words = std::mem::take(&mut full.meta_words_buf);
    for i in 0..meta_words_n {
        let at = i * 4;
        meta_words[i] = u32::from_le_bytes([
            meta_bytes[at],
            meta_bytes[at + 1],
            meta_bytes[at + 2],
            meta_bytes[at + 3],
        ]);
    }
    let extent = crate::full::packed_extent(count32, &meta_words);
    if extent > full.plan.bitstream_words * 4 {
        unmap_buffer(ctx, full.meta_stage);
        return Err("D3D11 pack wrote past the bitstream buffer".into());
    }
    let packed;
    if extent <= bit_cap {
        let bits = std::slice::from_raw_parts(stage_ptr.add(full.meta.bytes), extent);
        let gathered = crate::full::gather_packed(count32, &meta_words, bits);
        unmap_buffer(ctx, full.meta_stage);
        packed = gathered?;
    } else {
        unmap_buffer(ctx, full.meta_stage);
        copy_box_bytes(ctx, full.meta_stage, 0, full.bitstream.buffer, extent as u32);
        let stage_ptr2 = map_buffer(ctx, full.meta_stage, MAP_READ)? as *const u8;
        let bits2 = std::slice::from_raw_parts(stage_ptr2, extent);
        let gathered = crate::full::gather_packed(count32, &meta_words, bits2);
        unmap_buffer(ctx, full.meta_stage);
        packed = gathered?;
    }
    full.meta_bytes_buf = meta_bytes;
    full.meta_words_buf = meta_words;
    Ok(FrameBits {
        width,
        height,
        chroma_444,
        blocks: Vec::new(),
        packed: Some(packed),
    })
}

unsafe fn copy_resource(ctx: *mut c_void, dst: *mut c_void, src: *mut c_void) {
    type Copy = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void);
    let copy: Copy = vslot(ctx, 47);
    copy(ctx, dst, src);
}

/// Non-temporal copy. `_mm256_stream_si256` faults unless `dst` is 32-byte aligned,
/// so a short head uses ordinary stores. An sfence makes the stores visible.
pub(crate) unsafe fn copy_nt(src: *const u8, dst: *mut u8, n: usize) {
    #[cfg(target_arch = "x86_64")]
    if avx2_ok() {
        nt_copy_avx2(src, dst, n);
        std::arch::x86_64::_mm_sfence();
        return;
    }
    std::ptr::copy_nonoverlapping(src, dst, n);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn nt_copy_avx2(src: *const u8, dst: *mut u8, n: usize) {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_stream_si256};
    let mut i = 0usize;
    let mis = (dst as usize) & 31;
    if mis != 0 && n > 0 {
        let head = (32 - mis).min(n);
        std::ptr::copy_nonoverlapping(src, dst, head);
        i = head;
    }
    while i + 128 <= n {
        let a = _mm256_loadu_si256(src.add(i) as *const _);
        let b = _mm256_loadu_si256(src.add(i + 32) as *const _);
        let c = _mm256_loadu_si256(src.add(i + 64) as *const _);
        let d = _mm256_loadu_si256(src.add(i + 96) as *const _);
        _mm256_stream_si256(dst.add(i) as *mut _, a);
        _mm256_stream_si256(dst.add(i + 32) as *mut _, b);
        _mm256_stream_si256(dst.add(i + 64) as *mut _, c);
        _mm256_stream_si256(dst.add(i + 96) as *mut _, d);
        i += 128;
    }
    while i + 32 <= n {
        let a = _mm256_loadu_si256(src.add(i) as *const _);
        _mm256_stream_si256(dst.add(i) as *mut _, a);
        i += 32;
    }
    if i < n {
        std::ptr::copy_nonoverlapping(src.add(i), dst.add(i), n - i);
    }
}

fn avx2_ok() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}


struct GpuBuf {
    buffer: *mut c_void,
    uav: *mut c_void,
    srv: *mut c_void,
    bytes: usize,
    staging: *mut c_void,
}

const USAGE_DEFAULT: u32 = 0;
const USAGE_STAGING: u32 = 3;
const BIND_CONSTANT_BUFFER: u32 = 4;
const BIND_SHADER_RESOURCE: u32 = 8;
const BIND_UNORDERED_ACCESS: u32 = 0x80;
const CPU_ACCESS_WRITE: u32 = 0x10000;
const CPU_ACCESS_READ: u32 = 0x20000;
const MISC_RAW: u32 = 0x20;
const MAP_READ: u32 = 1;
const SRV_DIM_BUFFER: u32 = 1;
const UAV_DIM_BUFFER: u32 = 1;
const SRV_DIM_BUFFEREX: u32 = 11;
const FORMAT_R32_TYPELESS: u32 = 39;

#[repr(C)]
struct BufDesc {
    byte_width: u32,
    usage: u32,
    bind: u32,
    cpu: u32,
    misc: u32,
    stride: u32,
}

/// 24 bytes. The view union is 16 bytes. `d3d11.h` `D3D11_SHADER_RESOURCE_VIEW_DESC`.
#[repr(C)]
struct SrvDesc {
    format: u32,
    dimension: u32,
    a: u32,
    b: u32,
    c: u32,
    d: u32,
}

/// 20 bytes. `D3D11_UNORDERED_ACCESS_VIEW_DESC`.
#[repr(C)]
struct UavDesc {
    format: u32,
    dimension: u32,
    a: u32,
    b: u32,
    c: u32,
}

#[allow(dead_code)]
struct Mapped {
    data: *mut c_void,
    row: u32,
    depth: u32,
}

unsafe fn create_cb_bytes(device: *mut c_void, bytes: &[u8]) -> Result<GpuBuf, String> {
    let size = align16(bytes.len());
    let buffer = create_buffer(device, size, USAGE_DEFAULT, BIND_CONSTANT_BUFFER, 0, 0)?;
    Ok(GpuBuf {
        buffer,
        uav: std::ptr::null_mut(),
        srv: std::ptr::null_mut(),
        bytes: size,
        staging: std::ptr::null_mut(),
    })
}

fn align16(bytes: usize) -> usize {
    (bytes.max(16) + 15) & !15
}

unsafe fn create_buffer(
    device: *mut c_void,
    bytes: usize,
    usage: u32,
    bind: u32,
    cpu: u32,
    misc: u32,
) -> Result<*mut c_void, String> {
    create_buffer_strided(device, bytes, usage, bind, cpu, misc, 0)
}

unsafe fn create_buffer_strided(
    device: *mut c_void,
    bytes: usize,
    usage: u32,
    bind: u32,
    cpu: u32,
    misc: u32,
    stride: u32,
) -> Result<*mut c_void, String> {
    let desc = BufDesc {
        byte_width: bytes as u32,
        usage,
        bind,
        cpu,
        misc,
        stride,
    };
    type CreateBuffer = unsafe extern "system" fn(*mut c_void, *const BufDesc, *const c_void, *mut *mut c_void) -> i32;
    let create: CreateBuffer = vslot(device, 3);
    let mut buffer = std::ptr::null_mut();
    let hr = create(device, &desc, std::ptr::null(), &mut buffer);
    if hr < 0 || buffer.is_null() {
        return Err(format!("CreateBuffer failed: hr={hr:#x}"));
    }
    Ok(buffer)
}

unsafe fn make_srv_raw(device: *mut c_void, resource: *mut c_void, elems: u32) -> Result<*mut c_void, String> {
    // BUFFEREX: FirstElement, NumElements, Flags = RAW.
    let desc = SrvDesc {
        format: FORMAT_R32_TYPELESS,
        dimension: SRV_DIM_BUFFEREX,
        a: 0,
        b: elems,
        c: 1,
        d: 0,
    };
    make_srv(device, resource, &desc)
}

unsafe fn make_srv(device: *mut c_void, resource: *mut c_void, desc: &SrvDesc) -> Result<*mut c_void, String> {
    type CreateSrv = unsafe extern "system" fn(*mut c_void, *mut c_void, *const SrvDesc, *mut *mut c_void) -> i32;
    let mk: CreateSrv = vslot(device, 7);
    let mut view = std::ptr::null_mut();
    let hr = mk(device, resource, desc, &mut view);
    if hr < 0 || view.is_null() {
        return Err(format!("CreateShaderResourceView failed: hr={hr:#x}"));
    }
    Ok(view)
}

unsafe fn make_uav(device: *mut c_void, resource: *mut c_void, desc: &UavDesc) -> Result<*mut c_void, String> {
    type CreateUav = unsafe extern "system" fn(*mut c_void, *mut c_void, *const UavDesc, *mut *mut c_void) -> i32;
    let mk: CreateUav = vslot(device, 8);
    let mut view = std::ptr::null_mut();
    let hr = mk(device, resource, desc, &mut view);
    if hr < 0 || view.is_null() {
        return Err(format!("CreateUnorderedAccessView failed: hr={hr:#x}"));
    }
    Ok(view)
}

unsafe fn update_whole(ctx: *mut c_void, resource: *mut c_void, bytes: &[u8]) {
    type Update = unsafe extern "system" fn(*mut c_void, *mut c_void, u32, *const c_void, *const c_void, u32, u32);
    let update: Update = vslot(ctx, 48);
    update(ctx, resource, 0, std::ptr::null(), bytes.as_ptr() as *const c_void, 0, 0);
}

/// Byte range of a DEFAULT buffer. `right` is the end byte. Pitches stay 0;
/// nonzero pitches are for textures and make this call copy nothing.
/// `frame.cpp` clears the payload head the same way.
unsafe fn cs_set_srvs(ctx: *mut c_void, start: u32, views: &[*mut c_void]) {
    type SetSrvs = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
    let set: SetSrvs = vslot(ctx, 67);
    set(ctx, start, views.len() as u32, views.as_ptr());
}

unsafe fn cs_set_uavs(ctx: *mut c_void, start: u32, views: &[*mut c_void]) {
    type SetUavs = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void, *const u32);
    let set: SetUavs = vslot(ctx, 68);
    // -1 keeps an append offset. A null count array leaves the HD 6670 views unbound.
    let counts = vec![u32::MAX; views.len()];
    set(ctx, start, views.len() as u32, views.as_ptr(), counts.as_ptr());
}

unsafe fn create_upload(device: *mut c_void, bytes: usize) -> Result<*mut c_void, String> {
    #[repr(C)]
    struct BufDesc {
        byte_width: u32,
        usage: u32,
        bind: u32,
        cpu: u32,
        misc: u32,
        stride: u32,
    }
    let desc = BufDesc {
        byte_width: bytes as u32,
        usage: USAGE_STAGING,
        bind: 0,
        cpu: CPU_ACCESS_WRITE,
        misc: 0,
        stride: 0,
    };
    type CreateBuffer = unsafe extern "system" fn(*mut c_void, *const BufDesc, *const c_void, *mut *mut c_void) -> i32;
    let create: CreateBuffer = vslot(device, 3);
    let mut buffer = std::ptr::null_mut();
    let hr = create(device, &desc, std::ptr::null(), &mut buffer);
    if hr < 0 || buffer.is_null() {
        return Err(format!("CreateBuffer(upload) failed: hr={hr:#x}"));
    }
    Ok(buffer)
}

unsafe fn create_staging(device: *mut c_void, bytes: usize) -> Result<*mut c_void, String> {
    #[repr(C)]
    struct BufDesc {
        byte_width: u32,
        usage: u32,
        bind: u32,
        cpu: u32,
        misc: u32,
        stride: u32,
    }
    let desc = BufDesc {
        byte_width: bytes as u32,
        usage: USAGE_STAGING,
        bind: 0,
        cpu: CPU_ACCESS_READ,
        misc: 0,
        stride: 0,
    };
    type CreateBuffer = unsafe extern "system" fn(*mut c_void, *const BufDesc, *const c_void, *mut *mut c_void) -> i32;
    let create: CreateBuffer = vslot(device, 3);
    let mut buffer = std::ptr::null_mut();
    let hr = create(device, &desc, std::ptr::null(), &mut buffer);
    if hr < 0 || buffer.is_null() {
        return Err(format!("CreateBuffer(staging) failed: hr={hr:#x}"));
    }
    Ok(buffer)
}

unsafe fn cs_set_shader(ctx: *mut c_void, shader: *mut c_void) {
    type Set = unsafe extern "system" fn(*mut c_void, *mut c_void, *const *mut c_void, u32);
    let set: Set = vslot(ctx, 69);
    set(ctx, shader, std::ptr::null(), 0);
}

unsafe fn cs_set_cb(ctx: *mut c_void, cb: *mut c_void) {
    type Set = unsafe extern "system" fn(*mut c_void, u32, u32, *const *mut c_void);
    let set: Set = vslot(ctx, 71);
    set(ctx, 0, 1, &cb);
}

unsafe fn dispatch(ctx: *mut c_void, x: u32, y: u32, z: u32) {
    type Dispatch = unsafe extern "system" fn(*mut c_void, u32, u32, u32);
    let go: Dispatch = vslot(ctx, 41);
    go(ctx, x, y, z);
}

unsafe fn create_cs_bytes(device: *mut c_void, name: &str, bytes: &[u8]) -> Result<*mut c_void, String> {
    if bytes.len() < 4 || &bytes[..4] != b"DXBC" {
        return Err(format!("{name} is not DXBC"));
    }
    type CreateCs = unsafe extern "system" fn(*mut c_void, *const c_void, usize, *mut c_void, *mut *mut c_void) -> i32;
    let mk: CreateCs = vslot(device, 18);
    let mut shader = std::ptr::null_mut();
    let hr = mk(device, bytes.as_ptr() as *const c_void, bytes.len(), std::ptr::null_mut(), &mut shader);
    if hr < 0 || shader.is_null() {
        return Err(format!("CreateComputeShader({name}) failed: hr={hr:#x}"));
    }
    Ok(shader)
}

unsafe fn compile_cs5(device: *mut c_void, compile: CompileFn, name: &str, source: &str) -> Result<*mut c_void, String> {
    let filename = CString::new(name).unwrap();
    let entry = CString::new("main").unwrap();
    let target = CString::new(SHADER_TARGET).unwrap();
    let mut code = std::ptr::null_mut();
    let mut errors = std::ptr::null_mut();
    let flags = D3DCOMPILE_OPTIMIZATION_LEVEL3
        | D3DCOMPILE_IEEE_STRICTNESS
        | D3DCOMPILE_ENABLE_STRICTNESS
        | D3DCOMPILE_WARNINGS_ARE_ERRORS;
    let hr = compile(
        source.as_ptr(),
        source.len(),
        filename.as_ptr(),
        std::ptr::null(),
        std::ptr::null_mut(),
        entry.as_ptr(),
        target.as_ptr(),
        flags,
        0,
        &mut code,
        &mut errors,
    );
    if hr < 0 || code.is_null() {
        let msg = blob_string(errors);
        release(errors);
        release(code);
        return Err(format!("D3DCompile {name} as {SHADER_TARGET} failed: hr={hr:#x} {msg}"));
    }
    type GetPtr = unsafe extern "system" fn(*mut c_void) -> *const c_void;
    type GetLen = unsafe extern "system" fn(*mut c_void) -> usize;
    let get_ptr: GetPtr = vslot(code, 3);
    let get_len: GetLen = vslot(code, 4);
    let bytes = get_ptr(code);
    let len = get_len(code);
    type CreateCs = unsafe extern "system" fn(*mut c_void, *const c_void, usize, *mut c_void, *mut *mut c_void) -> i32;
    let mk: CreateCs = vslot(device, 18);
    let mut shader = std::ptr::null_mut();
    let hr = mk(device, bytes, len, std::ptr::null_mut(), &mut shader);
    release(errors);
    release(code);
    if hr < 0 || shader.is_null() {
        return Err(format!("CreateComputeShader({name}) failed: hr={hr:#x}"));
    }
    Ok(shader)
}

unsafe fn adapter_identity(device: *mut c_void) -> Result<(u32, u32, String), String> {
    type Qi = unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32;
    let qi: Qi = vslot(device, 0);
    let mut dxgi = std::ptr::null_mut();
    let hr = qi(device, &IID_IDXGI_DEVICE, &mut dxgi);
    if hr < 0 || dxgi.is_null() {
        return Err(format!("IDXGIDevice query failed: hr={hr:#x}"));
    }
    type GetAdapter = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32;
    let get_adapter: GetAdapter = vslot(dxgi, 7);
    let mut adapter = std::ptr::null_mut();
    let hr = get_adapter(dxgi, &mut adapter);
    release(dxgi);
    if hr < 0 || adapter.is_null() {
        return Err(format!("GetAdapter failed: hr={hr:#x}"));
    }
    #[repr(C)]
    struct Desc {
        description: [u16; 128],
        vendor: u32,
        device: u32,
        subsys: u32,
        revision: u32,
        dedicated_video: usize,
        dedicated_system: usize,
        shared_system: usize,
        luid_low: u32,
        luid_high: i32,
    }
    type GetDesc = unsafe extern "system" fn(*mut c_void, *mut Desc) -> i32;
    let get_desc: GetDesc = vslot(adapter, 8);
    let mut desc = std::mem::zeroed::<Desc>();
    let hr = get_desc(adapter, &mut desc);
    release(adapter);
    if hr < 0 {
        return Err(format!("GetDesc failed: hr={hr:#x}"));
    }
    let name = String::from_utf16_lossy(&desc.description)
        .trim_end_matches('\0')
        .to_string();
    Ok((desc.vendor, desc.device, name))
}

unsafe fn blob_string(blob: *mut c_void) -> String {
    if blob.is_null() {
        return String::new();
    }
    type GetPtr = unsafe extern "system" fn(*mut c_void) -> *const u8;
    type GetLen = unsafe extern "system" fn(*mut c_void) -> usize;
    let get_ptr: GetPtr = vslot(blob, 3);
    let get_len: GetLen = vslot(blob, 4);
    let ptr = get_ptr(blob);
    let len = get_len(blob);
    if ptr.is_null() || len == 0 {
        return String::new();
    }
    let bytes = std::slice::from_raw_parts(ptr, len);
    String::from_utf8_lossy(bytes).into_owned()
}

unsafe fn release(obj: *mut c_void) {
    if obj.is_null() {
        return;
    }
    type Release = unsafe extern "system" fn(*mut c_void) -> u32;
    let release: Release = vslot(obj, 2);
    release(obj);
}

unsafe fn vslot<T>(obj: *mut c_void, slot: usize) -> T {
    let vtbl = *(obj as *const *const usize);
    let fp = *vtbl.add(slot);
    std::mem::transmute_copy(&fp)
}

type CreateDevice = unsafe extern "system" fn(
    *mut c_void,
    u32,
    *mut c_void,
    u32,
    *const u32,
    u32,
    u32,
    *mut *mut c_void,
    *mut u32,
    *mut *mut c_void,
) -> i32;

type CompileFn = unsafe extern "system" fn(
    *const u8,
    usize,
    *const c_char,
    *const c_void,
    *mut c_void,
    *const c_char,
    *const c_char,
    u32,
    u32,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;

#[cfg(test)]
mod copy_tests {
    #[test]
    fn streaming_nt_matches_the_source_at_both_alignments() {
        let n = 1280usize * 8;
        let src: Vec<u8> = (0..n).map(|i| (i * 19 + 5) as u8).collect();
        for offset in [0usize, 3, 32] {
            let mut dst = vec![0x5Au8; n + 64];
            unsafe { super::copy_nt(src.as_ptr(), dst.as_mut_ptr().add(offset), n) };
            assert_eq!(&dst[offset..offset + n], &src[..], "offset {offset}");
            if offset > 0 {
                assert!(dst[..offset].iter().all(|&b| b == 0x5A));
            }
        }
    }
}

#[cfg(unix)]
unsafe fn open_library(name: &str) -> Result<*mut c_void, String> {
    #[link(name = "dl")]
    extern "C" {
        fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
        fn dlerror() -> *mut c_char;
    }
    let c = CString::new(name).unwrap();
    let handle = dlopen(c.as_ptr(), 2);
    if handle.is_null() {
        let err = dlerror();
        let detail = if err.is_null() {
            format!("dlopen {name} returned null")
        } else {
            std::ffi::CStr::from_ptr(err).to_string_lossy().into_owned()
        };
        Err(detail)
    } else {
        Ok(handle)
    }
}

#[cfg(unix)]
unsafe fn lib_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    #[link(name = "dl")]
    extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    let c = CString::new(name).unwrap();
    let p = dlsym(handle, c.as_ptr());
    if p.is_null() {
        Err(format!("missing {name}"))
    } else {
        Ok(std::mem::transmute_copy(&p))
    }
}

#[cfg(unix)]
unsafe fn free_library(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    #[link(name = "dl")]
    extern "C" {
        fn dlclose(handle: *mut c_void) -> i32;
    }
    dlclose(handle);
}

#[cfg(target_os = "windows")]
unsafe fn open_library(name: &str) -> Result<*mut c_void, String> {
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetLastError() -> u32;
    }
    let c = CString::new(name).unwrap();
    let handle = LoadLibraryA(c.as_ptr());
    if handle.is_null() {
        Err(format!("LoadLibrary {name} failed: GetLastError={}", GetLastError()))
    } else {
        Ok(handle)
    }
}

#[cfg(target_os = "windows")]
unsafe fn lib_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    let c = CString::new(name).unwrap();
    let p = GetProcAddress(handle, c.as_ptr());
    if p.is_null() {
        Err(format!("missing {name}"))
    } else {
        Ok(std::mem::transmute_copy(&p))
    }
}

#[cfg(target_os = "windows")]
unsafe fn free_library(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn FreeLibrary(module: *mut c_void) -> i32;
    }
    FreeLibrary(handle);
}

#[cfg(not(any(unix, target_os = "windows")))]
unsafe fn open_library(name: &str) -> Result<*mut c_void, String> {
    let _ = name;
    Err("d3d11.dll is not loadable on this target".into())
}
#[cfg(not(any(unix, target_os = "windows")))]
unsafe fn lib_sym<T>(handle: *mut c_void, name: &str) -> Result<T, String> {
    let _ = (handle, name);
    Err("no loader".into())
}
#[cfg(not(any(unix, target_os = "windows")))]
unsafe fn free_library(handle: *mut c_void) {
    let _ = handle;
}

