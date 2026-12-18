//! Vulkan compute encode. Loads the real loader, rejects lavapipe unless
//! `allow_software` is set, and runs the full DWT, quant, analyze, finalize,
//! resolve, and pack pipeline in one command buffer.

use crate::packet::FrameBits;
use crate::Chroma;
use std::ffi::CString;
use std::os::raw::{c_char, c_void};

const SPV_DWT: &[u8] = include_bytes!("vk_dwt.spv");
const SPV_QUANT: &[u8] = include_bytes!("vk_quant.spv");
const SPV_ANALYZE: &[u8] = include_bytes!("vk_analyze.spv");
const SPV_FINALIZE: &[u8] = include_bytes!("vk_finalize.spv");
const SPV_RESOLVE: &[u8] = include_bytes!("vk_resolve.spv");
const SPV_PACK: &[u8] = include_bytes!("vk_pack.spv");
const FULL_BINDINGS: u32 = 14;
const FULL_PUSH_BYTES: u32 = 64;
const MEM_BARRIER_STYPE: u32 = 46;

const API_1_0: u32 = 1 << 22;
const QUEUE_COMPUTE: u32 = 0x2;
const STAGE_COMPUTE: u32 = 0x20;
const STAGE_HOST: u32 = 0x4000;
const ACCESS_SHADER_READ: u32 = 0x20;
const ACCESS_SHADER_WRITE: u32 = 0x40;
const ACCESS_HOST_WRITE: u32 = 0x4000;
const BUFFER_STORAGE: u32 = 0x20;
const BUFFER_TRANSFER_SRC: u32 = 0x1;
const BUFFER_TRANSFER_DST: u32 = 0x2;
const MEM_DEVICE_LOCAL: u32 = 0x1;
const MEM_HOST_VISIBLE: u32 = 0x2;
const MEM_HOST_COHERENT: u32 = 0x4;
const MEM_HOST_CACHED: u32 = 0x8;
const STAGE_TRANSFER: u32 = 0x1000;
const ACCESS_TRANSFER_READ: u32 = 0x800;
const ACCESS_TRANSFER_WRITE: u32 = 0x1000;
const DESC_STORAGE: u32 = 7;
const BIND_COMPUTE: u32 = 1;
const WHOLE: u64 = u64::MAX;

type GetProc = unsafe extern "system" fn(u64, *const c_char) -> *const c_void;
type FnCreateInstance = unsafe extern "system" fn(*const InstanceInfo, *const c_void, *mut u64) -> i32;
type FnEnumPhys = unsafe extern "system" fn(u64, *mut u32, *mut u64) -> i32;
type FnProps = unsafe extern "system" fn(u64, *mut u8);
type FnQueueFamilies = unsafe extern "system" fn(u64, *mut u32, *mut QueueFamily);
type FnCreateDevice = unsafe extern "system" fn(u64, *const DeviceInfo, *const c_void, *mut u64) -> i32;
type FnGetQueue = unsafe extern "system" fn(u64, u32, u32, *mut u64);
type FnMemProps = unsafe extern "system" fn(u64, *mut MemProps);
type FnCreateBuffer = unsafe extern "system" fn(u64, *const BufferInfo, *const c_void, *mut u64) -> i32;
type FnDestroyBuffer = unsafe extern "system" fn(u64, u64, *const c_void);
type FnBufReqs = unsafe extern "system" fn(u64, u64, *mut MemReq);
type FnAlloc = unsafe extern "system" fn(u64, *const AllocInfo, *const c_void, *mut u64) -> i32;
type FnFreeMem = unsafe extern "system" fn(u64, u64, *const c_void);
type FnBind = unsafe extern "system" fn(u64, u64, u64, u64) -> i32;
type FnMap = unsafe extern "system" fn(u64, u64, u64, u64, u32, *mut *mut c_void) -> i32;
type FnCreateShader = unsafe extern "system" fn(u64, *const ShaderInfo, *const c_void, *mut u64) -> i32;
type FnSetLayout = unsafe extern "system" fn(u64, *const SetLayoutInfo, *const c_void, *mut u64) -> i32;
type FnPipeLayout = unsafe extern "system" fn(u64, *const PipeLayoutInfo, *const c_void, *mut u64) -> i32;
type FnComputePipe = unsafe extern "system" fn(u64, u64, u32, *const ComputeInfo, *const c_void, *mut u64) -> i32;
type FnPool = unsafe extern "system" fn(u64, *const PoolInfo, *const c_void, *mut u64) -> i32;
type FnAllocSets = unsafe extern "system" fn(u64, *const SetAlloc, *mut u64) -> i32;
type FnUpdateSets = unsafe extern "system" fn(u64, u32, *const WriteSet, u32, *const c_void);
type FnCmdPool = unsafe extern "system" fn(u64, *const CmdPoolInfo, *const c_void, *mut u64) -> i32;
type FnAllocCmd = unsafe extern "system" fn(u64, *const CmdAlloc, *mut u64) -> i32;
type FnFence = unsafe extern "system" fn(u64, *const FenceInfo, *const c_void, *mut u64) -> i32;
type FnBegin = unsafe extern "system" fn(u64, *const BeginInfo) -> i32;
type FnEnd = unsafe extern "system" fn(u64) -> i32;
type FnBindPipe = unsafe extern "system" fn(u64, u32, u64);
type FnBindSets = unsafe extern "system" fn(u64, u32, u64, u32, u32, *const u64, u32, *const u32);
type FnPush = unsafe extern "system" fn(u64, u64, u32, u32, u32, *const u8);
type FnDispatch = unsafe extern "system" fn(u64, u32, u32, u32);
type FnCopy = unsafe extern "system" fn(u64, u64, u64, u32, *const CopyRegion);
type FnFill = unsafe extern "system" fn(u64, u64, u64, u64, u32);
type FnBarrier = unsafe extern "system" fn(u64, u32, u32, u32, u32, *const c_void, u32, *const BufBarrier, u32, *const c_void);
type FnResetFence = unsafe extern "system" fn(u64, u32, *const u64) -> i32;
type FnFenceStatus = unsafe extern "system" fn(u64, u64) -> i32;
type FnSubmit = unsafe extern "system" fn(u64, u32, *const SubmitInfo, u64) -> i32;
type FnWait = unsafe extern "system" fn(u64, u32, *const u64, u32, u64) -> i32;
type FnResetPool = unsafe extern "system" fn(u64, u64, u32) -> i32;

#[repr(C)]
struct InstanceInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    app: *const AppInfo,
    layer_count: u32,
    layers: *const *const c_char,
    ext_count: u32,
    exts: *const *const c_char,
}

#[repr(C)]
struct AppInfo {
    s_type: u32,
    p_next: *const c_void,
    name: *const c_char,
    app_version: u32,
    engine: *const c_char,
    engine_version: u32,
    api: u32,
}

#[repr(C)]
struct QueueInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    family: u32,
    count: u32,
    priorities: *const f32,
}

#[repr(C)]
struct DeviceInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_count: u32,
    queues: *const QueueInfo,
    layer_count: u32,
    layers: *const *const c_char,
    ext_count: u32,
    exts: *const *const c_char,
    features: *const c_void,
}

#[repr(C)]
#[derive(Clone)]
struct QueueFamily {
    flags: u32,
    count: u32,
    timestamp: u32,
    gx: u32,
    gy: u32,
    gz: u32,
}

#[repr(C)]
struct MemType {
    flags: u32,
    heap: u32,
}

#[repr(C)]
struct MemHeap {
    size: u64,
    flags: u32,
    _pad: u32,
}

#[repr(C)]
struct MemProps {
    type_count: u32,
    types: [MemType; 32],
    heap_count: u32,
    _pad: u32,
    heaps: [MemHeap; 16],
}

#[repr(C)]
struct BufferInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    size: u64,
    usage: u32,
    sharing: u32,
    family_count: u32,
    families: *const u32,
}

#[repr(C)]
struct MemReq {
    size: u64,
    alignment: u64,
    bits: u32,
    _pad: u32,
}

#[repr(C)]
struct AllocInfo {
    s_type: u32,
    p_next: *const c_void,
    size: u64,
    index: u32,
}

#[repr(C)]
struct Binding {
    binding: u32,
    desc_type: u32,
    count: u32,
    stages: u32,
    samplers: *const c_void,
}

#[repr(C)]
struct SetLayoutInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    count: u32,
    bindings: *const Binding,
}

#[repr(C)]
struct PushRange {
    stages: u32,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct PipeLayoutInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    set_count: u32,
    sets: *const u64,
    push_count: u32,
    pushes: *const PushRange,
}

#[repr(C)]
struct ShaderInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    code_size: usize,
    code: *const u32,
}

#[repr(C)]
struct StageInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: u32,
    module: u64,
    name: *const c_char,
    spec: *const c_void,
}

#[repr(C)]
struct ComputeInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: StageInfo,
    layout: u64,
    base: u64,
    base_index: i32,
}

#[repr(C)]
struct PoolSize {
    desc_type: u32,
    count: u32,
}

#[repr(C)]
struct PoolInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    max_sets: u32,
    size_count: u32,
    sizes: *const PoolSize,
}

#[repr(C)]
struct SetAlloc {
    s_type: u32,
    p_next: *const c_void,
    pool: u64,
    count: u32,
    layouts: *const u64,
}

#[repr(C)]
struct BufDesc {
    buffer: u64,
    offset: u64,
    range: u64,
}

#[repr(C)]
struct WriteSet {
    s_type: u32,
    p_next: *const c_void,
    dst: u64,
    binding: u32,
    element: u32,
    count: u32,
    desc_type: u32,
    image: *const c_void,
    buffer: *const BufDesc,
    texel: *const c_void,
}

#[repr(C)]
struct CmdPoolInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    family: u32,
}

#[repr(C)]
struct CmdAlloc {
    s_type: u32,
    p_next: *const c_void,
    pool: u64,
    level: u32,
    count: u32,
}

#[repr(C)]
struct FenceInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
}

#[repr(C)]
struct BeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    inherit: *const c_void,
}

#[repr(C)]
struct BufBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access: u32,
    dst_access: u32,
    src_queue: u32,
    dst_queue: u32,
    buffer: u64,
    offset: u64,
    size: u64,
}

#[repr(C)]
struct CopyRegion {
    src: u64,
    dst: u64,
    size: u64,
}

#[repr(C)]
struct SubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_count: u32,
    waits: *const u64,
    wait_stages: *const u32,
    cmd_count: u32,
    cmds: *const u64,
    signal_count: u32,
    signals: *const u64,
}

#[repr(C)]
struct MemBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access: u32,
    dst_access: u32,
}

#[repr(C)]
struct FullDwtDispatchPush {
    level: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
struct FullQuantPush {
    stride_words: u32,
    total8: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
struct FullAnalyzePush {
    count32: u32,
    per_sub: u32,
    shamt: u32,
    aligned: u32,
    epoch: u32,
}

#[repr(C)]
struct FullResolvePush {
    target_words: i32,
    per_sub: u32,
    count32: u32,
    epoch: u32,
}

#[repr(C)]
struct FullPackPush {
    sequence: u32,
    count32: u32,
    payload_bytes: u32,
    max_words: u32,
}

struct Full {
    plan: crate::full::Plan,
    planes: u64,
    planes_mem: u64,
    staging: u64,
    staging_mem: u64,
    map_staging: *mut u8,
    bands: u64,
    bands_mem: u64,
    band_infos: u64,
    band_infos_mem: u64,
    subs: u64,
    subs_mem: u64,
    payload: u64,
    payload_mem: u64,
    savings: u64,
    savings_mem: u64,
    ops: u64,
    ops_mem: u64,
    quant: u64,
    quant_mem: u64,
    blocks: u64,
    blocks_mem: u64,
    bitstream: u64,
    bitstream_mem: u64,
    map_bitstream: *mut u8,
    meta: u64,
    meta_mem: u64,
    map_meta: *mut u8,
    byte_lut: u64,
    byte_lut_mem: u64,
    clusters: u64,
    clusters_mem: u64,
    dwt_jobs_buf: u64,
    dwt_jobs_mem: u64,
}

struct Procs {
    destroy_buffer: FnDestroyBuffer,
    free_mem: FnFreeMem,
    create_buffer: FnCreateBuffer,
    buf_reqs: FnBufReqs,
    alloc: FnAlloc,
    bind: FnBind,
    map: FnMap,
    alloc_sets: FnAllocSets,
    update_sets: FnUpdateSets,
    alloc_cmd: FnAllocCmd,
    begin: FnBegin,
    end: FnEnd,
    bind_pipe: FnBindPipe,
    bind_sets: FnBindSets,
    push: FnPush,
    dispatch: FnDispatch,
    copy: FnCopy,
    fill: FnFill,
    barrier: FnBarrier,
    reset_fence: FnResetFence,
    fence_status: FnFenceStatus,
    submit: FnSubmit,
    wait: FnWait,
    reset_pool: FnResetPool,
}

struct Gpu {
    #[allow(dead_code)]
    lib: *mut c_void,
    device: u64,
    queue: u64,
    cmd_pool: u64,
    cmd: u64,
    fence: u64,
    mem: MemProps,
    full_layout: u64,
    full_set: u64,
    full_pipes: [u64; 6],
    full: Option<Box<Full>>,
    procs: Procs,
}

pub struct Device {
    name: String,
    gpu: std::cell::RefCell<Gpu>,
}

pub fn device_name(device: &Device) -> &str {
    &device.name
}

pub fn create_device(allow_software: bool) -> Result<Device, String> {
    create_device_inner(allow_software).map_err(|err| format!("Vulkan device create failed: {err}"))
}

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
    let mut gpu = device.gpu.borrow_mut();
    unsafe { encode_full(&mut gpu, y, u, v, width, height, chroma, target, sequence) }
        .map_err(|err| format!("Vulkan encode failed: {err}"))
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
    let mut gpu = device.gpu.borrow_mut();
    let first = unsafe { encode_full(&mut gpu, y0, u0, v0, width, height, chroma, target, seq0) }
        .map_err(|err| format!("Vulkan encode failed: {err}"))?;
    let second = unsafe { encode_full(&mut gpu, y1, u1, v1, width, height, chroma, target, seq1) }
        .map_err(|err| format!("Vulkan encode failed: {err}"))?;
    Ok((first, second))
}

unsafe fn full_mem_barrier(
    gpu: &Gpu,
    cmd: u64,
    src_stage: u32,
    dst_stage: u32,
    src_access: u32,
    dst_access: u32,
) {
    let mb = MemBarrier {
        s_type: MEM_BARRIER_STYPE,
        p_next: std::ptr::null(),
        src_access,
        dst_access,
    };
    (gpu.procs.barrier)(
        cmd,
        src_stage,
        dst_stage,
        0,
        0,
        &mb as *const MemBarrier as *const c_void,
        0,
        std::ptr::null(),
        0,
        std::ptr::null(),
    );
}

unsafe fn upload_device_sync(gpu: &mut Gpu, dst: u64, data: &[u8]) -> Result<(), String> {
    let padded = (data.len() + 3) & !3;
    if padded == 0 {
        return Ok(());
    }
    let (src, mem, map) = make_buffer(gpu, padded as u64, BUFFER_TRANSFER_SRC, Place::HostShared)?;
    std::ptr::write_bytes(map, 0, padded);
    std::ptr::copy_nonoverlapping(data.as_ptr(), map, data.len());
    vk((gpu.procs.reset_pool)(gpu.device, gpu.cmd_pool, 0), "vkResetCommandPool")?;
    let begin = BeginInfo { s_type: 42, p_next: std::ptr::null(), flags: 0x1, inherit: std::ptr::null() };
    vk((gpu.procs.begin)(gpu.cmd, &begin), "vkBeginCommandBuffer")?;
    full_mem_barrier(
        gpu,
        gpu.cmd,
        STAGE_HOST,
        STAGE_TRANSFER,
        ACCESS_HOST_WRITE,
        ACCESS_TRANSFER_READ,
    );
    let region = CopyRegion { src: 0, dst: 0, size: padded as u64 };
    (gpu.procs.copy)(gpu.cmd, src, dst, 1, &region);
    full_mem_barrier(
        gpu,
        gpu.cmd,
        STAGE_TRANSFER,
        STAGE_COMPUTE,
        ACCESS_TRANSFER_WRITE,
        ACCESS_SHADER_READ,
    );
    vk((gpu.procs.end)(gpu.cmd), "vkEndCommandBuffer")?;
    vk((gpu.procs.reset_fence)(gpu.device, 1, &gpu.fence), "vkResetFences")?;
    let submit = SubmitInfo {
        s_type: 4,
        p_next: std::ptr::null(),
        wait_count: 0,
        waits: std::ptr::null(),
        wait_stages: std::ptr::null(),
        cmd_count: 1,
        cmds: &gpu.cmd,
        signal_count: 0,
        signals: std::ptr::null(),
    };
    vk((gpu.procs.submit)(gpu.queue, 1, &submit, gpu.fence), "vkQueueSubmit")?;
    wait_fence(gpu, gpu.fence)?;
    (gpu.procs.destroy_buffer)(gpu.device, src, std::ptr::null());
    (gpu.procs.free_mem)(gpu.device, mem, std::ptr::null());
    Ok(())
}

unsafe fn free_full(gpu: &Gpu, full: &Full) {
    for (buf, mem) in [
        (full.planes, full.planes_mem),
        (full.staging, full.staging_mem),
        (full.bands, full.bands_mem),
        (full.band_infos, full.band_infos_mem),
        (full.subs, full.subs_mem),
        (full.payload, full.payload_mem),
        (full.savings, full.savings_mem),
        (full.ops, full.ops_mem),
        (full.quant, full.quant_mem),
        (full.blocks, full.blocks_mem),
        (full.bitstream, full.bitstream_mem),
        (full.meta, full.meta_mem),
        (full.byte_lut, full.byte_lut_mem),
        (full.clusters, full.clusters_mem),
        (full.dwt_jobs_buf, full.dwt_jobs_mem),
    ] {
        if buf != 0 {
            (gpu.procs.destroy_buffer)(gpu.device, buf, std::ptr::null());
        }
        if mem != 0 {
            (gpu.procs.free_mem)(gpu.device, mem, std::ptr::null());
        }
    }
}

unsafe fn prepare_full(
    gpu: &mut Gpu,
    width: u32,
    height: u32,
    chroma_444: bool,
    cw: u32,
    ch: u32,
) -> Result<(), String> {
    if let Some(old) = gpu.full.take() {
        free_full(gpu, &old);
    }
    let plan = crate::full::build_plan(width, height, chroma_444, cw, ch)?;
    let count32 = plan.count32;
    let total8 = plan.total8;
    let savings_u32 = crate::full::SAVINGS_WORDS;
    let ops_entries = plan.ops_entries;
    let meta_padded = plan.meta_bytes;

    let make_dev = |size: u64, usage: u32| make_buffer(gpu, size.max(4), usage, Place::Device);
    let (planes, planes_mem, _) =
        make_buffer(gpu, plan.in_bytes.max(4) as u64, BUFFER_STORAGE | BUFFER_TRANSFER_DST, Place::Device)?;
    let (staging, staging_mem, map_staging) =
        make_buffer(gpu, plan.in_bytes.max(4) as u64, BUFFER_TRANSFER_SRC, Place::HostShared)?;
    let (bands, bands_mem, _) =
        make_dev((plan.total_floats * 4) as u64, BUFFER_STORAGE | BUFFER_TRANSFER_DST)?;
    let (band_infos_buf, band_infos_mem, _) =
        make_dev(plan.band_info_bytes.len() as u64, BUFFER_STORAGE | BUFFER_TRANSFER_DST)?;
    let (subs, subs_mem, _) = make_dev((total8 * 144) as u64, BUFFER_STORAGE)?;
    let (payload, payload_mem, _) =
        make_dev((total8 * crate::full::PAYLOAD_STRIDE_BYTES).max(4) as u64, BUFFER_STORAGE)?;
    let (savings, savings_mem, _) =
        make_dev((savings_u32 * 4) as u64, BUFFER_STORAGE | BUFFER_TRANSFER_DST)?;
    let (ops, ops_mem, _) =
        make_dev((ops_entries * 8) as u64, BUFFER_STORAGE | BUFFER_TRANSFER_DST)?;
    let (quant, quant_mem, _) =
        make_dev((count32 * 4).max(4) as u64, BUFFER_STORAGE | BUFFER_TRANSFER_DST)?;
    let (blocks_buf, blocks_mem, _) =
        make_dev(plan.block_bytes.len() as u64, BUFFER_STORAGE | BUFFER_TRANSFER_DST)?;
    let (bitstream, bitstream_mem, map_bitstream) = make_buffer(
        gpu,
        (plan.bitstream_words * 4) as u64,
        BUFFER_STORAGE,
        Place::HostShared,
    )?;
    let (meta, meta_mem, map_meta) =
        make_buffer(gpu, meta_padded as u64, BUFFER_STORAGE, Place::HostShared)?;
    let (byte_lut, byte_lut_mem, _) =
        make_dev(plan.lut_bytes.len() as u64, BUFFER_STORAGE | BUFFER_TRANSFER_DST)?;
    let (clusters_buf, clusters_mem, _) =
        make_dev(plan.cluster_bytes.len() as u64, BUFFER_STORAGE | BUFFER_TRANSFER_DST)?;
    let (dwt_jobs_buf, dwt_jobs_mem, _) =
        make_dev(plan.dwt_job_bytes.len() as u64, BUFFER_STORAGE | BUFFER_TRANSFER_DST)?;

    let full = Box::new(Full {
        plan,
        planes,
        planes_mem,
        staging,
        staging_mem,
        map_staging,
        bands,
        bands_mem,
        band_infos: band_infos_buf,
        band_infos_mem,
        subs,
        subs_mem,
        payload,
        payload_mem,
        savings,
        savings_mem,
        ops,
        ops_mem,
        quant,
        quant_mem,
        blocks: blocks_buf,
        blocks_mem,
        bitstream,
        bitstream_mem,
        map_bitstream,
        meta,
        meta_mem,
        map_meta,
        byte_lut,
        byte_lut_mem,
        clusters: clusters_buf,
        clusters_mem,
        dwt_jobs_buf,
        dwt_jobs_mem,
    });
    upload_device_sync(gpu, full.byte_lut, &full.plan.lut_bytes)?;
    upload_device_sync(gpu, full.band_infos, &full.plan.band_info_bytes)?;
    upload_device_sync(gpu, full.blocks, &full.plan.block_bytes)?;
    upload_device_sync(gpu, full.clusters, &full.plan.cluster_bytes)?;
    upload_device_sync(gpu, full.dwt_jobs_buf, &full.plan.dwt_job_bytes)?;
    let zero_ops = vec![0u8; ops_entries * 8];
    upload_device_sync(gpu, full.ops, &zero_ops)?;
    let bufs = [
        full.planes,
        full.bands,
        full.band_infos,
        full.subs,
        full.payload,
        full.savings,
        full.ops,
        full.quant,
        full.blocks,
        full.bitstream,
        full.meta,
        full.byte_lut,
        full.clusters,
        full.dwt_jobs_buf,
    ];
    let descs: [BufDesc; 14] = std::array::from_fn(|i| BufDesc {
        buffer: bufs[i],
        offset: 0,
        range: WHOLE,
    });
    let writes: [WriteSet; 14] = std::array::from_fn(|i| WriteSet {
        s_type: 35,
        p_next: std::ptr::null(),
        dst: gpu.full_set,
        binding: i as u32,
        element: 0,
        count: 1,
        desc_type: DESC_STORAGE,
        image: std::ptr::null(),
        buffer: &descs[i],
        texel: std::ptr::null(),
    });
    (gpu.procs.update_sets)(gpu.device, 14, writes.as_ptr(), 0, std::ptr::null());
    gpu.full = Some(full);
    Ok(())
}

unsafe fn encode_full(
    gpu: &mut Gpu,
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
    let need_prepare = match &gpu.full {
        None => true,
        Some(f) => f.plan.width != width || f.plan.height != height || f.plan.chroma_444 != chroma_444,
    };
    if need_prepare {
        prepare_full(gpu, width, height, chroma_444, cw, ch)?;
    }
    let full = gpu.full.as_ref().ok_or("Vulkan pipeline was not prepared")?;
    std::ptr::copy_nonoverlapping(y.as_ptr(), full.map_staging, yb);
    std::ptr::copy_nonoverlapping(u.as_ptr(), full.map_staging.add(yb), cb);
    std::ptr::copy_nonoverlapping(v.as_ptr(), full.map_staging.add(yb + cb), cb);
    let meta_ptr = full.map_meta as *mut u32;
    *meta_ptr.add(full.plan.count32 * 2) = 0;
    let epoch = {
        use std::sync::atomic::{AtomicU32, Ordering};
        static EPOCH: AtomicU32 = AtomicU32::new(0);
        let v = (EPOCH.fetch_add(1, Ordering::Relaxed).wrapping_add(1)) & 0x0fff_ffff;
        if v == 0 { 1 } else { v }
    };

    let cmd = gpu.cmd;
    vk((gpu.procs.reset_pool)(gpu.device, gpu.cmd_pool, 0), "vkResetCommandPool")?;
    let begin = BeginInfo { s_type: 42, p_next: std::ptr::null(), flags: 0x1, inherit: std::ptr::null() };
    vk((gpu.procs.begin)(cmd, &begin), "vkBeginCommandBuffer")?;
    full_mem_barrier(
        gpu,
        cmd,
        STAGE_HOST,
        STAGE_TRANSFER | STAGE_COMPUTE,
        ACCESS_HOST_WRITE,
        ACCESS_TRANSFER_READ | ACCESS_SHADER_READ | ACCESS_SHADER_WRITE,
    );
    let copy = CopyRegion { src: 0, dst: 0, size: (yb + 2 * cb) as u64 };
    (gpu.procs.copy)(cmd, full.staging, full.planes, 1, &copy);
    let savings_bytes = (2052usize * 4) as u64;
    let quant_bytes = (full.plan.count32 * 4).max(4) as u64;
    (gpu.procs.fill)(cmd, full.savings, 0, savings_bytes, 0);
    (gpu.procs.fill)(cmd, full.quant, 0, quant_bytes, 0);
    full_mem_barrier(
        gpu,
        cmd,
        STAGE_TRANSFER,
        STAGE_COMPUTE,
        ACCESS_TRANSFER_WRITE,
        ACCESS_SHADER_READ | ACCESS_SHADER_WRITE,
    );

    (gpu.procs.bind_pipe)(cmd, BIND_COMPUTE, gpu.full_pipes[0]);
    (gpu.procs.bind_sets)(
        cmd,
        BIND_COMPUTE,
        gpu.full_layout,
        0,
        1,
        &gpu.full_set,
        0,
        std::ptr::null(),
    );
    for level in 0..5usize {
        let comps = if level == 0 && !full.plan.chroma_444 { 1 } else { 3 };
        let (gx, gy) = full.plan.dwt_grids[level];
        let dpush = FullDwtDispatchPush { level: level as u32, pad0: 0, pad1: 0, pad2: 0 };
        (gpu.procs.push)(
            cmd,
            gpu.full_layout,
            STAGE_COMPUTE,
            0,
            std::mem::size_of::<FullDwtDispatchPush>() as u32,
            &dpush as *const FullDwtDispatchPush as *const u8,
        );
        (gpu.procs.dispatch)(cmd, gx, gy, comps as u32);
        full_mem_barrier(
            gpu,
            cmd,
            STAGE_COMPUTE,
            STAGE_COMPUTE,
            ACCESS_SHADER_WRITE,
            ACCESS_SHADER_READ | ACCESS_SHADER_WRITE,
        );
    }

    let bind_stage = |pipe_idx: usize| {
        (gpu.procs.bind_pipe)(cmd, BIND_COMPUTE, gpu.full_pipes[pipe_idx]);
        (gpu.procs.bind_sets)(
            cmd,
            BIND_COMPUTE,
            gpu.full_layout,
            0,
            1,
            &gpu.full_set,
            0,
            std::ptr::null(),
        );
    };
    bind_stage(1);
    let qpush = FullQuantPush {
        stride_words: crate::full::PAYLOAD_STRIDE_WORDS as u32,
        total8: full.plan.total8 as u32,
        pad0: 0,
        pad1: 0,
    };
    (gpu.procs.push)(
        cmd,
        gpu.full_layout,
        STAGE_COMPUTE,
        0,
        std::mem::size_of::<FullQuantPush>() as u32,
        &qpush as *const FullQuantPush as *const u8,
    );
    (gpu.procs.dispatch)(cmd, ((full.plan.total8 as u32) + 63) / 64, 1, 1);
    full_mem_barrier(
        gpu,
        cmd,
        STAGE_COMPUTE,
        STAGE_COMPUTE,
        ACCESS_SHADER_WRITE,
        ACCESS_SHADER_READ | ACCESS_SHADER_WRITE,
    );

    bind_stage(2);
    let apush = FullAnalyzePush {
        count32: full.plan.count32 as u32,
        per_sub: full.plan.per_sub as u32,
        shamt: full.plan.shamt,
        aligned: full.plan.aligned,
        epoch,
    };
    (gpu.procs.push)(
        cmd,
        gpu.full_layout,
        STAGE_COMPUTE,
        0,
        std::mem::size_of::<FullAnalyzePush>() as u32,
        &apush as *const FullAnalyzePush as *const u8,
    );
    (gpu.procs.dispatch)(cmd, ((full.plan.count32 as u32) + 1) / 2, 1, 1);
    full_mem_barrier(
        gpu,
        cmd,
        STAGE_COMPUTE,
        STAGE_COMPUTE,
        ACCESS_SHADER_WRITE,
        ACCESS_SHADER_READ | ACCESS_SHADER_WRITE,
    );

    bind_stage(3);
    (gpu.procs.dispatch)(cmd, 1, 1, 1);
    full_mem_barrier(
        gpu,
        cmd,
        STAGE_COMPUTE,
        STAGE_COMPUTE,
        ACCESS_SHADER_WRITE,
        ACCESS_SHADER_READ | ACCESS_SHADER_WRITE,
    );

    bind_stage(4);
    let mut words_budget = target;
    if words_budget >= 8 {
        words_budget -= 8;
    }
    let rpush = FullResolvePush {
        target_words: (words_budget / 4) as i32,
        per_sub: full.plan.per_sub as u32,
        count32: full.plan.count32 as u32,
        epoch,
    };
    (gpu.procs.push)(
        cmd,
        gpu.full_layout,
        STAGE_COMPUTE,
        0,
        std::mem::size_of::<FullResolvePush>() as u32,
        &rpush as *const FullResolvePush as *const u8,
    );
    (gpu.procs.dispatch)(cmd, 32, 1, 1);
    full_mem_barrier(
        gpu,
        cmd,
        STAGE_COMPUTE,
        STAGE_COMPUTE,
        ACCESS_SHADER_WRITE,
        ACCESS_SHADER_READ | ACCESS_SHADER_WRITE,
    );

    bind_stage(5);
    let ppush = FullPackPush {
        sequence: sequence & 7,
        count32: full.plan.count32 as u32,
        payload_bytes: (full.plan.total8 * crate::full::PAYLOAD_STRIDE_BYTES) as u32,
        max_words: crate::full::MAX_PACKET_WORDS as u32,
    };
    (gpu.procs.push)(
        cmd,
        gpu.full_layout,
        STAGE_COMPUTE,
        0,
        std::mem::size_of::<FullPackPush>() as u32,
        &ppush as *const FullPackPush as *const u8,
    );
    (gpu.procs.dispatch)(cmd, full.plan.count32 as u32, 1, 1);
    vk((gpu.procs.end)(cmd), "vkEndCommandBuffer")?;
    vk((gpu.procs.reset_fence)(gpu.device, 1, &gpu.fence), "vkResetFences")?;
    let submit = SubmitInfo {
        s_type: 4,
        p_next: std::ptr::null(),
        wait_count: 0,
        waits: std::ptr::null(),
        wait_stages: std::ptr::null(),
        cmd_count: 1,
        cmds: &cmd,
        signal_count: 0,
        signals: std::ptr::null(),
    };
    vk((gpu.procs.submit)(gpu.queue, 1, &submit, gpu.fence), "vkQueueSubmit")?;
    wait_fence(gpu, gpu.fence)?;

    let meta = std::slice::from_raw_parts(full.map_meta as *const u32, full.plan.count32 * 2);
    let bits = std::slice::from_raw_parts(
        full.map_bitstream as *const u8,
        full.plan.bitstream_words * 4,
    );
    let packed = crate::full::gather_packed(full.plan.count32, meta, bits)?;
    Ok(FrameBits {
        width,
        height,
        chroma_444,
        blocks: Vec::new(),
        packed: Some(packed),
    })
}

unsafe fn wait_fence(gpu: &Gpu, fence: u64) -> Result<(), String> {
    // Spin briefly on the status before falling back to the blocking wait.
    // The driver's wait wakeup adds latency on short frames.
    for _ in 0..20_000u32 {
        let r = (gpu.procs.fence_status)(gpu.device, fence);
        if r == 0 {
            return Ok(());
        }
        if r != 1 {
            return vk(r, "vkGetFenceStatus");
        }
        std::hint::spin_loop();
    }
    vk((gpu.procs.wait)(gpu.device, 1, &fence, 1, 30_000_000_000), "vkWaitForFences")
}

fn create_device_inner(allow_software: bool) -> Result<Device, String> {
    for blob in [
        SPV_DWT, SPV_QUANT, SPV_ANALYZE, SPV_FINALIZE, SPV_RESOLVE, SPV_PACK,
    ] {
        if blob.len() < 20 || blob.len() % 4 != 0 || blob[0..4] != [0x03, 0x02, 0x23, 0x07] {
            return Err("embedded SPIR-V is not a shader module".into());
        }
    }
    let (lib, get) = open_loader()?;
    unsafe {
        let create_instance: FnCreateInstance = load(&get, 0, "vkCreateInstance")?;
        let app_name = CString::new("pyrowave-rs").unwrap();
        let app = AppInfo {
            s_type: 0,
            p_next: std::ptr::null(),
            name: app_name.as_ptr(),
            app_version: 0,
            engine: std::ptr::null(),
            engine_version: 0,
            api: API_1_0,
        };
        let info = InstanceInfo {
            s_type: 1,
            p_next: std::ptr::null(),
            flags: 0,
            app: &app,
            layer_count: 0,
            layers: std::ptr::null(),
            ext_count: 0,
            exts: std::ptr::null(),
        };
        let mut instance = 0u64;
        vk(create_instance(&info, std::ptr::null(), &mut instance), "vkCreateInstance")?;
        let enum_phys: FnEnumPhys = load(&get, instance, "vkEnumeratePhysicalDevices")?;
        let props: FnProps = load(&get, instance, "vkGetPhysicalDeviceProperties")?;
        let families_fn: FnQueueFamilies = load(&get, instance, "vkGetPhysicalDeviceQueueFamilyProperties")?;
        let create_device: FnCreateDevice = load(&get, instance, "vkCreateDevice")?;
        let get_queue: FnGetQueue = load(&get, instance, "vkGetDeviceQueue")?;
        let mut count = 0u32;
        vk(enum_phys(instance, &mut count, std::ptr::null_mut()), "vkEnumeratePhysicalDevices")?;
        if count == 0 {
            return Err("no physical device".into());
        }
        let mut phys = vec![0u64; count as usize];
        vk(enum_phys(instance, &mut count, phys.as_mut_ptr()), "vkEnumeratePhysicalDevices")?;
        let mut chosen: Option<(u64, u32, String, u32)> = None;
        let mut software_name = String::new();
        for p in phys {
            let mut raw = vec![0u8; 4096];
            props(p, raw.as_mut_ptr());
            let vendor = u32::from_le_bytes(raw[8..12].try_into().unwrap());
            let device_type = u32::from_le_bytes(raw[16..20].try_into().unwrap());
            let name = cstr_at(&raw[20..20 + 256]);
            let software = device_type == 4
                || vendor == 0x10005
                || name_is_software(&name);
            if software {
                software_name = name.clone();
                if !allow_software {
                    continue;
                }
            }
            let mut nfam = 0u32;
            families_fn(p, &mut nfam, std::ptr::null_mut());
            if nfam == 0 {
                continue;
            }
            let mut fams = vec![
                QueueFamily { flags: 0, count: 0, timestamp: 0, gx: 0, gy: 0, gz: 0 };
                nfam as usize
            ];
            families_fn(p, &mut nfam, fams.as_mut_ptr());
            let Some(family) = fams.iter().position(|f| f.flags & QUEUE_COMPUTE != 0) else {
                continue;
            };
            let better = match &chosen {
                None => true,
                Some((_, _, _, old_vendor)) => vendor == 0x10de && *old_vendor != 0x10de,
            };
            if better {
                chosen = Some((p, family as u32, name, vendor));
            }
        }
        let Some((phys, family, name, _vendor)) = chosen else {
            if !software_name.is_empty() && !allow_software {
                return Err(format!("software device '{software_name}' rejected"));
            }
            return Err("no hardware Vulkan device with a compute queue".into());
        };
        let prio = 1.0f32;
        let queue = QueueInfo {
            s_type: 2,
            p_next: std::ptr::null(),
            flags: 0,
            family,
            count: 1,
            priorities: &prio,
        };
        let dev_info = DeviceInfo {
            s_type: 3,
            p_next: std::ptr::null(),
            flags: 0,
            queue_count: 1,
            queues: &queue,
            layer_count: 0,
            layers: std::ptr::null(),
            ext_count: 0,
            exts: std::ptr::null(),
            features: std::ptr::null(),
        };
        let mut device = 0u64;
        vk(create_device(phys, &dev_info, std::ptr::null(), &mut device), "vkCreateDevice")?;
        let mut queue_h = 0u64;
        get_queue(device, family, 0, &mut queue_h);

        let mem_props: FnMemProps = load(&get, instance, "vkGetPhysicalDeviceMemoryProperties")?;
        let mut mem = std::mem::zeroed::<MemProps>();
        mem_props(phys, &mut mem);
        let procs = Procs {
            destroy_buffer: load(&get, instance, "vkDestroyBuffer")?,
            free_mem: load(&get, instance, "vkFreeMemory")?,
            create_buffer: load(&get, instance, "vkCreateBuffer")?,
            buf_reqs: load(&get, instance, "vkGetBufferMemoryRequirements")?,
            alloc: load(&get, instance, "vkAllocateMemory")?,
            bind: load(&get, instance, "vkBindBufferMemory")?,
            map: load(&get, instance, "vkMapMemory")?,
            alloc_sets: load(&get, instance, "vkAllocateDescriptorSets")?,
            update_sets: load(&get, instance, "vkUpdateDescriptorSets")?,
            alloc_cmd: load(&get, instance, "vkAllocateCommandBuffers")?,
            begin: load(&get, instance, "vkBeginCommandBuffer")?,
            end: load(&get, instance, "vkEndCommandBuffer")?,
            bind_pipe: load(&get, instance, "vkCmdBindPipeline")?,
            bind_sets: load(&get, instance, "vkCmdBindDescriptorSets")?,
            push: load(&get, instance, "vkCmdPushConstants")?,
            dispatch: load(&get, instance, "vkCmdDispatch")?,
            copy: load(&get, instance, "vkCmdCopyBuffer")?,
            fill: load(&get, instance, "vkCmdFillBuffer")?,
            barrier: load(&get, instance, "vkCmdPipelineBarrier")?,
            reset_fence: load(&get, instance, "vkResetFences")?,
            fence_status: load(&get, instance, "vkGetFenceStatus")?,
            submit: load(&get, instance, "vkQueueSubmit")?,
            wait: load(&get, instance, "vkWaitForFences")?,
            reset_pool: load(&get, instance, "vkResetCommandPool")?,
        };
        let create_shader: FnCreateShader = load(&get, instance, "vkCreateShaderModule")?;
        let set_layout_fn: FnSetLayout = load(&get, instance, "vkCreateDescriptorSetLayout")?;
        let pipe_layout_fn: FnPipeLayout = load(&get, instance, "vkCreatePipelineLayout")?;
        let pipe_fn: FnComputePipe = load(&get, instance, "vkCreateComputePipelines")?;
        let pool_fn: FnPool = load(&get, instance, "vkCreateDescriptorPool")?;
        let cmd_pool_info = CmdPoolInfo { s_type: 39, p_next: std::ptr::null(), flags: 0, family };
        let cmd_pool_fn: FnCmdPool = load(&get, instance, "vkCreateCommandPool")?;
        let mut cmd_pool = 0u64;
        vk(cmd_pool_fn(device, &cmd_pool_info, std::ptr::null(), &mut cmd_pool), "vkCreateCommandPool")?;
        let cmd_alloc = CmdAlloc { s_type: 40, p_next: std::ptr::null(), pool: cmd_pool, level: 0, count: 1 };
        let mut cmds = [0u64; 1];
        vk((procs.alloc_cmd)(device, &cmd_alloc, cmds.as_mut_ptr()), "vkAllocateCommandBuffers")?;
        let cmd = cmds[0];
        let fence_info = FenceInfo { s_type: 8, p_next: std::ptr::null(), flags: 0 };
        let fence_fn: FnFence = load(&get, instance, "vkCreateFence")?;
        let mut fence = 0u64;
        vk(fence_fn(device, &fence_info, std::ptr::null(), &mut fence), "vkCreateFence")?;
        let entry = CString::new("main").unwrap();

        let full_bindings: Vec<Binding> = (0..FULL_BINDINGS)
            .map(|b| Binding {
                binding: b,
                desc_type: DESC_STORAGE,
                count: 1,
                stages: STAGE_COMPUTE,
                samplers: std::ptr::null(),
            })
            .collect();
        let full_set_info = SetLayoutInfo {
            s_type: 32,
            p_next: std::ptr::null(),
            flags: 0,
            count: FULL_BINDINGS,
            bindings: full_bindings.as_ptr(),
        };
        let mut full_set_layout = 0u64;
        vk(
            set_layout_fn(device, &full_set_info, std::ptr::null(), &mut full_set_layout),
            "vkCreateDescriptorSetLayout",
        )?;
        let full_push = PushRange { stages: STAGE_COMPUTE, offset: 0, size: FULL_PUSH_BYTES };
        let full_pipe_info = PipeLayoutInfo {
            s_type: 30,
            p_next: std::ptr::null(),
            flags: 0,
            set_count: 1,
            sets: &full_set_layout,
            push_count: 1,
            pushes: &full_push,
        };
        let mut full_layout = 0u64;
        vk(
            pipe_layout_fn(device, &full_pipe_info, std::ptr::null(), &mut full_layout),
            "vkCreatePipelineLayout",
        )?;
        let full_pool_size = PoolSize { desc_type: DESC_STORAGE, count: FULL_BINDINGS };
        let full_pool_info = PoolInfo {
            s_type: 33,
            p_next: std::ptr::null(),
            flags: 0,
            max_sets: 1,
            size_count: 1,
            sizes: &full_pool_size,
        };
        let mut full_pool = 0u64;
        vk(pool_fn(device, &full_pool_info, std::ptr::null(), &mut full_pool), "vkCreateDescriptorPool")?;
        let full_set_alloc = SetAlloc {
            s_type: 34,
            p_next: std::ptr::null(),
            pool: full_pool,
            count: 1,
            layouts: &full_set_layout,
        };
        let mut full_set = 0u64;
        vk((procs.alloc_sets)(device, &full_set_alloc, &mut full_set), "vkAllocateDescriptorSets")?;
        let mut full_pipes = [0u64; 6];
        for (i, blob) in [SPV_DWT, SPV_QUANT, SPV_ANALYZE, SPV_FINALIZE, SPV_RESOLVE, SPV_PACK]
            .iter()
            .enumerate()
        {
            let sh_info = ShaderInfo {
                s_type: 16,
                p_next: std::ptr::null(),
                flags: 0,
                code_size: blob.len(),
                code: blob.as_ptr() as *const u32,
            };
            let mut module = 0u64;
            vk(create_shader(device, &sh_info, std::ptr::null(), &mut module), "vkCreateShaderModule")?;
            let st = StageInfo {
                s_type: 18,
                p_next: std::ptr::null(),
                flags: 0,
                stage: STAGE_COMPUTE,
                module,
                name: entry.as_ptr(),
                spec: std::ptr::null(),
            };
            let ci = ComputeInfo {
                s_type: 29,
                p_next: std::ptr::null(),
                flags: 0,
                stage: st,
                layout: full_layout,
                base: 0,
                base_index: -1,
            };
            vk(pipe_fn(device, 0, 1, &ci, std::ptr::null(), &mut full_pipes[i]), "vkCreateComputePipelines")?;
        }
        Ok(Device {
            name,
            gpu: std::cell::RefCell::new(Gpu {
                lib,
                device,
                queue: queue_h,
                cmd_pool,
                cmd,
                fence,
                mem,
                full_layout,
                full_set,
                full_pipes,
                full: None,
                procs,
            }),
        })
    }
}

enum Place {
    Device,
    HostShared,
}

unsafe fn make_buffer(gpu: &Gpu, size: u64, usage: u32, place: Place) -> Result<(u64, u64, *mut u8), String> {
    let info = BufferInfo {
        s_type: 12,
        p_next: std::ptr::null(),
        flags: 0,
        size,
        usage,
        sharing: 0,
        family_count: 0,
        families: std::ptr::null(),
    };
    let mut buffer = 0u64;
    vk((gpu.procs.create_buffer)(gpu.device, &info, std::ptr::null(), &mut buffer), "vkCreateBuffer")?;
    let mut req = MemReq { size: 0, alignment: 0, bits: 0, _pad: 0 };
    (gpu.procs.buf_reqs)(gpu.device, buffer, &mut req);
    let index = match mem_index(&gpu.mem, req.bits, &place) {
        Ok(index) => index,
        Err(err) => {
            (gpu.procs.destroy_buffer)(gpu.device, buffer, std::ptr::null());
            return Err(err);
        }
    };
    let alloc = AllocInfo { s_type: 5, p_next: std::ptr::null(), size: req.size.max(size), index };
    let mut memory = 0u64;
    vk((gpu.procs.alloc)(gpu.device, &alloc, std::ptr::null(), &mut memory), "vkAllocateMemory")?;
    vk((gpu.procs.bind)(gpu.device, buffer, memory, 0), "vkBindBufferMemory")?;
    let mut mapped = std::ptr::null_mut();
    if !matches!(place, Place::Device) {
        vk((gpu.procs.map)(gpu.device, memory, 0, WHOLE, 0, &mut mapped), "vkMapMemory")?;
    }
    Ok((buffer, memory, mapped as *mut u8))
}

fn mem_index(mem: &MemProps, bits: u32, place: &Place) -> Result<u32, String> {
    let mut fallback = None;
    for i in 0..mem.type_count {
        if bits & (1 << i) == 0 {
            continue;
        }
        let flags = mem.types[i as usize].flags;
        match place {
            Place::Device => {
                if flags & MEM_DEVICE_LOCAL == 0 {
                    continue;
                }
                if flags & MEM_HOST_VISIBLE == 0 {
                    return Ok(i);
                }
                fallback = Some(i);
            }
            Place::HostShared => {
                let host = MEM_HOST_VISIBLE | MEM_HOST_COHERENT;
                if flags & host != host {
                    continue;
                }
                if flags & MEM_HOST_CACHED != 0 {
                    return Ok(i);
                }
                fallback = Some(i);
            }
        }
    }
    fallback.ok_or_else(|| "no compatible Vulkan memory type".to_string())
}

fn name_is_software(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.contains("lavapipe") || n.contains("llvmpipe") || n.contains("swiftshader")
}

fn cstr_at(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn vk(res: i32, what: &str) -> Result<(), String> {
    if res == 0 {
        Ok(())
    } else {
        Err(format!("{what} returned {res}"))
    }
}

unsafe fn load<T: Copy>(get: &GetProc, obj: u64, name: &str) -> Result<T, String> {
    let c = CString::new(name).unwrap();
    let p = get(obj, c.as_ptr());
    if p.is_null() {
        return Err(format!("missing {name}"));
    }
    Ok(std::mem::transmute_copy(&p))
}

#[cfg(unix)]
fn open_loader() -> Result<(*mut c_void, GetProc), String> {
    // NixOS keeps the loader and ICDs off the default soname path. Publish the
    // ICD JSON list only when the caller has not already chosen drivers.
    publish_driver_files();
    unsafe {
        for name in [b"libvulkan.so.1\0".as_slice(), b"libvulkan.so\0".as_slice()] {
            if let Some(got) = open_named(name.as_ptr() as *const c_char) {
                return Ok(got);
            }
        }
        let mut paths = nix_store_loaders();
        let run = std::path::PathBuf::from("/run/opengl-driver/lib/libvulkan.so.1");
        if run.is_file() {
            paths.push(run);
        }
        paths.sort_by(|a, b| loader_rank(b).cmp(&loader_rank(a)));
        let mut last = String::from("libvulkan.so.1: dlopen failed");
        for path in &paths {
            let text = path.to_string_lossy();
            let Ok(c) = CString::new(text.as_ref()) else {
                continue;
            };
            if let Some(got) = open_named(c.as_ptr()) {
                return Ok(got);
            }
            last = format!("{text}: {}", dlerror_text());
        }
        if paths.is_empty() {
            let extra = dlerror_text();
            if !extra.is_empty() {
                last = format!("libvulkan.so.1: dlopen failed: {extra}");
            }
        }
        Err(last)
    }
}

#[cfg(unix)]
unsafe fn open_named(name: *const c_char) -> Option<(*mut c_void, GetProc)> {
    let handle = dlopen(name, 2);
    if handle.is_null() {
        return None;
    }
    let sym = dlsym(handle, b"vkGetInstanceProcAddr\0".as_ptr() as *const c_char);
    if sym.is_null() {
        dlclose(handle);
        return None;
    }
    let get: GetProc = std::mem::transmute(sym);
    Some((handle, get))
}

/// Highest `vulkan-loader` version under `/nix/store`, without a store hash.
#[cfg(unix)]
fn nix_store_loaders() -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir("/nix/store") else {
        return out;
    };
    for ent in rd.flatten() {
        let name = ent.file_name();
        let name = name.to_string_lossy();
        if !name.contains("-vulkan-loader-") {
            continue;
        }
        let lib = ent.path().join("lib").join("libvulkan.so.1");
        if lib.is_file() {
            out.push(lib);
        }
    }
    out
}

#[cfg(unix)]
fn loader_rank(path: &std::path::Path) -> (u32, u32, u32, u32) {
    let text = path.to_string_lossy();
    let Some(rest) = text.split("-vulkan-loader-").nth(1) else {
        return (0, 0, 0, 0);
    };
    let ver = rest.split('/').next().unwrap_or("");
    let mut parts = ver.split('.').map(|p| p.parse::<u32>().unwrap_or(0));
    (
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
    )
}

#[cfg(unix)]
fn getenv_set(key: &str) -> bool {
    let Ok(k) = CString::new(key) else {
        return false;
    };
    extern "C" {
        fn getenv(name: *const c_char) -> *const c_char;
    }
    unsafe { !getenv(k.as_ptr()).is_null() }
}

/// Point the loader at one ICD JSON (for example lavapipe) when the caller has
/// not already set `VK_DRIVER_FILES` or `VK_ICD_FILENAMES`.
#[cfg(all(unix, test))]
fn pin_named_icd(needle: &str) {
    if getenv_set("VK_DRIVER_FILES") || getenv_set("VK_ICD_FILENAMES") {
        return;
    }
    let dir = std::path::Path::new("/run/opengl-driver/share/vulkan/icd.d");
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let needle = needle.to_ascii_lowercase();
    let Some(path) = rd.flatten().map(|ent| ent.path()).find(|p| {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
        name.contains(&needle) && name.ends_with(".json")
    }) else {
        return;
    };
    let Ok(key) = CString::new("VK_DRIVER_FILES") else {
        return;
    };
    let Ok(val) = CString::new(path.to_string_lossy().as_ref()) else {
        return;
    };
    extern "C" {
        fn setenv(name: *const c_char, value: *const c_char, overwrite: i32) -> i32;
    }
    unsafe {
        let _ = setenv(key.as_ptr(), val.as_ptr(), 0);
    }
}

#[cfg(all(not(unix), test))]
fn pin_named_icd(_needle: &str) {}

#[cfg(unix)]
fn publish_driver_files() {
    if getenv_set("VK_DRIVER_FILES") || getenv_set("VK_ICD_FILENAMES") {
        return;
    }
    let dir = std::path::Path::new("/run/opengl-driver/share/vulkan/icd.d");
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<std::path::PathBuf> = rd
        .flatten()
        .map(|ent| ent.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
        .collect();
    files.sort();
    if files.is_empty() {
        return;
    }
    let joined = files.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join(":");
    let Ok(key) = CString::new("VK_DRIVER_FILES") else {
        return;
    };
    let Ok(val) = CString::new(joined) else {
        return;
    };
    extern "C" {
        fn setenv(name: *const c_char, value: *const c_char, overwrite: i32) -> i32;
    }
    unsafe {
        let _ = setenv(key.as_ptr(), val.as_ptr(), 0);
    }
}

#[cfg(unix)]
fn dlerror_text() -> String {
    extern "C" {
        fn dlerror() -> *mut c_char;
    }
    unsafe {
        let p = dlerror();
        if p.is_null() {
            return String::new();
        }
        std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

#[cfg(unix)]
unsafe fn dlopen(name: *const c_char, flags: i32) -> *mut c_void {
    extern "C" {
        fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
    }
    dlopen(name, flags)
}

#[cfg(unix)]
unsafe fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void {
    extern "C" {
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    dlsym(handle, name)
}

#[cfg(unix)]
unsafe fn dlclose(handle: *mut c_void) {
    extern "C" {
        fn dlclose(handle: *mut c_void) -> i32;
    }
    let _ = dlclose(handle);
}

#[cfg(windows)]
fn open_loader() -> Result<(*mut c_void, GetProc), String> {
    unsafe {
        extern "system" {
            fn LoadLibraryA(name: *const c_char) -> *mut c_void;
            fn LoadLibraryExA(name: *const c_char, file: *mut c_void, flags: u32) -> *mut c_void;
            fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
            fn GetLastError() -> u32;
            fn GetEnvironmentVariableA(name: *const c_char, buf: *mut c_char, n: u32) -> u32;
            fn SetEnvironmentVariableA(name: *const c_char, value: *const c_char) -> i32;
        }
        // LOAD_WITH_ALTERED_SEARCH_PATH: the lavapipe shim loads vulkan_lvp.dll
        // from its own directory. A bare name would not find that sibling.
        const ALTERED_SEARCH: u32 = 0x0000_0008;
        let mut last_err = 0u32;
        let mut handle = LoadLibraryA(b"vulkan-1.dll\0".as_ptr() as *const c_char);
        if handle.is_null() {
            last_err = GetLastError();
            // Lavapipe reads this when the ICD is first loaded. 128 and 256
            // fail encoder_create; 512 is the width the bundled driver was built for.
            let mut width = [0u8; 8];
            let have = GetEnvironmentVariableA(
                b"LP_NATIVE_VECTOR_WIDTH\0".as_ptr() as *const c_char,
                width.as_mut_ptr() as *mut c_char,
                8,
            );
            if have == 0 {
                SetEnvironmentVariableA(
                    b"LP_NATIVE_VECTOR_WIDTH\0".as_ptr() as *const c_char,
                    b"512\0".as_ptr() as *const c_char,
                );
            }
            handle = LoadLibraryExA(
                b"C:\\Program Files\\etherquic\\vulkan-cpu\\vulkan-1.dll\0".as_ptr() as *const c_char,
                std::ptr::null_mut(),
                ALTERED_SEARCH,
            );
            if handle.is_null() {
                last_err = GetLastError();
            }
        }
        if handle.is_null() {
            return Err(format!("vulkan-1.dll: LoadLibrary failed {last_err}"));
        }
        let sym = GetProcAddress(handle, b"vkGetInstanceProcAddr\0".as_ptr() as *const c_char);
        if sym.is_null() {
            return Err("vulkan-1.dll is missing vkGetInstanceProcAddr".into());
        }
        let get: GetProc = std::mem::transmute(sym);
        Ok((handle, get))
    }
}

#[cfg(not(any(unix, windows)))]
fn open_loader() -> Result<(*mut c_void, GetProc), String> {
    Err("no Vulkan loader on this target".into())
}

#[cfg(test)]
mod tests {
    #[test]
    fn spirv_modules_are_embedded() {
        for blob in [
            super::SPV_DWT,
            super::SPV_QUANT,
            super::SPV_ANALYZE,
            super::SPV_FINALIZE,
            super::SPV_RESOLVE,
            super::SPV_PACK,
        ] {
            assert!(blob.len() > 64 && blob.len() % 4 == 0);
            assert_eq!(&blob[..4], &[0x03, 0x02, 0x23, 0x07]);
        }
    }
}
