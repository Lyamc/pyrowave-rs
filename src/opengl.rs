//! OpenGL 4.3 compute backend. The full pipeline is compiled from the
//! canonical `gl_full_*.comp` GLSL 430 sources. If the context exposes fewer
//! than 14 shader-storage-buffer bindings, `encode` / `encode_pair` fall back
//! to the bit-exact CPU pipeline. Software renderers (llvmpipe, softpipe,
//! SwiftShader) are rejected unless `allow_software` is set.

use crate::packet::FrameBits;
use crate::Chroma;

use std::ffi::{CStr, CString};
#[allow(unused_imports)]
use std::os::raw::{c_char, c_int, c_void};

pub const GL_MAJOR: i32 = 4;
pub const GL_MINOR: i32 = 3;

const FULL_DWT_GLSL: &str = include_str!("../shaders/gl_full_dwt.comp");
const FULL_QUANT_GLSL: &str = include_str!("../shaders/gl_full_quant.comp");
const FULL_ANALYZE_GLSL: &str = include_str!("../shaders/gl_full_analyze.comp");
const FULL_FINALIZE_GLSL: &str = include_str!("../shaders/gl_full_finalize.comp");
const FULL_RESOLVE_GLSL: &str = include_str!("../shaders/gl_full_resolve.comp");
const FULL_PACK_GLSL: &str = include_str!("../shaders/gl_full_pack.comp");
const FULL_STAGE_DWT: usize = 0;
const FULL_STAGE_QUANT: usize = 1;
const FULL_STAGE_ANALYZE: usize = 2;
const FULL_STAGE_FINALIZE: usize = 3;
const FULL_STAGE_RESOLVE: usize = 4;
const FULL_STAGE_PACK: usize = 5;
const REQUIRED_SSBO_BINDINGS: i32 = 14;

const GL_COMPUTE_SHADER: u32 = 0x91B9;
const GL_COMPILE_STATUS: u32 = 0x8B81;
const GL_LINK_STATUS: u32 = 0x8B82;
const GL_INFO_LOG_LENGTH: u32 = 0x8B84;
const GL_SHADER_STORAGE_BUFFER: u32 = 0x90D2;
const GL_UNIFORM_BUFFER: u32 = 0x8A11;
const GL_DYNAMIC_DRAW: u32 = 0x88E8;
const GL_STREAM_READ: u32 = 0x88E1;
const GL_PIXEL_PACK_BUFFER: u32 = 0x88EB;
const GL_COPY_READ_BUFFER: u32 = 0x8F36;
const GL_COPY_WRITE_BUFFER: u32 = 0x8F37;
const GL_MAP_READ_BIT: u32 = 0x0001;
const GL_SHADER_STORAGE_BARRIER_BIT: u32 = 0x2000;
const GL_R32UI: u32 = 0x8236;
const GL_RED_INTEGER: u32 = 0x8D94;
const GL_UNSIGNED_INT: u32 = 0x1405;
const GL_MAJOR_VERSION: u32 = 0x821B;
const GL_MINOR_VERSION: u32 = 0x821C;
const GL_RENDERER: u32 = 0x1F01;
const GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS: u32 = 0x90DD;

pub fn is_software_renderer(name: &str) -> bool {
    name.contains("llvmpipe") || name.contains("softpipe") || name.contains("SwiftShader")
}

pub fn software_rejected(name: &str, allow_software: bool) -> bool {
    is_software_renderer(name) && !allow_software
}

pub fn glsl_is_430() -> bool {
    [FULL_DWT_GLSL, FULL_QUANT_GLSL, FULL_PACK_GLSL].iter().all(|src| {
        src.starts_with("#version 430") && !src.contains("layout(set =") && !src.contains("cs_6_0")
    })
}

struct Gl {
    create_shader: unsafe extern "system" fn(u32) -> u32,
    shader_source: unsafe extern "system" fn(u32, i32, *const *const c_char, *const i32),
    compile_shader: unsafe extern "system" fn(u32),
    get_shaderiv: unsafe extern "system" fn(u32, u32, *mut i32),
    get_shader_info: unsafe extern "system" fn(u32, i32, *mut i32, *mut c_char),
    delete_shader: unsafe extern "system" fn(u32),
    create_program: unsafe extern "system" fn() -> u32,
    attach_shader: unsafe extern "system" fn(u32, u32),
    link_program: unsafe extern "system" fn(u32),
    get_programiv: unsafe extern "system" fn(u32, u32, *mut i32),
    get_program_info: unsafe extern "system" fn(u32, i32, *mut i32, *mut c_char),
    use_program: unsafe extern "system" fn(u32),
    delete_program: unsafe extern "system" fn(u32),
    gen_buffers: unsafe extern "system" fn(i32, *mut u32),
    bind_buffer: unsafe extern "system" fn(u32, u32),
    buffer_data: unsafe extern "system" fn(u32, isize, *const c_void, u32),
    buffer_sub_data: unsafe extern "system" fn(u32, isize, isize, *const c_void),
    copy_sub_data: unsafe extern "system" fn(u32, u32, isize, isize, isize),
    map_range: unsafe extern "system" fn(u32, isize, isize, u32) -> *mut c_void,
    unmap: unsafe extern "system" fn(u32) -> u8,
    bind_buffer_base: unsafe extern "system" fn(u32, u32, u32),
    delete_buffers: unsafe extern "system" fn(i32, *const u32),
    dispatch: unsafe extern "system" fn(u32, u32, u32),
    barrier: unsafe extern "system" fn(u32),
    clear_buffer: unsafe extern "system" fn(u32, u32, isize, isize, u32, u32, *const c_void),
    get_string: unsafe extern "system" fn(u32) -> *const u8,
    get_integer: unsafe extern "system" fn(u32, *mut i32),
}

struct Egl {
    lib: *mut c_void,
    dpy: *mut c_void,
    ctx: *mut c_void,
    surf: *mut c_void,
    make_current: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void) -> u32,
    destroy_context: unsafe extern "system" fn(*mut c_void, *mut c_void) -> u32,
    destroy_surface: Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> u32>,
    terminate: unsafe extern "system" fn(*mut c_void) -> u32,
}

pub struct Device {
    name: String,
    gl: Gl,
    egl: Egl,
    full_ok: bool,
    full_progs: [u32; 6],
    full: std::cell::RefCell<Option<GlFull>>,
}

pub fn device_name(device: &Device) -> &str {
    &device.name
}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe {
            if let Some(full) = self.full.get_mut().take() {
                free_gl_full(&self.gl, &full);
            }
            for prog in self.full_progs {
                if prog != 0 {
                    (self.gl.delete_program)(prog);
                }
            }
            (self.egl.make_current)(self.egl.dpy, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
            if !self.egl.surf.is_null() {
                if let Some(destroy) = self.egl.destroy_surface {
                    destroy(self.egl.dpy, self.egl.surf);
                }
            }
            (self.egl.destroy_context)(self.egl.dpy, self.egl.ctx);
            (self.egl.terminate)(self.egl.dpy);
            #[cfg(unix)]
            dlclose(self.egl.lib);
            #[cfg(windows)]
            {
                // WGL frees opengl32.dll; EGL's dlclose is Unix-only.
                let _ = self.egl.lib;
            }
        }
    }
}

pub fn create_device(allow_software: bool) -> Result<Device, String> {
    #[cfg(unix)]
    {
        unsafe { create_egl(allow_software) }
    }
    #[cfg(windows)]
    {
        unsafe { create_wgl(allow_software) }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = allow_software;
        Err("OpenGL device create failed: no EGL or WGL on this target".into())
    }
}

/// Dispatch the full GLSL 430 pipeline on this context.
pub fn encode(
    device: &Device,
    scratch: &mut crate::rdo::Scratch,
    y: &[u8],
    u: &[u8],
    v: &[u8],
    width: u32,
    height: u32,
    chroma: Chroma,
    target: u32,
    sequence: u32,
) -> Result<FrameBits, String> {
    if !device.full_ok {
        return crate::rdo::encode_frame(scratch, y, u, v, width, height, chroma, target, sequence)
            .map_err(|err| format!("OpenGL encode failed: {err}"));
    }
    make_current(device)?;
    unsafe { encode_full_gl(device, y, u, v, width, height, chroma, target, sequence) }
        .map_err(|err| format!("OpenGL encode failed: {err}"))
}

pub fn encode_pair(
    device: &Device,
    slot0: &mut crate::rdo::Scratch,
    slot1: &mut crate::rdo::Scratch,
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
    if !device.full_ok {
        return crate::rdo::encode_pair_scratch(
            slot0, slot1, y0, u0, v0, y1, u1, v1, width, height, chroma, target, seq0, seq1,
            &mut crate::rdo::CpuWave,
        )
        .map_err(|err| format!("OpenGL encode failed: {err}"));
    }
    make_current(device)?;
    let first = unsafe { encode_full_gl(device, y0, u0, v0, width, height, chroma, target, seq0) }
        .map_err(|err| format!("OpenGL encode failed: {err}"))?;
    let second = unsafe { encode_full_gl(device, y1, u1, v1, width, height, chroma, target, seq1) }
        .map_err(|err| format!("OpenGL encode failed: {err}"))?;
    Ok((first, second))
}

fn make_current(device: &Device) -> Result<(), String> {
    unsafe {
        let current = (device.egl.make_current)(device.egl.dpy, device.egl.surf, device.egl.surf, device.egl.ctx);
        if current == 0 {
            return Err("OpenGL encode failed: makeCurrent".into());
        }
    }
    Ok(())
}

#[cfg(unix)]
fn egl_env_set(key: &str) -> bool {
    let Ok(name) = CString::new(key) else {
        return false;
    };
    extern "C" {
        fn getenv(name: *const c_char) -> *const c_char;
    }
    unsafe { !getenv(name.as_ptr()).is_null() }
}

#[cfg(unix)]
fn egl_set_platform(value: &str) {
    let Ok(name) = CString::new("EGL_PLATFORM") else {
        return;
    };
    let Ok(value) = CString::new(value) else {
        return;
    };
    extern "C" {
        fn setenv(name: *const c_char, value: *const c_char, overwrite: i32) -> i32;
    }
    unsafe {
        let _ = setenv(name.as_ptr(), value.as_ptr(), 1);
    }
}

/// NVIDIA returns `EGL_NO_DISPLAY` from `eglGetDisplay(NULL)` until `EGL_PLATFORM`
/// names one of the installed platforms. Surfaceless matches this encoder, which
/// never presents a window. An already-set value is left alone.
#[cfg(unix)]
unsafe fn egl_open_display(
    get: unsafe extern "system" fn(*mut c_void) -> *mut c_void,
) -> *mut c_void {
    if egl_env_set("EGL_PLATFORM") {
        return get(std::ptr::null_mut());
    }
    for platform in ["surfaceless", "x11", "wayland", "device"] {
        egl_set_platform(platform);
        let dpy = get(std::ptr::null_mut());
        if !dpy.is_null() {
            return dpy;
        }
    }
    std::ptr::null_mut()
}

#[cfg(unix)]
unsafe fn create_egl(allow_software: bool) -> Result<Device, String> {
    #[link(name = "dl")]
    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlerror() -> *mut c_char;
    }
    let candidates = ["libEGL.so.1\0", "libEGL.so\0", "/run/opengl-driver/lib/libEGL.so.1\0"];
    let mut lib = std::ptr::null_mut();
    for path in candidates {
        lib = dlopen(path.as_ptr() as *const c_char, 2);
        if !lib.is_null() {
            break;
        }
    }
    if lib.is_null() {
        let err = dlerror();
        let detail = if err.is_null() {
            "dlopen returned null".to_string()
        } else {
            CStr::from_ptr(err).to_string_lossy().into_owned()
        };
        return Err(format!("OpenGL device create failed: dlopen libEGL failed: {detail}"));
    }

    fn sym<T>(lib: *mut c_void, name: &str) -> Result<T, String> {
        let c = CString::new(name).unwrap();
        let p = unsafe { dlsym(lib, c.as_ptr()) };
        if p.is_null() {
            Err(format!("OpenGL device create failed: missing {name}"))
        } else {
            Ok(unsafe { std::mem::transmute_copy(&p) })
        }
    }

    type GetProc = unsafe extern "system" fn(*const c_char) -> *mut c_void;
    type EglGetDisplay = unsafe extern "system" fn(*mut c_void) -> *mut c_void;
    type EglInitialize = unsafe extern "system" fn(*mut c_void, *mut c_int, *mut c_int) -> u32;
    type EglBindApi = unsafe extern "system" fn(u32) -> u32;
    type EglCreateContext = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *const c_int) -> *mut c_void;
    type EglMakeCurrent = unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void) -> u32;
    type EglDestroyContext = unsafe extern "system" fn(*mut c_void, *mut c_void) -> u32;
    type EglTerminate = unsafe extern "system" fn(*mut c_void) -> u32;

    let egl_get_proc: GetProc = match sym(lib, "eglGetProcAddress") {
        Ok(f) => f,
        Err(err) => {
            dlclose(lib);
            return Err(err);
        }
    };
    let egl_get_display: EglGetDisplay = sym(lib, "eglGetDisplay")?;
    let egl_initialize: EglInitialize = sym(lib, "eglInitialize")?;
    let egl_bind: EglBindApi = sym(lib, "eglBindAPI")?;
    let egl_create: EglCreateContext = sym(lib, "eglCreateContext")?;
    let egl_make: EglMakeCurrent = sym(lib, "eglMakeCurrent")?;
    let egl_destroy: EglDestroyContext = sym(lib, "eglDestroyContext")?;
    let egl_terminate: EglTerminate = sym(lib, "eglTerminate")?;
    let egl_destroy_surface: Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> u32> =
        sym(lib, "eglDestroySurface").ok();

    let dpy = egl_open_display(egl_get_display);
    if dpy.is_null() {
        dlclose(lib);
        return Err("OpenGL device create failed: eglGetDisplay returned null".into());
    }
    let mut major = 0;
    let mut minor = 0;
    if egl_initialize(dpy, &mut major, &mut minor) == 0 {
        dlclose(lib);
        return Err("OpenGL device create failed: eglInitialize failed".into());
    }
    const EGL_OPENGL_API: u32 = 0x30A2;
    if egl_bind(EGL_OPENGL_API) == 0 {
        egl_terminate(dpy);
        dlclose(lib);
        return Err("OpenGL device create failed: eglBindAPI(OpenGL) failed".into());
    }
    const EGL_CONTEXT_MAJOR_VERSION: c_int = 0x3098;
    const EGL_CONTEXT_MINOR_VERSION: c_int = 0x30FB;
    const EGL_CONTEXT_OPENGL_PROFILE_MASK: c_int = 0x30FD;
    const EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT: c_int = 0x0001;
    const EGL_NONE: c_int = 0x3038;
    let attribs = [
        EGL_CONTEXT_MAJOR_VERSION,
        GL_MAJOR,
        EGL_CONTEXT_MINOR_VERSION,
        GL_MINOR,
        EGL_CONTEXT_OPENGL_PROFILE_MASK,
        EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
        EGL_NONE,
    ];
    let mut ctx = egl_create(dpy, std::ptr::null_mut(), std::ptr::null_mut(), attribs.as_ptr());
    let mut surf = std::ptr::null_mut();
    if ctx.is_null() || egl_make(dpy, std::ptr::null_mut(), std::ptr::null_mut(), ctx) == 0 {
        if !ctx.is_null() {
            egl_destroy(dpy, ctx);
        }
        // Surfaceless failed. Try a 16x16 pbuffer, the same fallback as gl_api.cpp.
        type Choose = unsafe extern "system" fn(*mut c_void, *const c_int, *mut *mut c_void, c_int, *mut c_int) -> u32;
        type Pbuffer = unsafe extern "system" fn(*mut c_void, *mut c_void, *const c_int) -> *mut c_void;
        let choose: Result<Choose, String> = sym(lib, "eglChooseConfig");
        let pbuffer: Result<Pbuffer, String> = sym(lib, "eglCreatePbufferSurface");
        let (choose, pbuffer) = match (choose, pbuffer) {
            (Ok(c), Ok(p)) => (c, p),
            _ => {
                egl_terminate(dpy);
                dlclose(lib);
                return Err(format!(
                    "OpenGL device create failed: OpenGL {GL_MAJOR}.{GL_MINOR} core context failed (EGL {major}.{minor})"
                ));
            }
        };
        const EGL_SURFACE_TYPE: c_int = 0x3033;
        const EGL_PBUFFER_BIT: c_int = 0x0001;
        const EGL_RENDERABLE_TYPE: c_int = 0x3040;
        const EGL_OPENGL_BIT: c_int = 0x0008;
        const EGL_RED_SIZE: c_int = 0x3024;
        const EGL_GREEN_SIZE: c_int = 0x3023;
        const EGL_BLUE_SIZE: c_int = 0x3022;
        const EGL_WIDTH: c_int = 0x3057;
        const EGL_HEIGHT: c_int = 0x3056;
        let cfg_attr = [
            EGL_SURFACE_TYPE,
            EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE,
            EGL_OPENGL_BIT,
            EGL_RED_SIZE,
            8,
            EGL_GREEN_SIZE,
            8,
            EGL_BLUE_SIZE,
            8,
            EGL_NONE,
        ];
        let mut cfg = std::ptr::null_mut();
        let mut ncfg = 0;
        if choose(dpy, cfg_attr.as_ptr(), &mut cfg, 1, &mut ncfg) == 0 || ncfg < 1 {
            egl_terminate(dpy);
            dlclose(lib);
            return Err("OpenGL device create failed: eglChooseConfig failed".into());
        }
        ctx = egl_create(dpy, cfg, std::ptr::null_mut(), attribs.as_ptr());
        let pb = [EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE];
        surf = pbuffer(dpy, cfg, pb.as_ptr());
        if ctx.is_null() || surf.is_null() || egl_make(dpy, surf, surf, ctx) == 0 {
            if !ctx.is_null() {
                egl_destroy(dpy, ctx);
            }
            egl_terminate(dpy);
            dlclose(lib);
            return Err(format!(
                "OpenGL device create failed: OpenGL {GL_MAJOR}.{GL_MINOR} core context failed (EGL {major}.{minor})"
            ));
        }
    }

    let gl = match load_gl(egl_get_proc) {
        Ok(gl) => gl,
        Err(err) => {
            egl_make(dpy, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
            egl_destroy(dpy, ctx);
            egl_terminate(dpy);
            dlclose(lib);
            return Err(err);
        }
    };
    let mut vmaj = 0;
    let mut vmin = 0;
    (gl.get_integer)(GL_MAJOR_VERSION, &mut vmaj);
    (gl.get_integer)(GL_MINOR_VERSION, &mut vmin);
    if vmaj < GL_MAJOR || (vmaj == GL_MAJOR && vmin < GL_MINOR) {
        egl_make(dpy, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
        egl_destroy(dpy, ctx);
        egl_terminate(dpy);
        dlclose(lib);
        return Err(format!("OpenGL device create failed: need {GL_MAJOR}.{GL_MINOR}, got {vmaj}.{vmin}"));
    }
    let rend_ptr = (gl.get_string)(GL_RENDERER);
    let name = if rend_ptr.is_null() {
        String::new()
    } else {
        CStr::from_ptr(rend_ptr as *const c_char).to_string_lossy().into_owned()
    };
    if software_rejected(&name, allow_software) {
        egl_make(dpy, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
        egl_destroy(dpy, ctx);
        egl_terminate(dpy);
        dlclose(lib);
        return Err(format!("OpenGL device create failed: software renderer rejected: {name}"));
    }
    if name.is_empty() {
        egl_make(dpy, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
        egl_destroy(dpy, ctx);
        egl_terminate(dpy);
        dlclose(lib);
        return Err("OpenGL device create failed: empty GL_RENDERER".into());
    }

    let mut max_ssbo = 0i32;
    (gl.get_integer)(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &mut max_ssbo);
    let full_ok = max_ssbo >= REQUIRED_SSBO_BINDINGS;
    let full_progs = if full_ok {
        match compile_full_programs(&gl) {
            Ok(progs) => progs,
            Err(err) => {
                fail_ctx(&gl, dpy, ctx, egl_make, egl_destroy, egl_terminate, lib);
                return Err(format!("OpenGL device create failed: full pipeline: {err}"));
            }
        }
    } else {
        [0u32; 6]
    };

    Ok(Device {
        name,
        gl,
        egl: Egl {
            lib,
            dpy,
            ctx,
            surf,
            make_current: egl_make,
            destroy_context: egl_destroy,
            destroy_surface: egl_destroy_surface,
            terminate: egl_terminate,
        },
        full_ok,
        full_progs,
        full: std::cell::RefCell::new(None),
    })
}

#[cfg(unix)]
unsafe fn fail_ctx(
    _gl: &Gl,
    dpy: *mut c_void,
    ctx: *mut c_void,
    make: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void) -> u32,
    destroy: unsafe extern "system" fn(*mut c_void, *mut c_void) -> u32,
    terminate: unsafe extern "system" fn(*mut c_void) -> u32,
    lib: *mut c_void,
) {
    make(dpy, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
    destroy(dpy, ctx);
    terminate(dpy);
    dlclose(lib);
}

#[cfg(unix)]
unsafe fn dlclose(handle: *mut c_void) {
    #[link(name = "dl")]
    extern "C" {
        fn dlclose(handle: *mut c_void) -> c_int;
    }
    if !handle.is_null() {
        dlclose(handle);
    }
}

unsafe fn load_gl(get_proc: unsafe extern "system" fn(*const c_char) -> *mut c_void) -> Result<Gl, String> {
    fn req<T>(get_proc: unsafe extern "system" fn(*const c_char) -> *mut c_void, name: &str) -> Result<T, String> {
        let c = CString::new(name).unwrap();
        let p = unsafe { get_proc(c.as_ptr()) };
        if p.is_null() {
            Err(format!("OpenGL device create failed: missing {name}"))
        } else {
            Ok(unsafe { std::mem::transmute_copy(&p) })
        }
    }
    Ok(Gl {
        create_shader: req(get_proc, "glCreateShader")?,
        shader_source: req(get_proc, "glShaderSource")?,
        compile_shader: req(get_proc, "glCompileShader")?,
        get_shaderiv: req(get_proc, "glGetShaderiv")?,
        get_shader_info: req(get_proc, "glGetShaderInfoLog")?,
        delete_shader: req(get_proc, "glDeleteShader")?,
        create_program: req(get_proc, "glCreateProgram")?,
        attach_shader: req(get_proc, "glAttachShader")?,
        link_program: req(get_proc, "glLinkProgram")?,
        get_programiv: req(get_proc, "glGetProgramiv")?,
        get_program_info: req(get_proc, "glGetProgramInfoLog")?,
        use_program: req(get_proc, "glUseProgram")?,
        delete_program: req(get_proc, "glDeleteProgram")?,
        gen_buffers: req(get_proc, "glGenBuffers")?,
        bind_buffer: req(get_proc, "glBindBuffer")?,
        buffer_data: req(get_proc, "glBufferData")?,
        buffer_sub_data: req(get_proc, "glBufferSubData")?,
        copy_sub_data: req(get_proc, "glCopyBufferSubData")?,
        map_range: req(get_proc, "glMapBufferRange")?,
        unmap: req(get_proc, "glUnmapBuffer")?,
        bind_buffer_base: req(get_proc, "glBindBufferBase")?,
        delete_buffers: req(get_proc, "glDeleteBuffers")?,
        dispatch: req(get_proc, "glDispatchCompute")?,
        barrier: req(get_proc, "glMemoryBarrier")?,
        clear_buffer: req(get_proc, "glClearBufferSubData")?,
        get_string: req(get_proc, "glGetString")?,
        get_integer: req(get_proc, "glGetIntegerv")?,
    })
}

unsafe fn build_program(gl: &Gl, src: &str) -> Result<u32, String> {
    let c = CString::new(src).map_err(|_| "shader source contains a null")?;
    let sh = (gl.create_shader)(GL_COMPUTE_SHADER);
    let ptr = c.as_ptr();
    (gl.shader_source)(sh, 1, &ptr, std::ptr::null());
    (gl.compile_shader)(sh);
    let mut ok = 0;
    (gl.get_shaderiv)(sh, GL_COMPILE_STATUS, &mut ok);
    if ok == 0 {
        let msg = info_log(gl, sh, true);
        (gl.delete_shader)(sh);
        return Err(msg);
    }
    let prog = (gl.create_program)();
    (gl.attach_shader)(prog, sh);
    (gl.link_program)(prog);
    (gl.delete_shader)(sh);
    (gl.get_programiv)(prog, GL_LINK_STATUS, &mut ok);
    if ok == 0 {
        let msg = info_log(gl, prog, false);
        (gl.delete_program)(prog);
        return Err(msg);
    }
    Ok(prog)
}

unsafe fn info_log(gl: &Gl, obj: u32, shader: bool) -> String {
    let mut n = 0;
    if shader {
        (gl.get_shaderiv)(obj, GL_INFO_LOG_LENGTH, &mut n);
    } else {
        (gl.get_programiv)(obj, GL_INFO_LOG_LENGTH, &mut n);
    }
    if n <= 1 {
        return "compile failed".into();
    }
    let mut buf = vec![0u8; n as usize];
    if shader {
        (gl.get_shader_info)(obj, n, std::ptr::null_mut(), buf.as_mut_ptr() as *mut c_char);
    } else {
        (gl.get_program_info)(obj, n, std::ptr::null_mut(), buf.as_mut_ptr() as *mut c_char);
    }
    String::from_utf8_lossy(&buf).trim_end_matches('\0').to_string()
}

unsafe fn compile_full_programs(gl: &Gl) -> Result<[u32; 6], String> {
    let sources = [
        ("dwt", FULL_DWT_GLSL),
        ("quant", FULL_QUANT_GLSL),
        ("analyze", FULL_ANALYZE_GLSL),
        ("finalize", FULL_FINALIZE_GLSL),
        ("resolve", FULL_RESOLVE_GLSL),
        ("pack", FULL_PACK_GLSL),
    ];
    let mut progs = [0u32; 6];
    for (i, (name, src)) in sources.iter().enumerate() {
        match build_program(gl, src) {
            Ok(prog) => progs[i] = prog,
            Err(err) => {
                for prog in progs {
                    if prog != 0 {
                        (gl.delete_program)(prog);
                    }
                }
                return Err(format!("{name}: {err}"));
            }
        }
    }
    Ok(progs)
}

#[repr(C)]
struct Buf {
    id: u32,
    bytes: usize,
}

unsafe fn write_bytes(gl: &Gl, buf: &Buf, offset: usize, data: &[u8]) {
    if buf.id == 0 || data.is_empty() || offset >= buf.bytes {
        return;
    }
    let n = data.len().min(buf.bytes - offset);
    (gl.bind_buffer)(GL_SHADER_STORAGE_BUFFER, buf.id);
    (gl.buffer_sub_data)(GL_SHADER_STORAGE_BUFFER, offset as isize, n as isize, data.as_ptr() as *const c_void);
}

unsafe fn upload_ssbo(gl: &Gl, buf: &Buf, data: &[u8]) {
    if buf.id == 0 || data.is_empty() {
        return;
    }
    (gl.bind_buffer)(GL_SHADER_STORAGE_BUFFER, buf.id);
    let n = data.len().min(buf.bytes);
    (gl.buffer_sub_data)(GL_SHADER_STORAGE_BUFFER, 0, n as isize, data.as_ptr() as *const c_void);
}

unsafe fn make_buffer(gl: &Gl, bytes: usize, data: *const c_void) -> Buf {
    let bytes = bytes.max(4);
    let mut id = 0u32;
    (gl.gen_buffers)(1, &mut id);
    (gl.bind_buffer)(GL_SHADER_STORAGE_BUFFER, id);
    (gl.buffer_data)(GL_SHADER_STORAGE_BUFFER, bytes as isize, data, GL_DYNAMIC_DRAW);
    Buf { id, bytes }
}

unsafe fn zero_buffer(gl: &Gl, buf: &Buf) {
    if buf.id == 0 || buf.bytes == 0 {
        return;
    }
    (gl.bind_buffer)(GL_SHADER_STORAGE_BUFFER, buf.id);
    if buf.bytes <= 65536 {
        // The per-frame clears are the quant table and the output meta.
        // glClearBufferSubData on those stalls the NVIDIA driver.
        let zeros = vec![0u8; buf.bytes];
        (gl.buffer_sub_data)(GL_SHADER_STORAGE_BUFFER, 0, buf.bytes as isize, zeros.as_ptr() as *const c_void);
        return;
    }
    let z = 0u32;
    (gl.clear_buffer)(
        GL_SHADER_STORAGE_BUFFER,
        GL_R32UI,
        0,
        buf.bytes as isize,
        GL_RED_INTEGER,
        GL_UNSIGNED_INT,
        &z as *const u32 as *const c_void,
    );
}

unsafe fn make_pack_buffer(gl: &Gl, bytes: usize) -> Buf {
    let bytes = bytes.max(4);
    let mut id = 0u32;
    (gl.gen_buffers)(1, &mut id);
    (gl.bind_buffer)(GL_PIXEL_PACK_BUFFER, id);
    (gl.buffer_data)(GL_PIXEL_PACK_BUFFER, bytes as isize, std::ptr::null(), GL_STREAM_READ);
    Buf { id, bytes }
}

/// Grow `dst` to `len` without writing zeroes over a buffer that is about to be filled.
unsafe fn dma_map_read(gl: &Gl, stage: &mut Buf, src: &Buf, offset: usize, len: usize) -> Result<*const u8, String> {
    if len == 0 {
        return Ok(std::ptr::null());
    }
    if src.id == 0 || offset.saturating_add(len) > src.bytes {
        return Err("OpenGL readback exceeds the buffer".into());
    }
    if stage.bytes < len {
        free_buffer(gl, stage);
        *stage = make_pack_buffer(gl, len);
    }
    (gl.bind_buffer)(GL_COPY_READ_BUFFER, src.id);
    (gl.bind_buffer)(GL_COPY_WRITE_BUFFER, stage.id);
    (gl.copy_sub_data)(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, offset as isize, 0, len as isize);
    (gl.bind_buffer)(GL_PIXEL_PACK_BUFFER, stage.id);
    let mapped = (gl.map_range)(GL_PIXEL_PACK_BUFFER, 0, len as isize, GL_MAP_READ_BIT);
    if mapped.is_null() {
        return Err("OpenGL MapBufferRange failed".into());
    }
    Ok(mapped as *const u8)
}

unsafe fn free_buffer(gl: &Gl, buf: &Buf) {
    if buf.id != 0 {
        (gl.delete_buffers)(1, &buf.id);
    }
}

struct GlFull {
    plan: crate::full::Plan,
    planes: Buf,
    bands: Buf,
    band_infos: Buf,
    subs: Buf,
    payload: Buf,
    savings: Buf,
    ops: Buf,
    quant: Buf,
    blocks: Buf,
    bitstream: Buf,
    meta: Buf,
    readback: Buf,
    byte_lut: Buf,
    clusters: Buf,
    dwt_jobs: Buf,
    dwt_ubos: [Buf; 5],
    quant_ubo: Buf,
    analyze_ubo: Buf,
    resolve_ubo: Buf,
    pack_ubo: Buf,
    zero_buf: Vec<u8>,
    meta_words_buf: Vec<u32>,
}

#[repr(C)]
struct GlFullDwtPush {
    level: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
struct GlFullQuantPush {
    stride_words: u32,
    total8: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
struct GlFullAnalyzePush {
    count32: u32,
    per_sub: u32,
    shamt: u32,
    aligned: u32,
    epoch: u32,
}

#[repr(C)]
struct GlFullResolvePush {
    target_words: i32,
    per_sub: u32,
    count32: u32,
    epoch: u32,
}

#[repr(C)]
struct GlFullPackPush {
    sequence: u32,
    count32: u32,
    payload_bytes: u32,
    max_words: u32,
}

unsafe fn make_ubo_buffer(gl: &Gl, bytes: usize, data: *const c_void) -> Buf {
    let bytes = bytes.max(16);
    let mut id = 0u32;
    (gl.gen_buffers)(1, &mut id);
    (gl.bind_buffer)(GL_UNIFORM_BUFFER, id);
    (gl.buffer_data)(GL_UNIFORM_BUFFER, bytes as isize, data, GL_DYNAMIC_DRAW);
    Buf { id, bytes }
}

unsafe fn write_ubo<T>(gl: &Gl, buf: &Buf, value: &T) {
    let n = std::mem::size_of::<T>();
    if buf.id == 0 || n > buf.bytes {
        return;
    }
    (gl.bind_buffer)(GL_UNIFORM_BUFFER, buf.id);
    (gl.buffer_sub_data)(GL_UNIFORM_BUFFER, 0, n as isize, value as *const T as *const c_void);
}

unsafe fn make_static_ssbo(gl: &Gl, bytes: &[u8]) -> Buf {
    let size = (bytes.len().max(4) + 15) & !15;
    if size == bytes.len() {
        make_buffer(gl, size, bytes.as_ptr() as *const c_void)
    } else {
        let mut v = Vec::with_capacity(size);
        v.extend_from_slice(bytes);
        v.resize(size, 0);
        make_buffer(gl, size, v.as_ptr() as *const c_void)
    }
}

unsafe fn make_zero_ssbo(gl: &Gl, bytes: usize) -> Buf {
    let size = (bytes.max(4) + 15) & !15;
    let buf = make_buffer(gl, size, std::ptr::null());
    zero_buffer(gl, &buf);
    buf
}

unsafe fn prepare_gl_full(
    gl: &Gl,
    width: u32,
    height: u32,
    chroma_444: bool,
    cw: u32,
    ch: u32,
) -> Result<GlFull, String> {
    let plan = crate::full::build_plan(width, height, chroma_444, cw, ch)?;
    let savings_bytes = crate::full::SAVINGS_WORDS * 4;
    let quant_bytes = plan.count32 * 4;
    let ops_bytes = plan.ops_entries * 8;
    let payload_bytes = plan.total8 * crate::full::PAYLOAD_STRIDE_BYTES;
    let bands_bytes = plan.total_floats * 4;
    let bitstream_bytes = plan.bitstream_words * 4;
    let dwt_ubos = std::array::from_fn(|level| {
        let push = GlFullDwtPush { level: level as u32, pad0: 0, pad1: 0, pad2: 0 };
        make_ubo_buffer(gl, 16, &push as *const GlFullDwtPush as *const c_void)
    });
    let qpush = GlFullQuantPush {
        stride_words: crate::full::PAYLOAD_STRIDE_WORDS as u32,
        total8: plan.total8 as u32,
        pad0: 0,
        pad1: 0,
    };
    let quant_ubo = make_ubo_buffer(gl, 16, &qpush as *const GlFullQuantPush as *const c_void);
    let analyze_ubo = make_ubo_buffer(gl, 32, std::ptr::null());
    let resolve_ubo = make_ubo_buffer(gl, 16, std::ptr::null());
    let pack_ubo = make_ubo_buffer(gl, 16, std::ptr::null());
    let zero_len = savings_bytes.max(quant_bytes).max(4);
    let full = GlFull {
        planes: make_buffer(gl, plan.in_bytes.max(4), std::ptr::null()),
        bands: make_zero_ssbo(gl, bands_bytes),
        band_infos: make_static_ssbo(gl, &plan.band_info_bytes),
        subs: make_zero_ssbo(gl, plan.total8 * 144),
        payload: make_zero_ssbo(gl, payload_bytes),
        savings: make_zero_ssbo(gl, savings_bytes),
        ops: make_zero_ssbo(gl, ops_bytes),
        quant: make_zero_ssbo(gl, quant_bytes),
        blocks: make_static_ssbo(gl, &plan.block_bytes),
        bitstream: make_buffer(gl, bitstream_bytes.max(4), std::ptr::null()),
        meta: make_zero_ssbo(gl, plan.meta_bytes),
        readback: make_pack_buffer(gl, plan.meta_bytes.max(256)),
        byte_lut: make_static_ssbo(gl, &plan.lut_bytes),
        clusters: make_static_ssbo(gl, &plan.cluster_bytes),
        dwt_jobs: make_static_ssbo(gl, &plan.dwt_job_bytes),
        dwt_ubos,
        quant_ubo,
        analyze_ubo,
        resolve_ubo,
        pack_ubo,
        zero_buf: vec![0u8; zero_len],
        meta_words_buf: vec![0u32; plan.meta_words],
        plan,
    };
    Ok(full)
}

unsafe fn free_gl_full(gl: &Gl, full: &GlFull) {
    for buf in [
        &full.planes, &full.bands, &full.band_infos, &full.subs, &full.payload,
        &full.savings, &full.ops, &full.quant, &full.blocks, &full.bitstream,
        &full.meta, &full.readback, &full.byte_lut, &full.clusters, &full.dwt_jobs,
        &full.quant_ubo, &full.analyze_ubo, &full.resolve_ubo, &full.pack_ubo,
    ] {
        free_buffer(gl, buf);
    }
    for buf in &full.dwt_ubos {
        free_buffer(gl, buf);
    }
}

unsafe fn bind_gl_full(gl: &Gl, full: &GlFull) {
    let ids = [
        full.planes.id,
        full.bands.id,
        full.band_infos.id,
        full.subs.id,
        full.payload.id,
        full.savings.id,
        full.ops.id,
        full.quant.id,
        full.blocks.id,
        full.bitstream.id,
        full.meta.id,
        full.byte_lut.id,
        full.clusters.id,
        full.dwt_jobs.id,
    ];
    for (i, id) in ids.iter().enumerate() {
        (gl.bind_buffer_base)(GL_SHADER_STORAGE_BUFFER, i as u32, *id);
    }
}

unsafe fn encode_full_gl(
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
    let gl = &device.gl;
    let mut slot = device.full.borrow_mut();
    let reuse = slot.as_ref().is_some_and(|f| {
        f.plan.width == width && f.plan.height == height && f.plan.chroma_444 == chroma_444
    });
    if !reuse {
        if let Some(old) = slot.take() {
            free_gl_full(gl, &old);
        }
        *slot = Some(prepare_gl_full(gl, width, height, chroma_444, cw, ch)?);
    }
    let full = slot.as_mut().unwrap();
    let count32 = full.plan.count32;
    let total8 = full.plan.total8;
    let savings_bytes = crate::full::SAVINGS_WORDS * 4;
    let quant_bytes = count32 * 4;
    upload_ssbo(gl, &full.planes, y);
    write_bytes(gl, &full.planes, yb, u);
    write_bytes(gl, &full.planes, yb + cb, v);
    let used = yb + 2 * cb;
    if full.plan.in_bytes > used {
        write_bytes(gl, &full.planes, used, &full.zero_buf[..full.plan.in_bytes - used]);
    }
    write_bytes(gl, &full.savings, 0, &full.zero_buf[..savings_bytes]);
    write_bytes(gl, &full.quant, 0, &full.zero_buf[..quant_bytes]);
    write_bytes(gl, &full.meta, count32 * 2 * 4, &[0u8; 4]);
    bind_gl_full(gl, full);

    (gl.use_program)(device.full_progs[FULL_STAGE_DWT]);
    for level in 0..5usize {
        (gl.bind_buffer_base)(GL_UNIFORM_BUFFER, 0, full.dwt_ubos[level].id);
        let (gx, gy) = full.plan.dwt_grids[level];
        let comps = if level == 0 && !chroma_444 { 1 } else { 3 };
        (gl.dispatch)(gx, gy, comps);
        (gl.barrier)(GL_SHADER_STORAGE_BARRIER_BIT);
    }

    (gl.use_program)(device.full_progs[FULL_STAGE_QUANT]);
    (gl.bind_buffer_base)(GL_UNIFORM_BUFFER, 0, full.quant_ubo.id);
    (gl.dispatch)(((total8 as u32) + 63) / 64, 1, 1);
    (gl.barrier)(GL_SHADER_STORAGE_BARRIER_BIT);

    let epoch = {
        use std::sync::atomic::{AtomicU32, Ordering};
        static EPOCH: AtomicU32 = AtomicU32::new(0);
        let v = (EPOCH.fetch_add(1, Ordering::Relaxed).wrapping_add(1)) & 0x0fff_ffff;
        if v == 0 { 1 } else { v }
    };
    let analyze = GlFullAnalyzePush {
        count32: count32 as u32,
        per_sub: full.plan.per_sub as u32,
        shamt: full.plan.shamt,
        aligned: full.plan.aligned,
        epoch,
    };
    write_ubo(gl, &full.analyze_ubo, &analyze);
    (gl.bind_buffer_base)(GL_UNIFORM_BUFFER, 0, full.analyze_ubo.id);
    (gl.use_program)(device.full_progs[FULL_STAGE_ANALYZE]);
    (gl.dispatch)(((count32 as u32) + 1) / 2, 1, 1);
    (gl.barrier)(GL_SHADER_STORAGE_BARRIER_BIT);

    (gl.use_program)(device.full_progs[FULL_STAGE_FINALIZE]);
    (gl.dispatch)(1, 1, 1);
    (gl.barrier)(GL_SHADER_STORAGE_BARRIER_BIT);

    let mut words_budget = target;
    if words_budget >= 8 {
        words_budget -= 8;
    }
    let resolve = GlFullResolvePush {
        target_words: (words_budget / 4) as i32,
        per_sub: full.plan.per_sub as u32,
        count32: count32 as u32,
        epoch,
    };
    write_ubo(gl, &full.resolve_ubo, &resolve);
    (gl.bind_buffer_base)(GL_UNIFORM_BUFFER, 0, full.resolve_ubo.id);
    (gl.use_program)(device.full_progs[FULL_STAGE_RESOLVE]);
    (gl.dispatch)(32, 1, 1);
    (gl.barrier)(GL_SHADER_STORAGE_BARRIER_BIT);

    let pack = GlFullPackPush {
        sequence: sequence & 7,
        count32: count32 as u32,
        payload_bytes: (total8 * crate::full::PAYLOAD_STRIDE_BYTES) as u32,
        max_words: crate::full::MAX_PACKET_WORDS as u32,
    };
    write_ubo(gl, &full.pack_ubo, &pack);
    (gl.bind_buffer_base)(GL_UNIFORM_BUFFER, 0, full.pack_ubo.id);
    (gl.use_program)(device.full_progs[FULL_STAGE_PACK]);
    (gl.dispatch)(count32 as u32, 1, 1);
    (gl.barrier)(GL_SHADER_STORAGE_BARRIER_BIT);

    let meta_bytes_n = full.plan.meta_bytes;
    let meta_ptr = dma_map_read(gl, &mut full.readback, &full.meta, 0, meta_bytes_n)?;
    let meta_words_n = full.plan.meta_words;
    let mut meta_words = std::mem::take(&mut full.meta_words_buf);
    let meta_slice = std::slice::from_raw_parts(meta_ptr, meta_bytes_n);
    for i in 0..meta_words_n {
        let at = i * 4;
        meta_words[i] = u32::from_le_bytes([
            meta_slice[at],
            meta_slice[at + 1],
            meta_slice[at + 2],
            meta_slice[at + 3],
        ]);
    }
    if (gl.unmap)(GL_PIXEL_PACK_BUFFER) == 0 {
        return Err("OpenGL UnmapBuffer failed".into());
    }
    let extent = crate::full::packed_extent(count32, &meta_words);
    if extent > full.plan.bitstream_words * 4 {
        return Err("OpenGL pack wrote past the bitstream buffer".into());
    }
    let packed;
    if extent > 0 {
        let bits_ptr = dma_map_read(gl, &mut full.readback, &full.bitstream, 0, extent)?;
        let bits_slice = std::slice::from_raw_parts(bits_ptr, extent);
        let gathered = crate::full::gather_packed(count32, &meta_words, bits_slice);
        if (gl.unmap)(GL_PIXEL_PACK_BUFFER) == 0 {
            return Err("OpenGL UnmapBuffer failed".into());
        }
        packed = gathered?;
    } else {
        packed = crate::packet::PackedBlocks { bytes: Vec::new(), lens: vec![0u32; count32] };
    }
    full.meta_words_buf = meta_words;
    Ok(FrameBits {
        width,
        height,
        chroma_444,
        blocks: Vec::new(),
        packed: Some(packed),
    })
}

#[cfg(windows)]
unsafe fn create_wgl(allow_software: bool) -> Result<Device, String> {
    init_wgl(allow_software).map_err(|err| format!("OpenGL device create failed: {err}"))?;
    let gl = load_gl(wgl_get).map_err(|err| format!("OpenGL device create failed: {err}"))?;
    let mut vmaj = 0;
    let mut vmin = 0;
    (gl.get_integer)(GL_MAJOR_VERSION, &mut vmaj);
    (gl.get_integer)(GL_MINOR_VERSION, &mut vmin);
    if vmaj < GL_MAJOR || (vmaj == GL_MAJOR && vmin < GL_MINOR) {
        return Err(format!("OpenGL device create failed: need {GL_MAJOR}.{GL_MINOR}, got {vmaj}.{vmin}"));
    }
    let rend_ptr = (gl.get_string)(GL_RENDERER);
    let name = if rend_ptr.is_null() {
        String::new()
    } else {
        CStr::from_ptr(rend_ptr as *const c_char).to_string_lossy().into_owned()
    };
    if software_rejected(&name, allow_software) {
        return Err(format!("OpenGL device create failed: software renderer rejected: {name}"));
    }
    if name.is_empty() {
        return Err("OpenGL device create failed: empty GL_RENDERER".into());
    }
    let mut max_ssbo = 0i32;
    (gl.get_integer)(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &mut max_ssbo);
    let full_ok = max_ssbo >= REQUIRED_SSBO_BINDINGS;
    let full_progs = if full_ok {
        compile_full_programs(&gl).map_err(|err| format!("OpenGL device create failed: full pipeline: {err}"))?
    } else {
        [0u32; 6]
    };
    Ok(Device {
        name,
        gl,
        egl: Egl {
            lib: std::ptr::null_mut(),
            dpy: std::ptr::null_mut(),
            ctx: std::ptr::null_mut(),
            surf: std::ptr::null_mut(),
            make_current: wgl_make_current,
            destroy_context: wgl_destroy_noop,
            destroy_surface: None,
            terminate: wgl_term_noop,
        },
        full_ok,
        full_progs,
        full: std::cell::RefCell::new(None),
    })
}

#[cfg(windows)]
static mut WGL_HDC: *mut c_void = std::ptr::null_mut();
#[cfg(windows)]
static mut WGL_RC: *mut c_void = std::ptr::null_mut();

#[cfg(windows)]
unsafe extern "system" fn wgl_get(name: *const c_char) -> *mut c_void {
    #[link(name = "opengl32")]
    extern "system" {
        fn wglGetProcAddress(name: *const i8) -> *mut c_void;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetProcAddress(module: *mut c_void, name: *const i8) -> *mut c_void;
        fn GetModuleHandleA(name: *const i8) -> *mut c_void;
    }
    let p = wglGetProcAddress(name as *const i8);
    let bad = p.is_null() || (p as isize) <= 3 || (p as isize) == -1;
    if !bad {
        return p;
    }
    let opengl = GetModuleHandleA(b"opengl32.dll\0".as_ptr() as *const i8);
    GetProcAddress(opengl, name as *const i8)
}

#[cfg(windows)]
unsafe extern "system" fn wgl_make_current(_: *mut c_void, _: *mut c_void, _: *mut c_void, _: *mut c_void) -> u32 {
    #[link(name = "opengl32")]
    extern "system" {
        fn wglMakeCurrent(hdc: *mut c_void, rc: *mut c_void) -> i32;
        fn wglGetCurrentContext() -> *mut c_void;
    }
    if !WGL_RC.is_null() && wglGetCurrentContext() == WGL_RC {
        return 1;
    }
    if wglMakeCurrent(WGL_HDC, WGL_RC) == 0 { 0 } else { 1 }
}

#[cfg(windows)]
unsafe extern "system" fn wgl_destroy_noop(_: *mut c_void, _: *mut c_void) -> u32 {
    1
}

#[cfg(windows)]
unsafe extern "system" fn wgl_term_noop(_: *mut c_void) -> u32 {
    1
}

#[cfg(windows)]
unsafe fn init_wgl(_allow_software: bool) -> Result<(), String> {
    #[link(name = "user32")]
    extern "system" {
        fn RegisterClassW(class: *const WndClass) -> u16;
        fn CreateWindowExW(ex: u32, class: *const u16, title: *const u16, style: u32, x: i32, y: i32, w: i32, h: i32, parent: *mut c_void, menu: *mut c_void, inst: *mut c_void, param: *mut c_void) -> *mut c_void;
        fn GetDC(hwnd: *mut c_void) -> *mut c_void;
        fn DefWindowProcW(hwnd: *mut c_void, msg: u32, w: usize, l: isize) -> isize;
    }
    #[link(name = "gdi32")]
    extern "system" {
        fn ChoosePixelFormat(hdc: *mut c_void, pfd: *const Pfd) -> i32;
        fn SetPixelFormat(hdc: *mut c_void, format: i32, pfd: *const Pfd) -> i32;
    }
    #[link(name = "opengl32")]
    extern "system" {
        fn wglCreateContext(hdc: *mut c_void) -> *mut c_void;
        fn wglMakeCurrent(hdc: *mut c_void, rc: *mut c_void) -> i32;
        fn wglGetProcAddress(name: *const i8) -> *mut c_void;
        fn wglDeleteContext(rc: *mut c_void) -> i32;
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
    }
    let inst = GetModuleHandleW(std::ptr::null());
    let class: Vec<u16> = "PyroWgl\0".encode_utf16().collect();
    let wnd = WndClass {
        style: 0,
        wnd_proc: DefWindowProcW,
        cls_extra: 0,
        wnd_extra: 0,
        instance: inst,
        icon: std::ptr::null_mut(),
        cursor: std::ptr::null_mut(),
        brush: std::ptr::null_mut(),
        menu: std::ptr::null(),
        class_name: class.as_ptr(),
    };
    let _ = RegisterClassW(&wnd);
    let hwnd = CreateWindowExW(0, class.as_ptr(), class.as_ptr(), 0, 0, 0, 16, 16, std::ptr::null_mut(), std::ptr::null_mut(), inst, std::ptr::null_mut());
    if hwnd.is_null() {
        return Err("CreateWindowExW failed".into());
    }
    let hdc = GetDC(hwnd);
    let pfd = Pfd {
        n_size: std::mem::size_of::<Pfd>() as u16,
        n_version: 1,
        flags: 0x25,
        pixel_type: 0,
        color_bits: 32,
        red_bits: 0,
        red_shift: 0,
        green_bits: 0,
        green_shift: 0,
        blue_bits: 0,
        blue_shift: 0,
        alpha_bits: 0,
        alpha_shift: 0,
        accum_bits: 0,
        accum_red: 0,
        accum_green: 0,
        accum_blue: 0,
        accum_alpha: 0,
        depth_bits: 24,
        stencil_bits: 8,
        aux: 0,
        layer_type: 0,
        reserved: 0,
        layer_mask: 0,
        visible_mask: 0,
        damage_mask: 0,
    };
    let fmt = ChoosePixelFormat(hdc, &pfd);
    if fmt == 0 || SetPixelFormat(hdc, fmt, &pfd) == 0 {
        return Err("SetPixelFormat failed".into());
    }
    let dummy = wglCreateContext(hdc);
    if dummy.is_null() || wglMakeCurrent(hdc, dummy) == 0 {
        return Err("wglCreateContext failed".into());
    }
    let attribs_name = b"wglCreateContextAttribsARB\0";
    let create_attribs: unsafe extern "system" fn(*mut c_void, *mut c_void, *const i32) -> *mut c_void =
        std::mem::transmute(wglGetProcAddress(attribs_name.as_ptr() as *const i8));
    let attribs = [0x2091, 4, 0x2092, 3, 0x9126, 0x1, 0];
    let rc = create_attribs(hdc, std::ptr::null_mut(), attribs.as_ptr());
    if rc.is_null() {
        return Err("OpenGL 4.3 core context failed".into());
    }
    wglMakeCurrent(hdc, rc);
    wglDeleteContext(dummy);
    WGL_HDC = hdc;
    WGL_RC = rc;
    Ok(())
}

#[cfg(windows)]
#[repr(C)]
struct WndClass {
    style: u32,
    wnd_proc: unsafe extern "system" fn(*mut c_void, u32, usize, isize) -> isize,
    cls_extra: i32,
    wnd_extra: i32,
    instance: *mut c_void,
    icon: *mut c_void,
    cursor: *mut c_void,
    brush: *mut c_void,
    menu: *const u16,
    class_name: *const u16,
}

#[cfg(windows)]
#[repr(C)]
struct Pfd {
    n_size: u16,
    n_version: u16,
    flags: u32,
    pixel_type: u8,
    color_bits: u8,
    red_bits: u8,
    red_shift: u8,
    green_bits: u8,
    green_shift: u8,
    blue_bits: u8,
    blue_shift: u8,
    alpha_bits: u8,
    alpha_shift: u8,
    accum_bits: u8,
    accum_red: u8,
    accum_green: u8,
    accum_blue: u8,
    accum_alpha: u8,
    depth_bits: u8,
    stencil_bits: u8,
    aux: u8,
    layer_type: u8,
    reserved: u8,
    layer_mask: u32,
    visible_mask: u32,
    damage_mask: u32,
}
