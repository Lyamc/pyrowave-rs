// cs_5_0
// Full-pipeline D3D11 DWT level shader. Same 32x32 tile and register lift as
// the Vulkan/OpenGL full pipelines, reading u8 planes or a previous LL band
// and writing all four bands into the shared flat band buffer.

cbuffer DwtPush : register(b0)
{
    uint g_level;
    uint pad0;
    uint pad1;
    uint pad2;
};

ByteAddressBuffer planes_in : register(t0);
RWStructuredBuffer<float> bands : register(u1);
#ifdef PYRO_AMD
// TeraScale 2 clears the even dword on a groupshared packed fp16 store.
// A UAV dword scratch round-trips the same bits.
RWStructuredBuffer<uint> dwt_scratch : register(u2);
#endif
StructuredBuffer<uint> byte_lut : register(t11);

struct DwtJob
{
    int res_w;
    int res_h;
    int aligned_w;
    int aligned_h;
    int dc;
    int src_kind;
    uint src_off;
    uint dst_off;
};

StructuredBuffer<DwtJob> jobs : register(t13);

static const float ALPHA = -1.586134342059924;
static const float BETA = -0.052980118572961;
static const float GAMMA = 0.882911075530934;
static const float DELTA = 0.443506852043971;
static const float KCOEF = 1.230174104914001;
static const float INV_K = 1.0 / KCOEF;

#ifndef PYRO_AMD
groupshared uint sm[20 * 41];
#endif

static DwtJob J;
static uint g_scratch_base;

// TeraScale 2 integer multiply does not return a full 32-bit product.
// DWT index products stay below 2^24, where an f32 product is exact.
uint mul_u(uint a, uint b)
{
#ifdef PYRO_AMD
    precise float product = float(a) * float(b);
    return (uint)product;
#else
    return a * b;
#endif
}

int mul_i(int a, int b)
{
#ifdef PYRO_AMD
    return (int)mul_u((uint)a, (uint)b);
#else
    return a * b;
#endif
}

void tile_barrier()
{
#ifdef PYRO_AMD
    AllMemoryBarrierWithGroupSync();
#else
    GroupMemoryBarrierWithGroupSync();
#endif
}

uint f16_from_bits(uint bits)
{
    uint sign = (bits >> 16u) & 0x8000u;
    int exp = (int)((bits >> 23u) & 0xffu);
    uint mant = bits & 0x007fffffu;
    if (exp == 255) {
        if (mant == 0u) return sign | 0x7c00u;
        uint nan = mant >> 13u;
        if (nan == 0u) nan = 1u;
        return sign | 0x7c00u | nan;
    }
    if (exp == 0) return sign;
    int e = exp - 127 + 15;
    if (e >= 31) return sign | 0x7c00u;
    if (e <= 0) {
        if (e < -10) return sign;
        uint m = mant | 0x00800000u;
        uint shift = (uint)(14 - e);
        uint h = m >> shift;
        uint rem = m & ((1u << shift) - 1u);
        uint tie = 1u << (shift - 1u);
        if (rem > tie || (rem == tie && (h & 1u) == 1u)) h += 1u;
        return sign | h;
    }
    uint h = mant >> 13u;
    uint roundb = (mant >> 12u) & 1u;
    uint sticky = mant & 0x0fffu;
    if (roundb == 1u && (sticky != 0u || (h & 1u) == 1u)) {
        h += 1u;
        if (h == 0x400u) {
            h = 0u;
            e += 1;
            if (e >= 31) return sign | 0x7c00u;
        }
    }
    return sign | ((uint)e << 10u) | h;
}

uint f32_to_f16(float val)
{
    uint bits = asuint(val);
#ifdef PYRO_AMD
    // The integer converter returns only the sign bit for some live registers.
    // Hardware f32tof16 stays correct on those, except it truncates where
    // RTNE rounds up. Prefer the integer result, and fix the hardware result
    // when the integer path collapses.
    uint hw = f32tof16(val);
    bits ^= (uint)J.res_w;
    bits ^= (uint)J.res_w;
    uint soft = f16_from_bits(bits);
    uint mant = bits & 0x007fffffu;
    uint roundb = (mant >> 12u) & 1u;
    uint sticky = mant & 0x0fffu;
    uint exp = (bits >> 23u) & 0xffu;
    int e = (int)exp - 127 + 15;
    uint sign = hw & 0x8000u;
    uint fixed = hw;
    if (exp > 0u && exp < 255u && e > 0 && e < 31) {
        uint h = mant >> 13u;
        uint trunc = sign | ((uint)e << 10u) | h;
        if (hw == trunc && roundb == 1u && (sticky != 0u || (h & 1u) == 1u)) {
            fixed = sign | ((hw & 0x7fffu) + 1u);
        }
    }
    if ((soft & 0x7fffu) == 0u && (hw & 0x7fffu) != 0u) return fixed;
    return soft;
#else
    uint sign = (bits >> 16u) & 0x8000u;
    uint exp = (bits >> 23u) & 0xffu;
    if (exp > 112u && exp < 143u) {
        uint mant = bits & 0x007fffffu;
        uint h = mant >> 13u;
        uint roundb = (mant >> 12u) & 1u;
        uint sticky = mant & 0x0fffu;
        if (roundb == 1u && (sticky != 0u || (h & 1u) == 1u)) {
            h += 1u;
            if (h == 0x400u) {
                h = 0u;
                exp += 1u;
                if (exp >= 143u) return sign | 0x7c00u;
            }
        }
        return sign | ((exp - 112u) << 10u) | h;
    }
    return f16_from_bits(bits);
#endif
}

float f16_to_f32(uint h)
{
    return f16tof32(h);
}

float soft_fma(float a, float b, float c)
{
    precise float ph = a * b;
    precise float ax = 4097.0f * a;
    precise float ahi = ax - (ax - a);
    precise float alo = a - ahi;
    precise float bx = 4097.0f * b;
    precise float bhi = bx - (bx - b);
    precise float blo = b - bhi;
    precise float t0 = ahi * bhi;
    precise float t1 = ph - t0;
    precise float t2 = alo * bhi;
    precise float t3 = t1 - t2;
    precise float t4 = ahi * blo;
    precise float t5 = t3 - t4;
    precise float t6 = alo * blo;
    precise float pl = t6 - t5;
    precise float sh = c + ph;
    precise float bb = sh - c;
    precise float sl = (c - (sh - bb)) + (ph - bb);
    precise float err = sl + pl;
    return sh + err;
}

float madd(float a, float b, float c)
{
#ifdef PYRO_AMD
    return soft_fma(a, b, c);
#else
    return mad(a, b, c);
#endif
}

int wrap_mirror(int i, int size)
{
    if (size <= 1) return 0;
    if (size == 2) {
        int t = i & 3;
        return (t >= 2) ? (3 - t) : t;
    }
    int n = size << 1;
    if (i < 0) {
        int q = -i;
        i = n - q;
    } else if (i >= n) {
        i -= n;
    }
    if (i >= size) {
        i = n - 1 - i;
    }
    return i;
}

int gather_raw(int coord, int resolution, int aligned)
{
    int c = coord;
    if (c < 0) c -= 1;
    c += 1;
    int end = (aligned << 1) - resolution;
    int past = c + ((resolution - aligned) << 1) + 1;
    int mapped = (c >= end) ? past : min(c, resolution);
    return mapped - 1;
}

float load_wrapped(int xx, int yy)
{
    uint idx = mul_u((uint)yy, (uint)J.res_w) + (uint)xx;
    if (J.src_kind == 0) {
        uint bi = J.src_off + idx;
        uint word = planes_in.Load((bi >> 2u) * 4u);
        uint bytev = (word >> ((bi & 3u) << 3u)) & 0xffu;
        return asfloat(byte_lut[bytev]) - 0.5f;
    }
    return bands[J.src_off + idx];
}

float4 gather4(int x, int y)
{
    int i0 = gather_raw(x, J.res_w, J.aligned_w);
    int j0 = gather_raw(y, J.res_h, J.aligned_h);
    int x0 = wrap_mirror(i0, J.res_w);
    int x1 = wrap_mirror(i0 + 1, J.res_w);
    int y0 = wrap_mirror(j0, J.res_h);
    int y1 = wrap_mirror(j0 + 1, J.res_h);
    float a = load_wrapped(x0, y0);
    float b = load_wrapped(x1, y0);
    float c = load_wrapped(x0, y1);
    float d = load_wrapped(x1, y1);
    return float4(a, b, c, d);
}

void unswizzle(int index, out int x, out int y)
{
    y = (index & 1) | (((index >> 3) & 3) << 1);
    x = ((index >> 1) & 3) | (((index >> 5) & 1) << 2);
}

uint cell_index(int y, int x)
{
#ifdef PYRO_AMD
    return g_scratch_base + mul_u((uint)y, 41u) + (uint)x;
#else
    return mul_u((uint)y, 41u) + (uint)x;
#endif
}

float2 ld(int y, int x)
{
#ifdef PYRO_AMD
    uint bits = dwt_scratch[cell_index(y, x)];
#else
    uint bits = sm[cell_index(y, x)];
#endif
    float lo = f16_to_f32(bits & 0xffffu);
    float hi = f16_to_f32(bits >> 16u);
    return float2(lo, hi);
}

void st(int y, int x, float2 v)
{
    uint lo = f32_to_f16(v.x);
    uint hi = f32_to_f16(v.y);
#ifdef PYRO_AMD
    dwt_scratch[cell_index(y, x)] = lo | (hi << 16u);
#else
    sm[cell_index(y, x)] = lo | (hi << 16u);
#endif
}

void load_apron(int local, int gx, int gy)
{
    int base_x = (gx << 5) - 4;
    int base_y = (gy << 5) - 4;
    int ux;
    int uy;
    unswizzle(local, ux, uy);
    int lx = ux << 1;
    int ly = uy << 1;
    float4 t0 = gather4(base_x + lx, base_y + ly);
    float4 t1 = gather4(base_x + lx + 16, base_y + ly);
    float4 t2 = gather4(base_x + lx, base_y + ly + 16);
    float4 t3 = gather4(base_x + lx + 16, base_y + ly + 16);
    int sy = ly >> 1;
    st(sy, lx, float2(t0.x, t0.z));
    st(sy, lx + 1, float2(t0.y, t0.w));
    st(sy, lx + 16, float2(t1.x, t1.z));
    st(sy, lx + 17, float2(t1.y, t1.w));
    st(sy + 8, lx, float2(t2.x, t2.z));
    st(sy + 8, lx + 1, float2(t2.y, t2.w));
    st(sy + 8, lx + 16, float2(t3.x, t3.z));
    st(sy + 8, lx + 17, float2(t3.y, t3.w));

    int ax = 32 + ((local & 3) << 1);
    int ay = (local >> 2) << 1;
    float4 tr = gather4(base_x + ax, base_y + ay);
    st(ay >> 1, ax, float2(tr.x, tr.z));
    st(ay >> 1, ax + 1, float2(tr.y, tr.w));

    int bx = (local & 15) << 1;
    int by = 32 + ((local >> 4) << 1);
    float4 bl = gather4(base_x + bx, base_y + by);
    st(by >> 1, bx, float2(bl.x, bl.z));
    st(by >> 1, bx + 1, float2(bl.y, bl.w));

    if (local < 16) {
        int cx = 32 + ((local & 3) << 1);
        int cy = 32 + ((local >> 2) << 1);
        float4 br = gather4(base_x + cx, base_y + cy);
        st(cy >> 1, cx, float2(br.x, br.z));
        st(cy >> 1, cx + 1, float2(br.y, br.w));
    }
}

void xform8(int local)
{
    int local_coord_x = (local & 3) << 3;
    int local_coord_y = local >> 2;
    float2 v0 = ld(local_coord_y, local_coord_x + 0);
    float2 v1 = ld(local_coord_y, local_coord_x + 1);
    float2 v2 = ld(local_coord_y, local_coord_x + 2);
    float2 v3 = ld(local_coord_y, local_coord_x + 3);
    float2 v4 = ld(local_coord_y, local_coord_x + 4);
    float2 v5 = ld(local_coord_y, local_coord_x + 5);
    float2 v6 = ld(local_coord_y, local_coord_x + 6);
    float2 v7 = ld(local_coord_y, local_coord_x + 7);
    float2 v8 = ld(local_coord_y, local_coord_x + 8);
    float2 v9 = ld(local_coord_y, local_coord_x + 9);
    float2 v10 = ld(local_coord_y, local_coord_x + 10);
    float2 v11 = ld(local_coord_y, local_coord_x + 11);
    float2 v12 = ld(local_coord_y, local_coord_x + 12);
    float2 v13 = ld(local_coord_y, local_coord_x + 13);
    float2 v14 = ld(local_coord_y, local_coord_x + 14);
    float2 v15 = ld(local_coord_y, local_coord_x + 15);
    tile_barrier();
    float2 sALPHA_1 = v0 + v2;
    v1 = float2(madd(ALPHA, sALPHA_1.x, v1.x), madd(ALPHA, sALPHA_1.y, v1.y));
    float2 sALPHA_3 = v2 + v4;
    v3 = float2(madd(ALPHA, sALPHA_3.x, v3.x), madd(ALPHA, sALPHA_3.y, v3.y));
    float2 sALPHA_5 = v4 + v6;
    v5 = float2(madd(ALPHA, sALPHA_5.x, v5.x), madd(ALPHA, sALPHA_5.y, v5.y));
    float2 sALPHA_7 = v6 + v8;
    v7 = float2(madd(ALPHA, sALPHA_7.x, v7.x), madd(ALPHA, sALPHA_7.y, v7.y));
    float2 sALPHA_9 = v8 + v10;
    v9 = float2(madd(ALPHA, sALPHA_9.x, v9.x), madd(ALPHA, sALPHA_9.y, v9.y));
    float2 sALPHA_11 = v10 + v12;
    v11 = float2(madd(ALPHA, sALPHA_11.x, v11.x), madd(ALPHA, sALPHA_11.y, v11.y));
    float2 sALPHA_13 = v12 + v14;
    v13 = float2(madd(ALPHA, sALPHA_13.x, v13.x), madd(ALPHA, sALPHA_13.y, v13.y));
    float2 sBETA_2 = v1 + v3;
    v2 = float2(madd(BETA, sBETA_2.x, v2.x), madd(BETA, sBETA_2.y, v2.y));
    float2 sBETA_4 = v3 + v5;
    v4 = float2(madd(BETA, sBETA_4.x, v4.x), madd(BETA, sBETA_4.y, v4.y));
    float2 sBETA_6 = v5 + v7;
    v6 = float2(madd(BETA, sBETA_6.x, v6.x), madd(BETA, sBETA_6.y, v6.y));
    float2 sBETA_8 = v7 + v9;
    v8 = float2(madd(BETA, sBETA_8.x, v8.x), madd(BETA, sBETA_8.y, v8.y));
    float2 sBETA_10 = v9 + v11;
    v10 = float2(madd(BETA, sBETA_10.x, v10.x), madd(BETA, sBETA_10.y, v10.y));
    float2 sBETA_12 = v11 + v13;
    v12 = float2(madd(BETA, sBETA_12.x, v12.x), madd(BETA, sBETA_12.y, v12.y));
    float2 sGAMMA_3 = v2 + v4;
    v3 = float2(madd(GAMMA, sGAMMA_3.x, v3.x), madd(GAMMA, sGAMMA_3.y, v3.y));
    float2 sGAMMA_5 = v4 + v6;
    v5 = float2(madd(GAMMA, sGAMMA_5.x, v5.x), madd(GAMMA, sGAMMA_5.y, v5.y));
    float2 sGAMMA_7 = v6 + v8;
    v7 = float2(madd(GAMMA, sGAMMA_7.x, v7.x), madd(GAMMA, sGAMMA_7.y, v7.y));
    float2 sGAMMA_9 = v8 + v10;
    v9 = float2(madd(GAMMA, sGAMMA_9.x, v9.x), madd(GAMMA, sGAMMA_9.y, v9.y));
    float2 sGAMMA_11 = v10 + v12;
    v11 = float2(madd(GAMMA, sGAMMA_11.x, v11.x), madd(GAMMA, sGAMMA_11.y, v11.y));
    float2 sDELTA_4 = v3 + v5;
    v4 = float2(madd(DELTA, sDELTA_4.x, v4.x), madd(DELTA, sDELTA_4.y, v4.y));
    float2 sDELTA_6 = v5 + v7;
    v6 = float2(madd(DELTA, sDELTA_6.x, v6.x), madd(DELTA, sDELTA_6.y, v6.y));
    float2 sDELTA_8 = v7 + v9;
    v8 = float2(madd(DELTA, sDELTA_8.x, v8.x), madd(DELTA, sDELTA_8.y, v8.y));
    float2 sDELTA_10 = v9 + v11;
    v10 = float2(madd(DELTA, sDELTA_10.x, v10.x), madd(DELTA, sDELTA_10.y, v10.y));
    int ybase = local_coord_x >> 1;
    int xbase = local_coord_y << 1;
    float2 a2 = v4 * INV_K;
    float2 b2 = v5 * KCOEF;
    st(ybase + 0, xbase, float2(a2.x, b2.x));
    st(ybase + 0, xbase + 1, float2(a2.y, b2.y));
    float2 a3 = v6 * INV_K;
    float2 b3 = v7 * KCOEF;
    st(ybase + 1, xbase, float2(a3.x, b3.x));
    st(ybase + 1, xbase + 1, float2(a3.y, b3.y));
    float2 a4 = v8 * INV_K;
    float2 b4 = v9 * KCOEF;
    st(ybase + 2, xbase, float2(a4.x, b4.x));
    st(ybase + 2, xbase + 1, float2(a4.y, b4.y));
    float2 a5 = v10 * INV_K;
    float2 b5 = v11 * KCOEF;
    st(ybase + 3, xbase, float2(a5.x, b5.x));
    st(ybase + 3, xbase + 1, float2(a5.y, b5.y));
    tile_barrier();
}

void xform4(int local)
{
    float2 v0 = float2(0.0, 0.0); float2 v1 = float2(0.0, 0.0);
    float2 v2 = float2(0.0, 0.0); float2 v3 = float2(0.0, 0.0);
    float2 v4 = float2(0.0, 0.0); float2 v5 = float2(0.0, 0.0);
    float2 v6 = float2(0.0, 0.0); float2 v7 = float2(0.0, 0.0);
    float2 v8 = float2(0.0, 0.0); float2 v9 = float2(0.0, 0.0);
    float2 v10 = float2(0.0, 0.0); float2 v11 = float2(0.0, 0.0);
    int local_coord_x = (local & 7) << 2;
    int local_coord_y = (local >> 3) + 16;
    bool active_lane = local < 32;
    if (active_lane) {
        v0 = ld(local_coord_y, local_coord_x + 0);
        v1 = ld(local_coord_y, local_coord_x + 1);
        v2 = ld(local_coord_y, local_coord_x + 2);
        v3 = ld(local_coord_y, local_coord_x + 3);
        v4 = ld(local_coord_y, local_coord_x + 4);
        v5 = ld(local_coord_y, local_coord_x + 5);
        v6 = ld(local_coord_y, local_coord_x + 6);
        v7 = ld(local_coord_y, local_coord_x + 7);
        v8 = ld(local_coord_y, local_coord_x + 8);
        v9 = ld(local_coord_y, local_coord_x + 9);
        v10 = ld(local_coord_y, local_coord_x + 10);
        v11 = ld(local_coord_y, local_coord_x + 11);
    }
    tile_barrier();
    if (active_lane) {
        float2 sALPHA_1 = v0 + v2;
        v1 = float2(madd(ALPHA, sALPHA_1.x, v1.x), madd(ALPHA, sALPHA_1.y, v1.y));
        float2 sALPHA_3 = v2 + v4;
        v3 = float2(madd(ALPHA, sALPHA_3.x, v3.x), madd(ALPHA, sALPHA_3.y, v3.y));
        float2 sALPHA_5 = v4 + v6;
        v5 = float2(madd(ALPHA, sALPHA_5.x, v5.x), madd(ALPHA, sALPHA_5.y, v5.y));
        float2 sALPHA_7 = v6 + v8;
        v7 = float2(madd(ALPHA, sALPHA_7.x, v7.x), madd(ALPHA, sALPHA_7.y, v7.y));
        float2 sALPHA_9 = v8 + v10;
        v9 = float2(madd(ALPHA, sALPHA_9.x, v9.x), madd(ALPHA, sALPHA_9.y, v9.y));
        float2 sBETA_2 = v1 + v3;
        v2 = float2(madd(BETA, sBETA_2.x, v2.x), madd(BETA, sBETA_2.y, v2.y));
        float2 sBETA_4 = v3 + v5;
        v4 = float2(madd(BETA, sBETA_4.x, v4.x), madd(BETA, sBETA_4.y, v4.y));
        float2 sBETA_6 = v5 + v7;
        v6 = float2(madd(BETA, sBETA_6.x, v6.x), madd(BETA, sBETA_6.y, v6.y));
        float2 sBETA_8 = v7 + v9;
        v8 = float2(madd(BETA, sBETA_8.x, v8.x), madd(BETA, sBETA_8.y, v8.y));
        float2 sGAMMA_3 = v2 + v4;
        v3 = float2(madd(GAMMA, sGAMMA_3.x, v3.x), madd(GAMMA, sGAMMA_3.y, v3.y));
        float2 sGAMMA_5 = v4 + v6;
        v5 = float2(madd(GAMMA, sGAMMA_5.x, v5.x), madd(GAMMA, sGAMMA_5.y, v5.y));
        float2 sGAMMA_7 = v6 + v8;
        v7 = float2(madd(GAMMA, sGAMMA_7.x, v7.x), madd(GAMMA, sGAMMA_7.y, v7.y));
        float2 sDELTA_4 = v3 + v5;
        v4 = float2(madd(DELTA, sDELTA_4.x, v4.x), madd(DELTA, sDELTA_4.y, v4.y));
        float2 sDELTA_6 = v5 + v7;
        v6 = float2(madd(DELTA, sDELTA_6.x, v6.x), madd(DELTA, sDELTA_6.y, v6.y));
        float2 a2 = v4 * INV_K;
        float2 b2 = v5 * KCOEF;
        st((local_coord_x >> 1) + 0, local_coord_y << 1, float2(a2.x, b2.x));
        st((local_coord_x >> 1) + 0, (local_coord_y << 1) + 1, float2(a2.y, b2.y));
        float2 a3 = v6 * INV_K;
        float2 b3 = v7 * KCOEF;
        st((local_coord_x >> 1) + 1, local_coord_y << 1, float2(a3.x, b3.x));
        st((local_coord_x >> 1) + 1, (local_coord_y << 1) + 1, float2(a3.y, b3.y));
    }
    tile_barrier();
}

void store_out(int local, int gx, int gy)
{
    int ow = J.aligned_w >> 1;
    int oh = J.aligned_h >> 1;
    int span = mul_i(ow, oh);
    int lx;
    int ly0;
    unswizzle(local, lx, ly0);
    for (int y = ly0; y < 16; y += 8) {
        for (int x = lx << 1; x < 32; x += 16) {
            float2 v0 = ld(y, x);
            float2 v1 = ld(y, x + 1);
            int img_x = (gx << 4) + (x >> 1);
            int img_y = (gy << 4) + y;
            if (img_x >= 0 && img_y >= 0 && img_x < ow && img_y < oh) {
                uint at = J.dst_off + (uint)(mul_i(img_y, ow) + img_x);
                bands[at] = v0.x;
                bands[at + (uint)span] = v1.x;
                bands[at + (uint)(span << 1)] = v0.y;
                bands[at + (uint)(span + (span << 1))] = v1.y;
            }
        }
    }
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    J = jobs[mul_u(g_level, 3u) + gid.z];
    int local = (int)tid.x;
    int gx = (int)gid.x;
    int gy = (int)gid.y;
#ifdef PYRO_AMD
    uint tile = mul_u(gid.y, pad0) + gid.x;
    tile = mul_u(gid.z, mul_u(pad1, pad0)) + tile;
    g_scratch_base = mul_u(tile, 820u);
    [loop]
    for (int z = local; z < 820; z += 64) {
        dwt_scratch[g_scratch_base + (uint)z] = 0u;
    }
    tile_barrier();
#endif
    load_apron(local, gx, gy);
    tile_barrier();
    xform8(local);
    xform4(local);
    xform8(local);
    store_out(local, gx, gy);
}
