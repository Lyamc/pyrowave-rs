// cs_5_0
// Full-pipeline D3D11 quant stage. One thread per 8x8 cluster, flattened over
// the coding layout, matching the Vulkan/OpenGL full pipelines bit-exactly.

cbuffer QuantPush : register(b0)
{
    uint stride_words;
    uint total8;
    uint pad0;
    uint pad1;
};

struct BandInfo
{
    int w;
    int h;
    float qr;
    float dist_scale;
    int off8;
    int stride8;
    int n8x;
    int n8y;
    int off32;
    int stride32;
    int n32x;
    int n32y;
    int pix_off;
    uint pack_quant_code;
    int pad0i;
    int pad1i;
};

struct Sub
{
    uint code;
    uint offset;
    uint planes;
    uint pad;
    uint cost[16];
    float err[16];
};

struct ClusterEntry
{
    int band;
    int bx;
    int by;
    int pad;
};

struct Lane
{
    float4 a;
    float4 b;
};

StructuredBuffer<float> bands : register(t1);
StructuredBuffer<BandInfo> band_infos : register(t2);
RWStructuredBuffer<Sub> subs_buf : register(u3);
RWStructuredBuffer<uint> payload : register(u4);
StructuredBuffer<uint> byte_lut : register(t11);
StructuredBuffer<ClusterEntry> clusters : register(t12);

static int g_w;
static int g_h;
static uint g_pix;
static uint g_word_pos;
static uint g_slot;
static uint g_acc;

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

#ifdef PYRO_AMD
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
#endif

uint f32_to_f16(float val)
{
    uint bits = asuint(val);
#ifdef PYRO_AMD
    uint hw = f32tof16(val);
    bits ^= total8;
    bits ^= total8;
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
#endif
}

float f16_to_f32(uint h)
{
#ifdef PYRO_AMD
    return f16tof32(h);
#else
    uint sign = (h & 0x8000u) << 16u;
    uint exp = (h >> 10u) & 0x1fu;
    uint mant = h & 0x03ffu;
    uint bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint m = mant;
            int e = 127 - 15 + 1;
            while ((m & 0x400u) == 0u) {
                m <<= 1u;
                e -= 1;
            }
            m &= 0x3ffu;
            bits = sign | ((uint)e << 23u) | (m << 13u);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + (uint)(127 - 15)) << 23u) | (mant << 13u);
    }
    return asfloat(bits);
#endif
}

float round16(float x)
{
    return f16_to_f32(f32_to_f16(x));
}

float pow2i(int e)
{
    return asfloat((uint)(127 + e) << 23u);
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

float texel_at(int x, int y)
{
    if (x < 0 || y < 0 || x >= g_w || y >= g_h) return 0.0f;
    return bands[g_pix + (uint)(mul_i(y, g_w) + x)];
}

float tree8f(float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7)
{
    precise float a0 = v0 + v1;
    precise float a1 = v2 + v3;
    precise float a2 = v4 + v5;
    precise float a3 = v6 + v7;
    precise float b0 = a0 + a1;
    precise float b1 = a2 + a3;
    return b0 + b1;
}

int find_msb_i(int v)
{
    if (v <= 0) return -1;
    return (int)firstbithigh((uint)v);
}

uint count_sig_lane(Lane l)
{
    float4 aa = abs(l.a);
    float4 bb = abs(l.b);
    uint s = 0u;
    if (aa.x >= 1.0f) s += 1u;
    if (aa.y >= 1.0f) s += 1u;
    if (aa.z >= 1.0f) s += 1u;
    if (aa.w >= 1.0f) s += 1u;
    if (bb.x >= 1.0f) s += 1u;
    if (bb.y >= 1.0f) s += 1u;
    if (bb.z >= 1.0f) s += 1u;
    if (bb.w >= 1.0f) s += 1u;
    return s;
}

float max4(float4 v)
{
    float4 a = abs(v);
    return max(max(a.x, a.y), max(a.z, a.w));
}

Lane load_lane(int x0, int y0, float qr)
{
    float4 raw_a = float4(
        texel_at(x0, y0),
        texel_at(x0, y0 + 1),
        texel_at(x0 + 1, y0),
        texel_at(x0 + 1, y0 + 1));
    float4 raw_b = float4(
        texel_at(x0 + 2, y0),
        texel_at(x0 + 2, y0 + 1),
        texel_at(x0 + 3, y0),
        texel_at(x0 + 3, y0 + 1));
    precise float4 a = raw_a * qr;
    precise float4 b = raw_b * qr;
    Lane res;
    res.a = a;
    res.b = b;
    return res;
}

Lane scale_lane(Lane l, float qs)
{
    precise float4 a = l.a * qs;
    precise float4 b = l.b * qs;
    Lane res;
    res.a = a;
    res.b = b;
    return res;
}

float lane_max(Lane l)
{
    return max(max4(l.a), max4(l.b));
}

int early_lane(int b4, int msb, int quality, out int pc)
{
    int cost = (b4 > 0) ? 1 : 0;
    if (msb >= 3) {
        cost = quality + 1;
        b4 >>= quality;
    }
    pc = find_msb_i(b4) + 1;
    cost += pc;
    return cost;
}

int late_parts_lane(int b4raw, int msb, int q)
{
    int b4 = b4raw >> q;
    int cost = (b4 > 0) ? 1 : 0;
    int m = msb - q;
    if (m >= 3) {
        int qp = m - 2;
        cost = qp + 1;
        b4 >>= qp;
        m = find_msb_i(b4);
    } else {
        m = find_msb_i(b4);
    }
    cost += m + 1;
    int p = cost - 1;
    return (p > 0) ? p : 0;
}

float lane_part(float a, float two_neg, float two_pos, inout uint sig)
{
    precise float iv = floor(a * two_neg);
    if (iv != 0.0f) {
        sig += 1u;
        iv += 0.5f;
    }
    precise float iv2 = iv * two_pos;
    precise float d = a - iv2;
    return d * d;
}

float sq_err_lane(Lane l, float two_neg, float two_pos, float dist_scale, float inv_q2, out uint sig)
{
    float4 aa = abs(l.a);
    float4 bb = abs(l.b);
    sig = 0u;
    float e0 = lane_part(aa.x, two_neg, two_pos, sig);
    float e1 = lane_part(aa.y, two_neg, two_pos, sig);
    float e2 = lane_part(aa.z, two_neg, two_pos, sig);
    float e3 = lane_part(aa.w, two_neg, two_pos, sig);
    float e4 = lane_part(bb.x, two_neg, two_pos, sig);
    float e5 = lane_part(bb.y, two_neg, two_pos, sig);
    float e6 = lane_part(bb.z, two_neg, two_pos, sig);
    float e7 = lane_part(bb.w, two_neg, two_pos, sig);
    float err = 0.0f;
    precise float s0 = err + e0; err = s0;
    precise float s1 = err + e1; err = s1;
    precise float s2 = err + e2; err = s2;
    precise float s3 = err + e3; err = s3;
    precise float s4 = err + e4; err = s4;
    precise float s5 = err + e5; err = s5;
    precise float s6 = err + e6; err = s6;
    precise float s7 = err + e7; err = s7;
    precise float t0 = err * dist_scale;
    precise float t1 = t0 * inv_q2;
    return t1;
}

float q_err_lane(Lane l, float sm, float two_neg, float two_pos, float dist_scale, float inv_q2, out uint sig)
{
    if (sm == 0.0f) {
        sig = 0u;
        return 0.0f;
    }
    return sq_err_lane(l, two_neg, two_pos, dist_scale, inv_q2, sig);
}

float full_err_lane(Lane l, float inv_q2)
{
    float4 a = l.a;
    float4 b = l.b;
    float e = 0.0f;
    precise float t0 = a.x * a.x; precise float s0 = e + t0; e = s0;
    precise float t1 = a.y * a.y; precise float s1 = e + t1; e = s1;
    precise float t2 = a.z * a.z; precise float s2 = e + t2; e = s2;
    precise float t3 = a.w * a.w; precise float s3 = e + t3; e = s3;
    precise float t4 = b.x * b.x; precise float s4 = e + t4; e = s4;
    precise float t5 = b.y * b.y; precise float s5 = e + t5; e = s5;
    precise float t6 = b.z * b.z; precise float s6 = e + t6; e = s6;
    precise float t7 = b.w * b.w; precise float s7 = e + t7; e = s7;
    precise float f = e * inv_q2;
    return f;
}

void emit_byte(uint b)
{
    uint v = b & 0xffu;
    if (g_slot == 0u) g_acc = v;
    else if (g_slot == 1u) g_acc |= v << 8u;
    else if (g_slot == 2u) g_acc |= v << 16u;
    else g_acc |= v << 24u;
    g_slot += 1u;
    if (g_slot == 4u) {
        payload[g_word_pos] = g_acc;
        g_word_pos += 1u;
        g_slot = 0u;
        g_acc = 0u;
    }
}

void write_lane(Lane l, int early, int quality, int pc)
{
    if (early <= 0) return;
    uint sign = 0u;
    if (l.a.x < 0.0f) sign |= 1u << 0u;
    if (l.a.y < 0.0f) sign |= 1u << 1u;
    if (l.a.z < 0.0f) sign |= 1u << 2u;
    if (l.a.w < 0.0f) sign |= 1u << 3u;
    if (l.b.x < 0.0f) sign |= 1u << 4u;
    if (l.b.y < 0.0f) sign |= 1u << 5u;
    if (l.b.z < 0.0f) sign |= 1u << 6u;
    if (l.b.w < 0.0f) sign |= 1u << 7u;
    emit_byte(sign);
    uint v0 = (uint)abs((int)l.a.x);
    uint v1 = (uint)abs((int)l.a.y);
    uint v2 = (uint)abs((int)l.a.z);
    uint v3 = (uint)abs((int)l.a.w);
    uint v4 = (uint)abs((int)l.b.x);
    uint v5 = (uint)abs((int)l.b.y);
    uint v6 = (uint)abs((int)l.b.z);
    uint v7 = (uint)abs((int)l.b.w);
    int iters = quality + pc;
    uint mask = 1u;
    for (int k = 0; k < iters - 1; k++) {
        mask <<= 1u;
    }
    for (int qbit = 0; qbit < iters; qbit++) {
        uint byte_v = 0u;
        if ((v0 & mask) != 0u) byte_v |= 1u;
        if ((v1 & mask) != 0u) byte_v |= 2u;
        if ((v2 & mask) != 0u) byte_v |= 4u;
        if ((v3 & mask) != 0u) byte_v |= 8u;
        if ((v4 & mask) != 0u) byte_v |= 16u;
        if ((v5 & mask) != 0u) byte_v |= 32u;
        if ((v6 & mask) != 0u) byte_v |= 64u;
        if ((v7 & mask) != 0u) byte_v |= 128u;
        emit_byte(byte_v);
        mask >>= 1u;
    }
}

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint idx = (gid.x << 6u) + tid.x;
    if (idx >= total8) return;
    ClusterEntry ce = clusters[idx];
    BandInfo bi = band_infos[ce.band];
    g_w = bi.w;
    g_h = bi.h;
    g_pix = (uint)bi.pix_off;

    int x0 = ce.bx << 3;
    int y0 = ce.by << 3;
    int y1 = y0 + 2;
    int y2 = y0 + 4;
    int y3 = y0 + 6;

    Lane l0 = load_lane(x0, y0, bi.qr);
    Lane l1 = load_lane(x0, y1, bi.qr);
    Lane l2 = load_lane(x0, y2, bi.qr);
    Lane l3 = load_lane(x0, y3, bi.qr);
    Lane l4 = load_lane(x0 + 4, y0, bi.qr);
    Lane l5 = load_lane(x0 + 4, y1, bi.qr);
    Lane l6 = load_lane(x0 + 4, y2, bi.qr);
    Lane l7 = load_lane(x0 + 4, y3, bi.qr);

    float mx0 = lane_max(l0);
    float mx1 = lane_max(l1);
    float mx2 = lane_max(l2);
    float mx3 = lane_max(l3);
    float mx4 = lane_max(l4);
    float mx5 = lane_max(l5);
    float mx6 = lane_max(l6);
    float mx7 = lane_max(l7);
    float max_wave = max(max(max(mx0, mx1), max(mx2, mx3)), max(max(mx4, mx5), max(mx6, mx7)));

    uint quant_code = 6u;
    if (max_wave >= 1.0f) {
        float ym = max_wave - 0.25f;
        uint ybits = asuint(ym);
        int biased = (int)((ybits >> 23u) & 0xffu);
        int e = (biased == 0) ? 0 : (biased - 126);
        precise float target_max = pow2i(e) - 0.25f;
        float rd = ((uint)e < 64u) ? asfloat(byte_lut[1040u + (uint)e]) : (1.0f / target_max);
        float qd = max_wave * rd;
        float ed = madd(-qd, target_max, max_wave);
        precise float inv_scale = madd(ed, rd, qd);
        precise float tmp = (inv_scale - 0.25f) * 8.0f;
        quant_code = (uint)ceil(tmp);
    }
    float quant_scale;
    float inv_q;
    if (quant_code < 16u) {
        quant_scale = asfloat(byte_lut[256u + quant_code]);
        inv_q = asfloat(byte_lut[272u + ((uint)ce.band << 4u) + quant_code]);
    } else {
        float bq = (float)quant_code / 8.0f + 0.25f;
        float q1 = 1.0f / bq;
        float e1 = madd(-q1, bq, 1.0f);
        quant_scale = madd(e1, q1, q1);
        float overall_bad = bi.qr * quant_scale;
        float q2 = 1.0f / overall_bad;
        float e2 = madd(-q2, overall_bad, 1.0f);
        inv_q = madd(e2, q2, q2);
    }

    l0 = scale_lane(l0, quant_scale);
    l1 = scale_lane(l1, quant_scale);
    l2 = scale_lane(l2, quant_scale);
    l3 = scale_lane(l3, quant_scale);
    l4 = scale_lane(l4, quant_scale);
    l5 = scale_lane(l5, quant_scale);
    l6 = scale_lane(l6, quant_scale);
    l7 = scale_lane(l7, quant_scale);

    float sm0 = lane_max(l0);
    float sm1 = lane_max(l1);
    float sm2 = lane_max(l2);
    float sm3 = lane_max(l3);
    float sm4 = lane_max(l4);
    float sm5 = lane_max(l5);
    float sm6 = lane_max(l6);
    float sm7 = lane_max(l7);

    int max_abs = (int)(max_wave * quant_scale);
    if (max_abs == 0) {
        Sub s;
        s.code = 0u;
        s.offset = 0u;
        s.planes = 0u;
        s.pad = 0u;
        s.cost[0] = 0u;
        s.err[0] = 0.0f;
        subs_buf[idx].code = 0u;
        subs_buf[idx].offset = 0u;
        subs_buf[idx].planes = 0u;
        subs_buf[idx].pad = 0u;
        subs_buf[idx].cost[0] = 0u;
        subs_buf[idx].err[0] = 0.0f;
        return;
    }

    int msb = find_msb_i(max_abs);
    int quality = (msb >= 3) ? (msb - 2) : 0;
    int b40 = (int)sm0;
    int b41 = (int)sm1;
    int b42 = (int)sm2;
    int b43 = (int)sm3;
    int b44 = (int)sm4;
    int b45 = (int)sm5;
    int b46 = (int)sm6;
    int b47 = (int)sm7;
    int pc0, pc1, pc2, pc3, pc4, pc5, pc6, pc7;
    int e0 = early_lane(b40, msb, quality, pc0);
    int e1 = early_lane(b41, msb, quality, pc1);
    int e2 = early_lane(b42, msb, quality, pc2);
    int e3 = early_lane(b43, msb, quality, pc3);
    int e4 = early_lane(b44, msb, quality, pc4);
    int e5 = early_lane(b45, msb, quality, pc5);
    int e6 = early_lane(b46, msb, quality, pc6);
    int e7 = early_lane(b47, msb, quality, pc7);

    precise float inv_q2 = inv_q * inv_q;

    uint base_word = mul_u(idx, stride_words);
    uint offset_bytes = base_word << 2u;
    uint code_word = ((uint)quality << 16u);
    code_word = (code_word & ~(0xfu << 20u)) | ((quant_code & 0xfu) << 20u);
    code_word |= ((uint)pc0 & 3u) << 0u;
    code_word |= ((uint)pc1 & 3u) << 2u;
    code_word |= ((uint)pc2 & 3u) << 4u;
    code_word |= ((uint)pc3 & 3u) << 6u;
    code_word |= ((uint)pc4 & 3u) << 8u;
    code_word |= ((uint)pc5 & 3u) << 10u;
    code_word |= ((uint)pc6 & 3u) << 12u;
    code_word |= ((uint)pc7 & 3u) << 14u;

    uint sg0, sg1, sg2, sg3, sg4, sg5, sg6, sg7;
    uint sig_total = count_sig_lane(l0) + count_sig_lane(l1) + count_sig_lane(l2) + count_sig_lane(l3)
        + count_sig_lane(l4) + count_sig_lane(l5) + count_sig_lane(l6) + count_sig_lane(l7);
    int p0 = (e0 - 1 > 0) ? (e0 - 1) : 0;
    int p1 = (e1 - 1 > 0) ? (e1 - 1) : 0;
    int p2 = (e2 - 1 > 0) ? (e2 - 1) : 0;
    int p3 = (e3 - 1 > 0) ? (e3 - 1) : 0;
    int p4 = (e4 - 1 > 0) ? (e4 - 1) : 0;
    int p5 = (e5 - 1 > 0) ? (e5 - 1) : 0;
    int p6 = (e6 - 1 > 0) ? (e6 - 1) : 0;
    int p7 = (e7 - 1 > 0) ? (e7 - 1) : 0;
    uint late0 = (uint)(((p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7) << 3) + (int)sig_total);

    subs_buf[idx].code = code_word;
    subs_buf[idx].offset = offset_bytes;
    subs_buf[idx].planes = (uint)(msb + 1);
    subs_buf[idx].pad = 0u;
    subs_buf[idx].cost[0] = late0 & 0xffffu;
    subs_buf[idx].err[0] = 0.0f;

    for (int q = 1; q <= msb; q++) {
        precise float tn = pow2i(-q);
        precise float tp = pow2i(q);
        float qe0 = q_err_lane(l0, sm0, tn, tp, bi.dist_scale, inv_q2, sg0);
        float qe1 = q_err_lane(l1, sm1, tn, tp, bi.dist_scale, inv_q2, sg1);
        float qe2 = q_err_lane(l2, sm2, tn, tp, bi.dist_scale, inv_q2, sg2);
        float qe3 = q_err_lane(l3, sm3, tn, tp, bi.dist_scale, inv_q2, sg3);
        float qe4 = q_err_lane(l4, sm4, tn, tp, bi.dist_scale, inv_q2, sg4);
        float qe5 = q_err_lane(l5, sm5, tn, tp, bi.dist_scale, inv_q2, sg5);
        float qe6 = q_err_lane(l6, sm6, tn, tp, bi.dist_scale, inv_q2, sg6);
        float qe7 = q_err_lane(l7, sm7, tn, tp, bi.dist_scale, inv_q2, sg7);
        precise float qerr = tree8f(qe0, qe1, qe2, qe3, qe4, qe5, qe6, qe7);
        int lp0 = late_parts_lane(b40, msb, q);
        int lp1 = late_parts_lane(b41, msb, q);
        int lp2 = late_parts_lane(b42, msb, q);
        int lp3 = late_parts_lane(b43, msb, q);
        int lp4 = late_parts_lane(b44, msb, q);
        int lp5 = late_parts_lane(b45, msb, q);
        int lp6 = late_parts_lane(b46, msb, q);
        int lp7 = late_parts_lane(b47, msb, q);
        uint qsig = sg0 + sg1 + sg2 + sg3 + sg4 + sg5 + sg6 + sg7;
        uint late = (uint)(((lp0 + lp1 + lp2 + lp3 + lp4 + lp5 + lp6 + lp7) << 3) + (int)qsig);
        if (q < 16) {
            subs_buf[idx].cost[q] = late & 0xffffu;
            subs_buf[idx].err[q] = round16(min(qerr, 60000.0f));
        }
    }
    int drop_at = msb + 1;
    if (drop_at < 16) {
        float f0 = (sm0 == 0.0f) ? 0.0f : full_err_lane(l0, inv_q2);
        float f1 = (sm1 == 0.0f) ? 0.0f : full_err_lane(l1, inv_q2);
        float f2 = (sm2 == 0.0f) ? 0.0f : full_err_lane(l2, inv_q2);
        float f3 = (sm3 == 0.0f) ? 0.0f : full_err_lane(l3, inv_q2);
        float f4 = (sm4 == 0.0f) ? 0.0f : full_err_lane(l4, inv_q2);
        float f5 = (sm5 == 0.0f) ? 0.0f : full_err_lane(l5, inv_q2);
        float f6 = (sm6 == 0.0f) ? 0.0f : full_err_lane(l6, inv_q2);
        float f7 = (sm7 == 0.0f) ? 0.0f : full_err_lane(l7, inv_q2);
        precise float full = tree8f(f0, f1, f2, f3, f4, f5, f6, f7);
        subs_buf[idx].cost[drop_at] = 0u;
        subs_buf[idx].err[drop_at] = round16(min(full, 60000.0f));
    }

    g_word_pos = base_word;
    g_slot = 0u;
    g_acc = 0u;
    write_lane(l0, e0, quality, pc0);
    write_lane(l1, e1, quality, pc1);
    write_lane(l2, e2, quality, pc2);
    write_lane(l3, e3, quality, pc3);
    write_lane(l4, e4, quality, pc4);
    write_lane(l5, e5, quality, pc5);
    write_lane(l6, e6, quality, pc6);
    write_lane(l7, e7, quality, pc7);
    if (g_slot != 0u) {
        payload[g_word_pos] = g_acc;
    }
}
