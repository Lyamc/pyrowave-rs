// cs_5_0
// Full-pipeline D3D11 analyze stage. Two 32x32 blocks per 32-thread group,
// one thread per quant level, matching the Vulkan/OpenGL full pipelines.

cbuffer AnalyzePush : register(b0)
{
    uint count32;
    uint per_sub;
    uint shamt;
    uint align_value;
    uint epoch;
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
    int pad0;
    int pad1;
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

struct BlockEntry
{
    int band;
    int bx;
    int by;
    int pad;
};

struct RdoOp
{
    int quant;
    uint packed_op;
};

StructuredBuffer<BandInfo> band_infos : register(t2);
StructuredBuffer<Sub> subs_buf : register(t3);
RWStructuredBuffer<uint> savings : register(u5);
RWStructuredBuffer<RdoOp> ops_buf : register(u6);
StructuredBuffer<BlockEntry> blocks : register(t8);

groupshared float s_dist[32];
groupshared uint s_cost[32];
groupshared uint s_bucket[32];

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

float log2_det(float x)
{
    uint bits = asuint(x);
    int exp = (int)((bits >> 23u) & 0xffu);
    if (exp == 0) return -128.0f;
    int e = exp - 127;
    float m = asfloat((bits & 0x007fffffu) | 0x3f800000u);
    if (m > asfloat(0x3fb504f3u)) {
        m *= 0.5f;
        e += 1;
    }
    precise float f = m - 1.0f;
    precise float p = asfloat(0xbd93bb63u);
    {
        precise float t = p * f;
        precise float u = t + asfloat(0x3d9b81e1u);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0xbda4258au);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0x3dadcd65u);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0xbdb8aa3bu);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0x3dc4f9d9u);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0xbdd30bb1u);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0x3de347abu);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0xbdf6384fu);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0x3e064d42u);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0xbe13bb63u);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0x3e24258au);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0xbe38aa3bu);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0x3e530bb1u);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0xbe76384fu);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0x3e93bb63u);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0xbeb8aa3bu);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0x3ef6384fu);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0xbf38aa3bu);
        p = u;
    }
    {
        precise float t = p * f;
        precise float u = t + asfloat(0x3fb8aa3bu);
        p = u;
    }
    precise float fp = f * p;
    return (float)e + fp;
}

uint bucket_of(float d, float cost, float d_base, float cost_base)
{
    if (cost == cost_base) return 0u;
    precise float nd = d - d_base;
    precise float num = max(nd, 0.0f);
    precise float den = cost_base - cost;
    float rd = 1.0f / den;
    float qd = num * rd;
    float ed = madd(-qd, den, num);
    precise float ratio = madd(ed, rd, qd);
    if (!(ratio > 0.0f) || ratio > 1.0e38f) return 0u;
    precise float l2 = log2_det(ratio);
    precise float two = 2.0f * l2;
    precise float index = 60.0f + two;
    precise float shifted = index + 0.5f;
    if (!(shifted > 0.0f)) return 0u;
    return (uint)shifted;
}

[numthreads(32, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint lid = tid.x;
    uint slot = lid >> 4u;
    uint qi = lid & 15u;
    uint bi = (gid.x << 1u) + slot;
    bool valid = bi < count32;

    BandInfo bi_info = {0, 0, 0.0f, 0.0f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    int bx = 0;
    int by = 0;
    if (valid) {
        BlockEntry be = blocks[bi];
        bi_info = band_infos[be.band];
        bx = be.bx;
        by = be.by;
    }
    float dl[16];
    uint cl[16];
    for (int sub = 0; sub < 16; sub++) {
        if (!valid) {
            dl[sub] = 0.0f;
            cl[sub] = 0u;
            continue;
        }
        int lx = sub & 3;
        int ly = sub >> 2;
        int x8 = (bx << 2) + lx;
        int y8 = (by << 2) + ly;
        if (x8 >= bi_info.n8x || y8 >= bi_info.n8y) {
            dl[sub] = 0.0f;
            cl[sub] = 0u;
            continue;
        }
        uint si = (uint)(bi_info.off8 + mul_i(y8, bi_info.stride8) + x8);
        uint planes = subs_buf[si].planes;
        uint idx = qi;
        if (idx > planes) idx = planes;
        if (idx > 15u) idx = 15u;
        uint c = subs_buf[si].cost[idx];
        if (c != 0u) c += 24u;
        dl[sub] = subs_buf[si].err[idx];
        cl[sub] = c;
    }
    if (valid) {
        precise float a0 = dl[0] + dl[1];
        precise float a1 = dl[2] + dl[3];
        precise float a2 = dl[4] + dl[5];
        precise float a3 = dl[6] + dl[7];
        precise float a4 = dl[8] + dl[9];
        precise float a5 = dl[10] + dl[11];
        precise float a6 = dl[12] + dl[13];
        precise float a7 = dl[14] + dl[15];
        precise float b0 = a0 + a1;
        precise float b1 = a2 + a3;
        precise float b2 = a4 + a5;
        precise float b3 = a6 + a7;
        precise float dsum = (b0 + b1) + (b2 + b3);
        uint u0 = cl[0] + cl[1];
        uint u1 = cl[2] + cl[3];
        uint u2 = cl[4] + cl[5];
        uint u3 = cl[6] + cl[7];
        uint u4 = cl[8] + cl[9];
        uint u5 = cl[10] + cl[11];
        uint u6 = cl[12] + cl[13];
        uint u7 = cl[14] + cl[15];
        uint v0 = u0 + u1;
        uint v1 = u2 + u3;
        uint v2 = u4 + u5;
        uint v3 = u6 + u7;
        uint csum = (v0 + v1) + (v2 + v3);
        if (csum != 0u) csum += 64u;
        s_cost[(slot << 4u) + qi] = (csum + 31u) >> 5u;
        s_dist[(slot << 4u) + qi] = dsum;
    }
    GroupMemoryBarrierWithGroupSync();
    if (valid) {
        float d0 = s_dist[(slot << 4u)];
        float cbase = (float)s_cost[(slot << 4u)];
        uint bucket = 0u;
        if (qi != 0u) {
            bucket = bucket_of(s_dist[(slot << 4u) + qi], (float)s_cost[(slot << 4u) + qi], d0, cbase);
        }
        s_bucket[(slot << 4u) + qi] = bucket;
    } else {
        s_bucket[(slot << 4u) + qi] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (valid && qi == 0u) {
        uint old_sum;
        InterlockedAdd(savings[2048], s_cost[(slot << 4u)], old_sum);
        for (uint i = 0u; i < 16u; i++) {
            uint lim = 112u + i;
            uint bv = s_bucket[(slot << 4u) + i];
            if (bv > lim) bv = lim;
            s_bucket[(slot << 4u) + i] = bv;
        }
        for (uint si = 0u; si < 4u; si++) {
            uint sh = 1u << si;
            uint old[16];
            for (uint j0 = 0u; j0 < 16u; j0++) {
                old[j0] = s_bucket[(slot << 4u) + j0];
            }
            for (uint j1 = 0u; j1 < 16u; j1++) {
                if (j1 >= sh) {
                    uint up = old[j1 - sh] + sh;
                    if (up > s_bucket[(slot << 4u) + j1]) {
                        s_bucket[(slot << 4u) + j1] = up;
                    }
                }
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (valid && qi >= 1u) {
        uint saving = s_cost[(slot << 4u) + qi - 1u] - s_cost[(slot << 4u) + qi];
        if (saving != 0u) {
            uint b = s_bucket[(slot << 4u) + qi];
            uint subdivision = bi >> shamt;
            if (b < 128u && subdivision < 16u) {
                uint old_sum;
                InterlockedAdd(savings[(b << 4u) + subdivision], saving, old_sum);
            }
            uint op_slot = bi + mul_u(b, align_value);
            if (op_slot < (per_sub << 11u)) {
                ops_buf[op_slot].quant = (int)((epoch << 4u) | qi);
                ops_buf[op_slot].packed_op = (bi & 0xffffu) | (saving << 16);
            }
        }
    }
}
