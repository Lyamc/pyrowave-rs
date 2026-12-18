// cs_5_0
// Full-pipeline D3D11 finalize stage. Matches the Vulkan/OpenGL Hillis-Steele
// scan over 512 uvec4 values.

RWStructuredBuffer<uint> savings : register(u5);

groupshared uint scan[512];
groupshared uint upv[512];

[numthreads(128, 1, 1)]
void main(uint3 tid3 : SV_GroupThreadID)
{
    uint tid = tid3.x;
    uint4 vals[4];
    for (int k = 0; k < 4; k++) {
        uint t = tid + ((uint)k << 7u);
        uint b = t << 2u;
        uint x0 = savings[b + 0u];
        uint x1 = savings[b + 1u];
        uint x2 = savings[b + 2u];
        uint x3 = savings[b + 3u];
        x1 = x1 + x0;
        x2 = x2 + x1;
        x3 = x3 + x2;
        vals[k] = uint4(x0, x1, x2, x3);
        scan[t] = x3;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint step = 1u; step < 256u; step <<= 1u) {
        for (int k0 = 0; k0 < 4; k0++) {
            uint t0 = tid + ((uint)k0 << 7u);
            upv[t0] = (t0 >= step) ? scan[t0 - step] : 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        for (int k1 = 0; k1 < 4; k1++) {
            uint t1 = tid + ((uint)k1 << 7u);
            uint4 addv = uint4(upv[t1], upv[t1], upv[t1], upv[t1]);
            vals[k1] = vals[k1] + addv;
            scan[t1] = vals[k1].w;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    for (int k2 = 0; k2 < 4; k2++) {
        uint t2 = tid + ((uint)k2 << 7u);
        uint b2 = t2 << 2u;
        savings[b2 + 0u] = vals[k2].x;
        savings[b2 + 1u] = vals[k2].y;
        savings[b2 + 2u] = vals[k2].z;
        savings[b2 + 3u] = vals[k2].w;
    }
}
