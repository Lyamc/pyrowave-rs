// cs_5_0
// Full-pipeline D3D11 resolve stage. One thread per bucket (2048).

cbuffer ResolvePush : register(b0)
{
    int target_words;
    uint per_sub;
    uint count32;
    uint epoch;
};

struct RdoOp
{
    int quant;
    uint packed_op;
};

uint mul_u(uint a, uint b)
{
#ifdef PYRO_AMD
    precise float product = float(a) * float(b);
    return (uint)product;
#else
    return a * b;
#endif
}

StructuredBuffer<uint> savings : register(t5);
StructuredBuffer<RdoOp> ops_buf : register(t6);
RWStructuredBuffer<uint> quant_data : register(u7);

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint xid = (gid.x << 6u) + tid.x;
    if (xid >= 2048u) return;
    int required0 = (int)savings[2048] - target_words;
    int x = (int)xid;
    int req = required0;
    if (x != 0) {
        if (savings[x] == savings[x - 1]) return;
        req -= (int)savings[x - 1];
    } else if (savings[0] == 0u) {
        return;
    }
    if (req <= 0) return;
    uint req_u = (uint)req;
    uint total_saved = 0u;
    uint i = 0u;
    while (i < per_sub && total_saved < req_u) {
        uint prefix = 0u;
        for (uint t = 0u; t < 32u; t++) {
            uint idx = i + t;
            uint sav = 0u;
            uint blk = 0u;
            uint qv = 0u;
            if (idx < per_sub) {
                RdoOp op = ops_buf[mul_u((uint)x, per_sub) + idx];
                uint raw = (uint)op.quant;
                if ((raw >> 4u) == epoch) {
                    sav = op.packed_op >> 16;
                    blk = op.packed_op & 0xffffu;
                    qv = raw & 15u;
                }
            }
            if (sav != 0u && (total_saved + prefix) < req_u) {
                if (blk < count32) {
                    InterlockedMax(quant_data[blk], qv);
                }
            }
            prefix = prefix + sav;
        }
        total_saved = total_saved + prefix;
        i += 32u;
    }
}
