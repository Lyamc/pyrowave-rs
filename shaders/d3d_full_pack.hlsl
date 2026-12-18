// cs_5_0
// Full-pipeline D3D11 pack stage. One 16-thread group per 32x32 block.

cbuffer PackPush : register(b0)
{
    uint sequence;
    uint count32;
    uint payload_bytes;
    uint max_words;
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

StructuredBuffer<BandInfo> band_infos : register(t2);
StructuredBuffer<Sub> subs_buf : register(t3);
StructuredBuffer<uint> payload : register(t4);
StructuredBuffer<uint> quant_data : register(t7);
StructuredBuffer<BlockEntry> blocks : register(t8);
RWStructuredBuffer<uint> bitstream : register(u0);
RWStructuredBuffer<uint> meta_out : register(u1);

static const uint MAX_WORDS = 1024u;
static const uint Q_PLANES_OFFSET = 16u;
static const uint Q_PLANES_BITS = 4u;

int mul_i(int a, int b)
{
#ifdef PYRO_AMD
    precise float product = float(a) * float(b);
    return (int)product;
#else
    return a * b;
#endif
}

groupshared uint s_pkt[1024];
groupshared uint s_bank[32];
groupshared uint s_code[16];
groupshared uint s_meta_code[16];
groupshared uint s_meta_off[16];
groupshared uint s_plane_bytes[16];
groupshared uint s_sign_bits[16];
groupshared uint s_bits_meta[16];
groupshared uint s_ballot;
groupshared uint s_base;
groupshared uint s_words;

uint bex(uint v, int off, int bits)
{
    if (bits <= 0) return 0u;
    return (v >> (uint)off) & ((1u << (uint)bits) - 1u);
}

uint bins(uint v, uint ins, int off, int bits)
{
    uint mask = ((1u << (uint)bits) - 1u) << (uint)off;
    return (v & ~mask) | ((ins << (uint)off) & mask);
}

uint required_size(uint control)
{
    uint q_bits = bex(control, (int)Q_PLANES_OFFSET, (int)Q_PLANES_BITS);
    uint lsbs = control & 0x5555u;
    uint msbs = control & 0xaaaau;
    msbs |= msbs >> 1u;
    return (uint)(countbits(lsbs) + countbits(msbs)) + (q_bits << 3u);
}

uint quantize_code_word(uint control, int quant)
{
    if (quant != 0 && control != 0u) {
        int q_bits = (int)bex(control, (int)Q_PLANES_OFFSET, (int)Q_PLANES_BITS);
        int sub_q = (q_bits < quant) ? q_bits : quant;
        q_bits -= sub_q;
        quant -= sub_q;
        if (quant != 0) {
            quant = (quant < 3) ? quant : 3;
            uint plane0 = control & 0x5555u;
            uint plane1 = (control & 0xaaaau) >> 1u;
            uint plane2 = plane0 & plane1;
            while (true) {
                plane0 = plane1;
                plane1 = plane2;
                plane2 = 0u;
                quant -= 1;
                if (quant == 0) break;
            }
            plane0 &= ~plane1;
            uint new_word = plane0 | (plane1 << 1u);
            control = bins(control, new_word, 0, 16);
        }
        control = bins(control, (uint)q_bits, (int)Q_PLANES_OFFSET, (int)Q_PLANES_BITS);
    }
    return control;
}

uint modify_quant_code(uint code, int quant)
{
    int e = (int)bex(code, 3, 5);
    e = (e - quant > 0) ? (e - quant) : 0;
    return bins(code, (uint)e, 3, 5);
}

uint load_payload_byte(uint idx)
{
    if (idx >= payload_bytes) return 0u;
    uint word = payload[idx >> 2u];
    return (word >> ((idx & 3u) << 3u)) & 0xffu;
}

void pkt_put_byte(uint byteoff, uint val)
{
    uint wi = byteoff >> 2u;
    uint sh = (byteoff & 3u) << 3u;
    InterlockedOr(s_pkt[wi], (val & 0xffu) << sh);
}

void flush_sign_bits(uint bits, uint count, uint start)
{
    if (bits == 0u || count == 0u) return;
    uint word = start >> 5u;
    uint sh = start & 31u;
    if (word < 32u) {
        InterlockedOr(s_bank[word], bits << sh);
    }
    if (sh != 0u && count + sh > 32u && word + 1u < 32u) {
        InterlockedOr(s_bank[word + 1u], bits >> (32u - sh));
    }
}

[numthreads(16, 1, 1)]
void main(uint3 gid : SV_GroupID, uint3 tid : SV_GroupThreadID)
{
    uint block_index = gid.x;
    if (block_index >= count32) return;
    uint lid = tid.x;
    BlockEntry be = blocks[block_index];
    BandInfo info = band_infos[be.band];
    int gx = be.bx;
    int gy = be.by;
    for (uint w0 = lid; w0 < 32u; w0 += 16u) {
        s_bank[w0] = 0u;
    }
    if (lid == 0u) {
        s_ballot = 0u;
        s_base = 0u;
        s_words = 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint sub = lid;
    int lx = (int)(sub & 3u);
    int ly = (int)(sub >> 2u);
    int x8 = (gx << 2) + lx;
    int y8 = (gy << 2) + ly;
    bool in_range = (x8 < info.n8x) && (y8 < info.n8y);
    int q = (int)quant_data[block_index];

    uint meta_code = 0u;
    uint meta_off = 0u;
    uint nb = 0u;
    uint cw = 0u;
    bool is_live = false;
    uint plane_bytes = 0u;
    uint sign_bits = 0u;
    uint bits_meta = 0u;
    if (in_range) {
        uint si = (uint)(info.off8 + mul_i(y8, info.stride8) + x8);
        meta_code = subs_buf[si].code;
        meta_off = subs_buf[si].offset;
        uint idx = (uint)q;
        uint planes = subs_buf[si].planes;
        if (idx > planes) idx = planes;
        if (idx > 15u) idx = 15u;
        nb = subs_buf[si].cost[idx];
        cw = quantize_code_word(meta_code, q);
        is_live = (cw & 0xffffu) != 0u;
        plane_bytes = required_size(cw);
        sign_bits = nb - (plane_bytes << 3u);
        bits_meta = (nb != 0u) ? (nb + 24u) : 0u;
    }
    s_code[sub] = cw;
    s_meta_code[sub] = meta_code;
    s_meta_off[sub] = meta_off;
    s_plane_bytes[sub] = plane_bytes;
    s_sign_bits[sub] = sign_bits;
    s_bits_meta[sub] = bits_meta;
    if (is_live) {
        InterlockedOr(s_ballot, 1u << sub);
    }
    GroupMemoryBarrierWithGroupSync();

    uint total_bits = 0u;
    for (int i0 = 0; i0 < 16; i0++) {
        total_bits += s_bits_meta[i0];
    }
    uint words = (total_bits + 31u) >> 5u;
    if (words != 0u) words += 2u;
    if (words == 0u) {
        if (lid == 0u) {
            meta_out[block_index << 1u] = 0u;
            meta_out[(block_index << 1u) + 1u] = 0u;
        }
        return;
    }
    if (words > MAX_WORDS) words = MAX_WORDS;
    for (uint w1 = lid; w1 < words; w1 += 16u) {
        s_pkt[w1] = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lid == 0u) {
        uint base;
        InterlockedAdd(meta_out[count32 << 1u], words, base);
        s_base = base;
        s_words = words;
        uint ballot = s_ballot;
        uint w0 = ballot | (words << 16u) | ((sequence & 7u) << 28u);
        uint w1h = modify_quant_code(info.pack_quant_code, q) | (block_index << 8u);
        s_pkt[0] = w0;
        s_pkt[1] = w1h;
    }
    GroupMemoryBarrierWithGroupSync();
    uint base_word = s_base;
    uint ballot = s_ballot;
    uint nsub = (uint)countbits(ballot);
    uint total_plane_bytes = 0u;
    uint total_sign_bits = 0u;
    for (int i1 = 0; i1 < 16; i1++) {
        total_plane_bytes += s_plane_bytes[i1];
        total_sign_bits += s_sign_bits[i1];
    }
    uint plane_excl = 0u;
    uint sign_excl = 0u;
    for (int i2 = 0; i2 < (int)sub; i2++) {
        plane_excl += s_plane_bytes[i2];
        sign_excl += s_sign_bits[i2];
    }
    if (is_live) {
        uint hdr = (uint)countbits(ballot & ((1u << sub) - 1u));
        pkt_put_byte(8u + (hdr << 1u), cw & 0xffu);
        pkt_put_byte(8u + (hdr << 1u) + 1u, (cw >> 8u) & 0xffu);
        pkt_put_byte(8u + (nsub << 1u) + hdr, (cw >> 16u) & 0xffu);
        uint in_off = meta_off;
        uint out_off = 8u + (nsub << 1u) + nsub + plane_excl;
        uint local_sign = sign_excl;
        uint sign_start = local_sign;
        uint sign_bits_acc = 0u;
        uint sign_count = 0u;
        uint in_q = bex(meta_code, (int)Q_PLANES_OFFSET, (int)Q_PLANES_BITS);
        uint out_q = bex(cw, (int)Q_PLANES_OFFSET, (int)Q_PLANES_BITS);
        for (int bit = 0; bit < 16; bit += 2) {
            uint out_planes = bex(cw, bit, 2) + out_q;
            uint in_planes = bex(meta_code, bit, 2) + in_q;
            if (in_planes != 0u) in_planes += 1u;
            uint sign_plane = load_payload_byte(in_off);
            if (out_planes != 0u) {
                uint significant = 0u;
                uint src_i = in_off + 1u;
                for (uint p = 0u; p < out_planes; p++) {
                    uint byte_v = load_payload_byte(src_i);
                    significant |= byte_v;
                    pkt_put_byte(out_off, byte_v);
                    out_off += 1u;
                    src_i += 1u;
                }
                uint sig = significant;
                while (sig != 0u) {
                    int b = (int)firstbitlow(sig);
                    sig &= sig - 1u;
                    uint sign_bit = (sign_plane >> (uint)b) & 1u;
                    sign_bits_acc |= sign_bit << sign_count;
                    sign_count += 1u;
                    local_sign += 1u;
                    if (sign_count == 32u) {
                        flush_sign_bits(sign_bits_acc, 32u, sign_start);
                        sign_start = local_sign;
                        sign_bits_acc = 0u;
                        sign_count = 0u;
                    }
                }
            }
            in_off += in_planes;
        }
        if (sign_count != 0u) {
            flush_sign_bits(sign_bits_acc, sign_count, sign_start);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint sign_bytes = (total_sign_bits + 7u) >> 3u;
    uint sign_base = 8u + (nsub << 1u) + nsub + total_plane_bytes;
    for (uint i3 = lid; i3 < sign_bytes; i3 += 16u) {
        uint word = s_bank[i3 >> 2u];
        uint byte_v = (word >> ((i3 & 3u) << 3u)) & 0xffu;
        pkt_put_byte(sign_base + i3, byte_v);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint w2 = lid; w2 < s_words; w2 += 16u) {
        bitstream[base_word + w2] = s_pkt[w2];
    }
    if (lid == 0u) {
        meta_out[block_index << 1u] = base_word;
        meta_out[(block_index << 1u) + 1u] = s_words;
    }
}
