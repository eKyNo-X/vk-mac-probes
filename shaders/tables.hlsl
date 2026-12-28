// Shaders of the descriptor probe. One source, three entry points.
// Built to SPIR-V with DirectXShaderCompiler (see shaders/build.sh); the
// result is checked in as shaders/spv.h so the probe needs no compiler.
//
// Every value is an integer, or a float that 8 bits hold exactly, so the
// probe can compute on the processor what each shader must write.

#define CELLS 1024  // outputs of the compute pass
#define SIDE 64     // side of the picture, in pixels

// Fed by push constants (descriptor sets) or by push data (descriptor
// heap). The probe keeps the heap table indices right after this block.
struct Counts {
    uint buffers; // how many read-only buffers in `words`
    uint images;  // how many images in `pictures`
    uint salt;
    uint pad;
};
[[vk::push_constant]] Counts counts;

StructuredBuffer<uint> words[] : register(t0, space0);   // 4 words each
Texture2D<float4> pictures[] : register(t0, space1);     // 4x4, RGBA 8 bits
RWStructuredBuffer<uint> result : register(u0, space2);  // CELLS words
SamplerState samplers[] : register(s0, space3);          // 0 clamp, 1 repeat

uint texel_word(float4 c) {
    uint4 v = uint4(round(c * 255.0));
    return v.x | (v.y << 8) | (v.z << 16) | (v.w << 24);
}

// Compute: cell i reads one buffer and one image, each through its own
// descriptor, so every descriptor of both tables is read.
[numthreads(64, 1, 1)]
void cs_main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= CELLS) return;
    uint b = i % counts.buffers;
    uint p = (i * 7 + 3) % counts.images;
    uint w = words[NonUniformResourceIndex(b)][i & 3];
    float4 c = pictures[NonUniformResourceIndex(p)].Load(int3(i & 3, (i >> 2) & 3, 0));
    result[i] = (i * 2654435761u) ^ w ^ (texel_word(c) * 31u) ^ counts.salt;
}

// Compute, one small set per pass: the set holds one image and one buffer,
// and the pass is told which of many such sets is its own. `pad` is the
// number of the pass; each writes 64 words of its own.
Texture2D<float4> own_picture : register(t0, space4);
StructuredBuffer<uint> own_words : register(t1, space4);

[numthreads(64, 1, 1)]
void cs_own(uint3 id : SV_DispatchThreadID) {
    uint i = counts.pad * 64 + id.x;
    float4 c = own_picture.Load(int3(i & 3, (i >> 2) & 3, 0));
    result[i] = (i * 2654435761u) ^ own_words[i & 3] ^ (texel_word(c) * 31u) ^ counts.salt;
}

// Compute, a long program: about as many instructions as a large shader of a
// game, to time what a driver takes to build it. The result is checked too.
#define STEP(k) a = a * 1664525u + 1013904223u + (k); b ^= (a >> 7) + own_words[(a >> 3) & 3]; if (b & 1) a += b; else a ^= b << 1;
#define S4(k) STEP(k) STEP((k) + 1) STEP((k) + 2) STEP((k) + 3)
#define S16(k) S4(k) S4((k) + 4) S4((k) + 8) S4((k) + 12)
#define S64(k) S16(k) S16((k) + 16) S16((k) + 32) S16((k) + 48)
#define S256(k) S64(k) S64((k) + 64) S64((k) + 128) S64((k) + 192)

[numthreads(64, 1, 1)]
void cs_big(uint3 id : SV_DispatchThreadID) {
    uint a = id.x, b = counts.salt;
    S256(0) S256(256)
    result[id.x] = a ^ b;
}

// Draw: one triangle over the whole target, no vertex buffer.
float4 vs_main(uint v : SV_VertexID) : SV_Position {
    return float4(float((v << 1) & 2) * 2.0 - 1.0, float(v & 2) * 2.0 - 1.0, 0.0, 1.0);
}

// Pixel (x, y) samples image p at the centre of one texel, through sampler 0
// (clamp) or 1 (repeat). The coordinate is one texel past the right edge when
// x is odd, where the two samplers answer differently.
float4 ps_main(float4 pos : SV_Position) : SV_Target0 {
    uint x = uint(pos.x), y = uint(pos.y);
    uint cell = x + y * SIDE;
    uint p = (cell * 5 + 1) % counts.images;
    uint s = (x >> 1) & 1;
    float u = (float((x & 1) ? 4 : (y & 3)) + 0.5) / 4.0;
    float v = (float((x >> 2) & 3) + 0.5) / 4.0;
    return pictures[NonUniformResourceIndex(p)].SampleLevel(samplers[NonUniformResourceIndex(s)], float2(u, v), 0.0);
}

// The same picture through one sampler that is not an array: the kind a
// pipeline can be given whole, with no sampler descriptor to read.
SamplerState fixed_sampler : register(s0, space5);

float4 ps_fixed(float4 pos : SV_Position) : SV_Target0 {
    uint x = uint(pos.x), y = uint(pos.y);
    uint cell = x + y * SIDE;
    uint p = (cell * 5 + 1) % counts.images;
    float u = (float((x & 1) ? 4 : (y & 3)) + 0.5) / 4.0;
    float v = (float((x >> 2) & 3) + 0.5) / 4.0;
    return pictures[NonUniformResourceIndex(p)].SampleLevel(fixed_sampler, float2(u, v), 0.0);
}
