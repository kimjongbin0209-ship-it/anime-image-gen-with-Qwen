#include <metal_stdlib>
using namespace metal;

#pragma clang fp contract(off)

static inline half read_half(const device uchar* bytes) {
    const ushort bits = ushort(bytes[0]) | (ushort(bytes[1]) << 8);
    return as_type<half>(bits);
}

static inline half decode_q4_value(const device uchar* packed, uint index) {
    const uint lane = index % 256;
    const device uchar* block = packed + (index / 256) * 144;
    const device uchar* scales = block + 4;
    const uint group = lane / 32;
    const uint scale = group < 4 ? (scales[group] & 63)
        : ((scales[group + 4] & 15) | ((scales[group - 4] >> 2) & 48));
    const uint minimum = group < 4 ? (scales[group + 4] & 63)
        : ((scales[group + 4] >> 4) | ((scales[group] >> 2) & 48));
    const uint nibble = (block[16 + (lane / 64) * 32 + lane % 32] >> ((group % 2) * 4)) & 15;

    // The portable decoder rounds after each multiplication before subtracting.
    const half step = half(float(read_half(block)) * float(scale));
    const half offset = half(float(read_half(block + 2)) * float(minimum));
    const half product = half(float(step) * float(nibble));
    return half(float(product) - float(offset));
}

static inline half decode_q6_value(const device uchar* packed, uint index) {
    const uint lane = index % 256;
    const device uchar* block = packed + (index / 256) * 210;
    const uint chunk = lane / 128;
    const uint low = (block[chunk * 64 + lane % 64] >> ((lane / 64 % 2) * 4)) & 15;
    const uint high = (block[128 + chunk * 32 + lane % 32] >> ((lane / 32 % 4) * 2)) & 3;
    const int quantized = int(low | (high << 4)) - 32;
    const int scale = int(as_type<char>(block[192 + lane / 16]));
    const half step = half(float(read_half(block + 208)) * float(scale));
    return half(float(step) * float(quantized));
}

kernel void decode_q4_k_f16(const device uchar* packed [[buffer(0)]],
                            device half* decoded [[buffer(1)]],
                            uint index [[thread_position_in_grid]]) {
    decoded[index] = decode_q4_value(packed, index);
}

kernel void decode_q6_k_f16(const device uchar* packed [[buffer(0)]],
                            device half* decoded [[buffer(1)]],
                            uint index [[thread_position_in_grid]]) {
    decoded[index] = decode_q6_value(packed, index);
}

kernel void decode_q4_k_bf16(const device uchar* packed [[buffer(0)]],
                             device bfloat* decoded [[buffer(1)]],
                             uint index [[thread_position_in_grid]]) {
    decoded[index] = bfloat(float(decode_q4_value(packed, index)));
}

kernel void decode_q6_k_bf16(const device uchar* packed [[buffer(0)]],
                             device bfloat* decoded [[buffer(1)]],
                             uint index [[thread_position_in_grid]]) {
    decoded[index] = bfloat(float(decode_q6_value(packed, index)));
}
