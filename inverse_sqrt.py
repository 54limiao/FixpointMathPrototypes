import numpy as np

def cos_similarity(a, b):
    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)

def mse_error(a, b):
    return np.mean((a - b) ** 2)

def quantize_f32i16(x, scale=None):
    if scale is None:
        max = np.max(np.abs(x))
    else:
        max = scale
        x = np.clip(x, -max, max)
    largest_exp2 = np.ceil(np.log2(max + 1e-20))
    shift = (31 - largest_exp2).astype(np.int32)
    multiplier = np.minimum(max * 2.0**shift, np.iinfo(np.int32).max).astype(np.int32)
    quantized = np.round(x / max * np.iinfo(np.int16).max).astype(np.int16)
    return quantized, multiplier, shift + 15

def quantize_i10(x, multiplier, shift):
    x = x.astype(np.int64)
    round_offset = (1 << (shift - 1))
    out = (x * multiplier + round_offset) >> shift
    # out = x * multiplier >> shift
    out = np.clip(out, -512, 511)
    return out.astype(np.int16)

def quantize_i16(x, multiplier, shift):
    x = x.astype(np.int64)
    round_offset = (1 << (shift - 1))
    out = (x * multiplier + round_offset) >> shift
    # out = x * multiplier >> shift
    out = np.clip(out, np.iinfo(np.int16).min, np.iinfo(np.int16).max)
    return out.astype(np.int16)

def quantize_i32(x, multiplier, shift):
    x = x.astype(np.int64)
    round_offset = (1 << (shift - 1))
    out = (x * multiplier + round_offset) >> shift
    # out = x * multiplier >> shift
    out = np.clip(out, np.iinfo(np.int32).min, np.iinfo(np.int32).max)
    return out.astype(np.int32)

def dequantize(x, multiplier, shift):
    scale = multiplier / 2.0**shift
    return x.astype(np.float32) * scale


def inverse_sqrt_fixed_point_test0(x, multiplier, shift):
    # precompute the inverse sqrt lookup table
    inv_sqrt_lut = 1.0 / np.sqrt(np.linspace(0.0, 4.0, 1024).astype(np.float32))
    inv_sqrt_lut = np.clip(inv_sqrt_lut * (1 << 10) + 0.5, 0, 1023).astype(np.int16)

    # x^-0.5 = (2**2n * m)^-0.5 = 2**-n * m^-0.5 where  1 <= m < 4
    # -n is integer, m^-0.5 can be computed by lut\
    x_int32 = quantize_i32(x, multiplier, shift - 16)
    largest_pow2 = x_int32
    largest_pow2 = largest_pow2 | (largest_pow2 >> 1)
    largest_pow2 = largest_pow2 | (largest_pow2 >> 2)
    largest_pow2 = largest_pow2 | (largest_pow2 >> 4)
    largest_pow2 = largest_pow2 | (largest_pow2 >> 8)
    largest_pow2 = largest_pow2 | (largest_pow2 >> 16)
    largest_pow2 = largest_pow2 - (largest_pow2 >> 1)
    debruijn_mult = 0x06EB14F9
    idx = ((largest_pow2 * debruijn_mult) >> 27) & 0x1F
    DEBRUIJN_TABLE = np.array([
         0,  1, 16,  2, 29, 17,  3, 22, 30, 20, 18, 11, 13,  4,  7, 23,
        31, 15, 28, 21, 19, 10, 12,  6, 14, 27,  9,  5, 26,  8, 25, 24,
    ])
    DEBRUIJN_TABLE = DEBRUIJN_TABLE >> 1 << 1
    # print("DeBruijn Table:", DEBRUIJN_TABLE)
    largest_bit_pos = DEBRUIJN_TABLE[idx]
    x_norm = quantize_i32(x_int32, 0xFFFFFFFF, 24 + largest_bit_pos)
    x_inv_sqrt_lut = inv_sqrt_lut[x_norm]
    x_inv_sqrt = dequantize(x_inv_sqrt_lut, 0xFFFFFFFF, 34 + (largest_bit_pos >> 1))

    return x_inv_sqrt


if __name__ == "__main__":
    # set seed
    np.random.seed(0)
    # 示例输入数据
    input_data = np.random.uniform(0, 50, size=10).astype(np.float32)
    # input_data = np.array([1.0, 2.0, 3.9, 8.0, 16.0, 32.0], dtype=np.float32)
    # input_data = np.random.randn(5).astype(np.float32) * 10
    print("Input Data (first 5 elements):", input_data[:5])

    quantized_data, multiplier, shift = quantize_f32i16(input_data)
    print("Quantized Data (first 5 elements):", quantized_data[:5])
    print("Multiplier:", multiplier)
    print("Shift:", shift)

    dequantized_data = dequantize(quantized_data, multiplier, shift)
    print("Dequantized Data (first 5 elements):", dequantized_data[:5])

    # Compute reference result
    inverse_sqrt_data = 1.0 / np.sqrt(dequantized_data)
    print("Inverse Sqrt Output (first 5 elements):", inverse_sqrt_data[:5])
    
    inverse_sqrt_data_fixed0 = inverse_sqrt_fixed_point_test0(quantized_data, multiplier, shift)
    print("Inverse Sqrt Fixed Point Test0 Output (first 5 elements):", inverse_sqrt_data_fixed0[:5])
    print("Cosine Similarity Test0:", cos_similarity(inverse_sqrt_data, inverse_sqrt_data_fixed0))
    print("MSE Error Test0:", mse_error(inverse_sqrt_data, inverse_sqrt_data_fixed0))