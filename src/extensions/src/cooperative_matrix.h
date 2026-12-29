#pragma once

#include <metal_simdgroup_matrix>
#include <metal_stdlib>

using namespace metal;

namespace tiny_llm {

// Week 2, Day 4 starter: implement this fixed-shape cooperative loader before
// using it from quantized_matmul.metal. Each thread owns one contiguous source
// chunk. Keep the full-tile path branch-free, zero-fill partial tiles, and use
// TRANSPOSE_DESTINATION only when the matrix operand needs it.
template <typename T, int ROWS, int COLS, int DESTINATION_STRIDE, int THREADS, bool TRANSPOSE_DESTINATION = false,
          bool COPY_16_BYTES = false>
struct CooperativeTileLoader {
    static_assert((ROWS * COLS) % THREADS == 0);
    static_assert(COLS % ((ROWS * COLS) / THREADS) == 0);
    static_assert(!COPY_16_BYTES || (!TRANSPOSE_DESTINATION && sizeof(T) * ((ROWS * COLS) / THREADS) == 16));

    struct alignas(sizeof(T)) Read16Bytes {
        uint8_t values[16];
    };

    // Each thread copies CHUNK contiguous values; THREADS_PER_ROW threads cover one tile row.
    static constant constexpr int CHUNK = (ROWS * COLS) / THREADS;
    static constant constexpr int THREADS_PER_ROW = COLS / CHUNK;

    static METAL_FUNC void store(threadgroup T *destination, int row, int col, T value) {
        if (TRANSPOSE_DESTINATION) destination[col * DESTINATION_STRIDE + row] = value;
        else destination[row * DESTINATION_STRIDE + col] = value;
    }

    static METAL_FUNC void load(device const T *source, int source_stride, threadgroup T *destination,
                                uint thread_index, int valid_rows = ROWS, int valid_columns = COLS) {
        // TODO(Week 2 Day 4): dispatch to a branch-free full-tile load or an
        // edge-safe load that writes zero outside valid_rows/valid_columns.
        const int row = thread_index / THREADS_PER_ROW;
        const int col = (thread_index % THREADS_PER_ROW) * CHUNK;
        device const T *src = source + row * source_stride + col;
        if (valid_rows == ROWS && valid_columns == COLS) {           // full tile: no per-element checks
            if (COPY_16_BYTES) {
                *(threadgroup Read16Bytes *)(destination + row * DESTINATION_STRIDE + col) =
                    *(device const Read16Bytes *)src;
            } else {
                for (int c = 0; c < CHUNK; ++c) store(destination, row, col + c, src[c]);
            }
        } else {                                                      // edge tile: zero-fill past the edge
            for (int c = 0; c < CHUNK; ++c) {
                const bool ok = row < valid_rows && col + c < valid_columns;
                store(destination, row, col + c, ok ? src[c] : T(0));
            }
        }

    }
};

// Week 2, Day 4 starter: implement the lane-to-fragment mapping and direct
// simdgroup_matrix loads used by CooperativeBlockMMA. Do not import a hidden
// matrix-multiply helper; the exercise owns this fragment bookkeeping.
METAL_FUNC ushort2 course_matrix_coordinate(ushort lane) {
    // TODO(Week 2 Day 4): map one SIMD lane to its two 8x8 fragment elements.
    const ushort quad = lane / 4;
    const ushort row = (quad & 4) + ((lane / 2) % 4);
    const ushort col = (quad & 2) * 2 + (lane % 2) * 2;
    return ushort2(col, row);
}

template <typename T>
METAL_FUNC void course_load_matrix(thread simdgroup_matrix<T, 8, 8> &matrix, threadgroup const T *source,
                                   int row_stride, ushort lane) {
    // TODO(Week 2 Day 4): load the lane's two row-major fragment elements.
    const ushort2 rc = course_matrix_coordinate(lane);
    matrix.thread_elements()[0] = source[rc.y * row_stride + rc.x];
    matrix.thread_elements()[1] = source[rc.y * row_stride + rc.x + 1];

}

template <typename T>
METAL_FUNC void course_load_transposed_matrix(thread simdgroup_matrix<T, 8, 8> &matrix, threadgroup const T *source,
                                              int row_stride, ushort lane) {
    // TODO(Week 2 Day 4): view row-major [output, reduction] storage as the
    // transposed right-hand matrix without materializing another tile.
    const ushort2 rc = course_matrix_coordinate(lane);
    matrix.thread_elements()[0] = source[rc.x * row_stride + rc.y];        // Wᵀ[r][c]   = W[c][r]
    matrix.thread_elements()[1] = source[(rc.x + 1) * row_stride + rc.y];
}

template <typename T, typename OutT, int TILE_STRIDE>
struct CooperativeBlockMMA {
    // This lane's 2 elements of each 8x8 FP32 output fragment. A simdgroup_matrix
    // member has no default constructor, so keep float2 and rebuild the matrix
    // only around the multiply.
    float2 accumulators[2][2];
    ushort simdgroup_index;
    ushort lane_index;

    METAL_FUNC CooperativeBlockMMA(ushort simdgroup, ushort lane) thread : simdgroup_index(simdgroup), lane_index(lane) {
        // TODO(Week 2 Day 4): initialize every accumulator fragment to zero.
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) accumulators[i][j] = float2(0.0f);
    }

    METAL_FUNC void multiply_accumulate(threadgroup const T *left_tile, threadgroup const T *right_tile) thread {
        // TODO(Week 2 Day 4): load the four reduction fragments and call
        // simdgroup_multiply_accumulate for this SIMD group's 16x16 quadrant.
        const int row0 = (simdgroup_index / 2) * 16;
        const int col0 = (simdgroup_index % 2) * 16;
        for (int k = 0; k < 32; k += 8) {
            simdgroup_matrix<T, 8, 8> a[2], b[2];
            for (int i = 0; i < 2; ++i)
                course_load_matrix(a[i], left_tile + (row0 + 8 * i) * TILE_STRIDE + k, TILE_STRIDE, lane_index);
            for (int j = 0; j < 2; ++j)
                course_load_transposed_matrix(b[j], right_tile + (col0 + 8 * j) * TILE_STRIDE + k, TILE_STRIDE,
                                              lane_index);
            for (int i = 0; i < 2; ++i) {
                for (int j = 0; j < 2; ++j) {
                    simdgroup_matrix<float, 8, 8> acc;
                    acc.thread_elements()[0] = accumulators[i][j][0];
                    acc.thread_elements()[1] = accumulators[i][j][1];
                    simdgroup_multiply_accumulate(acc, a[i], b[j], acc);   // bf16 x bf16 -> fp32
                    accumulators[i][j] = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
                }
            }
        }
    }

    METAL_FUNC void store_result_safe(device OutT *output, int output_stride, short2 valid_shape) const thread {
        // TODO(Week 2 Day 4): store the lane-owned elements with row/column
        // guards and cast once from the FP32 accumulators.
        const int row0 = (simdgroup_index / 2) * 16;
        const int col0 = (simdgroup_index % 2) * 16;
        const ushort2 rc = course_matrix_coordinate(lane_index);
        for (int i = 0; i < 2; ++i) {
            for (int j = 0; j < 2; ++j) {
                const int r = row0 + 8 * i + rc.y;
                const int c = col0 + 8 * j + rc.x;
                for (int e = 0; e < 2; ++e)
                    if (r < valid_shape.y && c + e < valid_shape.x)
                        output[r * output_stride + c + e] = OutT(accumulators[i][j][e]);
            }
        }
    }
};

}  // namespace tiny_llm
