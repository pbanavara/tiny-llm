#include <metal_stdlib>

#include "mlx/backend/metal/kernels/utils.h"
#include "cooperative_matrix.h"
using namespace metal;

// Starter interface map. Implement the named kernels at these checkpoints;
// their argument lists are defined by the matching C++ encoder you complete.
//
// Week 2, Day 2:
//   quantized_matmul_vanilla_w4a16_g128
// Week 2, Day 3:
//   quantized_matvec_x4_fast_w4a16_g128
// Week 2, Day 4:
//   quantized_matmul_simdgroup_w4a16_g128
// Week 3, Day 4:
//   quantized_embedding_w4a16_g128
//
// The x2/x8 tuning variants in the reference extension are deliberately not
// starter interfaces. Add an experimental variant only while running the
// optional scheduling comparison, then keep the selected course path.


[[kernel]] void quantized_matmul_vanilla_w4a16_g128(
    device const bfloat16_t* scales [[buffer(0)]],
    device const bfloat16_t* biases [[buffer(1)]],
    device const bfloat16_t* a      [[buffer(2)]],
    device const uint32_t*   b      [[buffer(3)]],
    device bfloat16_t*       out    [[buffer(4)]],
    constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]],
    uint2 pos [[thread_position_in_grid]]) {
  const int k = pos.x;                       // output column = weight row
  const int i = pos.y;                       // output row = activation row
  if (i >= M || k >= K) return;              // grid may be rounded up past the edge

  constexpr int group_size = 128;
  constexpr int words_per_group = group_size / 8;   // 16 packed uint32 per group
  const int groups_per_row = N / group_size;

  device const bfloat16_t* a_row = a + i * N;
  device const uint32_t*   b_row = b + k * (N / 8);

  float acc = 0.0f;
  for (int g = 0; g < groups_per_row; ++g) {
    const float s    = scales[k * groups_per_row + g];
    const float bias = biases[k * groups_per_row + g];
    for (int w = 0; w < words_per_group; ++w) {
      const uint32_t packed = b_row[g * words_per_group + w];
      const int base = g * group_size + w * 8;
      for (int j = 0; j < 8; ++j) {
        const float q = float((packed >> (4 * j)) & 0xF);
        acc += float(a_row[base + j]) * (q * s + bias);
      }
    }
  }
  out[i * K + k] = bfloat16_t(acc);
}

// Decode path (M <= 8): one SIMD group computes 4 output columns; its 32 lanes
// split the N-long dot product into 16-value slices, then simd_sum reduces.
[[kernel]] void quantized_matvec_x4_fast_w4a16_g128(
    device const bfloat16_t* scales [[buffer(0)]],
    device const bfloat16_t* biases [[buffer(1)]],
    device const bfloat16_t* a      [[buffer(2)]],
    device const uint32_t*   b      [[buffer(3)]],
    device bfloat16_t*       out    [[buffer(4)]],
    constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]],
    uint3 tgid     [[threadgroup_position_in_grid]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  lane     [[thread_index_in_simdgroup]]) {
  constexpr int group_size = 128;
  constexpr int COLS = 4;            // output columns per SIMD group
  constexpr int SIMDS_PER_TG = 2;    // SIMD groups per threadgroup
  constexpr int VALS = 16;           // activations per lane per step (2 packed words)

  const int row = tgid.y;
  const int k0 = (tgid.x * SIMDS_PER_TG + simd_gid) * COLS;
  if (row >= M || k0 >= K) return;   // uniform per SIMD group

  const int words_per_row = N / 8;
  const int groups_per_row = N / group_size;
  device const bfloat16_t* a_row = a + row * N;

  float acc[COLS] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int n = lane * VALS; n < N; n += 32 * VALS) {
    float x[VALS];
    float x_sum = 0.0f;
    for (int j = 0; j < VALS; ++j) {
      x[j] = float(a_row[n + j]);
      x_sum += x[j];
    }
    const int g = n / group_size;
    const int w = n / 8;

    for (int c = 0; c < COLS; ++c) {
      const int k = k0 + c;
      if (k >= K) break;             // partial tile at the right edge
      const uint32_t w0 = b[k * words_per_row + w];
      const uint32_t w1 = b[k * words_per_row + w + 1];
      float qdot = 0.0f;
      for (int j = 0; j < 8; ++j) {
        qdot += x[j]     * float((w0 >> (4 * j)) & 0xF);
        qdot += x[j + 8] * float((w1 >> (4 * j)) & 0xF);
      }
      const float s    = scales[k * groups_per_row + g];
      const float bias = biases[k * groups_per_row + g];
      acc[c] += s * qdot + bias * x_sum;   // sum a(sq+b) = s*sum(aq) + b*sum(a)
    }
  }

  for (int c = 0; c < COLS; ++c) {
    const float total = simd_sum(acc[c]);  // all 32 lanes must reach this
    if (lane == 0 && k0 + c < K) out[row * K + k0 + c] = bfloat16_t(total);
  }
}


[[kernel]] void quantized_matmul_simdgroup_w4a16_g128(
    device const bfloat16_t* scales [[buffer(0)]],
    device const bfloat16_t* biases [[buffer(1)]],
    device const bfloat16_t* a      [[buffer(2)]],
    device const uint32_t*   b      [[buffer(3)]],
    device bfloat16_t*       out    [[buffer(4)]],
    constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint  tid      [[thread_index_in_threadgroup]],
    uint  simd_gid [[simdgroup_index_in_threadgroup]],
    uint  lane     [[thread_index_in_simdgroup]]) {
  constexpr int BM = 32, BN = 32, BK = 32, THREADS = 128;
  constexpr int S = BK + 8;            // +8 bf16 (16 B) padding so tile rows start in different banks
  threadgroup bfloat16_t a_tile[BM * S];
  threadgroup bfloat16_t w_tile[BN * S];

  const int row0 = tgid.y * BM;        // activation rows of this output tile
  const int col0 = tgid.x * BN;        // weight rows (= output columns) of this tile
  const int valid_rows = min(BM, M - row0);
  const int valid_cols = min(BN, K - col0);
  const int words_per_row = N / 8;
  const int groups_per_row = N / 128;

  tiny_llm::CooperativeBlockMMA<bfloat16_t, bfloat16_t, S> mma(simd_gid, lane);

  for (int n0 = 0; n0 < N; n0 += BK) {
    // 1. Activation tile [32 rows, 32 reduction]: 16-byte copies when full, zero-filled at the M edge.
    if (valid_rows == BM) {
      tiny_llm::CooperativeTileLoader<bfloat16_t, BM, BK, S, THREADS, false, true>::load(
          a + row0 * N + n0, N, a_tile, tid);
    } else {
      tiny_llm::CooperativeTileLoader<bfloat16_t, BM, BK, S, THREADS>::load(
          a + row0 * N + n0, N, a_tile, tid, valid_rows, BK);
    }
    // 2. Weight tile [32 outputs, 32 reduction] = 32 rows x 4 packed words: one word per thread.
    //    A 32-wide slice never crosses a 128-wide group, so one scale/bias per row.
    {
      const int r = tid / 4, w = tid % 4, k = col0 + r;
      if (k < K) {
        const uint32_t packed = b[k * words_per_row + n0 / 8 + w];
        const float s    = scales[k * groups_per_row + n0 / 128];
        const float bias = biases[k * groups_per_row + n0 / 128];
        for (int j = 0; j < 8; ++j)
          w_tile[r * S + w * 8 + j] = bfloat16_t(float((packed >> (4 * j)) & 0xF) * s + bias);
      } else {
        for (int j = 0; j < 8; ++j) w_tile[r * S + w * 8 + j] = bfloat16_t(0.0f);   // K edge
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);   // tiles complete before anyone reads them
    // 3. Each SIMD group multiplies its 16x16 quadrant.
    mma.multiply_accumulate(a_tile, w_tile);
    threadgroup_barrier(mem_flags::mem_threadgroup);   // everyone done reading before the next overwrite
  }
  // 4. Cast once, store only valid outputs.
  mma.store_result_safe(out + row0 * K + col0, K, short2(valid_cols, valid_rows));
}