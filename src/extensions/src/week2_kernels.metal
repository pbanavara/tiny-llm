#include <metal_stdlib>
#include <mlx/backend/metal/kernels/utils.h>
#include "cooperative_matrix.h"


using namespace metal;

// Week 2, Day 5:
//   week2_rms_norm_register_cached (keep a readable fallback for wide rows)
//   week2_rope
//   week2_swiglu
// Week 2, Day 6:
//   week2_dense_prefill_mma_bf16_d128
//
// Add each [[kernel]] function when its task asks for it. The C++ starter
// wrapper and binding already exist, but remain fail-closed until then.

//level 1 - simd sum inside each 32 lane simdgroup
// level 2 - each group's level 0 writes the partial, group 0 sums the partials 
inline float threadgroup_sum(float v, threadgroup float* partials, threadgroup float* total, 
                                uint simd_id, uint lane, uint num_simds) {

    const float group_sum = simd_sum(v);
    if (lane == 0) partials[simd_id] = group_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        const float s = simd_sum(lane < num_simds ? partials[lane] : 0.0f);
        if (lane == 0) *total = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);   // total visible to everyone
    return *total;
}

[[kernel]] void week2_rms_norm_register_cached(
    device const bfloat16_t* x      [[buffer(0)]],
    device const bfloat16_t* weight [[buffer(1)]],
    device bfloat16_t*       out    [[buffer(2)]],
    constant int&   hidden [[buffer(3)]],
    constant float& eps    [[buffer(4)]],
    uint row       [[threadgroup_position_in_grid]],
    uint tid       [[thread_position_in_threadgroup]],
    uint tg_size   [[threads_per_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint lane      [[thread_index_in_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]) {
    constexpr int VALS = 4;
    threadgroup float partials[32];
    threadgroup float total;
    device const bfloat16_t* x_row = x + size_t(row) * hidden;
    device bfloat16_t* out_row = out + size_t(row) * hidden;

    float v[VALS];
    float local = 0.0f;
    for (int j = 0; j < VALS; ++j) {
        const int i = tid + j * tg_size;          // strided: neighbouring threads read neighbouring values
        v[j] = i < hidden ? float(x_row[i]) : 0.0f;
        local += v[j] * v[j];
    }

    const float sum = threadgroup_sum(local, partials, &total, simd_id, lane, num_simds);
    const float inv_rms = rsqrt(sum / hidden + eps);

    for (int j = 0; j < VALS; ++j) {
        const int i = tid + j * tg_size;
        if (i < hidden) out_row[i] = bfloat16_t(v[j] * inv_rms * float(weight[i]));
    }

}

[[kernel]] void week2_rms_norm(
    device const bfloat16_t* x      [[buffer(0)]],
    device const bfloat16_t* weight [[buffer(1)]],
    device bfloat16_t*       out    [[buffer(2)]],
    constant int&   hidden [[buffer(3)]],
    constant float& eps    [[buffer(4)]],
    uint row       [[threadgroup_position_in_grid]],
    uint tid       [[thread_position_in_threadgroup]],
    uint tg_size   [[threads_per_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]],
    uint lane      [[thread_index_in_simdgroup]],
    uint num_simds [[simdgroups_per_threadgroup]]) {
  threadgroup float partials[32];
  threadgroup float total;
  device const bfloat16_t* x_row = x + size_t(row) * hidden;
  device bfloat16_t* out_row = out + size_t(row) * hidden;

  float local = 0.0f;
  for (int i = tid; i < hidden; i += tg_size) {
    const float xi = float(x_row[i]);
    local += xi * xi;
  }
  const float sum = threadgroup_sum(local, partials, &total, simd_id, lane, num_simds);
  const float inv_rms = rsqrt(sum / hidden + eps);

  for (int i = tid; i < hidden; i += tg_size) {
    out_row[i] = bfloat16_t(float(x_row[i]) * inv_rms * float(weight[i]));
  }
}
// One thread = one rotation pair p, rotated across a block of 4 heads.
// The angle (and its sin/cos) depends only on position and p, so it is
// computed once and reused for every head in the block.
[[kernel]] void week2_rope(
    device const bfloat16_t* x       [[buffer(0)]],
    device const int*        offsets [[buffer(1)]],   // start position per batch row
    device bfloat16_t*       out     [[buffer(2)]],
    constant int&   L           [[buffer(3)]],
    constant int&   H           [[buffer(4)]],
    constant int&   D           [[buffer(5)]],
    constant float& base        [[buffer(6)]],
    constant int&   traditional [[buffer(7)]],
    uint3 pos [[thread_position_in_grid]]) {
  constexpr int HEADS_PER_THREAD = 4;
  const int half_d = D / 2;
  const int p  = pos.x;
  const int h0 = pos.y * HEADS_PER_THREAD;
  const int t  = pos.z;                       // flattened (b, l)
  if (p >= half_d || h0 >= H) return;         // no barriers, so early exit is safe

  const int b = t / L;
  const int l = t % L;
  // base^(-p/half) = 2^(-p/half * log2(base))
  const float inv_freq = fast::exp2(-float(p) / float(half_d) * log2(base));
  const float angle = float(offsets[b] + l) * inv_freq;
  const float c = fast::cos(angle);
  const float s = fast::sin(angle);

  const int i_re = traditional ? 2 * p     : p;           // traditional: (2p, 2p+1)
  const int i_im = traditional ? 2 * p + 1 : p + half_d;  // Qwen/neox:   (p, p+D/2)

  for (int k = 0; k < HEADS_PER_THREAD; ++k) {
    const int h = h0 + k;
    if (h >= H) break;
    const size_t row = (size_t(t) * H + h) * D;
    const float re = float(x[row + i_re]);
    const float im = float(x[row + i_im]);
    out[row + i_re] = bfloat16_t(re * c - im * s);
    out[row + i_im] = bfloat16_t(im * c + re * s);
  }
}

[[kernel]] void week2_swiglu(
        device const bfloat16_t* gate [[buffer(0)]],
        device const bfloat16_t* up   [[buffer(1)]],
        device bfloat16_t*       out  [[buffer(2)]],
        constant uint& n [[buffer(3)]],
        uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    const float g = float(gate[i]);
    const float u = float(up[i]);
    out[i] = bfloat16_t(g / (1.0f + fast::exp(-g)) * u);
}

constant constexpr int ATT_D = 128;
constant constexpr int ATT_BQ = 32;
constant constexpr int ATT_BK = 16;
constant constexpr int ATT_STRIDE = ATT_D + 2;   // two padding elements per row
constant constexpr int ATT_THREADS = 128;

METAL_FUNC void load_bf16_as_float(thread simdgroup_matrix<float, 8, 8> &m, threadgroup const bfloat16_t *src,
                                   int stride, ushort lane) {
    const ushort2 rc = tiny_llm::course_matrix_coordinate(lane);
    m.thread_elements()[0] = float(src[rc.y * stride + rc.x]);
    m.thread_elements()[1] = float(src[rc.y * stride + rc.x + 1]);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void week2_dense_prefill_mma_bf16_d128(
    device const bfloat16_t *q    [[buffer(0)]],
    device const bfloat16_t *k    [[buffer(1)]],
    device const bfloat16_t *v    [[buffer(2)]],
    device const float      *mask [[buffer(3)]],
    device bfloat16_t       *out  [[buffer(4)]],
    constant int   &L            [[buffer(5)]],
    constant int   &S            [[buffer(6)]],
    constant float &scale        [[buffer(7)]],
    constant bool  &is_causal    [[buffer(8)]],
    constant bool  &has_mask     [[buffer(9)]],
    constant int   &num_heads    [[buffer(10)]],
    constant int   &num_kv_heads [[buffer(11)]],
    uint2  tg      [[threadgroup_position_in_grid]],
    uint   tid     [[thread_index_in_threadgroup]],
    ushort sg      [[simdgroup_index_in_threadgroup]],
    ushort lane    [[thread_index_in_simdgroup]]) {
    using QLoader = tiny_llm::CooperativeTileLoader<bfloat16_t, ATT_BQ, ATT_D, ATT_STRIDE, ATT_THREADS>;
    using KVLoader = tiny_llm::CooperativeTileLoader<bfloat16_t, ATT_BK, ATT_D, ATT_STRIDE, ATT_THREADS>;

    threadgroup bfloat16_t q_tile[ATT_BQ * ATT_STRIDE];
    threadgroup bfloat16_t kv_tile[ATT_BK * ATT_STRIDE];   // K, then reused for V

    // Grouped-query mapping: query head h reads KV head h / (Hq / Hkv). No copies.
    const int bh = int(tg.y);
    const int b = bh / num_heads;
    const int h = bh % num_heads;
    const int kvh = b * num_kv_heads + h / (num_heads / num_kv_heads);
    const int q0 = int(tg.x) * ATT_BQ;
    const int valid_q = min(ATT_BQ, L - q0);

    device const bfloat16_t *q_head = q + (size_t(bh) * L + q0) * ATT_D;
    device const bfloat16_t *k_head = k + size_t(kvh) * S * ATT_D;
    device const bfloat16_t *v_head = v + size_t(kvh) * S * ATT_D;

    // Q stays resident for the whole walk; padding rows are zero.
    QLoader::load(q_head, ATT_D, q_tile, tid, valid_q, ATT_D);

    // This lane's fragment row and columns.
    const ushort2 rc = tiny_llm::course_matrix_coordinate(lane);
    const int row_in_tile = int(sg) * 8 + rc.y;
    const int qi = q0 + row_in_tile;            // absolute query row
    const bool row_valid = qi < L;
    // Causal: query row i sees source positions <= S - L + i (aligned to the cache end).
    const int causal_limit = S - L + qi;

    // Scores are kept in the log2 domain so one exp2 does the softmax.
    const float log2e = 1.4426950408889634f;
    const float qk_scale = scale * log2e;

    float m = -INFINITY;   // running max (log2 domain) of this lane's row
    float l = 0.0f;        // running sum of exp2(score - m)
    float2 o[ATT_D / 8];   // this lane's two elements of each of the 16 output fragments
    for (int n = 0; n < ATT_D / 8; ++n) o[n] = float2(0.0f);

    // Causal: no row of this tile sees past S - L + last_row, so stop there.
    int k_end = S;
    if (is_causal) k_end = clamp(S - L + q0 + valid_q, 0, S);

    for (int k0 = 0; k0 < k_end; k0 += ATT_BK) {
        const int valid_k = min(ATT_BK, S - k0);

        // 1. K tile -> threadgroup memory.
        threadgroup_barrier(mem_flags::mem_threadgroup);   // previous V reads are done
        KVLoader::load(k_head + size_t(k0) * ATT_D, ATT_D, kv_tile, tid, valid_k, ATT_D);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Scores for this SIMD group's 8 rows x 16 keys: two 8x8 fragments.
        simdgroup_matrix<float, 8, 8> s_frag[2] = {make_filled_simdgroup_matrix<float, 8, 8>(0.0f),
                                                    make_filled_simdgroup_matrix<float, 8, 8>(0.0f)};
        for (int d = 0; d < ATT_D; d += 8) {
            simdgroup_matrix<bfloat16_t, 8, 8> a;
            tiny_llm::course_load_matrix(a, q_tile + (int(sg) * 8) * ATT_STRIDE + d, ATT_STRIDE, lane);
            for (int j = 0; j < 2; ++j) {
                simdgroup_matrix<bfloat16_t, 8, 8> bt;   // K^T[d..d+8][keys 8j..8j+8]
                tiny_llm::course_load_transposed_matrix(bt, kv_tile + (8 * j) * ATT_STRIDE + d, ATT_STRIDE, lane);
                simdgroup_multiply_accumulate(s_frag[j], a, bt, s_frag[j]);
            }
        }

        // Scale, mask, and find this tile's row max.
        float s[2][2];
        float tile_max = -INFINITY;
        for (int j = 0; j < 2; ++j) {
            for (int e = 0; e < 2; ++e) {
                const int kj = k0 + 8 * j + rc.x + e;
                float x = s_frag[j].thread_elements()[e] * qk_scale;
                bool ok = kj < S;
                if (is_causal) ok = ok && kj <= causal_limit;
                if (ok && has_mask && row_valid) x += mask[(size_t(bh) * L + qi) * S + kj] * log2e;
                x = ok ? x : -INFINITY;
                s[j][e] = x;
                tile_max = max(tile_max, x);
            }
        }
        // The 4 lanes sharing a fragment row differ in lane bits 0 and 3.
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
        tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));

        // 4. Online-softmax update. A row with no valid score yet stays at m = -inf,
        //    contributes nothing, and does not produce exp2(-inf - -inf) = NaN.
        const float m_new = max(m, tile_max);
        const bool any = m_new != -INFINITY;
        const float alpha = any ? exp2(m - m_new) : 1.0f;   // rescale both l and o
        float row_sum = 0.0f;
        simdgroup_matrix<float, 8, 8> p_frag[2];
        for (int j = 0; j < 2; ++j) {
            for (int e = 0; e < 2; ++e) {
                const float p = any ? exp2(s[j][e] - m_new) : 0.0f;
                p_frag[j].thread_elements()[e] = p;
                row_sum += p;
            }

        }
        row_sum += simd_shuffle_xor(row_sum, 1);
        row_sum += simd_shuffle_xor(row_sum, 8);
        l = alpha * l + row_sum;
        m = m_new;

        // 3. Reuse the same storage for the V tile.
        threadgroup_barrier(mem_flags::mem_threadgroup);   // everyone is done with K
        KVLoader::load(v_head + size_t(k0) * ATT_D, ATT_D, kv_tile, tid, valid_k, ATT_D);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // o = alpha * o + P[8x16] x V[16x128], one 8-wide output fragment at a time.
        for (int n = 0; n < ATT_D / 8; ++n) {
            simdgroup_matrix<float, 8, 8> acc;
            acc.thread_elements()[0] = o[n][0] * alpha;
            acc.thread_elements()[1] = o[n][1] * alpha;
            for (int j = 0; j < 2; ++j) {
                simdgroup_matrix<float, 8, 8> vb;   // V[keys 8j..8j+8][dims 8n..8n+8]
                load_bf16_as_float(vb, kv_tile + (8 * j) * ATT_STRIDE + 8 * n, ATT_STRIDE, lane);
                simdgroup_multiply_accumulate(acc, p_frag[j], vb, acc);
            }
            o[n] = float2(acc.thread_elements()[0], acc.thread_elements()[1]);
        }
    }

    // Normalize once and write BF16. A fully masked row (l == 0) writes zeros.
    if (!row_valid) return;
    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
    device bfloat16_t *out_row = out + (size_t(bh) * L + qi) * ATT_D;
    for (int n = 0; n < ATT_D / 8; ++n) {
        out_row[8 * n + rc.x] = bfloat16_t(o[n][0] * inv_l);
        out_row[8 * n + rc.x + 1] = bfloat16_t(o[n][1] * inv_l);
    }
}
