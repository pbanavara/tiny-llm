#include <metal_stdlib>
#include <mlx/backend/metal/kernels/utils.h>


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