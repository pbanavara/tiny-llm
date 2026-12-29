#include <stdexcept>
#include <string>
using namespace std;


#include "tiny_llm_ext.h"
#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#endif


namespace tiny_llm_ext {

namespace {

[[noreturn]] void checkpoint_todo(const char *function, const char *checkpoint) {
    throw std::runtime_error(std::string(function) + " is a starter stub; implement it in " + checkpoint);
}

}  // namespace

// Week 2, Day 4.
mx::array rms_norm(const mx::array &x, const mx::array &weight, float eps, mx::StreamOrDevice s) {
    if (x.dtype() != mx::bfloat16 || weight.dtype() != mx::bfloat16) {
        throw std::invalid_argument("rms_norm x and weight must be bfloat16");
    }
    if (x.ndim() < 1 || weight.ndim() != 1 || weight.shape(0) != x.shape(-1)) {
        throw std::invalid_argument("rms_norm: weight must be (hidden,) matching x's last dim");

    }
    return mx::array(x.shape(), mx::bfloat16,
        std::make_shared<Week2RMSNorm>(mx::to_stream(s), eps),
        {x, weight});
}

mx::array rope(const mx::array &x, const mx::array &offsets, int dims, float base, bool traditional,
               mx::StreamOrDevice s) {
    if (x.dtype() != mx::bfloat16) throw std::invalid_argument("rope: x must be bfloat16");
    if (x.ndim() != 4) throw std::invalid_argument("rope: x must be (B, L, H, D)");
    if (dims != x.shape(3) || dims % 2 != 0) throw std::invalid_argument("rope: dims must equal an even head_dim");
    if (offsets.dtype() != mx::int32 || offsets.ndim() != 1 || offsets.shape(0) != x.shape(0)) {
        throw std::invalid_argument("rope: offsets must be int32 with one entry per batch row");
    }
    return mx::array(x.shape(), mx::bfloat16,
                     std::make_shared<Week2RoPE>(mx::to_stream(s), dims, base, traditional),
                     {x, offsets});

}

mx::array swiglu(const mx::array &gate, const mx::array &up, mx::StreamOrDevice s) {
    if (gate.dtype() != mx::bfloat16 || up.dtype() != mx::bfloat16) {
        throw std::invalid_argument("swiglu: gate and up must be bfloat16");
    }
    if (gate.shape() != up.shape()) throw std::invalid_argument("swiglu: gate and up must have the same shape");
    return mx::array(gate.shape(), mx::bfloat16,
                     std::make_shared<Week2SwiGLU>(mx::to_stream(s)), {gate, up});
}

void Week2RMSNorm::eval_cpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    throw std::runtime_error("Week2 RMS NOrm is GPU only; run it on the GPU stream");
}

#ifdef _METAL_
void Week2RMSNorm::eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) {
    const auto &x = inputs[0];
    const auto &weight = inputs[1];
    auto &out = outputs[0];

    for (const auto *a : {&x, &weight}) {
        if (!a->flags().row_contiguous) throw std::runtime_error("rms_norm: inputs must be contiguous");
    }
    const int hidden = x.shape(-1);
    const int rows = x.size() / hidden;          // every leading dim flattened into rows
    out.set_data(mx::allocator::malloc(out.nbytes()));
    if (rows == 0) return;

    const bool register_cached = hidden <= 4096;
    const char *name = register_cached ? "week2_rms_norm_register_cached" : "week2_rms_norm";
    // 4 values per thread, rounded up to a whole SIMD group: 2560 -> 640, 128 -> 32
    const int threads = register_cached ? ((hidden + 3) / 4 + 31) / 32 * 32 : 256;

    auto &st = stream();
    auto &d = mx::metal::device(st.device);
    auto kernel = d.get_kernel(name, d.get_library("tiny_llm_ext"));
    auto &enc = mx::metal::get_command_encoder(st);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(weight, 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(hidden, 3);
    enc.set_bytes(eps_, 4);
    enc.dispatch_threadgroups(MTL::Size(rows, 1, 1), MTL::Size(threads, 1, 1));  // one threadgroup per row
}
#else
void Week2RMSNorm::eval_gpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    throw std::runtime_error("Week2RMSNorm has no GPU implementation in this build.");
}
#endif

void Week2RoPE::eval_cpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    throw std::runtime_error("Week2RoPE is GPU only; run it on the GPU stream");
}

#ifdef _METAL_
void Week2RoPE::eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) {
    const auto &x = inputs[0];
    const auto &offsets = inputs[1];
    auto &out = outputs[0];
    for (const auto *a : {&x, &offsets}) {
        if (!a->flags().row_contiguous) throw std::runtime_error("rope: inputs must be contiguous");
    }
    const int B = x.shape(0), L = x.shape(1), H = x.shape(2), D = x.shape(3);
    out.set_data(mx::allocator::malloc(out.nbytes()));
    if (x.size() == 0) return;

    const int half = D / 2;
    const int trad = traditional_ ? 1 : 0;
    auto &st = stream();
    auto &d = mx::metal::device(st.device);
    auto kernel = d.get_kernel("week2_rope", d.get_library("tiny_llm_ext"));
    auto &enc = mx::metal::get_command_encoder(st);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(x, 0);
    enc.set_input_array(offsets, 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(L, 3);
    enc.set_bytes(H, 4);
    enc.set_bytes(D, 5);
    enc.set_bytes(base_, 6);
    enc.set_bytes(trad, 7);
    enc.dispatch_threads(MTL::Size(half, (H + 3) / 4, B * L),
                         MTL::Size(std::min(half, 64), 1, 1));
}
#else
void Week2RoPE::eval_gpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    throw std::runtime_error("Week 2 RoPE build has no GPU implementation in this build.");
}
#endif

void Week2SwiGLU::eval_cpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    throw std::runtime_error("SwiGlu is a GPU only implementation");
}

#ifdef _METAL_
void Week2SwiGLU::eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) {
    const auto &gate = inputs[0];
    const auto &up = inputs[1];
    auto &out = outputs[0];
    for (const auto *a : {&gate, &up}) {
        if (!a->flags().row_contiguous) throw std::runtime_error("swiglu: inputs must be contiguous");
    }
    out.set_data(mx::allocator::malloc(out.nbytes()));
    const uint32_t n = static_cast<uint32_t>(out.size());
    if (n == 0) return;

    auto &st = stream();
    auto &d = mx::metal::device(st.device);
    auto kernel = d.get_kernel("week2_swiglu", d.get_library("tiny_llm_ext"));
    auto &enc = mx::metal::get_command_encoder(st);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(gate, 0);
    enc.set_input_array(up, 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(n, 3);
    enc.dispatch_threads(MTL::Size(n, 1, 1), MTL::Size(256, 1, 1));
}
#else
void Week2SwiGLU::eval_gpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    throw std::runtime_error("Week2SwiGLU has no GPU implementation in this build.");
}
#endif

mx::array _dense_attention_prefill_mma(const mx::array &q, const mx::array &k, const mx::array &v, 
                                        const mx::array &mask,
                                       float scale, bool is_causal, bool has_mask, 
                                       int num_heads, int num_kv_heads, mx::StreamOrDevice s) {
    // The Python adapter flattens to q: [B*Hq, L, D], k/v: [B*Hkv, S, D], mask: [B*Hq, L, S].
    for (const auto *a : {&q, &k, &v}) {
        if (a->dtype() != mx::bfloat16) throw std::invalid_argument("dense prefill: q, k, v must be bfloat16");
        if (a->ndim() != 3 || a->shape(2) != 128) throw std::invalid_argument("dense prefill: expects [BH, L, 128]");
    }
    if (k.shape() != v.shape()) throw std::invalid_argument("dense prefill: k and v shapes must match");
    if (num_heads <= 0 || num_kv_heads <= 0 || num_heads % num_kv_heads != 0) {
        throw std::invalid_argument("dense prefill: num_heads must be a multiple of num_kv_heads");
    }
    if (q.shape(0) % num_heads != 0 || k.shape(0) % num_kv_heads != 0 ||
        q.shape(0) / num_heads != k.shape(0) / num_kv_heads) {
        throw std::invalid_argument("dense prefill: q and k/v batch sizes must match");
    }
    if (q.shape(1) < 9) throw std::invalid_argument("dense prefill: requires L >= 9");
    if (has_mask) {
        if (is_causal) throw std::invalid_argument("dense prefill: pass either causal or a mask array, not both");
        if (mask.dtype() != mx::float32 || mask.ndim() != 3 || mask.shape(0) != q.shape(0) ||
            mask.shape(1) != q.shape(1) || mask.shape(2) != k.shape(1)) {
            throw std::invalid_argument("dense prefill: mask must be float32 [B*Hq, L, S]");
        }
    }
    return mx::array(q.shape(), mx::bfloat16,
                     std::make_shared<Week2DensePrefillMMA>(mx::to_stream(s), scale, is_causal, has_mask, num_heads,
                                                            num_kv_heads),
                     {q, k, v, mask});
}

void Week2DensePrefillMMA::eval_cpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    throw std::runtime_error("Week2 Dense Prefill MMA is GPU only");
}

#ifdef _METAL_
void Week2DensePrefillMMA::eval_gpu(const std::vector<mx::array> &inputs, std::vector<mx::array> &outputs) {
    const auto &q = inputs[0];
    const auto &k = inputs[1];
    const auto &v = inputs[2];
    const auto &mask = inputs[3];
    auto &out = outputs[0];
    for (const auto *a : {&q, &k, &v, &mask}) {
        if (!a->flags().row_contiguous) throw std::runtime_error("dense prefill: inputs must be contiguous");
    }
    out.set_data(mx::allocator::malloc(out.nbytes()));

    const int BH = q.shape(0);
    const int L = q.shape(1);
    const int S = k.shape(1);
    if (out.size() == 0) return;

    auto &st = stream();
    auto &d = mx::metal::device(st.device);
    auto kernel = d.get_kernel("week2_dense_prefill_mma_bf16_d128", d.get_library("tiny_llm_ext"));
    auto &enc = mx::metal::get_command_encoder(st);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(q, 0);
    enc.set_input_array(k, 1);
    enc.set_input_array(v, 2);
    enc.set_input_array(mask, 3);
    enc.set_output_array(out, 4);
    enc.set_bytes(L, 5);
    enc.set_bytes(S, 6);
    enc.set_bytes(scale_, 7);
    enc.set_bytes(is_causal_, 8);
    enc.set_bytes(has_mask_, 9);
    enc.set_bytes(num_heads_, 10);
    enc.set_bytes(num_kv_heads_, 11);
    // One threadgroup per 32 query rows of one (batch, query head); 4 SIMD groups.
    enc.dispatch_threadgroups(MTL::Size((L + 31) / 32, BH, 1), MTL::Size(128, 1, 1));
}
#else
void Week2DensePrefillMMA::eval_gpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    throw std::runtime_error("Week2DensePrefillMMA has no GPU implementation in this build.");
}
#endif

}  // namespace tiny_llm_ext
