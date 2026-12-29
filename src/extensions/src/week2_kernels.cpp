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

mx::array _dense_attention_prefill_mma(const mx::array &, const mx::array &, const mx::array &, const mx::array &,
                                       float, bool, bool, int, int, mx::StreamOrDevice) {
    checkpoint_todo("_dense_attention_prefill_mma", "Week 2, Day 6");
}

void Week2DensePrefillMMA::eval_cpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    checkpoint_todo("Week2DensePrefillMMA::eval_cpu", "Week 2, Day 6");
}

void Week2DensePrefillMMA::eval_gpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    checkpoint_todo("Week2DensePrefillMMA::eval_gpu", "Week 2, Day 6");
}

}  // namespace tiny_llm_ext
