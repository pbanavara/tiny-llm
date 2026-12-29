#include <stdexcept>
#include <string>

#include "tiny_llm_ext.h"
#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/utils.h"
#endif

namespace tiny_llm_ext {

namespace {

[[noreturn]] void checkpoint_todo(const char *function, const char *checkpoint) {
    throw std::runtime_error(
        std::string(function) + " is a starter stub; implement it in " + checkpoint);
}

}  // namespace
void check(bool ok, const std::string &msg) {
    if (!ok) throw std::invalid_argument("quantized_matmul: " + msg);
}

// Week 2, Day 2. Later days extend the dispatch policy behind this API.
mx::array quantized_matmul(const mx::array &scales, const mx::array &biases, int group_size, int bits, const mx::array &a, 
                            const mx::array &b, bool transpose_b,
                           bool use_simdgroup, bool use_split_k, mx::StreamOrDevice s) {
    check(group_size == 128 && bits == 4, "only group_size=128, bits=4 are supported");
    check(transpose_b, "only transpose_b=True is supported");
    check(a.ndim() == 2 && b.ndim() == 2 && scales.ndim() == 2 && biases.ndim() == 2, "inputs must be 2-D");
    check(a.dtype() == mx::bfloat16 && scales.dtype() == mx::bfloat16 && biases.dtype() == mx::bfloat16,
          "a, scales and biases must be bfloat16");
    check(b.dtype() == mx::uint32, "b must be packed uint32");

    const int M = a.shape(0);
    const int N = a.shape(1);
    const int K = b.shape(0);
    check(N % group_size == 0, "N must be a multiple of group_size");
    check(b.shape(1) * 8 == N, "b must be (K, N/8)");
    check(scales.shape(0) == K && scales.shape(1) == N / group_size, "scales must be (K, N/group_size)");
    check(biases.shape(0) == K && biases.shape(1) == N / group_size, "biases must be (K, N/group_size)");
        return mx::array({M, K}, mx::bfloat16,
            std::make_shared<QuantizedMatmul>(mx::to_stream(s), use_simdgroup, use_split_k),
            {scales, biases, a, b}
        );
}

void QuantizedMatmul::eval_cpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    throw std::runtime_error("Quantized matmul is GPU only; run it on the GPU stream");
}

#ifdef _METAL_
void QuantizedMatmul::eval_gpu(const std::vector<mx::array> &inputs, 
                                std::vector<mx::array> &outputs) {
    const auto &scales = inputs[0];
    const auto &biases = inputs[1];
    const auto &a = inputs[2];
    const auto &b = inputs[3];
    auto &out = outputs[0];

    //Metal gets raw pointers, no strides; the layout must be plain row-major
    for (const auto *x: {&scales, &biases, &a, &b}) {
        if (!x->flags().row_contiguous) {
            throw std::runtime_error("Rows must be contiguous use mx.contiguous");
        }
    }
    const int M = a.shape(0);
    const int N = a.shape(1);
    const int K = b.shape(0);
    out.set_data(mx::allocator::malloc(out.nbytes()));
    auto &st = stream();
    auto &d = mx::metal::device(st.device);
    const bool use_matvec = use_simdgroup_ && M <= 8;
    const bool use_tiled = use_simdgroup_ && M > 8;
    const char* name = use_matvec ? "quantized_matvec_x4_fast_w4a16_g128" 
                        : use_tiled ? "quantized_matmul_simdgroup_w4a16_g128"
                                    : "quantized_matmul_vanilla_w4a16_g128";
    auto kernel = d.get_kernel(name, d.get_library("tiny_llm_ext"));
    auto &enc = mx::metal::get_command_encoder(st);
    enc.set_compute_pipeline_state(kernel);
    enc.set_input_array(scales, 0);
    enc.set_input_array(biases, 1);
    enc.set_input_array(a, 2);
    enc.set_input_array(b, 3);
    enc.set_output_array(out, 4);
    enc.set_bytes(M, 5);
    enc.set_bytes(N, 6);
    enc.set_bytes(K, 7);
    if (use_matvec) {
        enc.dispatch_threadgroups(MTL::Size((K + 7) / 8, M, 1), MTL::Size(64, 1, 1));
    } else if (use_tiled) {
        enc.dispatch_threadgroups(MTL::Size((K + 31) / 32, (M + 31) / 32, 1), MTL::Size(128, 1, 1));
    } else {
        enc.dispatch_threads(MTL::Size(K , M, 1), MTL::Size(32, 8, 1));
    }
}
#else
void QuantizedMatmul::eval_gpu(const std::vector<mx::array> &, 
    std::vector<mx::array> &){
    throw std::runtime_error("QuantizedMatmul has no GPU implementation in this build.");
}
#endif

// Week 3, Day 4. The earlier Week 2 checkpoints keep the readable row lookup.
mx::array quantized_embedding(const mx::array &, const mx::array &, const mx::array &, const mx::array &, int, int,
                              mx::StreamOrDevice) {
    checkpoint_todo("quantized_embedding", "Week 3, Day 4");
}

void QuantizedEmbedding::eval_cpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    checkpoint_todo("QuantizedEmbedding::eval_cpu", "Week 3, Day 4");
}

void QuantizedEmbedding::eval_gpu(const std::vector<mx::array> &, std::vector<mx::array> &) {
    checkpoint_todo("QuantizedEmbedding::eval_gpu", "Week 3, Day 4");
}

}  // namespace tiny_llm_ext
