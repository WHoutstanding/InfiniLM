#include "glm5_next_decoder_layer.hpp"
#include "../../global_state/global_state.hpp"
#include "runtime/runtime.hpp"
#include <exception>

#include <stdexcept>
#include <string>

namespace infinilm::models::glm5_next {
Glm5NextDecoderLayer::Glm5NextDecoderLayer(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("Glm5NextDecoderLayer construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid Glm5NextDecoderLayer construction resources");
    }

    try {
        layer_idx_ = layer_idx;
        hidden_size_ = model_config->get<size_t>("hidden_size");
        hc_mult_ = model_config->get<size_t>("hc_mult");
        const size_t num_layers = model_config->get<size_t>("num_hidden_layers");
        if (hidden_size_ == 0 || hc_mult_ == 0 || layer_idx >= num_layers) {
            throw std::invalid_argument("Invalid Glm5NextDecoderLayer dimensions or layer index");
        }

        const auto &config = model_config->get_config_json();
        const auto layer_type = config.at("layer_types").at(layer_idx).get<std::string>();
        if (layer_type == "linear_attention") {
            is_linear_attention_ = true;
            linear_attention_ = std::make_shared<Glm5NextLinearAttention>(
                runtime, model_config, layer_idx, rank_info);
            this->bind_child("self_attn", linear_attention_);
        } else if (layer_type == "deepseek_sparse_attention") {
            sparse_attention_ = std::make_shared<Glm5NextDeepseekSparseAttention>(
                runtime, model_config, layer_idx, rank_info, attention_backend);
            this->bind_child("self_attn", sparse_attention_);
        } else {
            throw std::invalid_argument("glm5_next has an unsupported attention type at layer " + std::to_string(layer_idx));
        }

        const auto mlp_layer_type = config.at("mlp_layer_types").at(layer_idx).get<std::string>();
        if (mlp_layer_type == "dense") {
            mlp_ = std::make_shared<Glm5NextMLP>(runtime, model_config, rank_info);
            this->bind_child("mlp", mlp_);
        } else if (mlp_layer_type == "sparse") {
            is_moe_ = true;
            moe_ = std::make_shared<Glm5NextMoE>(runtime, model_config, rank_info, ep_config);
            this->bind_child("mlp", moe_);
        } else {
            throw std::invalid_argument("glm5_next has an unsupported MLP type at layer " + std::to_string(layer_idx));
        }

        attn_hc_ = std::make_shared<Glm5NextHyperConnection>(runtime, model_config);
        this->bind_child("attn_hc", attn_hc_);
        ffn_hc_ = std::make_shared<Glm5NextHyperConnection>(runtime, model_config);
        this->bind_child("ffn_hc", ffn_hc_);

        const auto dtype = model_config->get_dtype();
        const double eps = model_config->get<double>("rms_norm_eps");
        input_layernorm_ = std::make_shared<layers::RMSNorm>(runtime, hidden_size_, eps, dtype);
        this->bind_child("input_layernorm", input_layernorm_);
        post_attention_layernorm_ = std::make_shared<layers::RMSNorm>(runtime, hidden_size_, eps, dtype);
        this->bind_child("post_attention_layernorm", post_attention_layernorm_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor Glm5NextDecoderLayer::forward(
    const infinilm::runtime::Tensor &hidden_states,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();

    auto residual = hidden_states;
    const auto attn_state = attn_hc_->prepare(runtime, residual);
    auto current = input_layernorm_->forward(runtime, attn_state.collapsed);
    if (is_linear_attention_) {
        current = linear_attention_->forward(current, forward_context);
    } else {
        current = sparse_attention_->forward(current, forward_context);
    }
    auto output = attn_hc_->combine(
        runtime, residual, current, attn_state.post, attn_state.comb);

    residual = output;
    const auto ffn_state = ffn_hc_->prepare(runtime, residual);
    current = post_attention_layernorm_->forward(runtime, ffn_state.collapsed);
    current = is_moe_ ? moe_->forward(runtime, current) : mlp_->forward(runtime, current);
    return ffn_hc_->combine(
        runtime, residual, current, ffn_state.post, ffn_state.comb);
}
} // namespace infinilm::models::glm5_next

