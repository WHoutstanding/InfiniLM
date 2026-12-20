#include "glm5_next_for_conditional_generation.hpp"
#include <cmath>
#include <exception>

#include "../../global_state/global_state.hpp"
#include "../models_registry.hpp"
#include "runtime/runtime.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>


namespace infinilm::models::glm5_next {
Glm5NextForConditionalGeneration::Glm5NextForConditionalGeneration(
    runtime::Runtime &runtime,
    std::shared_ptr<config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        model_config_ = model_config;
        owner_tp_size_ = rank_info.tp_size;
        owner_pp_size_ = rank_info.pp_size;
        owner_pp_stage_ = rank_info.pp_stage;
        language_model_ = std::make_shared<std::remove_reference_t<decltype(*language_model_)>>(
            runtime, model_config, rank_info, attention_backend, ep_config);
        this->bind_child("language_model", language_model_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

void Glm5NextForConditionalGeneration::replace_multimodal_embeddings(
    infinilm::runtime::Tensor &,
    const Input &,
    global_state::ForwardContext &) const {
    throw std::runtime_error("glm5_next: multimodal input is not supported currently");
}

InfinilmModel::Output Glm5NextForConditionalGeneration::forward(
    const Input &input, global_state::ForwardContext &forward_context) const {
    forward_context.require_runtime().assertOwnerThread();
    if (input.pixel_values.has_value() && !input.pixel_values->empty()) {
        throw std::runtime_error("glm5_next: multimodal input is not supported currently");
    }
    return language_model_->forward(input, forward_context);
}

std::shared_ptr<infinilm::config::ModelConfig>
create_glm5_next_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (model_config->get<std::string>("model_type") != "glm5_next") {
        throw std::runtime_error("create_glm5_next_model_config: model_type is not glm5_next");
    }

    auto &config = model_config->get_config_json();
    const auto text_config = config.at("text_config");
    for (auto it = text_config.begin(); it != text_config.end(); ++it) {
        if (it.key() != "model_type") {
            config[it.key()] = it.value();
        }
    }

    config["head_dim"] = config.at("qk_nope_head_dim").get<size_t>()
                       + config.at("qk_rope_head_dim").get<size_t>();
    config["num_experts"] = config.at("n_routed_experts");
    config["norm_topk_prob"] = true;
    config["e_score_correction_bias"] = true;

    if (model_config->get<int64_t>("hidden_size") <= 0
        || model_config->get<int64_t>("vocab_size") <= 0
        || model_config->get<int64_t>("num_hidden_layers") <= 0
        || model_config->get<int64_t>("head_dim") <= 0) {
        throw std::invalid_argument("Invalid glm5_next construction dimensions");
    }

    const size_t num_layers = model_config->get<size_t>("num_hidden_layers");
    const size_t num_experts = model_config->get<size_t>("num_experts");
    const size_t num_experts_per_tok = model_config->get<size_t>("num_experts_per_tok");
    if (num_experts == 0 || num_experts_per_tok == 0 || num_experts_per_tok > num_experts) {
        throw std::invalid_argument("Invalid glm5_next MoE expert configuration");
    }

    auto layer_types = config.at("layer_types").get<std::vector<std::string>>();
    const auto mlp_layer_types = config.at("mlp_layer_types").get<std::vector<std::string>>();
    if (layer_types.size() != num_layers || mlp_layer_types.size() != num_layers) {
        throw std::invalid_argument("glm5_next layer type arrays must match num_hidden_layers");
    }

    bool needs_dense = false;
    bool needs_moe = false;
    bool needs_dsa = false;
    for (size_t i = 0; i < num_layers; ++i) {
        const auto &layer_type = layer_types[i];
        if (layer_type != "linear_attention" && layer_type != "deepseek_sparse_attention") {
            throw std::invalid_argument("glm5_next has an unsupported attention type at layer " + std::to_string(i));
        }
        needs_dsa = needs_dsa || layer_type == "deepseek_sparse_attention";

        const auto &mlp_layer_type = mlp_layer_types[i];
        if (mlp_layer_type == "dense") {
            needs_dense = true;
        } else if (mlp_layer_type == "sparse") {
            needs_moe = true;
        } else {
            throw std::invalid_argument("glm5_next has an unsupported MLP type at layer " + std::to_string(i));
        }
    }

    if (needs_dense && model_config->get<int64_t>("intermediate_size") <= 0) {
        throw std::invalid_argument("glm5_next dense layers require positive intermediate_size");
    }
    if (needs_moe && model_config->get<int64_t>("moe_intermediate_size") <= 0) {
        throw std::invalid_argument("glm5_next MoE layers require positive moe_intermediate_size");
    }
    if (needs_dsa) {
        for (const char *key : {"num_attention_heads", "q_lora_rank", "kv_lora_rank", "v_head_dim"}) {
            if (model_config->get<int64_t>(key) <= 0) {
                throw std::invalid_argument("glm5_next DSA layers require positive projection dimensions");
            }
        }
    }

    config["layer_types"] = std::move(layer_types);
    return model_config;
}
} // namespace infinilm::models::glm5_next

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    glm5_next,
    infinilm::models::glm5_next::Glm5NextForConditionalGeneration,
    infinilm::models::glm5_next::create_glm5_next_model_config);
} // namespace