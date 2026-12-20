#include "glm5_next_for_conditional_generation.hpp"
#include <cmath>
#include <exception>

#include "../../global_state/global_state.hpp"
#include "../models_registry.hpp"
#include "runtime/runtime.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>


namespace infinilm::models::glm5_next {
Glm5NextForConditionalGeneration::Glm5NextForConditionalGeneration(
    runtime::Runtime &runtime,
    std::shared_ptr<config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
}

InfinilmModel::Output Glm5NextForConditionalGeneration::forward(
    const Input &input, global_state::ForwardContext &forward_context) const {
    throw std::runtime_error(
        "Glm5Next forward is not implemented; only config parsing is available");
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
    config["num_experts_per_tok"] = config.at("num_experts_per_tok");

    return model_config;
}
} // namespace infinilm::models::glm5_next

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    glm5_next,
    infinilm::models::glm5_next::Glm5NextForConditionalGeneration,
    infinilm::models::glm5_next::create_glm5_next_model_config);
} // namespace