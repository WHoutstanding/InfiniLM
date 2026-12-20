#pragma once

#include "../../layers/causal_lm_templates/text_causal_lm.hpp"

#include <memory>

namespace infinilm::models::glm5_next {

class Glm5NextForConditionalGeneration : public infinilm::InfinilmModel {
public:
    Glm5NextForConditionalGeneration(
        runtime::Runtime &runtime,
        std::shared_ptr<config::ModelConfig> model_config,
        const engine::distributed::RankInfo &rank_info,
        backends::AttentionBackend attention_backend,
        const layers::moe::EPConfig &ep_config);

    Output forward(
        const Input &input,
        global_state::ForwardContext &forward_context) const override;
};

std::shared_ptr<config::ModelConfig> create_glm5_next_model_config(
    std::shared_ptr<config::ModelConfig> model_config);
    
} // namespace infinilm::models::glm5_next