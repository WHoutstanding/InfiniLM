#pragma once

#include "../../layers/causal_lm_templates/text_causal_lm.hpp"
#include "glm5_next_text_model.hpp"

#include <memory>

namespace infinilm::models::glm5_next {

using Glm5NextLanguageModel =
    infinilm::layers::causal_lm_templates::TextCausalLM<Glm5NextTextModel>;

class Glm5NextForConditionalGeneration : public infinilm::InfinilmModel {
public:
    Glm5NextForConditionalGeneration(
        runtime::Runtime &runtime,
        std::shared_ptr<config::ModelConfig> model_config,
        const engine::distributed::RankInfo &rank_info,
        backends::AttentionBackend attention_backend,
        const layers::moe::EPConfig &ep_config);

    Output forward(const Input &input, global_state::ForwardContext &forward_context) const override;

private:
    void replace_multimodal_embeddings(
        runtime::Tensor &inputs_embeds,
        const Input &input,
        global_state::ForwardContext &forward_context) const;

    size_t owner_tp_size_{1};
    size_t owner_pp_size_{1};
    size_t owner_pp_stage_{0};

    std::shared_ptr<Glm5NextLanguageModel> language_model_;
};

std::shared_ptr<config::ModelConfig> create_glm5_next_model_config(
    std::shared_ptr<config::ModelConfig> model_config);

} // namespace infinilm::models::glm5_next