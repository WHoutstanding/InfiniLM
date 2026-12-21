#pragma once

#include "../../config/model_config.hpp"
#include "../../models/infinilm_model.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"

#include "glm5_next_decoder_layer.hpp"

#include <runtime/tensor.hpp>

#include <memory>
#include <vector>

namespace infinilm::global_state {
struct ForwardContext;
}

namespace infinilm::models::glm5_next {

class Glm5NextTextModel : public infinilm::weights::ModelWeights {
public:
    Glm5NextTextModel(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const engine::distributed::RankInfo &rank_info,
        backends::AttentionBackend attention_backend,
        const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      global_state::ForwardContext &forward_context) const;
    infinilm::runtime::Tensor forward_embeds(const infinilm::runtime::Tensor &inputs_embeds,
                                             global_state::ForwardContext &forward_context) const;
    infinilm::runtime::Tensor embed_tokens(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &input_ids) const;

private:
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::vector<std::shared_ptr<Glm5NextDecoderLayer>> layers_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;

    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kFloat32};
    size_t hidden_size_{0};
    size_t num_hidden_streams_{0};
    size_t local_layer_begin_{0};
    size_t local_layer_end_{0};
};
} // namespace infinilm::models::glm5_next
