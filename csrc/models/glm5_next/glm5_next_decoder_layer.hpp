#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../config/model_config.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "glm5_next_deepseek_sparse_attention.hpp"
#include "glm5_next_hyper_connection.hpp"
#include "glm5_next_linear_attention.hpp"
#include "glm5_next_moe.hpp"

#include <runtime/tensor.hpp>

#include <cstddef>
#include <memory>

namespace infinilm::global_state {
struct ForwardContext;
}

namespace infinilm::models::glm5_next {

class Glm5NextDecoderLayer : public infinilm::weights::ModelWeights {
public:
    Glm5NextDecoderLayer(
        runtime::Runtime &runtime,
        std::shared_ptr<config::ModelConfig> model_config,
        size_t layer_idx,
        const engine::distributed::RankInfo &rank_info,
        backends::AttentionBackend attention_backend,
        const layers::moe::EPConfig &ep_config);

    runtime::Tensor forward(
        const runtime::Tensor &hidden_states,
        global_state::ForwardContext &forward_context) const;

private:
    size_t layer_idx_{0};
    size_t hidden_size_{0};
    bool is_linear_attention_{false};
    bool is_moe_{false};

    std::shared_ptr<Glm5NextHyperConnection> attn_hc_;
    std::shared_ptr<Glm5NextHyperConnection> ffn_hc_;

    std::shared_ptr<layers::RMSNorm> input_layernorm_;
    std::shared_ptr<layers::RMSNorm> post_attention_layernorm_;

    std::shared_ptr<Glm5NextLinearAttention> linear_attention_;
    std::shared_ptr<Glm5NextDeepseekSparseAttention> sparse_attention_;

    std::shared_ptr<Glm5NextMLP> mlp_;
    std::shared_ptr<Glm5NextMoE> moe_;
};

} // namespace infinilm::models::glm5_next
