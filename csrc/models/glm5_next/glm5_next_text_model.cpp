#include "glm5_next_text_model.hpp"

#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../models_registry.hpp"

#include <base/add.h>
#include <runtime/runtime.hpp>

#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::glm5_next {

Glm5NextTextModel::Glm5NextTextModel(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    if (rank_info.pp_size != 1 || rank_info.pp_stage != 0) {
        throw std::invalid_argument("glm5_next currently only supports PP=1");
    }
    std::shared_ptr<Glm5NextDecoderLayer> pending_child;
    try {
        dtype_ = model_config->get_dtype();
        hidden_size_ = model_config->get<size_t>("hidden_size");
        num_hidden_streams_ = model_config->get<size_t>("hc_mult");
        if (num_hidden_streams_ == 0) {
            throw std::invalid_argument("glm5_next requires hc_mult to be greater than zero");
        }
        local_layer_begin_ = 0;
        local_layer_end_ = model_config->get<size_t>("num_hidden_layers");

        embed_tokens_ = std::make_shared<infinilm::layers::Embedding>(
            runtime, model_config->get<size_t>("vocab_size"), hidden_size_, std::nullopt, dtype_);
        this->bind_child("embed_tokens", embed_tokens_);

        layers_.reserve(local_layer_end_ - local_layer_begin_);
        for (size_t layer_idx = local_layer_begin_; layer_idx < local_layer_end_; ++layer_idx) {
            pending_child = std::make_shared<Glm5NextDecoderLayer>(
                runtime, model_config, layer_idx, rank_info, attention_backend, ep_config);
            layers_.push_back(pending_child);
            this->bind_child("layers." + std::to_string(layer_idx), pending_child);
        }

        norm_ = std::make_shared<infinilm::layers::RMSNorm>(
            runtime, hidden_size_, model_config->get<double>("rms_norm_eps"), dtype_);
        this->bind_child("norm", norm_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor Glm5NextTextModel::embed_tokens(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_ids) const {
    return embed_tokens_->forward(runtime, input_ids);
}

infinilm::runtime::Tensor Glm5NextTextModel::forward(
    const infinilm::InfinilmModel::Input &input,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (!input.input_ids.has_value()) {
        throw std::invalid_argument("Glm5NextTextModel::forward requires input_ids");
    }
    return forward_embeds(embed_tokens(runtime, input.input_ids.value()), forward_context);
}

infinilm::runtime::Tensor Glm5NextTextModel::forward_embeds(
    const infinilm::runtime::Tensor &inputs_embeds,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (!inputs_embeds || inputs_embeds->ndim() != 3
        || inputs_embeds->size(2) != hidden_size_) {
        throw std::invalid_argument("Glm5NextTextModel expects inputs_embeds with shape [B,S,hidden_size]");
    }
    const auto input_shape = inputs_embeds->shape();
    const size_t token_count = input_shape[0] * input_shape[1];
    auto hidden_states = infinilm::runtime::Tensor::empty(
        runtime, {token_count, num_hidden_streams_, hidden_size_}, dtype_);

    for (size_t stream = 0; stream < num_hidden_streams_; ++stream) {
        hidden_states->narrow({{1, stream, 1}})
            ->view(input_shape)
            ->copy_from(runtime, inputs_embeds);
    }

    for (const auto &layer : layers_) {
        hidden_states = layer->forward(hidden_states, forward_context);
    }

    auto merged_hidden = infinilm::runtime::Tensor::empty(
        runtime, {token_count, hidden_size_}, dtype_);
    runtime.setDeviceMemory(merged_hidden->data(), 0, merged_hidden->nbytes());
    for (size_t stream = 0; stream < num_hidden_streams_; ++stream) {
        auto stream_hidden = hidden_states->narrow({{1, stream, 1}})
                                 ->view({token_count, hidden_size_});
        infinilm::execution::submit<infini::ops::Add>(
            runtime,
            infini::ops::Add::DefaultConfig(runtime.device().type()),
            merged_hidden,
            stream_hidden,
            1.0 / num_hidden_streams_,
            merged_hidden);
        INFINILM_TRACE_OP(Add, merged_hidden);
    }

    return norm_->forward(runtime, merged_hidden->view(input_shape));
}

} // namespace infinilm::models::glm5_next
