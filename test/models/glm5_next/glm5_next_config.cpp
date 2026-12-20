#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;

struct TextLayout {
    std::string architecture;
    std::size_t hidden_size;
    std::size_t num_hidden_layers;
    std::size_t num_experts;
    std::size_t num_experts_per_tok;
    std::vector<std::size_t> kda_layers;
    std::vector<std::size_t> dsa_layers;
    std::vector<std::size_t> dense_layers;
    std::vector<std::size_t> moe_layers;
};

std::size_t get_size(const json &object, const std::string &key) {
    if (!object.contains(key) || !object.at(key).is_number_integer()
        || object.at(key).get<long long>() < 0) {
        throw std::invalid_argument("glm5_next: " + key + " must be a non-negative integer");
    }
    return object.at(key).get<std::size_t>();
}

std::vector<std::size_t> get_layer_indices(
    const json &object,
    const std::string &key,
    std::size_t num_hidden_layers) {
    if (!object.contains(key) || !object.at(key).is_array()) {
        throw std::invalid_argument("glm5_next: " + key + " must be an array");
    }

    std::vector<std::size_t> indices;
    for (const auto &value : object.at(key)) {
        if (!value.is_number_integer() || value.get<long long>() < 0) {
            throw std::invalid_argument("glm5_next: " + key + " contains an invalid layer index");
        }
        const auto index = value.get<std::size_t>();
        if (index >= num_hidden_layers) {
            throw std::invalid_argument("glm5_next: " + key + " contains an out-of-range layer index");
        }
        if (!indices.empty() && index <= indices.back()) {
            throw std::invalid_argument("glm5_next: " + key + " must be strictly increasing");
        }
        indices.push_back(index);
    }
    return indices;
}

TextLayout parse_text_layout(const json &root) {
    if (root.value("model_type", "") != "glm5_next") {
        throw std::invalid_argument("glm5_next: top-level model_type must be glm5_next");
    }
    if (!root.contains("architectures") || !root.at("architectures").is_array()
        || root.at("architectures").empty()) {
        throw std::invalid_argument("glm5_next: architectures must be a non-empty array");
    }

    const auto architecture = root.at("architectures").at(0).get<std::string>();
    if (architecture != "Glm5NextForConditionalGeneration") {
        throw std::invalid_argument("glm5_next: unexpected architecture " + architecture);
    }
    if (!root.contains("text_config") || !root.at("text_config").is_object()) {
        throw std::invalid_argument("glm5_next: text_config must be an object");
    }

    const auto &text = root.at("text_config");
    if (text.value("model_type", "") != "glm5_next_text") {
        throw std::invalid_argument("glm5_next: text_config.model_type must be glm5_next_text");
    }

    TextLayout layout{
        architecture,
        get_size(text, "hidden_size"),
        get_size(text, "num_hidden_layers"),
        get_size(text, "n_routed_experts"),
        get_size(text, "num_experts_per_tok"),
        {},
        {},
        {},
        {},
    };
    if (layout.hidden_size == 0 || layout.num_hidden_layers == 0 || layout.num_experts == 0) {
        throw std::invalid_argument("glm5_next: model dimensions and expert count must be positive");
    }
    if (layout.num_experts_per_tok == 0
        || layout.num_experts_per_tok > layout.num_experts) {
        throw std::invalid_argument("glm5_next: num_experts_per_tok is outside the expert range");
    }

    if (!text.contains("layer_types") || !text.at("layer_types").is_array()
        || text.at("layer_types").size() != layout.num_hidden_layers) {
        throw std::invalid_argument("glm5_next: layer_types must cover every layer");
    }
    if (!text.contains("mlp_layer_types") || !text.at("mlp_layer_types").is_array()
        || text.at("mlp_layer_types").size() != layout.num_hidden_layers) {
        throw std::invalid_argument("glm5_next: mlp_layer_types must cover every layer");
    }

    for (std::size_t index = 0; index < layout.num_hidden_layers; ++index) {
        const auto attention_type = text.at("layer_types").at(index).get<std::string>();
        if (attention_type == "linear_attention") {
            layout.kda_layers.push_back(index);
        } else if (attention_type == "deepseek_sparse_attention"
                   || attention_type == "indexed_attention"
                   || attention_type == "full_attention") {
            layout.dsa_layers.push_back(index);
        } else {
            throw std::invalid_argument(
                "glm5_next: unknown layer_types value at layer " + std::to_string(index));
        }

        const auto mlp_type = text.at("mlp_layer_types").at(index).get<std::string>();
        if (mlp_type == "dense") {
            layout.dense_layers.push_back(index);
        } else if (mlp_type == "sparse") {
            layout.moe_layers.push_back(index);
        } else {
            throw std::invalid_argument(
                "glm5_next: unknown mlp_layer_types value at layer " + std::to_string(index));
        }
    }

    if (!text.contains("linear_attn_config") || !text.at("linear_attn_config").is_object()) {
        throw std::invalid_argument("glm5_next: linear_attn_config must be an object");
    }
    const auto &linear = text.at("linear_attn_config");
    if (get_layer_indices(linear, "kda_layers", layout.num_hidden_layers) != layout.kda_layers) {
        throw std::invalid_argument("glm5_next: linear_attn_config.kda_layers disagrees with layer_types");
    }

    const json *full_attention = nullptr;
    if (linear.contains("full_attn_layers")) {
        full_attention = &linear;
    } else if (text.contains("full_attn_layers")) {
        full_attention = &text;
    } else {
        throw std::invalid_argument("glm5_next: full_attn_layers is missing");
    }
    if (get_layer_indices(*full_attention, "full_attn_layers", layout.num_hidden_layers)
        != layout.dsa_layers) {
        throw std::invalid_argument("glm5_next: full_attn_layers disagrees with layer_types");
    }

    const auto first_k_dense_replace = get_size(text, "first_k_dense_replace");
    if (first_k_dense_replace != layout.dense_layers.size()) {
        throw std::invalid_argument("glm5_next: first_k_dense_replace disagrees with dense layer count");
    }
    for (std::size_t index = 0; index < layout.dense_layers.size(); ++index) {
        if (layout.dense_layers[index] != index) {
            throw std::invalid_argument("glm5_next: dense layers must form a prefix starting at layer 0");
        }
    }

    return layout;
}

json make_target_config() {
    std::vector<std::size_t> kda_layers;
    std::vector<std::size_t> full_attn_layers;
    json layer_types = json::array();
    json mlp_layer_types = json::array();

    for (std::size_t index = 0; index < 45; ++index) {
        if (index % 4 == 3) {
            full_attn_layers.push_back(index);
            layer_types.push_back("deepseek_sparse_attention");
        } else {
            kda_layers.push_back(index);
            layer_types.push_back("linear_attention");
        }
        mlp_layer_types.push_back(index < 3 ? "dense" : "sparse");
    }

    return json{
        {"model_type", "glm5_next"},
        {"architectures", {"Glm5NextForConditionalGeneration"}},
        {"text_config",
         {{"model_type", "glm5_next_text"},
          {"hidden_size", 4096},
          {"num_hidden_layers", 45},
          {"n_routed_experts", 288},
          {"num_experts_per_tok", 8},
          {"layer_types", std::move(layer_types)},
          {"mlp_layer_types", std::move(mlp_layer_types)},
          {"linear_attn_config",
           {{"kda_layers", kda_layers}, {"full_attn_layers", full_attn_layers}}},
          {"first_k_dense_replace", 3}}},
    };
}

void check_target_layout(const TextLayout &layout) {
    const std::vector<std::size_t> expected_dsa{3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43};
    const std::vector<std::size_t> expected_dense{0, 1, 2};

    if (layout.hidden_size != 4096 || layout.num_hidden_layers != 45
        || layout.kda_layers.size() != 34 || layout.dsa_layers != expected_dsa
        || layout.dense_layers != expected_dense || layout.moe_layers.size() != 42
        || layout.moe_layers.front() != 3 || layout.moe_layers.back() != 44
        || layout.num_experts != 288 || layout.num_experts_per_tok != 8) {
        throw std::runtime_error("glm5_next: parsed structure differs from GLM-5.3-Flash");
    }
}

void print_layout(const TextLayout &layout) {
    std::cout << layout.architecture << '\n'
              << "├── hidden_size: " << layout.hidden_size << '\n'
              << "├── num_hidden_layers: " << layout.num_hidden_layers << '\n'
              << "├── KDA layers: " << layout.kda_layers.size() << '\n'
              << "├── DSA layers: " << layout.dsa_layers.size() << '\n'
              << "├── Dense layers: " << layout.dense_layers.size() << '\n'
              << "├── MoE layers: " << layout.moe_layers.size() << '\n'
              << "├── num_experts: " << layout.num_experts << '\n'
              << "└── num_experts_per_tok: " << layout.num_experts_per_tok << '\n';
}

template <typename Mutation>
void expect_rejects(json config, Mutation mutation, const std::string &name) {
    mutation(config);
    try {
        (void)parse_text_layout(config);
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("glm5_next: negative test did not fail: " + name);
}

void run_negative_tests(const json &valid_config) {
    expect_rejects(
        valid_config,
        [](json &config) { config["text_config"]["layer_types"].erase(4); },
        "missing layer type");
    expect_rejects(
        valid_config,
        [](json &config) { config["text_config"]["linear_attn_config"]["kda_layers"][2] = 3; },
        "misaligned KDA layer");
    expect_rejects(
        valid_config,
        [](json &config) { config["text_config"]["num_experts_per_tok"] = 289; },
        "invalid expert top-k");
    expect_rejects(
        valid_config,
        [](json &config) { config["text_config"]["mlp_layer_types"][0] = "unknown"; },
        "unknown MLP type");
}

} // namespace

int main(int argc, char **argv) {
    if (argc > 2) {
        std::cerr << "Usage: " << argv[0] << " [config.json]\n";
        return 2;
    }

    try {
        json config;
        if (argc == 2) {
            std::ifstream input(argv[1]);
            if (!input) {
                throw std::runtime_error("cannot open config file: " + std::string(argv[1]));
            }
            input >> config;
        } else {
            config = make_target_config();
        }

        const auto layout = parse_text_layout(config);
        check_target_layout(layout);
        print_layout(layout);
        run_negative_tests(config);
        std::cout << "glm5_next config tests passed\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "glm5_next config test failed: " << error.what() << '\n';
        return 1;
    }
}
