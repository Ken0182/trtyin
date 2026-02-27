#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace explainer::model {

using Matrix = std::vector<std::vector<float>>;

struct TransformerConfig {
  int vocab_size = 512;
  int max_seq_len = 64;
  int d_model = 64;
  int n_heads = 4;
  int n_layers = 2;
  int d_ff = 128;
  float init_std = 0.08f;
};

struct LayerTrace {
  std::vector<Matrix> attention_weights;  // [head][token_i][token_j]
  Matrix attention_out;                   // [token][d_model]
  Matrix mlp_out;                         // [token][d_model]
  Matrix residual_after_attention;        // [token][d_model]
  Matrix residual_after_mlp;              // [token][d_model]
};

struct ForwardTrace {
  std::vector<int> token_ids;
  Matrix token_embeddings;              // [token][d_model] = token + position
  Matrix token_embedding_component;     // [token][d_model]
  Matrix positional_embedding_component;  // [token][d_model]
  std::vector<float> token_embedding_norms;     // [token]
  std::vector<float> positional_embedding_norms; // [token]
  std::vector<LayerTrace> layers;
  std::vector<float> final_hidden;  // [d_model]
  std::vector<float> logits;        // [vocab]
  std::vector<float> probs;         // [vocab]
};

struct ToyModelInit {
  TransformerConfig config;
  uint32_t seed = 1337;
};

ToyModelInit LoadToyModelInitFromJson(const std::string& path, const ToyModelInit& fallback = {});

class ToyTransformer {
 public:
  ToyTransformer(const TransformerConfig& config, uint32_t seed);

  const TransformerConfig& config() const { return config_; }

  ForwardTrace ForwardWithTrace(const std::vector<int>& token_ids) const;
  std::vector<float> PredictNextTokenProbs(const std::vector<int>& token_ids,
                                           float temperature = 1.0f) const;

 private:
  struct LayerWeights {
    std::vector<float> ln1_gain;
    std::vector<float> ln1_bias;
    std::vector<float> ln2_gain;
    std::vector<float> ln2_bias;

    std::vector<float> wq;
    std::vector<float> wk;
    std::vector<float> wv;
    std::vector<float> wo;

    std::vector<float> w1;
    std::vector<float> b1;
    std::vector<float> w2;
    std::vector<float> b2;
  };

  TransformerConfig config_;
  uint32_t seed_ = 0;

  std::vector<float> token_embedding_;      // [vocab][d_model]
  std::vector<float> positional_embedding_; // [max_seq_len][d_model]
  std::vector<LayerWeights> layers_;
  std::vector<float> ln_f_gain_;
  std::vector<float> ln_f_bias_;
  std::vector<float> final_linear_;  // [d_model][vocab]
  std::vector<float> final_bias_;    // [vocab]
};

}  // namespace explainer::model
