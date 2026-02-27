#include "model/ToyTransformer.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <regex>
#include <sstream>

namespace explainer::model {
namespace {

constexpr float kLayerNormEps = 1e-5f;

Matrix MakeMatrix(int rows, int cols, float fill = 0.0f) {
  return Matrix(rows, std::vector<float>(cols, fill));
}

std::vector<float> Softmax(const std::vector<float>& logits) {
  if (logits.empty()) {
    return {};
  }

  float max_value = -std::numeric_limits<float>::infinity();
  int argmax_idx = 0;
  bool saw_finite = false;
  for (size_t i = 0; i < logits.size(); ++i) {
    if (std::isfinite(logits[i]) && logits[i] > max_value) {
      max_value = logits[i];
      argmax_idx = static_cast<int>(i);
      saw_finite = true;
    }
  }

  std::vector<float> exps(logits.size(), 0.0f);
  if (!saw_finite) {
    exps[argmax_idx] = 1.0f;
    return exps;
  }

  float sum = 0.0f;
  for (size_t i = 0; i < logits.size(); ++i) {
    if (!std::isfinite(logits[i])) {
      continue;
    }
    const float shifted = std::clamp(logits[i] - max_value, -80.0f, 80.0f);
    exps[i] = std::exp(shifted);
    sum += exps[i];
  }

  if (!std::isfinite(sum) || sum <= 0.0f) {
    std::fill(exps.begin(), exps.end(), 0.0f);
    exps[argmax_idx] = 1.0f;
    return exps;
  }

  for (float& v : exps) {
    v /= sum;
    if (!std::isfinite(v)) {
      std::fill(exps.begin(), exps.end(), 0.0f);
      exps[argmax_idx] = 1.0f;
      return exps;
    }
  }
  return exps;
}

float Gelu(float x) {
  constexpr float kA = std::sqrt(2.0f / 3.1415926535f);
  return 0.5f * x * (1.0f + std::tanh(kA * (x + 0.044715f * x * x * x)));
}

float DotSegment(const std::vector<float>& a, int a_offset,
                 const std::vector<float>& b, int b_offset,
                 int count) {
  float out = 0.0f;
  for (int i = 0; i < count; ++i) {
    out += a[a_offset + i] * b[b_offset + i];
  }
  return out;
}

Matrix MatMul(const Matrix& input, const std::vector<float>& weight, int in_dim, int out_dim) {
  Matrix out = MakeMatrix(static_cast<int>(input.size()), out_dim, 0.0f);
  for (size_t r = 0; r < input.size(); ++r) {
    for (int k = 0; k < in_dim; ++k) {
      const float x = input[r][k];
      const int w_offset = k * out_dim;
      for (int c = 0; c < out_dim; ++c) {
        out[r][c] += x * weight[w_offset + c];
      }
    }
  }
  return out;
}

void AddBiasInPlace(Matrix& input, const std::vector<float>& bias) {
  for (auto& row : input) {
    for (size_t i = 0; i < row.size(); ++i) {
      row[i] += bias[i];
    }
  }
}

void AddInPlace(Matrix& base, const Matrix& delta) {
  for (size_t r = 0; r < base.size(); ++r) {
    for (size_t c = 0; c < base[r].size(); ++c) {
      base[r][c] += delta[r][c];
    }
  }
}

Matrix LayerNorm(const Matrix& input, const std::vector<float>& gain, const std::vector<float>& bias) {
  Matrix out = input;
  const int d = static_cast<int>(gain.size());

  for (size_t r = 0; r < input.size(); ++r) {
    float mean = std::accumulate(input[r].begin(), input[r].end(), 0.0f) / static_cast<float>(d);
    float variance = 0.0f;
    for (float v : input[r]) {
      const float centered = v - mean;
      variance += centered * centered;
    }
    variance /= static_cast<float>(d);
    const float inv_std = 1.0f / std::sqrt(variance + kLayerNormEps);

    for (int c = 0; c < d; ++c) {
      out[r][c] = (input[r][c] - mean) * inv_std * gain[c] + bias[c];
    }
  }

  return out;
}

int ExtractInt(const std::string& text, const std::string& key, int fallback) {
  std::regex pattern("\"" + key + "\"\\s*:\\s*([0-9]+)");
  std::smatch match;
  if (!std::regex_search(text, match, pattern)) {
    return fallback;
  }
  return std::stoi(match[1].str());
}

float ExtractFloat(const std::string& text, const std::string& key, float fallback) {
  std::regex pattern("\"" + key + "\"\\s*:\\s*([-+]?[0-9]*\\.?[0-9]+)");
  std::smatch match;
  if (!std::regex_search(text, match, pattern)) {
    return fallback;
  }
  return std::stof(match[1].str());
}

}  // namespace

ToyModelInit LoadToyModelInitFromJson(const std::string& path, const ToyModelInit& fallback) {
  std::ifstream file(path);
  if (!file) {
    return fallback;
  }

  std::stringstream buffer;
  buffer << file.rdbuf();
  const std::string json = buffer.str();

  ToyModelInit out = fallback;
  out.seed = static_cast<uint32_t>(ExtractInt(json, "seed", static_cast<int>(fallback.seed)));
  out.config.vocab_size = ExtractInt(json, "vocab_size", fallback.config.vocab_size);
  out.config.max_seq_len = ExtractInt(json, "max_seq_len", fallback.config.max_seq_len);
  out.config.d_model = ExtractInt(json, "d_model", fallback.config.d_model);
  out.config.n_heads = ExtractInt(json, "heads", fallback.config.n_heads);
  out.config.n_layers = ExtractInt(json, "layers", fallback.config.n_layers);
  out.config.d_ff = ExtractInt(json, "d_ff", fallback.config.d_ff);
  out.config.init_std = ExtractFloat(json, "init_std", fallback.config.init_std);
  return out;
}

ToyTransformer::ToyTransformer(const TransformerConfig& config, uint32_t seed)
    : config_(config), seed_(seed) {
  config_.vocab_size = std::max(config_.vocab_size, 64);
  config_.max_seq_len = std::max(config_.max_seq_len, 8);
  config_.d_model = std::max(config_.d_model, 16);
  config_.n_heads = std::max(config_.n_heads, 1);
  config_.n_layers = std::max(config_.n_layers, 1);
  config_.d_ff = std::max(config_.d_ff, config_.d_model);

  if (config_.d_model % config_.n_heads != 0) {
    config_.d_model -= (config_.d_model % config_.n_heads);
  }

  std::mt19937 rng(seed_);
  std::normal_distribution<float> dist(0.0f, config_.init_std);
  auto random_fill = [&](std::vector<float>& dst) {
    for (float& value : dst) {
      value = dist(rng);
    }
  };

  token_embedding_.resize(config_.vocab_size * config_.d_model);
  positional_embedding_.resize(config_.max_seq_len * config_.d_model);
  random_fill(token_embedding_);
  random_fill(positional_embedding_);

  layers_.resize(config_.n_layers);
  for (LayerWeights& layer : layers_) {
    layer.ln1_gain.assign(config_.d_model, 1.0f);
    layer.ln1_bias.assign(config_.d_model, 0.0f);
    layer.ln2_gain.assign(config_.d_model, 1.0f);
    layer.ln2_bias.assign(config_.d_model, 0.0f);

    layer.wq.resize(config_.d_model * config_.d_model);
    layer.wk.resize(config_.d_model * config_.d_model);
    layer.wv.resize(config_.d_model * config_.d_model);
    layer.wo.resize(config_.d_model * config_.d_model);
    random_fill(layer.wq);
    random_fill(layer.wk);
    random_fill(layer.wv);
    random_fill(layer.wo);

    layer.w1.resize(config_.d_model * config_.d_ff);
    layer.b1.assign(config_.d_ff, 0.0f);
    layer.w2.resize(config_.d_ff * config_.d_model);
    layer.b2.assign(config_.d_model, 0.0f);
    random_fill(layer.w1);
    random_fill(layer.w2);
  }

  ln_f_gain_.assign(config_.d_model, 1.0f);
  ln_f_bias_.assign(config_.d_model, 0.0f);
  final_linear_.resize(config_.d_model * config_.vocab_size);
  final_bias_.assign(config_.vocab_size, 0.0f);
  random_fill(final_linear_);
}

ForwardTrace ToyTransformer::ForwardWithTrace(const std::vector<int>& token_ids) const {
  std::vector<int> clipped = token_ids;
  if (clipped.empty()) {
    clipped.push_back(0);
  }
  if (static_cast<int>(clipped.size()) > config_.max_seq_len) {
    clipped.erase(clipped.begin(),
                 clipped.begin() + (static_cast<int>(clipped.size()) - config_.max_seq_len));
  }

  ForwardTrace trace;
  trace.token_ids = clipped;
  const int t_count = static_cast<int>(clipped.size());
  const int d_model = config_.d_model;
  const int n_heads = config_.n_heads;
  const int head_dim = d_model / n_heads;

  Matrix x = MakeMatrix(t_count, d_model, 0.0f);
  trace.token_embedding_component = MakeMatrix(t_count, d_model, 0.0f);
  trace.positional_embedding_component = MakeMatrix(t_count, d_model, 0.0f);
  trace.token_embedding_norms.assign(t_count, 0.0f);
  trace.positional_embedding_norms.assign(t_count, 0.0f);
  for (int t = 0; t < t_count; ++t) {
    const int safe_id = std::clamp(clipped[t], 0, config_.vocab_size - 1);
    float token_sq = 0.0f;
    float pos_sq = 0.0f;
    for (int d = 0; d < d_model; ++d) {
      const float token = token_embedding_[safe_id * d_model + d];
      const float pos = positional_embedding_[t * d_model + d];
      trace.token_embedding_component[t][d] = token;
      trace.positional_embedding_component[t][d] = pos;
      x[t][d] = token + pos;
      token_sq += token * token;
      pos_sq += pos * pos;
    }
    trace.token_embedding_norms[t] = std::sqrt(token_sq / static_cast<float>(d_model));
    trace.positional_embedding_norms[t] = std::sqrt(pos_sq / static_cast<float>(d_model));
  }
  trace.token_embeddings = x;

  trace.layers.reserve(layers_.size());
  for (size_t layer_idx = 0; layer_idx < layers_.size(); ++layer_idx) {
    const LayerWeights& w = layers_[layer_idx];
    LayerTrace layer_trace;

    Matrix ln1 = LayerNorm(x, w.ln1_gain, w.ln1_bias);
    Matrix q = MatMul(ln1, w.wq, d_model, d_model);
    Matrix k = MatMul(ln1, w.wk, d_model, d_model);
    Matrix v = MatMul(ln1, w.wv, d_model, d_model);

    Matrix attn_concat = MakeMatrix(t_count, d_model, 0.0f);
    layer_trace.attention_weights.resize(n_heads, MakeMatrix(t_count, t_count, 0.0f));

    for (int head = 0; head < n_heads; ++head) {
      const int offset = head * head_dim;
      for (int i = 0; i < t_count; ++i) {
        std::vector<float> scores(t_count, -1.0e9f);
        for (int j = 0; j <= i; ++j) {
          const float dot = DotSegment(q[i], offset, k[j], offset, head_dim);
          scores[j] = dot / std::sqrt(static_cast<float>(head_dim));
        }

        const std::vector<float> probs = Softmax(scores);
        for (int j = 0; j < t_count; ++j) {
          layer_trace.attention_weights[head][i][j] = probs[j];
        }

        for (int d = 0; d < head_dim; ++d) {
          float weighted_value = 0.0f;
          for (int j = 0; j < t_count; ++j) {
            weighted_value += probs[j] * v[j][offset + d];
          }
          attn_concat[i][offset + d] = weighted_value;
        }
      }
    }

    Matrix attention_out = MatMul(attn_concat, w.wo, d_model, d_model);
    Matrix residual_after_attention = x;
    AddInPlace(residual_after_attention, attention_out);

    Matrix ln2 = LayerNorm(residual_after_attention, w.ln2_gain, w.ln2_bias);
    Matrix ff1 = MatMul(ln2, w.w1, d_model, config_.d_ff);
    AddBiasInPlace(ff1, w.b1);
    for (auto& row : ff1) {
      for (float& value : row) {
        value = Gelu(value);
      }
    }

    Matrix mlp_out = MatMul(ff1, w.w2, config_.d_ff, d_model);
    AddBiasInPlace(mlp_out, w.b2);

    Matrix residual_after_mlp = residual_after_attention;
    AddInPlace(residual_after_mlp, mlp_out);

    layer_trace.attention_out = attention_out;
    layer_trace.mlp_out = mlp_out;
    layer_trace.residual_after_attention = residual_after_attention;
    layer_trace.residual_after_mlp = residual_after_mlp;
    trace.layers.push_back(layer_trace);

    x = residual_after_mlp;
  }

  const Matrix final_norm = LayerNorm(x, ln_f_gain_, ln_f_bias_);
  trace.final_hidden = final_norm.back();

  trace.logits.assign(config_.vocab_size, 0.0f);
  for (int v_id = 0; v_id < config_.vocab_size; ++v_id) {
    float sum = final_bias_[v_id];
    for (int d = 0; d < d_model; ++d) {
      sum += trace.final_hidden[d] * final_linear_[d * config_.vocab_size + v_id];
    }
    trace.logits[v_id] = sum;
  }
  trace.probs = Softmax(trace.logits);

  return trace;
}

std::vector<float> ToyTransformer::PredictNextTokenProbs(const std::vector<int>& token_ids,
                                                         float temperature) const {
  float clamped_temperature = temperature;
  if (!std::isfinite(clamped_temperature)) {
    clamped_temperature = 1.0f;
  }
  clamped_temperature = std::max(0.05f, clamped_temperature);
  ForwardTrace trace = ForwardWithTrace(token_ids);

  std::vector<float> scaled_logits = trace.logits;
  for (float& logit : scaled_logits) {
    if (!std::isfinite(logit)) {
      logit = 0.0f;
    }
    logit /= clamped_temperature;
  }
  return Softmax(scaled_logits);
}

}  // namespace explainer::model
