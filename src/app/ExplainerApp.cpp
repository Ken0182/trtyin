#include "app/ExplainerApp.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <sstream>
#include <string>

#include <imgui.h>
#include <rlImGui.h>

namespace explainer::app {
namespace {

std::string ToShortFloat(float value, int precision = 4) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.*f", precision, value);
  return buffer;
}

ImVec4 TokenClassImColor(model::TokenClass token_class) {
  switch (token_class) {
    case model::TokenClass::kSpecial:
      return ImVec4(0.82f, 0.60f, 1.0f, 1.0f);
    case model::TokenClass::kWord:
      return ImVec4(0.38f, 0.70f, 1.0f, 1.0f);
    case model::TokenClass::kNumber:
      return ImVec4(0.36f, 0.86f, 0.58f, 1.0f);
    case model::TokenClass::kPunctuation:
      return ImVec4(1.0f, 0.76f, 0.36f, 1.0f);
    case model::TokenClass::kUnknown:
      return ImVec4(0.98f, 0.44f, 0.44f, 1.0f);
  }
  return ImVec4(0.98f, 0.44f, 0.44f, 1.0f);
}

int Argmax(const std::vector<float>& values) {
  if (values.empty()) {
    return 0;
  }
  int best = 0;
  float best_value = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < static_cast<int>(values.size()); ++i) {
    if (std::isfinite(values[i]) && values[i] > best_value) {
      best_value = values[i];
      best = i;
    }
  }
  return best;
}

}  // namespace

ExplainerApp::ExplainerApp()
    : init_(model::LoadToyModelInitFromJson("data/toy_weights.json", {})),
      tokenizer_(init_.config.vocab_size),
      transformer_(init_.config, init_.seed),
      rng_(init_.seed) {
  const std::string default_prompt = "Explain how attention moves information between tokens.";
  std::snprintf(prompt_buffer_.data(), prompt_buffer_.size(), "%s", default_prompt.c_str());
  std::snprintf(tokenizer_editor_buffer_.data(), tokenizer_editor_buffer_.size(), "%s", default_prompt.c_str());

  strategy_params_.temperature = 1.0f;
  strategy_params_.top_k = 5;
  strategy_params_.top_p = 0.9f;
  strategy_params_.beam_width = 3;
  strategy_params_.branch_factor = 4;
  strategy_params_.max_depth = 24;
  strategy_params_.max_nodes = 1600;

  tokenizer_.SetOptions(tokenizer_options_);
  head_gates_.assign(transformer_.config().n_heads, 1.0f);

  RefreshTraceAndTree();
}

void ExplainerApp::Run() {
  SetConfigFlags(FLAG_WINDOW_RESIZABLE | FLAG_MSAA_4X_HINT);
  InitWindow(1560, 980, "Transformer Inference Explainer");
  SetTargetFPS(60);

  rlImGuiSetup(true);

  while (!WindowShouldClose()) {
    const float dt = GetFrameTime();

    const float left_panel_w = 355.0f;
    const float bottom_panel_h = 265.0f;
    Rectangle canvas{
        left_panel_w + 12.0f,
        10.0f,
        static_cast<float>(GetScreenWidth()) - left_panel_w - 22.0f,
        static_cast<float>(GetScreenHeight()) - bottom_panel_h - 20.0f,
    };
    if (canvas.width < 240.0f) {
      canvas.width = 240.0f;
    }
    if (canvas.height < 200.0f) {
      canvas.height = 200.0f;
    }

    BeginDrawing();
    ClearBackground({16, 18, 26, 255});

    DrawVisuals(canvas, dt);

    rlImGuiBegin();
    DrawUi(canvas);
    rlImGuiEnd();

    EndDrawing();
  }

  rlImGuiShutdown();
  CloseWindow();
}

void ExplainerApp::RefreshTraceAndTree() {
  tokenizer_.SetOptions(tokenizer_options_);
  std::string prompt = prompt_buffer_.data();
  if (prompt.empty()) {
    prompt = "<empty>";
  }

  prompt_ids_ = tokenizer_.Encode(prompt, true, false);
  trace_ = transformer_.ForwardWithTrace(prompt_ids_);

  selected_layer_ = std::clamp(selected_layer_, 0, transformer_.config().n_layers - 1);
  selected_head_ = std::clamp(selected_head_, 0, transformer_.config().n_heads - 1);
  if (static_cast<int>(head_gates_.size()) != transformer_.config().n_heads) {
    head_gates_.assign(transformer_.config().n_heads, 1.0f);
  }
  RebuildPromptTokenViews(prompt);
  if (static_cast<int>(token_x_offsets_.size()) != static_cast<int>(token_views_.size())) {
    token_x_offsets_.assign(token_views_.size(), 0.0f);
  }

  decode_tree_.Reset(trace_.token_ids);
  selected_tree_node_ = decode_tree_.root_id();
  hovered_tree_node_ = -1;
  tree_renderer_.ResetCamera();

  const int stage_count = static_cast<int>(BuildStages().size());
  walkthrough_stage_idx_ = std::clamp(walkthrough_stage_idx_, 0, std::max(0, stage_count - 1));
}

std::vector<ExplainerApp::Stage> ExplainerApp::BuildStages() const {
  std::vector<Stage> stages;
  stages.push_back(Stage{StageKind::kTokenize, -1});
  stages.push_back(Stage{StageKind::kEmbed, -1});
  for (int layer = 0; layer < transformer_.config().n_layers; ++layer) {
    stages.push_back(Stage{StageKind::kAttention, layer});
    stages.push_back(Stage{StageKind::kMlp, layer});
  }
  stages.push_back(Stage{StageKind::kLogits, -1});
  stages.push_back(Stage{StageKind::kDecode, -1});
  return stages;
}

std::string ExplainerApp::StageTitle(const Stage& stage) const {
  switch (stage.kind) {
    case StageKind::kTokenize:
      return "Tokenization";
    case StageKind::kEmbed:
      return "Embeddings";
    case StageKind::kAttention:
      return "Layer " + std::to_string(stage.layer + 1) + " attention";
    case StageKind::kMlp:
      return "Layer " + std::to_string(stage.layer + 1) + " MLP";
    case StageKind::kLogits:
      return "Logits and probability distribution";
    case StageKind::kDecode:
      return "Decoding strategy";
  }
  return "Stage";
}

std::string ExplainerApp::StageCaption(const Stage& stage) const {
  switch (stage.kind) {
    case StageKind::kTokenize:
      return "Student view: the tokenizer scans the prompt left-to-right, records token spans, and assigns each piece a class "
             "(special/word/number/punctuation/unknown) before converting to IDs.";
    case StageKind::kEmbed:
      return "Each token receives TWO vectors: token meaning + position index. These vectors are added to form the first residual "
             "stream state. Compare their separate norms to see which signal dominates.";
    case StageKind::kAttention:
      return "For every token, the model computes query/key/value vectors. Causal masking blocks the future; attention weights decide "
             "which earlier tokens contribute to the next representation.";
    case StageKind::kMlp:
      return "The MLP is a per-token nonlinear transform that enriches features (no token mixing here), then adds back through residual.";
    case StageKind::kLogits:
      return "The final hidden vector projects to logits over vocabulary. Stable softmax turns logits into next-token probabilities.";
    case StageKind::kDecode:
      return "Decoding strategy picks candidate tokens from the distribution (greedy/top-k/top-p/top-k+nucleus/beam), tracking scores "
             "and pruning decisions.";
  }
  return "";
}

void ExplainerApp::RebuildPromptTokenViews(const std::string& prompt_text) {
  const std::vector<model::TokenSpan> spans = tokenizer_.TokenizeWithSpans(prompt_text);

  std::vector<viz::AttentionTokenView> full_views;
  full_views.reserve(prompt_ids_.size());

  size_t span_index = 0;
  for (int token_id : prompt_ids_) {
    viz::AttentionTokenView view;
    view.text = tokenizer_.IdToToken(token_id);
    view.token_class = tokenizer_.ClassifyTokenId(token_id);

    const bool is_special = (token_id == tokenizer_.bos_id() || token_id == tokenizer_.eos_id() ||
                             token_id == tokenizer_.pad_id());
    if (!is_special && span_index < spans.size()) {
      view.text = spans[span_index].text;
      view.span_start = spans[span_index].start;
      view.span_end = spans[span_index].end;
      view.token_class = (token_id == tokenizer_.unk_id()) ? model::TokenClass::kUnknown : spans[span_index].token_class;
      ++span_index;
    }
    full_views.push_back(view);
  }

  token_views_ = full_views;
  if (token_views_.size() > trace_.token_ids.size()) {
    const size_t drop = token_views_.size() - trace_.token_ids.size();
    token_views_.erase(token_views_.begin(), token_views_.begin() + static_cast<std::ptrdiff_t>(drop));
  } else if (token_views_.size() < trace_.token_ids.size()) {
    while (token_views_.size() < trace_.token_ids.size()) {
      viz::AttentionTokenView filler;
      filler.text = tokenizer_.IdToToken(trace_.token_ids[trace_.token_ids.size() - token_views_.size() - 1]);
      filler.token_class = tokenizer_.ClassifyTokenText(filler.text);
      token_views_.insert(token_views_.begin(), filler);
    }
  }

  for (size_t i = 0; i < token_views_.size() && i < trace_.token_ids.size(); ++i) {
    const int id = trace_.token_ids[i];
    if (id == tokenizer_.unk_id()) {
      token_views_[i].token_class = model::TokenClass::kUnknown;
    }
    if (token_views_[i].text.empty()) {
      token_views_[i].text = tokenizer_.IdToToken(id);
    }
  }
}

std::vector<viz::AttentionTokenView> ExplainerApp::TraceTokens() const {
  if (!token_views_.empty()) {
    return token_views_;
  }
  std::vector<viz::AttentionTokenView> fallback;
  fallback.reserve(trace_.token_ids.size());
  for (int token_id : trace_.token_ids) {
    viz::AttentionTokenView view;
    view.text = tokenizer_.IdToToken(token_id);
    view.token_class = tokenizer_.ClassifyTokenId(token_id);
    fallback.push_back(view);
  }
  return fallback;
}

model::Matrix ExplainerApp::CurrentAttentionMatrix() const {
  if (trace_.layers.empty()) {
    return {};
  }
  const int layer = std::clamp(selected_layer_, 0, static_cast<int>(trace_.layers.size()) - 1);
  const auto& layer_trace = trace_.layers[layer];
  if (layer_trace.attention_weights.empty()) {
    return {};
  }

  const int token_count = static_cast<int>(trace_.token_ids.size());
  const int n_heads = static_cast<int>(layer_trace.attention_weights.size());
  std::vector<float> gates(n_heads, 1.0f);
  for (int h = 0; h < n_heads; ++h) {
    if (h < static_cast<int>(head_gates_.size()) && std::isfinite(head_gates_[h])) {
      gates[h] = std::clamp(head_gates_[h], 0.0f, 3.0f);
    }
  }

  model::Matrix matrix(token_count, std::vector<float>(token_count, 0.0f));
  if (!aggregate_heads_) {
    const int head = std::clamp(selected_head_, 0, static_cast<int>(layer_trace.attention_weights.size()) - 1);
    const float gate = gates[head];
    for (int i = 0; i < token_count; ++i) {
      for (int j = 0; j < token_count; ++j) {
        matrix[i][j] = layer_trace.attention_weights[head][i][j] * gate;
      }
    }
    return ApplyAttentionPlayground(matrix);
  }

  float gate_sum = 0.0f;
  for (float gate : gates) {
    gate_sum += gate;
  }
  if (gate_sum <= 1.0e-6f) {
    gate_sum = static_cast<float>(n_heads);
    std::fill(gates.begin(), gates.end(), 1.0f);
  }

  for (int h = 0; h < n_heads; ++h) {
    const model::Matrix& head_matrix = layer_trace.attention_weights[h];
    const float gate = gates[h];
    for (int i = 0; i < token_count; ++i) {
      for (int j = 0; j < token_count; ++j) {
        matrix[i][j] += head_matrix[i][j] * gate;
      }
    }
  }

  for (int i = 0; i < token_count; ++i) {
    for (int j = 0; j < token_count; ++j) {
      matrix[i][j] /= gate_sum;
    }
  }
  return ApplyAttentionPlayground(matrix);
}

model::Matrix ExplainerApp::ApplyAttentionPlayground(model::Matrix matrix) const {
  if (matrix.empty()) {
    return matrix;
  }

  const int token_count = static_cast<int>(matrix.size());
  const int window = std::max(0, attention_window_mask_);
  const float distance_bias = std::clamp(attention_distance_bias_, -2.5f, 2.5f);

  for (int i = 0; i < token_count; ++i) {
    if (i >= static_cast<int>(matrix.size())) {
      break;
    }
    const int row_size = static_cast<int>(matrix[i].size());
    int fallback = std::clamp(i, 0, std::max(0, row_size - 1));
    if (row_size > 0) {
      fallback = std::clamp(Argmax(matrix[i]), 0, row_size - 1);
    }

    float sum = 0.0f;
    for (int j = 0; j < row_size; ++j) {
      float value = matrix[i][j];
      if (!std::isfinite(value) || value < 0.0f) {
        value = 0.0f;
      }

      if (j > i) {
        value = 0.0f;
      }
      if (window > 0 && (i - j) > window) {
        value = 0.0f;
      }
      if (value > 0.0f && std::abs(distance_bias) > 1.0e-5f) {
        const float distance = static_cast<float>(i - j);
        const float factor = std::exp(-distance_bias * distance);
        if (std::isfinite(factor) && factor > 0.0f) {
          value *= factor;
        }
      }

      matrix[i][j] = value;
      sum += value;
    }

    if (!std::isfinite(sum) || sum <= 1.0e-12f) {
      std::fill(matrix[i].begin(), matrix[i].end(), 0.0f);
      if (!matrix[i].empty()) {
        matrix[i][fallback] = 1.0f;
      }
      continue;
    }

    for (float& value : matrix[i]) {
      value /= sum;
      if (!std::isfinite(value)) {
        std::fill(matrix[i].begin(), matrix[i].end(), 0.0f);
        matrix[i][fallback] = 1.0f;
        break;
      }
    }
  }
  return matrix;
}

std::vector<float> ExplainerApp::ResidualNormSnapshot() const {
  if (trace_.token_ids.empty()) {
    return {};
  }

  const std::vector<Stage> stages = BuildStages();
  const Stage stage = stages[std::clamp(walkthrough_stage_idx_, 0, static_cast<int>(stages.size()) - 1)];

  const model::Matrix* matrix = &trace_.token_embeddings;
  if (!trace_.layers.empty()) {
    if (stage.kind == StageKind::kAttention && stage.layer >= 0 &&
        stage.layer < static_cast<int>(trace_.layers.size())) {
      matrix = &trace_.layers[stage.layer].residual_after_attention;
    } else if ((stage.kind == StageKind::kMlp || stage.kind == StageKind::kLogits ||
                stage.kind == StageKind::kDecode) &&
               stage.layer >= 0 && stage.layer < static_cast<int>(trace_.layers.size())) {
      matrix = &trace_.layers[stage.layer].residual_after_mlp;
    } else if (stage.kind == StageKind::kLogits || stage.kind == StageKind::kDecode) {
      matrix = &trace_.layers.back().residual_after_mlp;
    }
  }

  std::vector<float> norms;
  norms.reserve(matrix->size());
  for (const auto& row : *matrix) {
    float sum = 0.0f;
    for (float value : row) {
      sum += value * value;
    }
    norms.push_back(std::sqrt(sum / std::max(1.0f, static_cast<float>(row.size()))));
  }
  return norms;
}

std::vector<std::pair<int, float>> ExplainerApp::TopNDistribution(int n) const {
  std::vector<std::pair<int, float>> pairs;
  pairs.reserve(trace_.probs.size());
  for (int i = 0; i < static_cast<int>(trace_.probs.size()); ++i) {
    float safe = trace_.probs[i];
    if (!std::isfinite(safe) || safe < 0.0f) {
      safe = 0.0f;
    }
    pairs.push_back({i, safe});
  }
  std::partial_sort(pairs.begin(),
                    pairs.begin() + std::min(n, static_cast<int>(pairs.size())),
                    pairs.end(),
                    [](const auto& a, const auto& b) { return a.second > b.second; });
  if (static_cast<int>(pairs.size()) > n) {
    pairs.resize(n);
  }
  return pairs;
}

void ExplainerApp::DrawVisuals(const Rectangle& canvas, float dt) {
  if (current_tab_ == Tab::kDecodingTree) {
    const viz::TreeRenderOptions tree_options{show_tree_layout_debug_, show_tree_coordinates_};
    const viz::TreeRenderResult result =
        tree_renderer_.Draw(canvas, decode_tree_, tokenizer_, selected_tree_node_, dt, tree_options);
    if (result.clicked_node >= 0) {
      selected_tree_node_ = result.clicked_node;
    }
    hovered_tree_node_ = result.hovered_node;
    return;
  }

  model::Matrix attention = CurrentAttentionMatrix();
  const std::vector<viz::AttentionTokenView> tokens = TraceTokens();
  if (static_cast<int>(token_x_offsets_.size()) != static_cast<int>(tokens.size())) {
    token_x_offsets_.assign(tokens.size(), 0.0f);
  }
  const std::vector<Stage> stages = BuildStages();
  const Stage stage = stages[std::clamp(walkthrough_stage_idx_, 0, static_cast<int>(stages.size()) - 1)];

  if (current_tab_ == Tab::kWalkthrough) {
    if (stage.kind == StageKind::kAttention && stage.layer >= 0) {
      selected_layer_ = stage.layer;
    }
    if (stage.kind == StageKind::kTokenize && !tokens.empty()) {
      attention.assign(tokens.size(), std::vector<float>(tokens.size(), 0.0f));
      for (size_t i = 0; i < tokens.size(); ++i) {
        attention[i][i] = 1.0f;
      }
    }
  }

  const bool show_embedding_split =
      show_embedding_split_toggle_ || (current_tab_ == Tab::kWalkthrough && stage.kind == StageKind::kEmbed);
  const viz::AttentionRenderConfig render_cfg{
      show_heatmap_,
      show_token_spans_,
      enable_token_drag_,
      show_embedding_split,
  };
  const viz::EmbeddingLinkData embedding_data{
      &trace_.token_embedding_norms,
      &trace_.positional_embedding_norms,
  };
  const viz::AttentionRenderResult result =
      attention_renderer_.Draw(canvas, tokens, attention, selected_token_, &token_x_offsets_, render_cfg, embedding_data);
  hovered_token_ = result.hovered_token;
  if (result.clicked_token >= 0) {
    selected_token_ = result.clicked_token;
  }
}

void ExplainerApp::DrawUi(const Rectangle& canvas) {
  DrawControlsPanel(canvas);
  DrawDetailsPanel(canvas);
}

void ExplainerApp::DrawControlsPanel(const Rectangle& canvas) {
  (void)canvas;
  ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_Always);
  ImGui::SetNextWindowSize(ImVec2(345.0f, static_cast<float>(GetScreenHeight()) - 20.0f), ImGuiCond_Always);
  ImGuiWindowFlags window_flags = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove;
  ImGui::Begin("Controls", nullptr, window_flags);

  ImGui::Text("Transformer Inference Explainer");
  ImGui::TextDisabled("Toy GPT-style forward pass (inference only)");
  ImGui::Separator();

  ImGui::Text("Prompt");
  ImGui::InputTextMultiline("##prompt", prompt_buffer_.data(), prompt_buffer_.size(), ImVec2(-1.0f, 84.0f));
  if (ImGui::Button("Run Prompt")) {
    RefreshTraceAndTree();
  }
  ImGui::SameLine();
  if (ImGui::Button("Reset Tree")) {
    decode_tree_.Reset(trace_.token_ids);
    selected_tree_node_ = decode_tree_.root_id();
    tree_renderer_.ResetCamera();
  }
  if (ImGui::Button("Reset token layout")) {
    token_x_offsets_.assign(token_views_.size(), 0.0f);
    attention_renderer_.ResetDragState();
  }

  ImGui::Separator();
  ImGui::Text("Model: d=%d, layers=%d, heads=%d, vocab=%d",
              transformer_.config().d_model,
              transformer_.config().n_layers,
              transformer_.config().n_heads,
              transformer_.config().vocab_size);

  if (ImGui::BeginTabBar("Tabs")) {
    if (ImGui::BeginTabItem("Walkthrough")) {
      current_tab_ = Tab::kWalkthrough;

      const std::vector<Stage> stages = BuildStages();
      walkthrough_stage_idx_ = std::clamp(walkthrough_stage_idx_, 0, static_cast<int>(stages.size()) - 1);

      if (ImGui::Button("Prev")) {
        walkthrough_stage_idx_ = std::max(0, walkthrough_stage_idx_ - 1);
      }
      ImGui::SameLine();
      if (ImGui::Button("Next")) {
        walkthrough_stage_idx_ = std::min(static_cast<int>(stages.size()) - 1, walkthrough_stage_idx_ + 1);
      }

      const Stage stage = stages[walkthrough_stage_idx_];
      ImGui::Text("Step %d / %d", walkthrough_stage_idx_ + 1, static_cast<int>(stages.size()));
      ImGui::TextColored(ImVec4(0.95f, 0.85f, 0.45f, 1.0f), "%s", StageTitle(stage).c_str());
      ImGui::TextWrapped("%s", StageCaption(stage).c_str());
      ImGui::Spacing();

      if (stage.kind == StageKind::kAttention && stage.layer >= 0) {
        selected_layer_ = stage.layer;
      }

      ImGui::SliderInt("Layer", &selected_layer_, 0, transformer_.config().n_layers - 1);
      ImGui::Checkbox("Aggregate heads", &aggregate_heads_);
      if (!aggregate_heads_) {
        ImGui::SliderInt("Head", &selected_head_, 0, transformer_.config().n_heads - 1);
      }
      ImGui::Checkbox("Show heatmap", &show_heatmap_);
      ImGui::Checkbox("Show token spans", &show_token_spans_);
      ImGui::Checkbox("Enable token drag", &enable_token_drag_);

      ImGui::EndTabItem();
    }

    if (ImGui::BeginTabItem("Attention Web")) {
      current_tab_ = Tab::kAttentionWeb;
      ImGui::SliderInt("Layer", &selected_layer_, 0, transformer_.config().n_layers - 1);
      ImGui::Checkbox("Aggregate heads", &aggregate_heads_);
      if (!aggregate_heads_) {
        ImGui::SliderInt("Head", &selected_head_, 0, transformer_.config().n_heads - 1);
      }
      ImGui::Checkbox("Show heatmap", &show_heatmap_);
      ImGui::Checkbox("Show token spans", &show_token_spans_);
      ImGui::Checkbox("Enable token drag", &enable_token_drag_);
      ImGui::Checkbox("Always show embedding split links", &show_embedding_split_toggle_);
      ImGui::Separator();
      ImGui::Text("Attention playground");
      ImGui::SliderInt("Window mask (0=off)", &attention_window_mask_, 0, 32);
      ImGui::SliderFloat("Distance bias", &attention_distance_bias_, -1.5f, 1.5f, "%.2f");
      ImGui::TextWrapped("Positive distance bias emphasizes nearby context. Negative values allow farther context to stand out.");

      if (ImGui::CollapsingHeader("Head gating", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (static_cast<int>(head_gates_.size()) != transformer_.config().n_heads) {
          head_gates_.assign(transformer_.config().n_heads, 1.0f);
        }
        for (int head = 0; head < transformer_.config().n_heads; ++head) {
          std::string label = "Head " + std::to_string(head) + " gate";
          ImGui::SliderFloat(label.c_str(), &head_gates_[head], 0.0f, 2.0f, "%.2f");
        }
      }
      ImGui::Separator();
      ImGui::TextWrapped("Hover a token node to highlight incoming/outgoing attention edges.");
      ImGui::TextWrapped("Head lens: gate heads to compare how each head contributes.");
      ImGui::EndTabItem();
    }

    if (ImGui::BeginTabItem("Decoding Tree")) {
      current_tab_ = Tab::kDecodingTree;

      int strategy_idx = static_cast<int>(decode_strategy_);
      ImGui::Combo("Strategy", &strategy_idx, "Greedy\0Top-k\0Top-p (nucleus)\0Top-k + top-p\0Beam search\0");
      decode_strategy_ = static_cast<decode::DecodingStrategy>(strategy_idx);

      ImGui::SliderFloat("Temperature", &strategy_params_.temperature, 0.1f, 2.0f, "%.2f");
      if (decode_strategy_ == decode::DecodingStrategy::kTopK ||
          decode_strategy_ == decode::DecodingStrategy::kTopKThenTopP) {
        ImGui::SliderInt("Top-k", &strategy_params_.top_k, 1, 20);
      }
      if (decode_strategy_ == decode::DecodingStrategy::kTopP ||
          decode_strategy_ == decode::DecodingStrategy::kTopKThenTopP) {
        ImGui::SliderFloat("Top-p", &strategy_params_.top_p, 0.05f, 1.0f, "%.2f");
      }
      if (decode_strategy_ == decode::DecodingStrategy::kBeamSearch) {
        ImGui::SliderInt("Beam width", &strategy_params_.beam_width, 1, 8);
        ImGui::SliderInt("Branch factor", &strategy_params_.branch_factor, 1, 12);
      }
      ImGui::SliderInt("Max depth", &strategy_params_.max_depth, 2, 96);
      ImGui::SliderInt("Max nodes", &strategy_params_.max_nodes, 32, 6000);
      ImGui::Checkbox("Layout debug overlay", &show_tree_layout_debug_);
      if (show_tree_layout_debug_) {
        ImGui::Checkbox("Show node coordinates", &show_tree_coordinates_);
      }

      if (ImGui::Button("Expand Selected")) {
        const std::vector<int> created =
            decode_tree_.ExpandNode(selected_tree_node_, decode_strategy_, strategy_params_, transformer_, &rng_);
        if (!created.empty()) {
          selected_tree_node_ = created.front();
          for (int child_id : created) {
            const decode::DecodeNode* child = decode_tree_.GetNode(child_id);
            if (child != nullptr && child->sampled) {
              selected_tree_node_ = child_id;
              break;
            }
          }
        }
      }

      if (decode_strategy_ == decode::DecodingStrategy::kBeamSearch) {
        if (ImGui::Button("Beam Step")) {
          const std::vector<int> active = decode_tree_.StepBeamSearch(strategy_params_, transformer_);
          if (!active.empty()) {
            selected_tree_node_ = active.front();
          }
        }
      }

      if (ImGui::Button("Back to Parent")) {
        const decode::DecodeNode* node = decode_tree_.GetNode(selected_tree_node_);
        if (node != nullptr && node->parent_id >= 0) {
          selected_tree_node_ = node->parent_id;
        }
      }
      ImGui::SameLine();
      if (ImGui::Button("Focus Selected")) {
        const decode::DecodeNode* node = decode_tree_.GetNode(selected_tree_node_);
        if (node != nullptr) {
          tree_renderer_.FocusOnNode(*node);
        }
      }

      ImGui::TextWrapped("Camera: wheel zoom, right/middle drag to pan, click node to select.");
      ImGui::EndTabItem();
    }

    ImGui::EndTabBar();
  }

  ImGui::Separator();
  if (ImGui::CollapsingHeader("Tokenizer editor", ImGuiTreeNodeFlags_DefaultOpen)) {
    ImGui::TextWrapped("Edit tokenization rules and inspect live token spans/classes before encoding.");

    bool options_changed = false;
    options_changed |= ImGui::Checkbox("Lowercase word tokens", &tokenizer_options_.lowercase_words);
    options_changed |= ImGui::Checkbox("Split punctuation", &tokenizer_options_.split_punctuation);
    options_changed |= ImGui::Checkbox("Allow apostrophe in words", &tokenizer_options_.apostrophe_in_word);
    options_changed |= ImGui::Checkbox("Allow underscore in words", &tokenizer_options_.underscore_in_word);
    if (options_changed) {
      tokenizer_.SetOptions(tokenizer_options_);
    }

    ImGui::InputTextMultiline("##tokenizer_editor",
                              tokenizer_editor_buffer_.data(),
                              tokenizer_editor_buffer_.size(),
                              ImVec2(-1.0f, 88.0f));

    if (ImGui::Button("Apply tokenizer settings to prompt")) {
      std::snprintf(prompt_buffer_.data(), prompt_buffer_.size(), "%s", tokenizer_editor_buffer_.data());
      RefreshTraceAndTree();
    }

    const std::vector<model::TokenSpan> preview = tokenizer_.TokenizeWithSpans(tokenizer_editor_buffer_.data());
    ImGui::Text("Live preview (%d tokens)", static_cast<int>(preview.size()));
    ImGui::BeginChild("token_preview_child", ImVec2(0.0f, 135.0f), true);
    for (size_t i = 0; i < preview.size(); ++i) {
      const int token_id = tokenizer_.TokenToId(preview[i].text);
      const model::TokenClass cls =
          (token_id == tokenizer_.unk_id()) ? model::TokenClass::kUnknown : preview[i].token_class;
      ImGui::PushStyleColor(ImGuiCol_Text, TokenClassImColor(cls));
      std::ostringstream oss;
      oss << "#" << i << "  \"" << preview[i].text << "\"  span[" << preview[i].start << "," << preview[i].end
          << ")  class=" << model::Tokenizer::TokenClassName(cls) << "  id=" << token_id;
      ImGui::TextUnformatted(oss.str().c_str());
      ImGui::PopStyleColor();
    }
    ImGui::EndChild();
  }

  ImGui::End();
}

void ExplainerApp::DrawDetailsPanel(const Rectangle& canvas) {
  Rectangle details{
      canvas.x,
      canvas.y + canvas.height + 8.0f,
      canvas.width,
      static_cast<float>(GetScreenHeight()) - (canvas.y + canvas.height) - 10.0f,
  };
  if (details.height < 160.0f) {
    details.height = 160.0f;
  }

  ImGui::SetNextWindowPos(ImVec2(details.x, details.y), ImGuiCond_Always);
  ImGui::SetNextWindowSize(ImVec2(details.width, details.height), ImGuiCond_Always);
  ImGuiWindowFlags flags = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove;
  ImGui::Begin("Details", nullptr, flags);

  if (current_tab_ == Tab::kDecodingTree) {
    const decode::DecodeNode* selected = decode_tree_.GetNode(selected_tree_node_);
    if (selected != nullptr) {
      ImGui::Text("Selected node id: %d", selected->id);
      ImGui::Text("Depth: %d", selected->depth);
      ImGui::Text("Cumulative logprob: %s", ToShortFloat(selected->cumulative_logprob, 4).c_str());
      ImGui::Text("Edge prob: %s", ToShortFloat(selected->edge_prob, 4).c_str());
      ImGui::Text("Position: (%.1f, %.1f) -> target (%.1f, %.1f)",
                  selected->x,
                  selected->y,
                  selected->target_x,
                  selected->target_y);
      ImGui::TextWrapped("Sequence: %s", tokenizer_.Decode(selected->token_ids, true).c_str());
    }
    if (hovered_tree_node_ >= 0) {
      ImGui::Text("Hovered node id: %d", hovered_tree_node_);
    }
    ImGui::Text("Tree nodes: %d", decode_tree_.node_count());

    ImGui::Separator();
    ImGui::Text("Breadcrumbs");
    const std::vector<int> breadcrumb = decode_tree_.Breadcrumb(selected_tree_node_);
    for (size_t i = 0; i < breadcrumb.size(); ++i) {
      const decode::DecodeNode* node = decode_tree_.GetNode(breadcrumb[i]);
      if (node == nullptr) {
        continue;
      }
      std::string label = (node->parent_id < 0) ? "ROOT" : tokenizer_.IdToToken(node->edge_token_id);
      ImGui::PushID(static_cast<int>(i));
      if (ImGui::SmallButton(label.c_str())) {
        selected_tree_node_ = node->id;
      }
      ImGui::PopID();
      if (i + 1 < breadcrumb.size()) {
        ImGui::SameLine();
        ImGui::TextUnformatted(">");
        ImGui::SameLine();
      }
    }

    if (decode_strategy_ == decode::DecodingStrategy::kBeamSearch) {
      ImGui::Separator();
      ImGui::Text("Active beams");
      for (int beam_id : decode_tree_.active_beam_ids()) {
        const decode::DecodeNode* node = decode_tree_.GetNode(beam_id);
        if (node == nullptr) {
          continue;
        }
        ImGui::BulletText("#%d  score=%s  text=%s",
                          node->id,
                          ToShortFloat(node->cumulative_logprob, 3).c_str(),
                          tokenizer_.Decode(node->token_ids, true).c_str());
      }
    }
  } else {
    const std::vector<Stage> stages = BuildStages();
    const Stage stage = stages[std::clamp(walkthrough_stage_idx_, 0, static_cast<int>(stages.size()) - 1)];
    ImGui::TextColored(ImVec4(0.95f, 0.85f, 0.45f, 1.0f), "%s", StageTitle(stage).c_str());
    ImGui::TextWrapped("%s", StageCaption(stage).c_str());
    ImGui::Separator();

    ImGui::Text("Tokens (with class + span)");
    const std::vector<viz::AttentionTokenView> tokens = TraceTokens();
    if (ImGui::BeginTable("token_table", 5, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY,
                          ImVec2(-1.0f, 130.0f))) {
      ImGui::TableSetupColumn("idx");
      ImGui::TableSetupColumn("token");
      ImGui::TableSetupColumn("class");
      ImGui::TableSetupColumn("span");
      ImGui::TableSetupColumn("id");
      ImGui::TableHeadersRow();
      for (size_t i = 0; i < tokens.size(); ++i) {
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::Text("%d", static_cast<int>(i));
        ImGui::TableSetColumnIndex(1);
        ImGui::TextUnformatted(tokens[i].text.c_str());
        ImGui::TableSetColumnIndex(2);
        ImGui::TextColored(TokenClassImColor(tokens[i].token_class), "%s",
                           model::Tokenizer::TokenClassName(tokens[i].token_class));
        ImGui::TableSetColumnIndex(3);
        if (tokens[i].span_start >= 0) {
          ImGui::Text("[%d,%d)", tokens[i].span_start, tokens[i].span_end);
        } else {
          ImGui::TextUnformatted("-");
        }
        ImGui::TableSetColumnIndex(4);
        if (i < trace_.token_ids.size()) {
          ImGui::Text("%d", trace_.token_ids[i]);
        } else {
          ImGui::TextUnformatted("-");
        }
      }
      ImGui::EndTable();
    }

    ImGui::Separator();
    ImGui::Text("Embedding components (token vs position norms)");
    const int norm_count =
        std::min<int>(std::min<int>(static_cast<int>(trace_.token_embedding_norms.size()), static_cast<int>(tokens.size())), 16);
    for (int i = 0; i < norm_count; ++i) {
      const std::string label = std::to_string(i) + " " + tokens[i].text;
      const float token_norm = trace_.token_embedding_norms[i];
      const float pos_norm = trace_.positional_embedding_norms[i];
      const float total = std::max(1.0e-5f, token_norm + pos_norm);
      const float token_share = token_norm / total;
      ImGui::Text("%s", label.c_str());
      ImGui::ProgressBar(token_share, ImVec2(-1.0f, 0.0f), ("token " + ToShortFloat(token_norm, 3)).c_str());
      ImGui::ProgressBar(1.0f - token_share, ImVec2(-1.0f, 0.0f), ("pos " + ToShortFloat(pos_norm, 3)).c_str());
    }

    ImGui::Separator();
    ImGui::Text("Residual stream summary (per token norm)");
    std::vector<float> norms = ResidualNormSnapshot();
    const float max_norm = norms.empty() ? 1.0f : std::max(1.0f, *std::max_element(norms.begin(), norms.end()));
    const int show_count = std::min<int>(static_cast<int>(norms.size()), 16);
    for (int i = 0; i < show_count; ++i) {
      const float scaled = norms[i] / max_norm;
      std::string label = std::to_string(i) + " " + tokens[i].text;
      ImGui::ProgressBar(scaled, ImVec2(-1.0f, 0.0f), label.c_str());
    }

    ImGui::Separator();
    ImGui::Text("Next-token distribution (top-10)");
    for (const auto& [token_id, prob] : TopNDistribution(10)) {
      const std::string label = tokenizer_.IdToToken(token_id) + "  p=" + ToShortFloat(prob, 4);
      ImGui::ProgressBar(prob, ImVec2(-1.0f, 0.0f), label.c_str());
    }
  }

  ImGui::End();
}

}  // namespace explainer::app
