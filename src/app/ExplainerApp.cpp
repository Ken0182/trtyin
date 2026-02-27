#include "app/ExplainerApp.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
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

}  // namespace

ExplainerApp::ExplainerApp()
    : init_(model::LoadToyModelInitFromJson("data/toy_weights.json", {})),
      tokenizer_(init_.config.vocab_size),
      transformer_(init_.config, init_.seed),
      rng_(init_.seed) {
  const std::string default_prompt = "Explain how attention moves information between tokens.";
  std::snprintf(prompt_buffer_.data(), prompt_buffer_.size(), "%s", default_prompt.c_str());

  strategy_params_.temperature = 1.0f;
  strategy_params_.top_k = 5;
  strategy_params_.top_p = 0.9f;
  strategy_params_.beam_width = 3;
  strategy_params_.branch_factor = 4;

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
  std::string prompt = prompt_buffer_.data();
  if (prompt.empty()) {
    prompt = "<empty>";
  }

  prompt_ids_ = tokenizer_.Encode(prompt, true, false);
  trace_ = transformer_.ForwardWithTrace(prompt_ids_);

  selected_layer_ = std::clamp(selected_layer_, 0, transformer_.config().n_layers - 1);
  selected_head_ = std::clamp(selected_head_, 0, transformer_.config().n_heads - 1);

  decode_tree_.Reset(trace_.token_ids);
  selected_tree_node_ = decode_tree_.root_id();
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
      return "The prompt is split into tokens (word and punctuation pieces), then mapped to IDs.";
    case StageKind::kEmbed:
      return "Token embeddings and positional embeddings are added to create the initial residual stream.";
    case StageKind::kAttention:
      return "Each token computes Q/K/V, applies causal masking, and mixes earlier token information through attention.";
    case StageKind::kMlp:
      return "A position-wise MLP transforms each token representation, then adds back through the residual connection.";
    case StageKind::kLogits:
      return "The final hidden state projects to vocabulary logits, then softmax gives next-token probabilities.";
    case StageKind::kDecode:
      return "Sampling/beam policies choose what to do with the next-token distribution.";
  }
  return "";
}

std::vector<std::string> ExplainerApp::TraceTokens() const {
  std::vector<std::string> tokens;
  tokens.reserve(trace_.token_ids.size());
  for (int token_id : trace_.token_ids) {
    tokens.push_back(tokenizer_.IdToToken(token_id));
  }
  return tokens;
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

  if (!aggregate_heads_) {
    const int head = std::clamp(selected_head_, 0, static_cast<int>(layer_trace.attention_weights.size()) - 1);
    return layer_trace.attention_weights[head];
  }

  const int token_count = static_cast<int>(trace_.token_ids.size());
  model::Matrix aggregated(token_count, std::vector<float>(token_count, 0.0f));
  for (const model::Matrix& head : layer_trace.attention_weights) {
    for (int i = 0; i < token_count; ++i) {
      for (int j = 0; j < token_count; ++j) {
        aggregated[i][j] += head[i][j];
      }
    }
  }
  const float inv_heads = 1.0f / static_cast<float>(layer_trace.attention_weights.size());
  for (auto& row : aggregated) {
    for (float& value : row) {
      value *= inv_heads;
    }
  }
  return aggregated;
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
    pairs.push_back({i, trace_.probs[i]});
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
    const viz::TreeRenderResult result =
        tree_renderer_.Draw(canvas, decode_tree_, tokenizer_, selected_tree_node_, dt);
    if (result.clicked_node >= 0) {
      selected_tree_node_ = result.clicked_node;
    }
    return;
  }

  model::Matrix attention = CurrentAttentionMatrix();
  const std::vector<std::string> tokens = TraceTokens();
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

  const viz::AttentionRenderResult result =
      attention_renderer_.Draw(canvas, tokens, attention, selected_token_, show_heatmap_);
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
      ImGui::Separator();
      ImGui::TextWrapped("Hover a token node to highlight incoming/outgoing attention edges.");
      ImGui::TextWrapped("Head lens: change the active head to see different attention patterns.");
      ImGui::EndTabItem();
    }

    if (ImGui::BeginTabItem("Decoding Tree")) {
      current_tab_ = Tab::kDecodingTree;

      int strategy_idx = static_cast<int>(decode_strategy_);
      ImGui::Combo("Strategy", &strategy_idx, "Greedy\0Top-k\0Top-p (nucleus)\0Beam search\0");
      decode_strategy_ = static_cast<decode::DecodingStrategy>(strategy_idx);

      ImGui::SliderFloat("Temperature", &strategy_params_.temperature, 0.1f, 2.0f, "%.2f");
      if (decode_strategy_ == decode::DecodingStrategy::kTopK) {
        ImGui::SliderInt("Top-k", &strategy_params_.top_k, 1, 20);
      }
      if (decode_strategy_ == decode::DecodingStrategy::kTopP) {
        ImGui::SliderFloat("Top-p", &strategy_params_.top_p, 0.05f, 1.0f, "%.2f");
      }
      if (decode_strategy_ == decode::DecodingStrategy::kBeamSearch) {
        ImGui::SliderInt("Beam width", &strategy_params_.beam_width, 1, 8);
        ImGui::SliderInt("Branch factor", &strategy_params_.branch_factor, 1, 12);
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
      ImGui::TextWrapped("Sequence: %s", tokenizer_.Decode(selected->token_ids, true).c_str());
    }

    ImGui::Separator();
    ImGui::Text("Breadcrumbs");
    const std::vector<int> breadcrumb = decode_tree_.Breadcrumb(selected_tree_node_);
    for (size_t i = 0; i < breadcrumb.size(); ++i) {
      const decode::DecodeNode* node = decode_tree_.GetNode(breadcrumb[i]);
      if (node == nullptr) {
        continue;
      }
      std::string label = (node->parent_id < 0) ? "ROOT" : tokenizer_.IdToToken(node->edge_token_id);
      if (ImGui::SmallButton(label.c_str())) {
        selected_tree_node_ = node->id;
      }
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

    ImGui::Text("Tokens");
    const std::vector<std::string> tokens = TraceTokens();
    for (size_t i = 0; i < tokens.size(); ++i) {
      ImGui::Text("%2d: %s", static_cast<int>(i), tokens[i].c_str());
      if (i < 14) {
        ImGui::SameLine(170.0f);
      }
      if ((i + 1) % 2 == 0) {
        continue;
      }
    }

    ImGui::Separator();
    ImGui::Text("Residual stream summary (per token norm)");
    std::vector<float> norms = ResidualNormSnapshot();
    const float max_norm = norms.empty() ? 1.0f : std::max(1.0f, *std::max_element(norms.begin(), norms.end()));
    const int show_count = std::min<int>(static_cast<int>(norms.size()), 16);
    for (int i = 0; i < show_count; ++i) {
      const float scaled = norms[i] / max_norm;
      std::string label = std::to_string(i) + " " + tokens[i];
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
