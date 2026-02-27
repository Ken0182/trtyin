#pragma once

#include <array>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <raylib.h>

#include "decode/DecodeTree.h"
#include "model/Tokenizer.h"
#include "model/ToyTransformer.h"
#include "viz/AttentionWebRenderer.h"
#include "viz/TreeRenderer.h"

namespace explainer::app {

class ExplainerApp {
 public:
  ExplainerApp();
  void Run();

 private:
  enum class Tab {
    kWalkthrough = 0,
    kAttentionWeb = 1,
    kDecodingTree = 2
  };

  enum class StageKind {
    kTokenize = 0,
    kEmbed = 1,
    kAttention = 2,
    kMlp = 3,
    kLogits = 4,
    kDecode = 5
  };

  struct Stage {
    StageKind kind = StageKind::kTokenize;
    int layer = -1;
  };

  void RefreshTraceAndTree();

  std::vector<Stage> BuildStages() const;
  std::string StageTitle(const Stage& stage) const;
  std::string StageCaption(const Stage& stage) const;

  void RebuildPromptTokenViews(const std::string& prompt_text);
  std::vector<viz::AttentionTokenView> TraceTokens() const;
  model::Matrix CurrentAttentionMatrix() const;
  model::Matrix ApplyAttentionPlayground(model::Matrix matrix) const;
  std::vector<float> ResidualNormSnapshot() const;
  std::vector<std::pair<int, float>> TopNDistribution(int n) const;

  void DrawVisuals(const Rectangle& canvas, float dt);
  void DrawUi(const Rectangle& canvas);
  void DrawControlsPanel(const Rectangle& canvas);
  void DrawDetailsPanel(const Rectangle& canvas);

  model::ToyModelInit init_;
  model::Tokenizer tokenizer_;
  model::ToyTransformer transformer_;
  model::ForwardTrace trace_;

  std::vector<int> prompt_ids_;
  std::array<char, 2048> prompt_buffer_{};
  std::array<char, 2048> tokenizer_editor_buffer_{};
  model::TokenizerOptions tokenizer_options_{};
  std::vector<viz::AttentionTokenView> token_views_;
  std::vector<float> token_x_offsets_;
  std::vector<float> head_gates_;

  Tab current_tab_ = Tab::kWalkthrough;
  int walkthrough_stage_idx_ = 0;
  int selected_layer_ = 0;
  int selected_head_ = 0;
  bool aggregate_heads_ = true;
  bool show_heatmap_ = true;
  bool show_token_spans_ = true;
  bool enable_token_drag_ = true;
  bool show_embedding_split_toggle_ = false;
  int attention_window_mask_ = 0;
  float attention_distance_bias_ = 0.0f;
  int selected_token_ = -1;
  int hovered_token_ = -1;

  decode::DecodeTree decode_tree_;
  decode::DecodingStrategy decode_strategy_ = decode::DecodingStrategy::kTopKThenTopP;
  decode::StrategyParams strategy_params_{};
  int selected_tree_node_ = 0;
  int hovered_tree_node_ = -1;
  bool show_tree_layout_debug_ = false;
  bool show_tree_coordinates_ = false;

  viz::AttentionWebRenderer attention_renderer_;
  viz::TreeRenderer tree_renderer_;
  std::mt19937 rng_{1337};
};

}  // namespace explainer::app
