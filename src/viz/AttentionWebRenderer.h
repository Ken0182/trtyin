#pragma once

#include <string>
#include <vector>

#include <raylib.h>

#include "model/Tokenizer.h"
#include "model/ToyTransformer.h"

namespace explainer::viz {

struct AttentionTokenView {
  std::string text;
  model::TokenClass token_class = model::TokenClass::kUnknown;
  int span_start = -1;
  int span_end = -1;
};

struct AttentionRenderConfig {
  bool show_heatmap = true;
  bool show_spans = false;
  bool enable_drag = false;
  bool show_embedding_split = false;
};

struct EmbeddingLinkData {
  const std::vector<float>* token_norms = nullptr;
  const std::vector<float>* positional_norms = nullptr;
};

struct AttentionRenderResult {
  int hovered_token = -1;
  int clicked_token = -1;
  int dragged_token = -1;
};

class AttentionWebRenderer {
 public:
  void ResetDragState();

  AttentionRenderResult Draw(const Rectangle& bounds,
                             const std::vector<AttentionTokenView>& tokens,
                             const model::Matrix& attention,
                             int selected_token,
                             std::vector<float>* token_x_offsets,
                             const AttentionRenderConfig& config,
                             const EmbeddingLinkData& embedding_data = {});

 private:
  static Color WeightColor(float w);
  static Color TokenClassColor(model::TokenClass token_class);
  static void DrawDashedLine(Vector2 from, Vector2 to, float thickness, Color color);
  static void DrawCurve(const Vector2& from,
                        const Vector2& to,
                        float arc_height,
                        float thickness,
                        Color color);

  int dragged_token_ = -1;
  float drag_start_mouse_x_ = 0.0f;
  float drag_start_offset_ = 0.0f;
  bool drag_moved_ = false;
};

}  // namespace explainer::viz
