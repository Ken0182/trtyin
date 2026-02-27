#pragma once

#include <string>
#include <vector>

#include <raylib.h>

#include "model/ToyTransformer.h"

namespace explainer::viz {

struct AttentionRenderResult {
  int hovered_token = -1;
  int clicked_token = -1;
};

class AttentionWebRenderer {
 public:
  AttentionRenderResult Draw(const Rectangle& bounds,
                             const std::vector<std::string>& tokens,
                             const model::Matrix& attention,
                             int selected_token,
                             bool show_heatmap) const;

 private:
  static Color WeightColor(float w);
  static void DrawCurve(const Vector2& from,
                        const Vector2& to,
                        float arc_height,
                        float thickness,
                        Color color);
};

}  // namespace explainer::viz
