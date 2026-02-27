#include "viz/AttentionWebRenderer.h"

#include <algorithm>
#include <cmath>

namespace explainer::viz {
namespace {

Color LerpColor(Color a, Color b, float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  Color c{};
  c.r = static_cast<unsigned char>(a.r + (b.r - a.r) * t);
  c.g = static_cast<unsigned char>(a.g + (b.g - a.g) * t);
  c.b = static_cast<unsigned char>(a.b + (b.b - a.b) * t);
  c.a = static_cast<unsigned char>(a.a + (b.a - a.a) * t);
  return c;
}

}  // namespace

Color AttentionWebRenderer::WeightColor(float w) {
  const Color cold = {65, 120, 220, 45};
  const Color hot = {255, 85, 60, 210};
  return LerpColor(cold, hot, std::clamp(w, 0.0f, 1.0f));
}

void AttentionWebRenderer::DrawCurve(const Vector2& from,
                                     const Vector2& to,
                                     float arc_height,
                                     float thickness,
                                     Color color) {
  Vector2 control{(from.x + to.x) * 0.5f, std::min(from.y, to.y) - arc_height};
  Vector2 last = from;

  constexpr int kSegments = 24;
  for (int i = 1; i <= kSegments; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(kSegments);
    const float u = 1.0f - t;
    Vector2 point{
        u * u * from.x + 2.0f * u * t * control.x + t * t * to.x,
        u * u * from.y + 2.0f * u * t * control.y + t * t * to.y,
    };
    DrawLineEx(last, point, thickness, color);
    last = point;
  }
}

AttentionRenderResult AttentionWebRenderer::Draw(const Rectangle& bounds,
                                                 const std::vector<std::string>& tokens,
                                                 const model::Matrix& attention,
                                                 int selected_token,
                                                 bool show_heatmap) const {
  AttentionRenderResult result;
  if (tokens.empty()) {
    DrawText("No tokens to visualize", static_cast<int>(bounds.x + 12), static_cast<int>(bounds.y + 12), 20, GRAY);
    return result;
  }

  const int t_count = static_cast<int>(tokens.size());
  const float top_height = show_heatmap ? bounds.height * 0.62f : bounds.height;
  const float token_y = bounds.y + top_height * 0.78f;
  const float x0 = bounds.x + 30.0f;
  const float x1 = bounds.x + bounds.width - 30.0f;
  const float step = (t_count > 1) ? ((x1 - x0) / static_cast<float>(t_count - 1)) : 0.0f;

  std::vector<Vector2> positions(t_count);
  const Vector2 mouse = GetMousePosition();
  for (int i = 0; i < t_count; ++i) {
    positions[i] = {x0 + step * i, token_y};
    if (CheckCollisionPointCircle(mouse, positions[i], 12.0f)) {
      result.hovered_token = i;
    }
  }

  for (int i = 0; i < t_count; ++i) {
    if (i >= static_cast<int>(attention.size())) {
      break;
    }
    for (int j = 0; j < t_count; ++j) {
      if (j >= static_cast<int>(attention[i].size())) {
        break;
      }
      if (j > i) {
        continue;
      }
      const float w = attention[i][j];
      if (w < 0.005f) {
        continue;
      }

      Color c = WeightColor(w);
      if (result.hovered_token >= 0 && result.hovered_token != i && result.hovered_token != j) {
        c.a = static_cast<unsigned char>(c.a * 0.15f);
      }

      const float distance = std::abs(static_cast<float>(i - j));
      const float arc_height = 18.0f + distance * 12.0f;
      const float thickness = 0.8f + w * 6.0f;
      DrawCurve(positions[i], positions[j], arc_height, thickness, c);
    }
  }

  for (int i = 0; i < t_count; ++i) {
    Color node_color = {45, 60, 85, 255};
    if (i == selected_token) {
      node_color = {245, 170, 60, 255};
    } else if (i == result.hovered_token) {
      node_color = {80, 170, 255, 255};
    }
    DrawCircleV(positions[i], 10.0f, node_color);
    DrawCircleLines(static_cast<int>(positions[i].x), static_cast<int>(positions[i].y), 10.0f, RAYWHITE);

    std::string label = tokens[i];
    if (label.size() > 12) {
      label = label.substr(0, 10) + "..";
    }
    const int text_w = MeasureText(label.c_str(), 14);
    DrawText(label.c_str(),
             static_cast<int>(positions[i].x - text_w * 0.5f),
             static_cast<int>(positions[i].y + 16),
             14,
             RAYWHITE);
  }

  DrawText("tokens and attention edges",
           static_cast<int>(bounds.x + 8),
           static_cast<int>(bounds.y + 6),
           16,
           LIGHTGRAY);

  if (show_heatmap) {
    const Rectangle heatmap{
        bounds.x + 20.0f,
        bounds.y + top_height + 16.0f,
        bounds.width - 40.0f,
        bounds.height - top_height - 24.0f,
    };
    const float cell_w = heatmap.width / static_cast<float>(t_count);
    const float cell_h = heatmap.height / static_cast<float>(t_count);

    DrawRectangleLinesEx(heatmap, 1.0f, {90, 90, 90, 220});
    for (int i = 0; i < t_count; ++i) {
      for (int j = 0; j < t_count; ++j) {
        float w = 0.0f;
        if (i < static_cast<int>(attention.size()) && j < static_cast<int>(attention[i].size())) {
          w = attention[i][j];
        }
        Color cell = LerpColor({20, 20, 35, 255}, {30, 180, 255, 255}, std::clamp(w, 0.0f, 1.0f));
        DrawRectangle(static_cast<int>(heatmap.x + j * cell_w),
                      static_cast<int>(heatmap.y + i * cell_h),
                      static_cast<int>(std::ceil(cell_w)),
                      static_cast<int>(std::ceil(cell_h)),
                      cell);
      }
    }

    const int label_stride = (t_count <= 16) ? 1 : (t_count <= 32 ? 2 : 4);
    for (int i = 0; i < t_count; i += label_stride) {
      std::string token = tokens[i];
      if (token.size() > 5) {
        token = token.substr(0, 5);
      }
      DrawText(token.c_str(),
               static_cast<int>(heatmap.x + i * cell_w + 2),
               static_cast<int>(heatmap.y - 14),
               10,
               GRAY);
      DrawText(token.c_str(),
               static_cast<int>(heatmap.x - 26),
               static_cast<int>(heatmap.y + i * cell_h + 2),
               10,
               GRAY);
    }

    DrawText("attention matrix",
             static_cast<int>(heatmap.x),
             static_cast<int>(heatmap.y - 30),
             14,
             LIGHTGRAY);
  }

  if (result.hovered_token >= 0 && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
    result.clicked_token = result.hovered_token;
  }

  return result;
}

}  // namespace explainer::viz
