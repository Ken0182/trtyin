#include "viz/AttentionWebRenderer.h"

#include <algorithm>
#include <cmath>
#include <string>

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

void AttentionWebRenderer::ResetDragState() {
  dragged_token_ = -1;
  drag_start_mouse_x_ = 0.0f;
  drag_start_offset_ = 0.0f;
  drag_moved_ = false;
}

Color AttentionWebRenderer::WeightColor(float w) {
  const Color cold = {65, 120, 220, 45};
  const Color hot = {255, 85, 60, 210};
  return LerpColor(cold, hot, std::clamp(w, 0.0f, 1.0f));
}

Color AttentionWebRenderer::TokenClassColor(model::TokenClass token_class) {
  switch (token_class) {
    case model::TokenClass::kSpecial:
      return Color{212, 154, 255, 255};
    case model::TokenClass::kWord:
      return Color{84, 174, 255, 255};
    case model::TokenClass::kNumber:
      return Color{95, 211, 150, 255};
    case model::TokenClass::kPunctuation:
      return Color{255, 190, 90, 255};
    case model::TokenClass::kUnknown:
      return Color{245, 106, 106, 255};
  }
  return Color{245, 106, 106, 255};
}

void AttentionWebRenderer::DrawDashedLine(Vector2 from, Vector2 to, float thickness, Color color) {
  const float dx = to.x - from.x;
  const float dy = to.y - from.y;
  const float length = std::sqrt(dx * dx + dy * dy);
  if (length <= 0.001f) {
    return;
  }
  const Vector2 direction{dx / length, dy / length};
  constexpr float dash = 8.0f;
  constexpr float gap = 5.0f;
  float traveled = 0.0f;
  while (traveled < length) {
    const float seg = std::min(dash, length - traveled);
    Vector2 a{from.x + direction.x * traveled, from.y + direction.y * traveled};
    Vector2 b{from.x + direction.x * (traveled + seg), from.y + direction.y * (traveled + seg)};
    DrawLineEx(a, b, thickness, color);
    traveled += dash + gap;
  }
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
                                                 const std::vector<AttentionTokenView>& tokens,
                                                 const model::Matrix& attention,
                                                 int selected_token,
                                                 std::vector<float>* token_x_offsets,
                                                 const AttentionRenderConfig& config,
                                                 const EmbeddingLinkData& embedding_data) {
  AttentionRenderResult result;
  if (tokens.empty()) {
    DrawText("No tokens to visualize", static_cast<int>(bounds.x + 12), static_cast<int>(bounds.y + 12), 20, GRAY);
    ResetDragState();
    return result;
  }

  const int t_count = static_cast<int>(tokens.size());
  if (token_x_offsets != nullptr && static_cast<int>(token_x_offsets->size()) != t_count) {
    token_x_offsets->assign(t_count, 0.0f);
  }

  const float top_height = config.show_heatmap ? bounds.height * 0.62f : bounds.height;
  const float token_y = bounds.y + top_height * 0.78f;
  const float x0 = bounds.x + 30.0f;
  const float x1 = bounds.x + bounds.width - 30.0f;
  const float step = (t_count > 1) ? ((x1 - x0) / static_cast<float>(t_count - 1)) : 0.0f;

  std::vector<Vector2> positions(t_count);
  const Vector2 mouse = GetMousePosition();
  for (int i = 0; i < t_count; ++i) {
    float x = x0 + step * i;
    if (token_x_offsets != nullptr) {
      x += (*token_x_offsets)[i];
    }
    positions[i] = {x, token_y};
    if (CheckCollisionPointCircle(mouse, positions[i], 12.0f)) {
      result.hovered_token = i;
    }
  }

  if (config.enable_drag && token_x_offsets != nullptr) {
    if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT) && result.hovered_token >= 0) {
      dragged_token_ = result.hovered_token;
      drag_start_mouse_x_ = mouse.x;
      drag_start_offset_ = (*token_x_offsets)[dragged_token_];
      drag_moved_ = false;
    }

    if (dragged_token_ >= 0 && IsMouseButtonDown(MOUSE_BUTTON_LEFT)) {
      const float delta = mouse.x - drag_start_mouse_x_;
      if (std::abs(delta) > 2.0f) {
        drag_moved_ = true;
      }
      const float limit = bounds.width * 0.46f;
      (*token_x_offsets)[dragged_token_] = std::clamp(drag_start_offset_ + delta, -limit, limit);
      positions[dragged_token_].x = x0 + step * dragged_token_ + (*token_x_offsets)[dragged_token_];
      result.dragged_token = dragged_token_;
    }

    if (dragged_token_ >= 0 && IsMouseButtonReleased(MOUSE_BUTTON_LEFT)) {
      if (!drag_moved_) {
        result.clicked_token = dragged_token_;
      }
      dragged_token_ = -1;
      drag_moved_ = false;
    }
  }

  if (config.show_embedding_split) {
    const Vector2 token_source{bounds.x + 26.0f, token_y - 110.0f};
    const Vector2 pos_source{bounds.x + 26.0f, token_y - 65.0f};
    DrawCircleV(token_source, 8.0f, {70, 170, 255, 255});
    DrawCircleV(pos_source, 8.0f, {255, 160, 84, 255});
    DrawText("token emb", static_cast<int>(token_source.x + 14), static_cast<int>(token_source.y - 8), 13, {120, 200, 255, 255});
    DrawText("pos emb", static_cast<int>(pos_source.x + 14), static_cast<int>(pos_source.y - 8), 13, {255, 190, 130, 255});

    for (int i = 0; i < t_count; ++i) {
      float token_norm = 1.0f;
      float pos_norm = 1.0f;
      if (embedding_data.token_norms != nullptr && i < static_cast<int>(embedding_data.token_norms->size())) {
        token_norm = std::max(0.2f, (*embedding_data.token_norms)[i] * 3.0f);
      }
      if (embedding_data.positional_norms != nullptr && i < static_cast<int>(embedding_data.positional_norms->size())) {
        pos_norm = std::max(0.2f, (*embedding_data.positional_norms)[i] * 3.0f);
      }

      DrawLineEx(token_source, {positions[i].x, positions[i].y - 12.0f}, std::min(4.0f, token_norm), {80, 180, 255, 130});
      DrawDashedLine(pos_source, {positions[i].x, positions[i].y - 12.0f}, std::min(4.0f, pos_norm), {255, 178, 84, 170});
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
    Color node_color = TokenClassColor(tokens[i].token_class);
    if (i == selected_token) {
      node_color = {245, 170, 60, 255};
    } else if (i == result.hovered_token) {
      node_color = {80, 170, 255, 255};
    }
    DrawCircleV(positions[i], 10.0f, node_color);
    DrawCircleLines(static_cast<int>(positions[i].x), static_cast<int>(positions[i].y), 10.0f, RAYWHITE);

    std::string label = tokens[i].text;
    if (label.size() > 12) {
      label = label.substr(0, 10) + "..";
    }
    const int text_w = MeasureText(label.c_str(), 14);
    DrawText(label.c_str(),
             static_cast<int>(positions[i].x - text_w * 0.5f),
             static_cast<int>(positions[i].y + 16),
             14,
             RAYWHITE);
    if (config.show_spans) {
      std::string span = "[" + std::to_string(tokens[i].span_start) + "," + std::to_string(tokens[i].span_end) + ")";
      const int span_w = MeasureText(span.c_str(), 11);
      DrawText(span.c_str(),
               static_cast<int>(positions[i].x - span_w * 0.5f),
               static_cast<int>(positions[i].y + 32),
               11,
               {170, 176, 190, 255});
    }
  }

  DrawText("tokens and attention edges",
           static_cast<int>(bounds.x + 8),
           static_cast<int>(bounds.y + 6),
           16,
           LIGHTGRAY);

  if (config.show_heatmap) {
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
      std::string token = tokens[i].text;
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

  if (!config.enable_drag && result.hovered_token >= 0 && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
    result.clicked_token = result.hovered_token;
  }

  // Token class legend
  const Vector2 legend_origin{bounds.x + 10.0f, bounds.y + bounds.height - 16.0f};
  const model::TokenClass classes[] = {
      model::TokenClass::kSpecial,
      model::TokenClass::kWord,
      model::TokenClass::kNumber,
      model::TokenClass::kPunctuation,
      model::TokenClass::kUnknown};
  float cursor_x = legend_origin.x;
  for (model::TokenClass token_class : classes) {
    DrawCircle(static_cast<int>(cursor_x), static_cast<int>(legend_origin.y), 5.0f, TokenClassColor(token_class));
    const std::string text = model::Tokenizer::TokenClassName(token_class);
    DrawText(text.c_str(), static_cast<int>(cursor_x + 9.0f), static_cast<int>(legend_origin.y - 7.0f), 11, LIGHTGRAY);
    cursor_x += 9.0f + static_cast<float>(MeasureText(text.c_str(), 11)) + 12.0f;
  }

  return result;
}

}  // namespace explainer::viz
