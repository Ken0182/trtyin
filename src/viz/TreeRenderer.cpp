#include "viz/TreeRenderer.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace explainer::viz {
namespace {

float LayoutSubtree(decode::DecodeTree& tree,
                    int node_id,
                    int depth,
                    float& next_leaf,
                    float x_spacing,
                    float y_spacing) {
  decode::DecodeNode* node = tree.GetNodeMutable(node_id);
  if (node == nullptr) {
    return 0.0f;
  }

  node->target_y = depth * y_spacing;
  if (node->children.empty()) {
    node->target_x = next_leaf * x_spacing;
    next_leaf += 1.0f;
    return node->target_x;
  }

  float sum = 0.0f;
  int count = 0;
  for (int child_id : node->children) {
    sum += LayoutSubtree(tree, child_id, depth + 1, next_leaf, x_spacing, y_spacing);
    ++count;
  }

  node->target_x = (count > 0) ? (sum / static_cast<float>(count)) : (next_leaf * x_spacing);
  return node->target_x;
}

std::string Shorten(const std::string& token, size_t max_len) {
  if (token.size() <= max_len) {
    return token;
  }
  return token.substr(0, max_len - 2) + "..";
}

}  // namespace

TreeRenderer::TreeRenderer() {
  ResetCamera();
}

void TreeRenderer::ResetCamera() {
  camera_ = {};
  camera_.zoom = 1.0f;
  camera_.target = {0.0f, 0.0f};
  camera_.offset = {0.0f, 0.0f};
}

void TreeRenderer::FocusOnNode(const decode::DecodeNode& node) {
  camera_.target = {node.x, node.y};
}

void TreeRenderer::UpdateLayout(decode::DecodeTree& tree) const {
  if (!tree.HasNode(tree.root_id())) {
    return;
  }

  float next_leaf = 0.0f;
  LayoutSubtree(tree, tree.root_id(), 0, next_leaf, 130.0f, 120.0f);

  const decode::DecodeNode* root = tree.GetNode(tree.root_id());
  if (root == nullptr) {
    return;
  }
  const float center_x = root->target_x;

  for (const decode::DecodeNode& node : tree.nodes()) {
    decode::DecodeNode* mutable_node = tree.GetNodeMutable(node.id);
    if (mutable_node == nullptr) {
      continue;
    }
    mutable_node->target_x -= center_x;
  }
}

TreeRenderResult TreeRenderer::Draw(const Rectangle& bounds,
                                    decode::DecodeTree& tree,
                                    const model::Tokenizer& tokenizer,
                                    int selected_node,
                                    float dt,
                                    const TreeRenderOptions& options) {
  TreeRenderResult result;

  camera_.offset = {bounds.x + bounds.width * 0.5f, bounds.y + 48.0f};
  const Vector2 mouse = GetMousePosition();
  const bool mouse_in_bounds = CheckCollisionPointRec(mouse, bounds);

  if (mouse_in_bounds) {
    const float wheel = GetMouseWheelMove();
    if (std::abs(wheel) > 0.001f) {
      const Vector2 before = GetScreenToWorld2D(mouse, camera_);
      camera_.zoom = std::clamp(camera_.zoom * (1.0f + wheel * 0.1f), 0.2f, 3.5f);
      const Vector2 after = GetScreenToWorld2D(mouse, camera_);
      camera_.target.x += before.x - after.x;
      camera_.target.y += before.y - after.y;
    }

    if (IsMouseButtonPressed(MOUSE_BUTTON_RIGHT) || IsMouseButtonPressed(MOUSE_BUTTON_MIDDLE)) {
      panning_ = true;
      last_mouse_ = mouse;
    }
  }
  if (panning_ && (IsMouseButtonDown(MOUSE_BUTTON_RIGHT) || IsMouseButtonDown(MOUSE_BUTTON_MIDDLE))) {
    const Vector2 delta{last_mouse_.x - mouse.x, last_mouse_.y - mouse.y};
    camera_.target.x += delta.x / camera_.zoom;
    camera_.target.y += delta.y / camera_.zoom;
    last_mouse_ = mouse;
  }
  if (IsMouseButtonReleased(MOUSE_BUTTON_RIGHT) || IsMouseButtonReleased(MOUSE_BUTTON_MIDDLE)) {
    panning_ = false;
  }

  UpdateLayout(tree);
  const float blend = std::clamp(dt * 9.0f, 0.0f, 1.0f);
  for (const decode::DecodeNode& node_view : tree.nodes()) {
    decode::DecodeNode* node = tree.GetNodeMutable(node_view.id);
    if (node == nullptr) {
      continue;
    }
    node->x += (node->target_x - node->x) * blend;
    node->y += (node->target_y - node->y) * blend;
  }

  BeginScissorMode(static_cast<int>(bounds.x),
                   static_cast<int>(bounds.y),
                   static_cast<int>(bounds.width),
                   static_cast<int>(bounds.height));
  DrawRectangleRec(bounds, {22, 24, 33, 255});

  BeginMode2D(camera_);

  for (int g = -16; g <= 16; ++g) {
    DrawLine(-2400, g * 120, 2400, g * 120, {28, 31, 45, 255});
  }

  for (const decode::DecodeNode& node : tree.nodes()) {
    if (node.parent_id < 0) {
      continue;
    }
    const decode::DecodeNode* parent = tree.GetNode(node.parent_id);
    if (parent == nullptr) {
      continue;
    }

    Color edge_color = node.pruned ? Color{165, 72, 72, 160} : Color{92, 205, 150, 220};
    if (node.sampled) {
      edge_color = {250, 188, 76, 255};
    }
    DrawLineEx({parent->x, parent->y}, {node.x, node.y}, node.pruned ? 1.5f : 2.8f, edge_color);

    std::string edge_label = tokenizer.IdToToken(node.edge_token_id);
    edge_label = Shorten(edge_label, 10);
    const std::string prob_text = edge_label + " (" + std::to_string(node.edge_prob).substr(0, 4) + ")";
    const int width = MeasureText(prob_text.c_str(), 11);
    DrawText(prob_text.c_str(),
             static_cast<int>((parent->x + node.x) * 0.5f - width * 0.5f),
             static_cast<int>((parent->y + node.y) * 0.5f - 8.0f),
             11,
             Fade(RAYWHITE, node.pruned ? 0.55f : 0.9f));
  }

  const Vector2 world_mouse = GetScreenToWorld2D(mouse, camera_);
  constexpr float kRadius = 18.0f;

  for (const decode::DecodeNode& node : tree.nodes()) {
    const float dx = world_mouse.x - node.x;
    const float dy = world_mouse.y - node.y;
    const bool hover = mouse_in_bounds && (dx * dx + dy * dy) <= (kRadius * kRadius);
    if (hover) {
      result.hovered_node = node.id;
    }

    Color fill = node.pruned ? Color{130, 72, 72, 255} : Color{75, 130, 225, 255};
    if (node.id == selected_node) {
      fill = {245, 180, 65, 255};
    } else if (node.sampled) {
      fill = {250, 188, 76, 255};
    }
    DrawCircleV({node.x, node.y}, kRadius, fill);
    DrawCircleLines(static_cast<int>(node.x), static_cast<int>(node.y), kRadius, RAYWHITE);

    std::string short_label = tokenizer.IdToToken(node.edge_token_id);
    if (node.parent_id < 0) {
      short_label = "ROOT";
    }
    short_label = Shorten(short_label, 8);
    const int text_w = MeasureText(short_label.c_str(), 12);
    DrawText(short_label.c_str(), static_cast<int>(node.x - text_w * 0.5f), static_cast<int>(node.y - 6), 12, WHITE);

    const std::string score = std::to_string(node.cumulative_logprob).substr(0, 6);
    const int score_w = MeasureText(score.c_str(), 10);
    DrawText(score.c_str(),
             static_cast<int>(node.x - score_w * 0.5f),
             static_cast<int>(node.y + 22),
             10,
             Fade(WHITE, 0.8f));

    if (options.show_layout_debug) {
      DrawLineEx({node.x, node.y}, {node.target_x, node.target_y}, 1.0f, Fade(ORANGE, 0.5f));
      DrawCircleV({node.target_x, node.target_y}, 3.0f, Fade(ORANGE, 0.75f));
      if (options.show_coordinates) {
        const std::string xy = "(" + std::to_string(static_cast<int>(node.x)) + "," +
                               std::to_string(static_cast<int>(node.y)) + ")";
        DrawText(xy.c_str(), static_cast<int>(node.x + 20), static_cast<int>(node.y - 24), 10, Fade(WHITE, 0.85f));
      }
    }

    if (hover && IsMouseButtonPressed(MOUSE_BUTTON_LEFT)) {
      result.clicked_node = node.id;
    }
  }

  EndMode2D();
  if (options.show_layout_debug) {
    const std::string debug = "layout debug: nodes=" + std::to_string(tree.node_count()) +
                              " maxDepth=" + std::to_string(tree.max_depth()) +
                              " maxNodes=" + std::to_string(tree.max_nodes());
    DrawText(debug.c_str(), static_cast<int>(bounds.x + 8), static_cast<int>(bounds.y + 8), 13, {200, 210, 240, 255});
  }
  DrawRectangleLinesEx(bounds, 1.0f, {80, 84, 99, 220});
  EndScissorMode();

  return result;
}

}  // namespace explainer::viz
