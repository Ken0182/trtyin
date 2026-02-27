#pragma once

#include <raylib.h>

#include "decode/DecodeTree.h"
#include "model/Tokenizer.h"

namespace explainer::viz {

struct TreeRenderResult {
  int clicked_node = -1;
  int hovered_node = -1;
};

struct TreeRenderOptions {
  bool show_layout_debug = false;
  bool show_coordinates = false;
};

class TreeRenderer {
 public:
  TreeRenderer();

  void ResetCamera();
  void FocusOnNode(const decode::DecodeNode& node);
  void UpdateLayout(decode::DecodeTree& tree) const;

  TreeRenderResult Draw(const Rectangle& bounds,
                        decode::DecodeTree& tree,
                        const model::Tokenizer& tokenizer,
                        int selected_node,
                        float dt,
                        const TreeRenderOptions& options = {});

 private:
  Camera2D camera_{};
  bool panning_ = false;
  Vector2 last_mouse_{};
};

}  // namespace explainer::viz
