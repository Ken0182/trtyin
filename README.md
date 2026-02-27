# Transformer Inference Explainer (C++ / raylib / ImGui)

Interactive desktop app that teaches GPT-style **inference mechanics** with:

1. **Attention Web** (token-to-token self-attention graph + heatmap)
2. **Decoding Tree** (greedy / top-k / top-p / top-k+nucleus / beam branching)
3. **Walkthrough** (step-by-step inference stages)

This is a toy-but-mechanically-correct transformer for educational use. It is not trained on real GPT weights.

---

## Project plan

The app is organized in four clear subsystems:

- `model/` – tokenizer + toy transformer forward pass with attention, MLP, residuals, layer norm, logits
- `decode/` – decoding algorithms and branching tree data model
- `viz/` – attention web drawing, heatmap, tree layout/render + camera
- `app/` – UI orchestration (tabs, controls, walkthrough captions, panels)

Stack choice:

- **Rendering/UI:** `raylib` + `Dear ImGui` (via `rlImGui`)
- **Build:** CMake, C++17
- **Platforms:** Linux/macOS/Windows

---

## Folder structure

```text
.
├── CMakeLists.txt
├── README.md
├── data/
│   └── toy_weights.json
└── src/
    ├── app/
    │   ├── ExplainerApp.cpp
    │   └── ExplainerApp.h
    ├── decode/
    │   ├── DecodeTree.cpp
    │   └── DecodeTree.h
    ├── model/
    │   ├── Tokenizer.cpp
    │   ├── Tokenizer.h
    │   ├── ToyTransformer.cpp
    │   └── ToyTransformer.h
    ├── viz/
    │   ├── AttentionWebRenderer.cpp
    │   ├── AttentionWebRenderer.h
    │   ├── TreeRenderer.cpp
    │   └── TreeRenderer.h
    └── main.cpp
```

---

## Build

### Requirements

- CMake 3.21+
- C++17 compiler
- OpenGL-capable desktop environment

Dependencies (`raylib`, `imgui`, `rlImGui`) are fetched automatically by CMake.

### Linux/macOS

```bash
cmake -S . -B build
cmake --build build -j
./build/transformer_explainer
```

### Windows (Developer PowerShell)

```powershell
cmake -S . -B build
cmake --build build --config Release
.\build\Release\transformer_explainer.exe
```

---

## Controls

### Global

- **Prompt input** + **Run/Refresh**
- **Tabs:** Walkthrough / Attention Web / Decoding Tree
- **Model controls:** layer, head, aggregate-head mode

### Attention Web tab

- Tokens shown on a horizontal line
- Curved edges = attention weights
- Hover token to highlight incoming/outgoing edges
- Heatmap for attention matrix
- Token class colors + legend (`special/word/number/punctuation/unknown`)
- Token span labels (`[start,end)`)
- Draggable token nodes for interactive layout exploration
- Attention playground:
  - window mask
  - distance bias
  - head gating sliders
- Embedding split links:
  - token embedding (solid style)
  - positional embedding (dashed style)

### Walkthrough tab

- Stepper (`Prev` / `Next`) through:
  - tokenize
  - embeddings
  - per-layer attention
  - per-layer MLP
  - logits / next-token distribution
- Educational caption per stage
- Residual summary bars per token
- Tokenization table with class + span metadata
- Separate token-vs-position embedding norm bars

### Decoding Tree tab

- Strategies:
  - Greedy
  - Top-k
  - Top-p (nucleus)
  - Top-k + Top-p (nucleus on top-k set)
  - Beam search
- Temperature scaling
- Expand selected node
- Beam mode shows **kept** vs **pruned** branches
- Pan/zoom camera and click nodes to focus
- Breadcrumb navigation for selected sequence
- Safety hardening:
  - stable probability handling
  - clamped `k` and `p`
  - non-empty candidate guarantees
  - argmax fallback on invalid/empty distributions
- Tree safety:
  - stable ID-based nodes
  - max-depth and max-node caps
  - layout debug overlay + coordinate display

### Tokenizer editor

- In-app tokenization rule editor with live preview
- Toggle lowercase/splitting/apostrophe/underscore behavior
- Preview includes token text, span, class, and vocab ID
- Apply edited text/rules directly to prompt

---

## Screenshots (placeholders)

- `docs/screenshots/walkthrough.png`
- `docs/screenshots/attention-web.png`
- `docs/screenshots/decoding-tree.png`

---

## Notes

- Tokenizer is simple whitespace + punctuation splitting.
- Model weights are deterministic random values (or optional JSON seed/config).
- Sequence length defaults to 64 tokens for interactive frame rates.
- Decoding implementation is defensive against NaNs/invalid probability rows.
