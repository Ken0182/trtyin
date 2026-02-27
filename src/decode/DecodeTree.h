#pragma once

#include <random>
#include <unordered_map>
#include <vector>

#include "model/ToyTransformer.h"

namespace explainer::decode {

enum class DecodingStrategy {
  kGreedy = 0,
  kTopK = 1,
  kTopP = 2,
  kTopKThenTopP = 3,
  kBeamSearch = 4
};

struct StrategyParams {
  float temperature = 1.0f;
  int top_k = 5;
  float top_p = 0.9f;
  int beam_width = 3;
  int branch_factor = 4;
  int max_depth = 24;
  int max_nodes = 1600;
};

struct DecodeNode {
  int id = -1;
  int parent_id = -1;
  int depth = 0;
  std::vector<int> token_ids;
  std::vector<int> children;

  int edge_token_id = -1;
  float edge_prob = 1.0f;
  float cumulative_logprob = 0.0f;

  bool kept = true;
  bool pruned = false;
  bool sampled = false;

  float x = 0.0f;
  float y = 0.0f;
  float target_x = 0.0f;
  float target_y = 0.0f;
};

class DecodeTree {
 public:
  DecodeTree();

  void Reset(const std::vector<int>& prompt_ids);

  int root_id() const { return root_id_; }
  bool HasNode(int node_id) const;
  int node_count() const { return static_cast<int>(nodes_.size()); }
  int max_depth() const { return max_depth_; }
  int max_nodes() const { return max_nodes_; }

  const DecodeNode* GetNode(int node_id) const;
  DecodeNode* GetNodeMutable(int node_id);
  const std::vector<DecodeNode>& nodes() const { return nodes_; }

  std::vector<int> ExpandNode(int node_id,
                              DecodingStrategy strategy,
                              const StrategyParams& params,
                              const model::ToyTransformer& model,
                              std::mt19937* rng = nullptr);

  std::vector<int> StepBeamSearch(const StrategyParams& params,
                                  const model::ToyTransformer& model);

  const std::vector<int>& active_beam_ids() const { return active_beam_ids_; }
  std::vector<int> Breadcrumb(int node_id) const;

 private:
  struct TokenProb {
    int token_id = 0;
    float prob = 0.0f;
  };

  static int Argmax(const std::vector<float>& probs);
  static std::vector<float> SanitizeProbs(const std::vector<float>& probs);
  static std::vector<TokenProb> TopK(const std::vector<float>& probs, int k);
  static std::vector<TokenProb> TopP(const std::vector<float>& probs, float p);
  static std::vector<TokenProb> TopKThenTopP(const std::vector<float>& probs, int k, float p);
  static int SampleIndex(const std::vector<TokenProb>& probs, std::mt19937* rng);

  void ApplyLimitsFromParams(const StrategyParams& params);
  int AppendChild(int parent_id,
                  int token_id,
                  float prob,
                  bool kept,
                  bool pruned,
                  bool sampled);

  std::vector<DecodeNode> nodes_;
  std::unordered_map<int, size_t> id_to_index_;
  int next_node_id_ = 0;
  int root_id_ = -1;
  std::vector<int> active_beam_ids_;
  int max_depth_ = 24;
  int max_nodes_ = 1600;
};

}  // namespace explainer::decode
