#include "decode/DecodeTree.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace explainer::decode {
namespace {

constexpr float kLogProbEps = 1.0e-8f;

}  // namespace

DecodeTree::DecodeTree() {
  Reset({});
}

void DecodeTree::Reset(const std::vector<int>& prompt_ids) {
  nodes_.clear();
  id_to_index_.clear();
  next_node_id_ = 0;

  DecodeNode root;
  root.id = next_node_id_++;
  root.parent_id = -1;
  root.depth = 0;
  root.token_ids = prompt_ids;
  root.edge_prob = 1.0f;
  root.cumulative_logprob = 0.0f;
  root.kept = true;
  root.pruned = false;
  root.sampled = false;
  nodes_.push_back(root);
  id_to_index_[root.id] = 0;
  root_id_ = root.id;
  active_beam_ids_ = {root_id_};
}

bool DecodeTree::HasNode(int node_id) const {
  return id_to_index_.find(node_id) != id_to_index_.end();
}

const DecodeNode* DecodeTree::GetNode(int node_id) const {
  auto it = id_to_index_.find(node_id);
  if (it == id_to_index_.end()) {
    return nullptr;
  }
  return &nodes_[it->second];
}

DecodeNode* DecodeTree::GetNodeMutable(int node_id) {
  auto it = id_to_index_.find(node_id);
  if (it == id_to_index_.end()) {
    return nullptr;
  }
  return &nodes_[it->second];
}

void DecodeTree::ApplyLimitsFromParams(const StrategyParams& params) {
  max_depth_ = std::clamp(params.max_depth, 1, 1024);
  max_nodes_ = std::clamp(params.max_nodes, 8, 50000);
}

int DecodeTree::Argmax(const std::vector<float>& probs) {
  if (probs.empty()) {
    return 0;
  }
  int best = 0;
  float best_value = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < static_cast<int>(probs.size()); ++i) {
    if (std::isfinite(probs[i]) && probs[i] > best_value) {
      best_value = probs[i];
      best = i;
    }
  }
  return best;
}

std::vector<float> DecodeTree::SanitizeProbs(const std::vector<float>& probs) {
  if (probs.empty()) {
    return {};
  }
  std::vector<float> out(probs.size(), 0.0f);
  float sum = 0.0f;
  for (size_t i = 0; i < probs.size(); ++i) {
    const float v = probs[i];
    if (std::isfinite(v) && v > 0.0f) {
      out[i] = v;
      sum += v;
    }
  }

  const int fallback = Argmax(probs);
  if (!std::isfinite(sum) || sum <= 0.0f) {
    std::fill(out.begin(), out.end(), 0.0f);
    out[std::clamp(fallback, 0, static_cast<int>(out.size()) - 1)] = 1.0f;
    return out;
  }

  for (float& v : out) {
    v /= sum;
    if (!std::isfinite(v)) {
      std::fill(out.begin(), out.end(), 0.0f);
      out[std::clamp(fallback, 0, static_cast<int>(out.size()) - 1)] = 1.0f;
      return out;
    }
  }
  return out;
}

std::vector<DecodeTree::TokenProb> DecodeTree::TopK(const std::vector<float>& probs, int k) {
  if (probs.empty()) {
    return {};
  }
  const std::vector<float> safe = SanitizeProbs(probs);
  k = std::clamp(k, 1, static_cast<int>(safe.size()));

  std::vector<int> ids(safe.size(), 0);
  std::iota(ids.begin(), ids.end(), 0);
  std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int a, int b) {
    return safe[a] > safe[b];
  });

  std::vector<TokenProb> out;
  out.reserve(k);
  for (int i = 0; i < k; ++i) {
    out.push_back(TokenProb{ids[i], safe[ids[i]]});
  }
  if (out.empty()) {
    const int fallback = Argmax(safe);
    out.push_back(TokenProb{fallback, safe[fallback]});
  }
  return out;
}

std::vector<DecodeTree::TokenProb> DecodeTree::TopP(const std::vector<float>& probs, float p) {
  if (probs.empty()) {
    return {};
  }

  const std::vector<float> safe = SanitizeProbs(probs);
  p = std::clamp(p, 0.05f, 1.0f);

  std::vector<int> ids(safe.size(), 0);
  std::iota(ids.begin(), ids.end(), 0);
  std::sort(ids.begin(), ids.end(), [&](int a, int b) {
    return safe[a] > safe[b];
  });

  std::vector<TokenProb> out;
  float cumulative = 0.0f;
  for (int token_id : ids) {
    out.push_back(TokenProb{token_id, safe[token_id]});
    cumulative += safe[token_id];
    if (cumulative >= p) {
      break;
    }
  }

  if (out.empty()) {
    const int fallback = Argmax(safe);
    out.push_back(TokenProb{fallback, safe[fallback]});
  }
  return out;
}

std::vector<DecodeTree::TokenProb> DecodeTree::TopKThenTopP(const std::vector<float>& probs, int k, float p) {
  const std::vector<TokenProb> top_k = TopK(probs, k);
  if (top_k.empty()) {
    return {};
  }

  p = std::clamp(p, 0.05f, 1.0f);
  std::vector<TokenProb> sorted = top_k;
  std::sort(sorted.begin(), sorted.end(), [](const TokenProb& a, const TokenProb& b) {
    return a.prob > b.prob;
  });

  std::vector<TokenProb> out;
  float cumulative = 0.0f;
  for (const TokenProb& token_prob : sorted) {
    out.push_back(token_prob);
    cumulative += std::max(0.0f, token_prob.prob);
    if (cumulative >= p) {
      break;
    }
  }
  if (out.empty()) {
    out.push_back(sorted.front());
  }
  return out;
}

int DecodeTree::SampleIndex(const std::vector<TokenProb>& probs, std::mt19937* rng) {
  if (probs.empty()) {
    return -1;
  }
  if (rng == nullptr) {
    return 0;
  }

  std::vector<double> weights;
  weights.reserve(probs.size());
  for (const TokenProb& token_prob : probs) {
    const float safe = (std::isfinite(token_prob.prob) && token_prob.prob > 0.0f) ? token_prob.prob : 0.0f;
    weights.push_back(static_cast<double>(safe));
  }

  double total = 0.0;
  for (double w : weights) {
    total += w;
  }
  if (total <= 0.0 || !std::isfinite(total)) {
    return 0;
  }

  std::discrete_distribution<int> dist(weights.begin(), weights.end());
  return dist(*rng);
}

int DecodeTree::AppendChild(int parent_id,
                            int token_id,
                            float prob,
                            bool kept,
                            bool pruned,
                            bool sampled) {
  if (static_cast<int>(nodes_.size()) >= max_nodes_) {
    return -1;
  }
  auto parent_it = id_to_index_.find(parent_id);
  if (parent_it == id_to_index_.end()) {
    return -1;
  }
  const size_t parent_index = parent_it->second;
  const DecodeNode parent_snapshot = nodes_[parent_index];
  if (parent_snapshot.depth >= max_depth_) {
    return -1;
  }

  DecodeNode child;
  child.id = next_node_id_++;
  child.parent_id = parent_id;
  child.depth = parent_snapshot.depth + 1;
  child.token_ids = parent_snapshot.token_ids;
  child.token_ids.push_back(token_id);
  child.edge_token_id = token_id;
  const float safe_prob = (std::isfinite(prob) && prob > 0.0f) ? prob : kLogProbEps;
  child.edge_prob = safe_prob;
  child.cumulative_logprob = parent_snapshot.cumulative_logprob + std::log(std::max(safe_prob, kLogProbEps));
  child.kept = kept;
  child.pruned = pruned;
  child.sampled = sampled;
  child.x = parent_snapshot.x;
  child.y = parent_snapshot.y;
  child.target_x = parent_snapshot.target_x;
  child.target_y = parent_snapshot.target_y;

  nodes_.push_back(child);
  id_to_index_[child.id] = nodes_.size() - 1;
  nodes_[parent_index].children.push_back(child.id);
  return child.id;
}

std::vector<int> DecodeTree::ExpandNode(int node_id,
                                        DecodingStrategy strategy,
                                        const StrategyParams& params,
                                        const model::ToyTransformer& model,
                                        std::mt19937* rng) {
  ApplyLimitsFromParams(params);
  DecodeNode* parent = GetNodeMutable(node_id);
  if (parent == nullptr || parent->pruned) {
    return {};
  }
  if (parent->depth >= max_depth_ || static_cast<int>(nodes_.size()) >= max_nodes_) {
    return {};
  }
  if (!parent->children.empty()) {
    return parent->children;
  }

  std::vector<int> created;
  const std::vector<int> parent_tokens = parent->token_ids;
  const std::vector<float> raw_probs = model.PredictNextTokenProbs(parent_tokens, params.temperature);
  const std::vector<float> probs = SanitizeProbs(raw_probs);
  const int vocab_limit = std::max(1, static_cast<int>(probs.size()));
  const int fallback = Argmax(probs);
  const float fallback_prob = probs.empty() ? 1.0f : probs[fallback];

  if (strategy == DecodingStrategy::kGreedy) {
    auto best = TopK(probs, 1);
    if (best.empty()) {
      best.push_back(TokenProb{fallback, fallback_prob});
    }
    if (!best.empty()) {
      const int child_id = AppendChild(node_id, best.front().token_id, best.front().prob, true, false, true);
      if (child_id >= 0) {
        created.push_back(child_id);
      }
    }
    return created;
  }

  if (strategy == DecodingStrategy::kTopK) {
    const int k = std::clamp(params.top_k, 1, vocab_limit);
    const auto top_k = TopK(probs, k);
    const int sampled_index = SampleIndex(top_k, rng);
    for (size_t i = 0; i < top_k.size(); ++i) {
      const int child_id = AppendChild(
          node_id, top_k[i].token_id, top_k[i].prob, true, false, static_cast<int>(i) == sampled_index);
      if (child_id >= 0) {
        created.push_back(child_id);
      }
    }
    if (created.empty()) {
      const int child_id = AppendChild(node_id, fallback, fallback_prob, true, false, true);
      if (child_id >= 0) {
        created.push_back(child_id);
      }
    }
    return created;
  }

  if (strategy == DecodingStrategy::kTopP) {
    const auto top_p = TopP(probs, params.top_p);
    const int sampled_index = SampleIndex(top_p, rng);
    for (size_t i = 0; i < top_p.size(); ++i) {
      const int child_id = AppendChild(
          node_id, top_p[i].token_id, top_p[i].prob, true, false, static_cast<int>(i) == sampled_index);
      if (child_id >= 0) {
        created.push_back(child_id);
      }
    }
    if (created.empty()) {
      const int child_id = AppendChild(node_id, fallback, fallback_prob, true, false, true);
      if (child_id >= 0) {
        created.push_back(child_id);
      }
    }
    return created;
  }

  if (strategy == DecodingStrategy::kTopKThenTopP) {
    const int k = std::clamp(params.top_k, 1, vocab_limit);
    const auto candidates = TopKThenTopP(probs, k, params.top_p);
    const int sampled_index = SampleIndex(candidates, rng);
    for (size_t i = 0; i < candidates.size(); ++i) {
      const int child_id = AppendChild(
          node_id, candidates[i].token_id, candidates[i].prob, true, false, static_cast<int>(i) == sampled_index);
      if (child_id >= 0) {
        created.push_back(child_id);
      }
    }
    if (created.empty()) {
      const int child_id = AppendChild(node_id, fallback, fallback_prob, true, false, true);
      if (child_id >= 0) {
        created.push_back(child_id);
      }
    }
    return created;
  }

  const int branch_k = std::clamp(std::max(params.branch_factor, params.beam_width * 2), 1, vocab_limit);
  const auto beam_candidates = TopK(probs, branch_k);
  for (size_t i = 0; i < beam_candidates.size(); ++i) {
    const bool keep = static_cast<int>(i) < std::max(1, params.beam_width);
    const int child_id = AppendChild(node_id,
                                     beam_candidates[i].token_id,
                                     beam_candidates[i].prob,
                                     keep,
                                     !keep,
                                     false);
    if (child_id >= 0) {
      created.push_back(child_id);
    }
  }
  if (created.empty()) {
    const int child_id = AppendChild(node_id, fallback, fallback_prob, true, false, true);
    if (child_id >= 0) {
      created.push_back(child_id);
    }
  }

  active_beam_ids_.clear();
  for (size_t i = 0; i < created.size(); ++i) {
    if (i < static_cast<size_t>(std::max(1, params.beam_width))) {
      active_beam_ids_.push_back(created[i]);
    }
  }
  return created;
}

std::vector<int> DecodeTree::StepBeamSearch(const StrategyParams& params,
                                            const model::ToyTransformer& model) {
  ApplyLimitsFromParams(params);
  std::vector<int> frontier = active_beam_ids_;
  if (frontier.empty()) {
    frontier = {root_id_};
  }

  std::vector<int> all_new_children;
  for (int node_id : frontier) {
    const DecodeNode* beam = GetNode(node_id);
    if (beam == nullptr || beam->pruned) {
      continue;
    }
    if (beam->depth >= max_depth_ || static_cast<int>(nodes_.size()) >= max_nodes_) {
      continue;
    }

    if (!beam->children.empty()) {
      for (int child_id : beam->children) {
        all_new_children.push_back(child_id);
      }
      continue;
    }

    const std::vector<float> probs = SanitizeProbs(model.PredictNextTokenProbs(beam->token_ids, params.temperature));
    const int vocab_limit = std::max(1, static_cast<int>(probs.size()));
    const int fallback = Argmax(probs);
    const float fallback_prob = probs.empty() ? 1.0f : probs[fallback];
    const int branch_k = std::clamp(std::max(params.branch_factor, params.beam_width * 2), 1, vocab_limit);
    const auto top = TopK(probs, branch_k);

    for (const TokenProb& token_prob : top) {
      const int child_id = AppendChild(node_id, token_prob.token_id, token_prob.prob, true, false, false);
      if (child_id >= 0) {
        all_new_children.push_back(child_id);
      }
    }
    if (top.empty()) {
      const int child_id = AppendChild(node_id, fallback, fallback_prob, true, false, true);
      if (child_id >= 0) {
        all_new_children.push_back(child_id);
      }
    }
  }

  std::sort(all_new_children.begin(), all_new_children.end(), [&](int a, int b) {
    const DecodeNode* na = GetNode(a);
    const DecodeNode* nb = GetNode(b);
    if (na == nullptr || nb == nullptr) {
      return false;
    }
    return na->cumulative_logprob > nb->cumulative_logprob;
  });

  const int keep_count = std::max(1, params.beam_width);
  active_beam_ids_.clear();
  for (size_t i = 0; i < all_new_children.size(); ++i) {
    DecodeNode* child = GetNodeMutable(all_new_children[i]);
    if (child == nullptr) {
      continue;
    }
    child->kept = static_cast<int>(i) < keep_count;
    child->pruned = !child->kept;
    if (child->kept) {
      active_beam_ids_.push_back(child->id);
    }
  }

  return active_beam_ids_;
}

std::vector<int> DecodeTree::Breadcrumb(int node_id) const {
  std::vector<int> reversed;
  const DecodeNode* current = GetNode(node_id);
  while (current != nullptr) {
    reversed.push_back(current->id);
    if (current->parent_id < 0) {
      break;
    }
    current = GetNode(current->parent_id);
  }

  std::vector<int> out(reversed.rbegin(), reversed.rend());
  return out;
}

}  // namespace explainer::decode
