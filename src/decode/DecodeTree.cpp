#include "decode/DecodeTree.h"

#include <algorithm>
#include <cmath>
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

std::vector<DecodeTree::TokenProb> DecodeTree::TopK(const std::vector<float>& probs, int k) {
  if (probs.empty() || k <= 0) {
    return {};
  }
  k = std::min(k, static_cast<int>(probs.size()));

  std::vector<int> ids(probs.size(), 0);
  std::iota(ids.begin(), ids.end(), 0);
  std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](int a, int b) {
    return probs[a] > probs[b];
  });

  std::vector<TokenProb> out;
  out.reserve(k);
  for (int i = 0; i < k; ++i) {
    out.push_back(TokenProb{ids[i], probs[ids[i]]});
  }
  return out;
}

std::vector<DecodeTree::TokenProb> DecodeTree::TopP(const std::vector<float>& probs, float p) {
  if (probs.empty()) {
    return {};
  }

  p = std::clamp(p, 0.01f, 1.0f);

  std::vector<int> ids(probs.size(), 0);
  std::iota(ids.begin(), ids.end(), 0);
  std::sort(ids.begin(), ids.end(), [&](int a, int b) {
    return probs[a] > probs[b];
  });

  std::vector<TokenProb> out;
  float cumulative = 0.0f;
  for (int token_id : ids) {
    out.push_back(TokenProb{token_id, probs[token_id]});
    cumulative += probs[token_id];
    if (cumulative >= p) {
      break;
    }
  }

  if (out.empty()) {
    out.push_back(TokenProb{ids.front(), probs[ids.front()]});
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
    weights.push_back(std::max(0.0f, token_prob.prob));
  }

  std::discrete_distribution<int> dist(weights.begin(), weights.end());
  return dist(*rng);
}

int DecodeTree::AppendChild(const DecodeNode& parent,
                            int token_id,
                            float prob,
                            bool kept,
                            bool pruned,
                            bool sampled) {
  DecodeNode child;
  child.id = next_node_id_++;
  child.parent_id = parent.id;
  child.depth = parent.depth + 1;
  child.token_ids = parent.token_ids;
  child.token_ids.push_back(token_id);
  child.edge_token_id = token_id;
  child.edge_prob = prob;
  child.cumulative_logprob = parent.cumulative_logprob + std::log(std::max(prob, kLogProbEps));
  child.kept = kept;
  child.pruned = pruned;
  child.sampled = sampled;
  child.x = parent.x;
  child.y = parent.y;
  child.target_x = parent.target_x;
  child.target_y = parent.target_y;

  nodes_.push_back(child);
  id_to_index_[child.id] = nodes_.size() - 1;
  DecodeNode* parent_mutable = GetNodeMutable(parent.id);
  if (parent_mutable != nullptr) {
    parent_mutable->children.push_back(child.id);
  }
  return child.id;
}

std::vector<int> DecodeTree::ExpandNode(int node_id,
                                        DecodingStrategy strategy,
                                        const StrategyParams& params,
                                        const model::ToyTransformer& model,
                                        std::mt19937* rng) {
  DecodeNode* parent = GetNodeMutable(node_id);
  if (parent == nullptr || parent->pruned) {
    return {};
  }
  if (!parent->children.empty()) {
    return parent->children;
  }

  std::vector<int> created;
  const std::vector<float> probs = model.PredictNextTokenProbs(parent->token_ids, params.temperature);

  if (strategy == DecodingStrategy::kGreedy) {
    const auto best = TopK(probs, 1);
    if (!best.empty()) {
      const int child_id = AppendChild(*parent, best.front().token_id, best.front().prob, true, false, true);
      created.push_back(child_id);
    }
    return created;
  }

  if (strategy == DecodingStrategy::kTopK) {
    const int k = std::max(1, params.top_k);
    const auto top_k = TopK(probs, k);
    const int sampled_index = SampleIndex(top_k, rng);
    for (size_t i = 0; i < top_k.size(); ++i) {
      const int child_id =
          AppendChild(*parent, top_k[i].token_id, top_k[i].prob, true, false, static_cast<int>(i) == sampled_index);
      created.push_back(child_id);
    }
    return created;
  }

  if (strategy == DecodingStrategy::kTopP) {
    const auto top_p = TopP(probs, params.top_p);
    const int sampled_index = SampleIndex(top_p, rng);
    for (size_t i = 0; i < top_p.size(); ++i) {
      const int child_id =
          AppendChild(*parent, top_p[i].token_id, top_p[i].prob, true, false, static_cast<int>(i) == sampled_index);
      created.push_back(child_id);
    }
    return created;
  }

  const int branch_k = std::max(1, std::max(params.branch_factor, params.beam_width * 2));
  const auto beam_candidates = TopK(probs, branch_k);
  for (size_t i = 0; i < beam_candidates.size(); ++i) {
    const bool keep = static_cast<int>(i) < std::max(1, params.beam_width);
    const int child_id = AppendChild(*parent,
                                     beam_candidates[i].token_id,
                                     beam_candidates[i].prob,
                                     keep,
                                     !keep,
                                     false);
    created.push_back(child_id);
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
  std::vector<int> frontier = active_beam_ids_;
  if (frontier.empty()) {
    frontier = {root_id_};
  }

  std::vector<int> all_new_children;
  for (int node_id : frontier) {
    DecodeNode* beam = GetNodeMutable(node_id);
    if (beam == nullptr || beam->pruned) {
      continue;
    }

    if (!beam->children.empty()) {
      for (int child_id : beam->children) {
        all_new_children.push_back(child_id);
      }
      continue;
    }

    const std::vector<float> probs = model.PredictNextTokenProbs(beam->token_ids, params.temperature);
    const int branch_k = std::max(1, std::max(params.branch_factor, params.beam_width * 2));
    const auto top = TopK(probs, branch_k);

    for (const TokenProb& token_prob : top) {
      const int child_id = AppendChild(*beam, token_prob.token_id, token_prob.prob, true, false, false);
      all_new_children.push_back(child_id);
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
