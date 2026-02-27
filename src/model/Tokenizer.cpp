#include "model/Tokenizer.h"

#include <algorithm>
#include <cctype>
#include <sstream>

namespace explainer::model {

Tokenizer::Tokenizer(int target_vocab_size) {
  BuildBaseVocab(std::max(64, target_vocab_size));
}

std::string Tokenizer::ToLower(std::string text) {
  std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return text;
}

bool Tokenizer::IsWordChar(char c) {
  return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '\'' || c == '_';
}

bool Tokenizer::IsPunctuationToken(const std::string& token) {
  static const std::string punct = ".,!?;:)]}\"'";
  return token.size() == 1 && punct.find(token[0]) != std::string::npos;
}

int Tokenizer::AddToken(const std::string& token) {
  const int id = static_cast<int>(id_to_token_.size());
  id_to_token_.push_back(token);
  token_to_id_[token] = id;
  return id;
}

int Tokenizer::LookupOrAdd(const std::string& token) {
  auto it = token_to_id_.find(token);
  if (it != token_to_id_.end()) {
    return it->second;
  }
  if (static_cast<int>(id_to_token_.size()) < target_vocab_size_) {
    return AddToken(token);
  }
  return unk_id_;
}

void Tokenizer::BuildBaseVocab(int target_vocab_size) {
  target_vocab_size_ = target_vocab_size;
  id_to_token_.clear();
  token_to_id_.clear();

  AddToken("<pad>");
  AddToken("<unk>");
  AddToken("<bos>");
  AddToken("<eos>");

  const std::vector<std::string> punct = {
      ".", ",", "!", "?", ";", ":", "(", ")", "[", "]", "{", "}", "\"", "'", "-", "_", "/", "\\"};
  for (const std::string& token : punct) {
    AddToken(token);
  }

  const std::vector<std::string> common_words = {
      "the",      "a",      "an",      "and",   "or",      "to",       "of",      "in",
      "on",       "with",   "for",     "is",    "are",     "this",     "that",    "it",
      "you",      "we",     "they",    "he",    "she",     "be",       "as",      "at",
      "from",     "by",     "not",     "can",   "will",    "do",       "does",    "explain",
      "model",    "token",  "attention", "layer", "decode",  "tree",     "probability",
      "prompt",   "hello",  "world",   "what",  "how",      "why",      "where",   "when",
      "generate", "text",   "next",    "step",  "sample",   "beam",     "search",  "transformer"};

  for (const std::string& token : common_words) {
    AddToken(token);
  }

  int index = 0;
  while (static_cast<int>(id_to_token_.size()) < target_vocab_size_) {
    std::ostringstream oss;
    oss << "tok_" << index++;
    AddToken(oss.str());
  }
}

std::vector<std::string> Tokenizer::Tokenize(const std::string& text) const {
  std::vector<std::string> tokens;
  std::string current;

  for (char raw : text) {
    const char c = static_cast<char>(raw);
    if (IsWordChar(c)) {
      current.push_back(c);
      continue;
    }
    if (!current.empty()) {
      tokens.push_back(ToLower(current));
      current.clear();
    }
    if (!std::isspace(static_cast<unsigned char>(c))) {
      tokens.emplace_back(1, c);
    }
  }

  if (!current.empty()) {
    tokens.push_back(ToLower(current));
  }
  return tokens;
}

std::vector<int> Tokenizer::Encode(const std::string& text, bool add_bos, bool add_eos) {
  std::vector<int> ids;
  if (add_bos) {
    ids.push_back(bos_id_);
  }

  const std::vector<std::string> tokens = Tokenize(text);
  ids.reserve(ids.size() + tokens.size() + (add_eos ? 1 : 0));
  for (const std::string& token : tokens) {
    ids.push_back(LookupOrAdd(token));
  }

  if (add_eos) {
    ids.push_back(eos_id_);
  }

  return ids;
}

int Tokenizer::TokenToId(const std::string& token) const {
  auto it = token_to_id_.find(token);
  return (it == token_to_id_.end()) ? unk_id_ : it->second;
}

const std::string& Tokenizer::IdToToken(int id) const {
  if (id < 0 || id >= static_cast<int>(id_to_token_.size())) {
    return id_to_token_[unk_id_];
  }
  return id_to_token_[id];
}

std::string Tokenizer::Decode(const std::vector<int>& ids, bool skip_special) const {
  std::string text;
  bool first = true;
  for (int id : ids) {
    const std::string& token = IdToToken(id);
    const bool is_special = !token.empty() && token.front() == '<' && token.back() == '>';
    if (skip_special && is_special) {
      continue;
    }
    const bool is_punct = IsPunctuationToken(token);
    if (!first && !is_punct) {
      text.push_back(' ');
    }
    text += token;
    first = false;
  }
  return text;
}

}  // namespace explainer::model
