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

bool Tokenizer::IsPunctuationToken(const std::string& token) {
  if (token.size() != 1) {
    return false;
  }
  return std::ispunct(static_cast<unsigned char>(token[0])) != 0;
}

bool Tokenizer::IsWordChar(char c, const TokenizerOptions& options) {
  const bool alnum = std::isalnum(static_cast<unsigned char>(c)) != 0;
  if (alnum) {
    return true;
  }
  if (options.apostrophe_in_word && c == '\'') {
    return true;
  }
  if (options.underscore_in_word && c == '_') {
    return true;
  }
  return false;
}

bool Tokenizer::IsNumberToken(const std::string& token) {
  if (token.empty()) {
    return false;
  }
  bool seen_digit = false;
  bool seen_decimal = false;
  size_t index = 0;
  if (token[0] == '+' || token[0] == '-') {
    index = 1;
  }
  for (; index < token.size(); ++index) {
    const char c = token[index];
    if (std::isdigit(static_cast<unsigned char>(c)) != 0) {
      seen_digit = true;
      continue;
    }
    if (c == '.' && !seen_decimal) {
      seen_decimal = true;
      continue;
    }
    return false;
  }
  return seen_digit;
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
  const std::vector<TokenSpan> spans = TokenizeWithSpans(text);
  tokens.reserve(spans.size());
  for (const TokenSpan& span : spans) {
    tokens.push_back(span.text);
  }
  return tokens;
}

std::vector<TokenSpan> Tokenizer::TokenizeWithSpans(const std::string& text) const {
  std::vector<TokenSpan> tokens;
  std::string current;
  int current_start = -1;

  auto push_current = [&]() {
    if (current.empty()) {
      return;
    }
    TokenSpan span;
    span.text = current;
    span.start = current_start;
    span.end = current_start + static_cast<int>(current.size());
    if (options_.lowercase_words && ClassifyTokenText(current) == TokenClass::kWord) {
      span.text = ToLower(span.text);
    }
    span.token_class = ClassifyTokenText(span.text);
    tokens.push_back(span);
    current.clear();
    current_start = -1;
  };

  for (int i = 0; i < static_cast<int>(text.size()); ++i) {
    const char c = text[i];

    if (IsWordChar(c, options_)) {
      if (current.empty()) {
        current_start = i;
      }
      current.push_back(c);
      continue;
    }

    if (!options_.split_punctuation && std::isspace(static_cast<unsigned char>(c)) == 0) {
      if (current.empty()) {
        current_start = i;
      }
      current.push_back(c);
      continue;
    }

    push_current();
    if (std::isspace(static_cast<unsigned char>(c)) == 0) {
      TokenSpan span;
      span.text = std::string(1, c);
      span.start = i;
      span.end = i + 1;
      span.token_class = ClassifyTokenText(span.text);
      tokens.push_back(span);
    }
  }

  push_current();
  return tokens;
}

void Tokenizer::SetOptions(const TokenizerOptions& options) {
  options_ = options;
}

TokenClass Tokenizer::ClassifyTokenText(const std::string& token) const {
  if (token.empty()) {
    return TokenClass::kUnknown;
  }
  const bool is_special = token.size() >= 2 && token.front() == '<' && token.back() == '>';
  if (is_special) {
    return TokenClass::kSpecial;
  }
  if (IsNumberToken(token)) {
    return TokenClass::kNumber;
  }
  if (IsPunctuationToken(token)) {
    return TokenClass::kPunctuation;
  }
  bool all_word = true;
  for (char c : token) {
    if (!IsWordChar(c, options_)) {
      all_word = false;
      break;
    }
  }
  if (all_word) {
    return TokenClass::kWord;
  }
  return TokenClass::kUnknown;
}

TokenClass Tokenizer::ClassifyTokenId(int id) const {
  if (id == unk_id_) {
    return TokenClass::kUnknown;
  }
  return ClassifyTokenText(IdToToken(id));
}

const char* Tokenizer::TokenClassName(TokenClass token_class) {
  switch (token_class) {
    case TokenClass::kSpecial:
      return "special";
    case TokenClass::kWord:
      return "word";
    case TokenClass::kNumber:
      return "number";
    case TokenClass::kPunctuation:
      return "punctuation";
    case TokenClass::kUnknown:
      return "unknown";
  }
  return "unknown";
}

std::vector<int> Tokenizer::Encode(const std::string& text, bool add_bos, bool add_eos) {
  std::vector<int> ids;
  if (add_bos) {
    ids.push_back(bos_id_);
  }

  const std::vector<TokenSpan> spans = TokenizeWithSpans(text);
  ids.reserve(ids.size() + spans.size() + (add_eos ? 1 : 0));
  for (const TokenSpan& span : spans) {
    ids.push_back(LookupOrAdd(span.text));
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
