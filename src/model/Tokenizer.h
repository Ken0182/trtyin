#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace explainer::model {

enum class TokenClass {
  kSpecial = 0,
  kWord = 1,
  kNumber = 2,
  kPunctuation = 3,
  kUnknown = 4
};

struct TokenizerOptions {
  bool lowercase_words = true;
  bool split_punctuation = true;
  bool apostrophe_in_word = true;
  bool underscore_in_word = true;
};

struct TokenSpan {
  std::string text;
  int start = -1;  // inclusive byte index
  int end = -1;    // exclusive byte index
  TokenClass token_class = TokenClass::kUnknown;
};

class Tokenizer {
 public:
  explicit Tokenizer(int target_vocab_size = 512);

  void SetOptions(const TokenizerOptions& options);
  const TokenizerOptions& options() const { return options_; }

  std::vector<std::string> Tokenize(const std::string& text) const;
  std::vector<TokenSpan> TokenizeWithSpans(const std::string& text) const;
  std::vector<int> Encode(const std::string& text, bool add_bos = true, bool add_eos = false);
  std::string Decode(const std::vector<int>& ids, bool skip_special = true) const;

  int TokenToId(const std::string& token) const;
  const std::string& IdToToken(int id) const;
  TokenClass ClassifyTokenText(const std::string& token) const;
  TokenClass ClassifyTokenId(int id) const;
  static const char* TokenClassName(TokenClass token_class);

  int bos_id() const { return bos_id_; }
  int eos_id() const { return eos_id_; }
  int pad_id() const { return pad_id_; }
  int unk_id() const { return unk_id_; }
  int vocab_size() const { return static_cast<int>(id_to_token_.size()); }

 private:
  static bool IsWordChar(char c, const TokenizerOptions& options);
  static bool IsNumberToken(const std::string& token);
  static bool IsPunctuationToken(const std::string& token);
  static std::string ToLower(std::string text);

  int AddToken(const std::string& token);
  int LookupOrAdd(const std::string& token);
  void BuildBaseVocab(int target_vocab_size);

  int target_vocab_size_ = 0;
  int pad_id_ = 0;
  int unk_id_ = 1;
  int bos_id_ = 2;
  int eos_id_ = 3;
  TokenizerOptions options_{};
  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, int> token_to_id_;
};

}  // namespace explainer::model
