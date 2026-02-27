#pragma once

#include <string>
#include <unordered_map>
#include <vector>

namespace explainer::model {

class Tokenizer {
 public:
  explicit Tokenizer(int target_vocab_size = 512);

  std::vector<std::string> Tokenize(const std::string& text) const;
  std::vector<int> Encode(const std::string& text, bool add_bos = true, bool add_eos = false);
  std::string Decode(const std::vector<int>& ids, bool skip_special = true) const;

  int TokenToId(const std::string& token) const;
  const std::string& IdToToken(int id) const;

  int bos_id() const { return bos_id_; }
  int eos_id() const { return eos_id_; }
  int pad_id() const { return pad_id_; }
  int unk_id() const { return unk_id_; }
  int vocab_size() const { return static_cast<int>(id_to_token_.size()); }

 private:
  static bool IsWordChar(char c);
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
  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, int> token_to_id_;
};

}  // namespace explainer::model
