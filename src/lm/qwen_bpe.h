// Qwen3 BPE tokenizer (tokenizer.json contract) for the KittenTTS 2 language model.
//
// NFC normalize -> split on added tokens -> GPT-2-style regex pre-tokenization ->
// byte-level BPE with the pinned merge ranks. add_special_tokens=False semantics:
// no template tokens are added, and special tokens written into the text map to
// their own ids.
//
// The pre-tokenizer reproduces the tokenizer.json Split regex
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
//    ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// leftmost-alternative with the regex's own backtracking, on NFC-normalized text.
// It is the same implementation as fornace-talks/engine/voxturn/src/tokenizer.cpp,
// validated there against the pinned Python tokenizer, and re-validated here by
// tok_check against AutoTokenizer on the 115 voice transcripts plus hard cases.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace kitten {

class BpeTokenizer {
 public:
  // Parses tokenizer.json. Throws std::runtime_error on malformed or unsupported input.
  void load(const std::string& tokenizer_json_path);

  // Encodes text, recognizing added special tokens. Safe to call concurrently.
  std::vector<int32_t> encode(std::string_view text) const;

  // Vocabulary id for one token string, or -1.
  int32_t id(std::string_view token) const;

  int32_t vocab_size() const {
    return static_cast<int32_t>(id_of_.size() + added_.size());
  }

 private:
  std::unordered_map<std::string, int32_t> id_of_;
  std::unordered_map<int32_t, std::string> str_of_;
  std::unordered_map<std::string, int32_t> added_;
  std::unordered_map<uint64_t, int32_t> merge_rank_;
  mutable std::unordered_map<uint64_t, int32_t> merge_merged_;
};

}  // namespace kitten
