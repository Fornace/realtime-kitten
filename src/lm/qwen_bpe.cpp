#include "qwen_bpe.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

#include "minjson.h"
#include "unicode.h"

namespace kitten {
namespace {

// GPT-2 byte-level map: every byte -> visible unicode codepoint.
std::array<int, 256> byte_encoder() {
  std::array<int, 256> be{};
  int n = 0;
  for (int b = 0; b < 256; ++b) {
    bool keep = (b >= '!' && b <= '~') || (b >= 0xA1 && b != 0xAD);
    be[b] = keep ? b : 256 + n++;
  }
  return be;
}

// Pre-tokenizer: exact semantics of the tokenizer.json Split regex, over NFC UTF-32.
void pretokenize(const std::u32string& s, std::vector<std::pair<size_t, size_t>>& out) {
  size_t i = 0, n = s.size();
  auto is_nl = [](uint32_t c) { return c == '\r' || c == '\n'; };
  auto lower = [](uint32_t c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; };
  while (i < n) {
    uint32_t c0 = s[i];
    // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (c0 == '\'' && i + 1 < n) {
      uint32_t c1 = lower(s[i + 1]);
      size_t len = 0;
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        len = 2;
      } else if (i + 2 < n && ((c1 == 'r' && lower(s[i + 2]) == 'e') ||
                               (c1 == 'v' && lower(s[i + 2]) == 'e') ||
                               (c1 == 'l' && lower(s[i + 2]) == 'l'))) {
        len = 3;
      }
      if (len) {
        out.push_back({i, i + len});
        i += len;
        continue;
      }
    }
    // 2. [^\r\n\p{L}\p{N}]?\p{L}+
    {
      size_t j = i;
      if (j < n && !is_nl(s[j]) && !uni::is_L(s[j]) && !uni::is_N(s[j])) ++j;
      size_t le = j;
      while (le < n && uni::is_L(s[le])) ++le;
      if (le > j) {
        out.push_back({i, le});
        i = le;
        continue;
      }
    }
    // 3. \p{N}
    if (uni::is_N(c0)) {
      out.push_back({i, i + 1});
      ++i;
      continue;
    }
    // 4. " ?[^\s\p{L}\p{N}]+[\r\n]*"
    {
      size_t j = i;
      if (j < n && s[j] == ' ') ++j;
      size_t se = j;
      while (se < n && !uni::is_ws(s[se]) && !uni::is_L(s[se]) && !uni::is_N(s[se])) ++se;
      if (se > j) {
        while (se < n && is_nl(s[se])) ++se;
        out.push_back({i, se});
        i = se;
        continue;
      }
    }
    // 5. "\s*[\r\n]+", 6. "\s+(?!\S)", 7. "\s+"
    if (uni::is_ws(c0)) {
      size_t we = i;
      while (we < n && uni::is_ws(s[we])) ++we;
      size_t last_nl = i;
      for (size_t k = i; k < we; ++k)
        if (is_nl(s[k])) last_nl = k + 1;
      if (last_nl > i) {
        out.push_back({i, last_nl});
        i = last_nl;
        continue;
      }
      if (we == n) {
        out.push_back({i, we});
        i = we;
        continue;
      }
      if (we - i >= 2) {
        out.push_back({i, we - 1});
        i = we - 1;
        continue;
      }
      out.push_back({i, i + 1});
      ++i;
      continue;
    }
    std::string utf8;
    uni::u32_to_utf8(std::u32string(1, c0), utf8);
    throw std::runtime_error("pretokenizer: no alternative matched for U+" +
                             std::to_string(c0));
  }
}

inline uint64_t pair_key(int32_t l, int32_t r) {
  return (static_cast<uint64_t>(static_cast<uint32_t>(l)) << 32) |
         static_cast<uint32_t>(r);
}

}  // namespace

void BpeTokenizer::load(const std::string& tokenizer_json_path) {
  std::ifstream f(tokenizer_json_path, std::ios::binary);
  if (!f) throw std::runtime_error("open tokenizer.json failed: " + tokenizer_json_path);
  std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::string err;
  auto jp = vt::Json::parse(buf, err);
  if (!jp) throw std::runtime_error("tokenizer.json parse: " + err);
  const vt::Json& j = *jp;
  const auto& model = j["model"];
  if (!model.get("type") || model["type"].str != "BPE") {
    throw std::runtime_error("tokenizer.json is not a BPE model");
  }
  id_of_.clear();
  str_of_.clear();
  added_.clear();
  merge_rank_.clear();
  merge_merged_.clear();

  for (const auto& kv : model["vocab"].obj) {
    int32_t token_id = static_cast<int32_t>(kv.second->int_value());
    id_of_[kv.first] = token_id;
    str_of_[token_id] = kv.first;
  }
  int32_t rank = 0;
  for (const auto& m : model["merges"].arr) {
    std::string l, r;
    if (m->is_arr()) {
      l = m->arr[0]->str;
      r = m->arr[1]->str;
    } else {
      const std::string& s = m->str;
      auto sp = s.find(' ');
      if (sp == std::string::npos) throw std::runtime_error("malformed merge: " + s);
      l = s.substr(0, sp);
      r = s.substr(sp + 1);
    }
    auto li = id_of_.find(l);
    auto ri = id_of_.find(r);
    if (li == id_of_.end() || ri == id_of_.end()) {
      throw std::runtime_error("merge references a token missing from vocab: " + l + " " + r);
    }
    merge_rank_[pair_key(li->second, ri->second)] = rank++;
  }
  for (const auto& a : j["added_tokens"].arr) {
    if (!a->get("content") || !a->get("id")) continue;
    added_[(*a)["content"].str] = static_cast<int32_t>((*a)["id"].int_value());
  }
}

int32_t BpeTokenizer::id(std::string_view token) const {
  auto it = id_of_.find(std::string(token));
  return it == id_of_.end() ? -1 : it->second;
}

std::vector<int32_t> BpeTokenizer::encode(std::string_view text) const {
  if (text.empty()) return {};
  std::vector<int32_t> ids;

  // Split on added tokens first: longest match at each position.
  struct Seg {
    size_t a, b;
    bool added;
    int32_t id;
  };
  std::vector<Seg> segs;
  size_t i = 0;
  while (i < text.size()) {
    size_t best = 0;
    int32_t best_id = -1;
    for (const auto& kv : added_) {
      if (kv.first.size() > best && text.compare(i, kv.first.size(), kv.first) == 0) {
        best = kv.first.size();
        best_id = kv.second;
      }
    }
    if (best) {
      segs.push_back({i, i + best, true, best_id});
      i += best;
      continue;
    }
    size_t j = i;
    while (j < text.size()) {
      bool hit = false;
      for (const auto& kv : added_) {
        if (text.compare(j, kv.first.size(), kv.first) == 0) {
          hit = true;
          break;
        }
      }
      if (hit) break;
      ++j;
    }
    segs.push_back({i, j, false, -1});
    i = j;
  }

  static const std::array<int, 256> kByteEncoder = byte_encoder();
  for (const auto& seg : segs) {
    if (seg.added) {
      ids.push_back(seg.id);
      continue;
    }
    std::u32string u32;
    uni::utf8_to_u32(std::string(text.substr(seg.a, seg.b - seg.a)), u32);
    std::u32string normalized = uni::nfc(u32);
    std::vector<std::pair<size_t, size_t>> pieces;
    pretokenize(normalized, pieces);
    for (const auto& piece : pieces) {
      std::string utf8;
      uni::u32_to_utf8(normalized.substr(piece.first, piece.second - piece.first), utf8);
      std::vector<int32_t> seq;
      seq.reserve(utf8.size());
      for (unsigned char c : utf8) {
        std::string tok;
        uni::u32_to_utf8(std::u32string(1, static_cast<uint32_t>(kByteEncoder[c])), tok);
        auto it = id_of_.find(tok);
        if (it == id_of_.end()) {
          throw std::runtime_error("byte-level token missing from vocab for byte " +
                                   std::to_string(static_cast<int>(c)));
        }
        seq.push_back(it->second);
      }
      while (seq.size() > 1) {
        int32_t best_rank = std::numeric_limits<int32_t>::max();
        size_t best_i = SIZE_MAX;
        for (size_t k = 0; k + 1 < seq.size(); ++k) {
          auto it = merge_rank_.find(pair_key(seq[k], seq[k + 1]));
          if (it != merge_rank_.end() && it->second < best_rank) {
            best_rank = it->second;
            best_i = k;
          }
        }
        if (best_i == SIZE_MAX) break;
        const int32_t l = seq[best_i], r = seq[best_i + 1];
        int32_t merged = -1;
        const uint64_t key = pair_key(l, r);
        auto mit = merge_merged_.find(key);
        if (mit != merge_merged_.end()) {
          merged = mit->second;
        } else {
          auto lit = str_of_.find(l);
          auto rit = str_of_.find(r);
          if (lit == str_of_.end() || rit == str_of_.end()) {
            throw std::runtime_error("merge produced unknown token");
          }
          auto vit = id_of_.find(lit->second + rit->second);
          if (vit != id_of_.end()) {
            merged = vit->second;
            merge_merged_[key] = merged;
          }
        }
        if (merged < 0) throw std::runtime_error("merge produced unknown token");
        seq[best_i] = merged;
        seq.erase(seq.begin() + static_cast<long>(best_i) + 1);
      }
      ids.insert(ids.end(), seq.begin(), seq.end());
    }
  }
  return ids;
}

}  // namespace kitten
