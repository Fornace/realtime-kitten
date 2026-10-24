// Minimal JSON parser (objects, arrays, strings with \u escapes incl. surrogate pairs,
// numbers, bools, null). Sufficient for tokenizer.json / questions.json / config files.
#pragma once
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace vt {

class Json {
 public:
  using Ptr = std::shared_ptr<Json>;
  enum Type { NUL, BOOL, NUM, STR, ARR, OBJ };
  Type type = NUL;
  bool b = false;
  double num = 0;
  std::string str;
  std::vector<Ptr> arr;
  std::vector<std::pair<std::string, Ptr>> obj;  // preserves insertion order

  bool is_null() const { return type == NUL; }
  bool is_obj() const { return type == OBJ; }
  bool is_arr() const { return type == ARR; }
  bool is_str() const { return type == STR; }
  bool is_num() const { return type == NUM; }
  const Ptr get(const std::string& key) const {
    for (auto& kv : obj)
      if (kv.first == key) return kv.second;
    return nullptr;
  }
  const Json& operator[](const std::string& key) const {
    static Json null_json;
    auto p = get(key);
    return p ? *p : null_json;
  }
  const Json& operator[](size_t i) const {
    static Json null_json;
    return i < arr.size() ? *arr[i] : null_json;
  }
  int64_t int_value() const { return (int64_t)llround(num); }

  static Ptr parse(const std::string& text, std::string& err) {
    size_t pos = 0;
    try {
      skip_ws(text, pos);
      auto v = parse_value(text, pos);
      skip_ws(text, pos);
      if (pos != text.size()) throw std::runtime_error("trailing data");
      return v;
    } catch (const std::exception& e) {
      err = e.what();
      return nullptr;
    }
  }

 private:
  static void skip_ws(const std::string& s, size_t& p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
  }
  static Ptr parse_value(const std::string& s, size_t& p) {
    if (p >= s.size()) throw std::runtime_error("eof");
    char c = s[p];
    if (c == '{') {
      auto v = std::make_shared<Json>(); v->type = OBJ; ++p;
      skip_ws(s, p);
      if (p < s.size() && s[p] == '}') { ++p; return v; }
      while (true) {
        skip_ws(s, p);
        auto k = parse_string(s, p);
        skip_ws(s, p);
        if (p >= s.size() || s[p] != ':') throw std::runtime_error("expected ':'");
        ++p;
        skip_ws(s, p);
        auto val = parse_value(s, p);
        v->obj.push_back({k, val});
        skip_ws(s, p);
        if (p < s.size() && s[p] == ',') { ++p; continue; }
        if (p < s.size() && s[p] == '}') { ++p; return v; }
        throw std::runtime_error("expected ',' or '}'");
      }
    }
    if (c == '[') {
      auto v = std::make_shared<Json>(); v->type = ARR; ++p;
      skip_ws(s, p);
      if (p < s.size() && s[p] == ']') { ++p; return v; }
      while (true) {
        skip_ws(s, p);
        auto val = parse_value(s, p);
        v->arr.push_back(val);
        skip_ws(s, p);
        if (p < s.size() && s[p] == ',') { ++p; continue; }
        if (p < s.size() && s[p] == ']') { ++p; return v; }
        throw std::runtime_error("expected ',' or ']'");
      }
    }
    if (c == '"') {
      auto v = std::make_shared<Json>(); v->type = STR; v->str = parse_string(s, p); return v;
    }
    if (s.compare(p, 4, "true") == 0) {
      auto v = std::make_shared<Json>(); v->type = BOOL; v->b = true; p += 4; return v;
    }
    if (s.compare(p, 5, "false") == 0) {
      auto v = std::make_shared<Json>(); v->type = BOOL; v->b = false; p += 5; return v;
    }
    if (s.compare(p, 4, "null") == 0) { ++p += 3; auto v = std::make_shared<Json>(); return v; }
    // number
    char* end = nullptr;
    double d = strtod(s.c_str() + p, &end);
    if (end == s.c_str() + p) throw std::runtime_error("bad value");
    p = end - s.c_str();
    auto v = std::make_shared<Json>(); v->type = NUM; v->num = d; return v;
  }
  static void utf8_append(std::string& out, uint32_t cp) {
    if (cp < 0x80) out += (char)cp;
    else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 0x3F)); }
    else if (cp < 0x10000) {
      out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 0x3F));
      out += (char)(0x80 | (cp & 0x3F));
    } else {
      out += (char)(0xF0 | (cp >> 18)); out += (char)(0x80 | ((cp >> 12) & 0x3F));
      out += (char)(0x80 | ((cp >> 6) & 0x3F)); out += (char)(0x80 | (cp & 0x3F));
    }
  }
  static std::string parse_string(const std::string& s, size_t& p) {
    if (s[p] != '"') throw std::runtime_error("expected string");
    ++p;
    std::string out;
    while (true) {
      if (p >= s.size()) throw std::runtime_error("unterminated string");
      unsigned char c = s[p];
      if (c == '"') { ++p; return out; }
      if (c == '\\') {
        ++p;
        char e = s[p++];
        switch (e) {
          case '"': out += '"'; break;
          case '\\': out += '\\'; break;
          case '/': out += '/'; break;
          case 'b': out += '\b'; break;
          case 'f': out += '\f'; break;
          case 'n': out += '\n'; break;
          case 'r': out += '\r'; break;
          case 't': out += '\t'; break;
          case 'u': {
            auto hex4 = [&](size_t q) -> uint32_t {
              uint32_t v = 0;
              for (int k = 0; k < 4; ++k) {
                char h = s[q + k];
                v = v * 16 + (h <= '9' ? h - '0' : (h | 32) - 'a' + 10);
              }
              return v;
            };
            uint32_t cp = hex4(p);
            p += 4;
            if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= s.size() && s[p] == '\\' && s[p + 1] == 'u') {
              uint32_t lo = hex4(p + 2);
              if (lo >= 0xDC00 && lo <= 0xDFFF) {
                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                p += 6;
              }
            }
            utf8_append(out, cp);
            break;
          }
          default: throw std::runtime_error("bad escape");
        }
      } else {
        out += (char)c;
        ++p;
      }
    }
  }
};

}  // namespace vt
