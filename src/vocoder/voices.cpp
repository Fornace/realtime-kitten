// Minimal JSON reader for voices.json: a recursive-descent parser that walks the
// top-level object and only materialises the requested voice, skipping the rest
// with a balanced-bracket scan so the 39 MB file costs one pass and a few MB.

#include "voices.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace vocoder {
namespace {

struct Reader {
  const char* p;
  const char* end;

  explicit Reader(const std::string& s) : p(s.data()), end(s.data() + s.size()) {}

  void ws() {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
  }
  char peek() {
    ws();
    if (p >= end) throw std::runtime_error("json: unexpected end");
    return *p;
  }
  void expect(char c) {
    if (peek() != c)
      throw std::runtime_error(std::string("json: expected '") + c + "' at offset " +
                               std::to_string(p - end));
    ++p;
  }
  bool accept(char c) {
    if (p < end && peek() == c) {
      ++p;
      return true;
    }
    return false;
  }
  std::string string() {
    expect('"');
    std::string out;
    while (p < end && *p != '"') {
      if (*p == '\\') {
        ++p;
        if (p >= end) break;
        switch (*p) {
          case 'n': out += '\n'; break;
          case 't': out += '\t'; break;
          case 'r': out += '\r'; break;
          case 'b': out += '\b'; break;
          case 'f': out += '\f'; break;
          case 'u': {
            if (end - p < 5) throw std::runtime_error("json: bad \\u escape");
            unsigned code = unsigned(std::strtoul(std::string(p + 1, 4).c_str(),
                                                  nullptr, 16));
            // enough for ASCII transcripts; other code points become '?'
            out += code < 128 ? char(code) : '?';
            p += 4;
            break;
          }
          default: out += *p; break;
        }
        ++p;
      } else {
        out += *p++;
      }
    }
    expect('"');
    return out;
  }
  double number() {
    ws();
    char* stop = nullptr;
    double v = std::strtod(p, &stop);
    if (stop == p) throw std::runtime_error("json: bad number");
    p = stop;
    return v;
  }
  void skip_value() {
    char c = peek();
    if (c == '"') {
      string();
      return;
    }
    if (c == '{' || c == '[') {
      int depth = 0;
      while (p < end) {
        char d = *p;
        if (d == '"') {  // strings may contain brackets
          string();
          continue;
        }
        if (d == '{' || d == '[') ++depth;
        if (d == '}' || d == ']') {
          --depth;
          ++p;
          if (depth == 0) return;
          continue;
        }
        ++p;
      }
      throw std::runtime_error("json: unterminated container");
    }
    number();
  }
  // Nested numeric array -> flat values + dims.
  void numbers(std::vector<double>& out, std::vector<int>& dims) {
    expect('[');
    dims.push_back(0);
    if (peek() == ']') {
      ++p;
      return;
    }
    while (true) {
      if (peek() == '[') {
        std::vector<int> inner;
        numbers(out, inner);
        if (dims.size() == 1) dims.insert(dims.end(), inner.begin(), inner.end());
        ++dims.back();
      } else {
        out.push_back(number());
        ++dims.back();
      }
      if (accept(',')) continue;
      expect(']');
      break;
    }
  }
};

}  // namespace

std::vector<std::string> list_voices(const std::string& json_path) {
  std::ifstream f(json_path);
  if (!f) throw std::runtime_error("cannot open " + json_path);
  std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  Reader r(s);
  std::vector<std::string> names;
  r.expect('{');
  if (r.accept('}')) return names;
  while (true) {
    names.push_back(r.string());
    r.expect(':');
    r.skip_value();
    if (r.accept(',')) continue;
    r.expect('}');
    break;
  }
  return names;
}

Voice load_voice(const std::string& json_path, const std::string& name) {
  std::ifstream f(json_path);
  if (!f) throw std::runtime_error("cannot open " + json_path);
  std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  Reader r(s);
  r.expect('{');
  bool found = false;
  Voice v;
  while (true) {
    std::string key = r.string();
    r.expect(':');
    if (key != name) {
      r.skip_value();
      if (r.accept(',')) continue;
      break;
    }
    found = true;
    v.name = key;
    r.expect('{');
    if (!r.accept('}')) {
      while (true) {
        std::string field = r.string();
        r.expect(':');
        auto floats = [&](std::vector<float>& dst) {
          std::vector<double> vals;
          std::vector<int> dims;
          r.numbers(vals, dims);
          dst.assign(vals.begin(), vals.end());
        };
        auto ints = [&](std::vector<int>& dst) {
          std::vector<double> vals;
          std::vector<int> dims;
          r.numbers(vals, dims);
          dst.clear();
          dst.reserve(vals.size());
          for (double d : vals) dst.push_back(int(std::lround(d)));
        };
        if (field == "embedding") {
          floats(v.xvec);
        } else if (field == "prompt_token") {
          ints(v.prompt_token);
        } else if (field == "prompt_feat") {
          std::vector<double> vals;
          std::vector<int> dims;
          r.numbers(vals, dims);
          v.prompt_feat.assign(vals.begin(), vals.end());
          v.prompt_frames = dims.size() == 3 ? dims[1] * dims[2] / 80
                                             : int(vals.size() / 80);
          v.prompt_frames = int(v.prompt_feat.size() / 80);
        } else if (field == "reference_tokens") {
          ints(v.reference_tokens);
        } else if (field == "transcript") {
          v.transcript = r.string();
        } else {
          r.skip_value();
        }
        if (r.accept(',')) continue;
        r.expect('}');
        break;
      }
    }
    if (r.accept(',')) continue;
    break;
  }
  if (!found) throw std::runtime_error("voice not found: " + name);
  if (v.xvec.empty()) throw std::runtime_error("voice has no embedding: " + name);
  if (v.prompt_token.empty()) throw std::runtime_error("voice has no prompt_token: " + name);
  if (v.prompt_frames < 2 * int(v.prompt_token.size()))
    throw std::runtime_error("voice prompt_feat shorter than 2 frames/token");
  return v;
}

}  // namespace vocoder
