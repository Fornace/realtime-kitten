// Unicode property lookups (L, N, White_Space) and full NFC normalization, matching the
// Unicode version of the generated tables (see tools/gen_unicode_tables.py).
// Hangul composition/decomposition is algorithmic per Unicode 3.12 conformance.
#pragma once
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "unicode_tables.h"

namespace uni {

inline bool in_ranges(uint32_t cp, const uint32_t* r, uint32_t n) {
  uint32_t lo = 0, hi = n;
  while (lo < hi) {
    uint32_t mid = (lo + hi) / 2;
    if (cp < r[2 * mid]) hi = mid;
    else if (cp > r[2 * mid + 1]) lo = mid + 1;
    else return true;
  }
  return false;
}
inline bool is_L(uint32_t cp) { return in_ranges(cp, U_L, U_L_N); }
inline bool is_N(uint32_t cp) { return in_ranges(cp, U_N, U_N_N); }
inline bool is_ws(uint32_t cp) { return in_ranges(cp, U_WS, U_WS_N); }

inline uint8_t combining(uint32_t cp) {
  uint32_t lo = 0, hi = U_CC_N;
  while (lo < hi) {
    uint32_t mid = (lo + hi) / 2;
    if (cp < U_CC[2 * mid]) hi = mid;
    else if (cp > U_CC[2 * mid]) lo = mid + 1;
    else return (uint8_t)U_CC[2 * mid + 1];
  }
  return 0;
}

// Recursive canonical decomposition via the generated table; Hangul algorithmic.
inline void decompose(uint32_t cp, std::vector<uint32_t>& out) {
  if (cp >= 0xAC00 && cp <= 0xD7A3) {  // Hangul syllable -> algorithmic
    uint32_t s = cp - 0xAC00, l = 0x1100 + s / 588, v = 0x1161 + (s % 588) / 28;
    uint32_t t = s % 28 ? 0x11A7 + s % 28 : 0;
    decompose(l, out); decompose(v, out);
    if (t) decompose(t, out);
    return;
  }
  // variable-length table; build a static (cp -> offset) index once
  static std::vector<uint32_t> off;
  static std::vector<uint32_t> cps;
  if (off.empty()) {
    uint32_t p = 0;
    for (uint32_t i = 0; i < U_DECOMP_N; ++i) {
      cps.push_back(U_DECOMP[p]);
      off.push_back(p);
      p += U_DECOMP[p + 1] + 2;
    }
  }
  uint32_t lo2 = 0, hi2 = (uint32_t)cps.size();
  const uint32_t* found = nullptr;
  while (lo2 < hi2) {
    uint32_t mid = (lo2 + hi2) / 2;
    if (cp < cps[mid]) hi2 = mid;
    else if (cp > cps[mid]) lo2 = mid + 1;
    else { found = &U_DECOMP[off[mid]]; break; }
  }
  if (!found) { out.push_back(cp); return; }
  uint32_t len = found[1];
  for (uint32_t i = 0; i < len; ++i) decompose(found[2 + i], out);
}

inline uint32_t compose_pair(uint32_t a, uint32_t b) {
  // Hangul algorithmic composition
  if (a >= 0x1100 && a <= 0x1112 && b >= 0x1161 && b <= 0x1175)
    return 0xAC00 + ((a - 0x1100) * 21 + (b - 0x1161)) * 28;
  if (a >= 0xAC00 && a <= 0xD7A3 && (a - 0xAC00) % 28 == 0 && b >= 0x11A8 && b <= 0x11C2)
    return a + (b - 0x11A7);
  static std::vector<uint64_t> keys;
  static std::vector<uint32_t> vals;
  if (keys.empty()) {
    for (uint32_t i = 0; i < U_COMPOSE_N; ++i) {
      keys.push_back(((uint64_t)U_COMPOSE[3 * i] << 32) | U_COMPOSE[3 * i + 1]);
      vals.push_back(U_COMPOSE[3 * i + 2]);
    }
  }
  uint64_t k = ((uint64_t)a << 32) | b;
  auto it = std::lower_bound(keys.begin(), keys.end(), k);
  if (it != keys.end() && *it == k) return vals[it - keys.begin()];
  return 0;
}

inline std::u32string nfc(const std::u32string& s) {
  std::vector<uint32_t> d;
  d.reserve(s.size());
  for (uint32_t c : s) decompose(c, d);
  // canonical ordering (stable insertion sort on nonzero combining classes)
  for (size_t i = 1; i < d.size(); ++i) {
    uint8_t ci = combining(d[i]);
    if (!ci) continue;
    size_t j = i;
    while (j > 0 && combining(d[j - 1]) > ci) { std::swap(d[j - 1], d[j]); --j; }
  }
  // UAX#15 composition: blocked when previous char has combining class >= this one's
  // (and is not the starter itself).
  std::u32string out;
  out.reserve(d.size());
  size_t starter_pos = SIZE_MAX;
  uint8_t last_cc = 0;
  for (uint32_t c : d) {
    uint8_t cc = combining(c);
    if (starter_pos != SIZE_MAX && (last_cc < cc || last_cc == 0)) {
      uint32_t comp = compose_pair(out[starter_pos], c);
      if (comp) { out[starter_pos] = comp; continue; }
    }
    out.push_back(c);
    if (cc == 0) { starter_pos = out.size() - 1; last_cc = 0; }
    else if (starter_pos == SIZE_MAX) { /* leading combining mark: stays uncomposed */ }
    else last_cc = cc;
  }
  return out;
}

inline void utf8_to_u32(const std::string& in, std::u32string& out) {
  out.clear();
  for (size_t i = 0; i < in.size();) {
    uint32_t c = (unsigned char)in[i];
    size_t n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
    if (i + n > in.size()) { out.push_back(0xFFFD); ++i; continue; }
    c = n == 1 ? c : n == 2 ? c & 0x1F : n == 3 ? c & 0x0F : c & 0x07;
    for (size_t k = 1; k < n; ++k) c = (c << 6) | ((unsigned char)in[i + k] & 0x3F);
    out.push_back(c); i += n;
  }
}
inline void u32_to_utf8(const std::u32string& in, std::string& out) {
  out.clear();
  for (uint32_t c : in) {
    if (c < 0x80) out += (char)c;
    else if (c < 0x800) { out += (char)(0xC0 | (c >> 6)); out += (char)(0x80 | (c & 0x3F)); }
    else if (c < 0x10000) { out += (char)(0xE0 | (c >> 12)); out += (char)(0x80 | ((c >> 6) & 0x3F)); out += (char)(0x80 | (c & 0x3F)); }
    else { out += (char)(0xF0 | (c >> 18)); out += (char)(0x80 | ((c >> 12) & 0x3F)); out += (char)(0x80 | ((c >> 6) & 0x3F)); out += (char)(0x80 | (c & 0x3F)); }
  }
}

}  // namespace uni
