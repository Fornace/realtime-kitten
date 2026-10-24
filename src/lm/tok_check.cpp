// Encodes each corpus line and prints the ids, one line per input.
//
// The corpus is JSON-lines: one JSON string literal per line, so texts containing
// newlines, tabs and NUL-free control characters survive the file format. The
// companion driver (tools/tok_check.py) writes it and compares against AutoTokenizer.
#include <fstream>
#include <iostream>
#include <string>

#include "minjson.h"
#include "qwen_bpe.h"

int main(int argc, char** argv) {
  if (argc != 3) {
    std::cerr << "usage: tok_check <tokenizer.json> <corpus.jsonl>\n";
    return 2;
  }
  kitten::BpeTokenizer tokenizer;
  tokenizer.load(argv[1]);
  std::ifstream corpus(argv[2], std::ios::binary);
  if (!corpus) {
    std::cerr << "cannot open corpus " << argv[2] << "\n";
    return 2;
  }
  std::string line;
  while (std::getline(corpus, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    std::string err;
    auto parsed = vt::Json::parse(line, err);
    if (!parsed || !parsed->is_str()) {
      std::cerr << "corpus line is not a JSON string: " << err << "\n";
      return 3;
    }
    std::vector<int32_t> ids = tokenizer.encode(parsed->str);
    for (size_t i = 0; i < ids.size(); ++i) {
      if (i) std::cout << ' ';
      std::cout << ids[i];
    }
    std::cout << '\n';
  }
  return 0;
}
