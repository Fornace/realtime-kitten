// Voice presets for the student_w4 decoder.
//
// Reads one entry out of the released `cpp/student_w4/voices.json` (39 MB, 125
// voices). Only the fields the decoder needs are materialised: the speaker
// x-vector, the reference prompt tokens and their mel frames (2 per token), and
// the reference utterance tokens (used as a token stream for end-to-end runs).
// Everything else in the file is skipped, not parsed.
#pragma once

#include <string>
#include <vector>

namespace vocoder {

struct Voice {
  std::string name;
  std::string transcript;
  std::vector<float> xvec;            // speaker embedding [192]
  std::vector<int> prompt_token;      // voice prompt codec tokens
  std::vector<float> prompt_feat;     // [frames * 80], frame-major, 2 frames/token
  int prompt_frames = 0;
  std::vector<int> reference_tokens;  // the voice's reference utterance
};

// Throws if the file or the voice is missing.
Voice load_voice(const std::string& json_path, const std::string& name);

// Voice names in file order (for CLI help / listing).
std::vector<std::string> list_voices(const std::string& json_path);

}  // namespace vocoder
