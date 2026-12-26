#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::window_prompt {

struct TimeSpan {
  double start_s = 0.0;
  double end_s = 0.0;
};

struct SplitResult {
  std::vector<std::string> texts;
  int beat_count = 0;
  bool had_separator = false;
  bool sliced_by_time = false;
};

std::vector<std::string> split_beats(std::string_view prompt, bool allow_single_pipe = true);

SplitResult split(std::string_view prompt, std::span<const TimeSpan> windows, bool allow_single_pipe = true);

}
