#include "models/common/window_prompt.h"

#include "core/parse.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::window_prompt {
namespace {

constexpr double k_time_eps = 1e-4;

enum class TimeFmt : std::uint8_t { mm_ss, hh_mm_ss, seconds };

struct ParsedTime {
  double seconds = 0.0;
  TimeFmt fmt = TimeFmt::seconds;
  int frac_digits = 0;
  std::size_t begin = 0;
  std::size_t end = 0;
  std::string unit_suffix;
};

struct CueMatch {
  std::size_t marker_begin = 0;
  std::size_t marker_end = 0;
  ParsedTime t1;
  bool has_t2 = false;
  ParsedTime t2;
};

struct TimedSegment {
  double start_s = 0.0;
  double end_s = std::numeric_limits<double>::infinity();
  std::size_t text_begin = 0;
  std::size_t text_end = 0;
  bool has_cue = false;
  CueMatch cue{};
};

bool is_ascii_digit(char c) noexcept { return c >= '0' && c <= '9'; }
bool is_ascii_alpha(char c) noexcept { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z'); }
bool is_ascii_alnum(char c) noexcept { return is_ascii_alpha(c) || is_ascii_digit(c); }
bool is_hspace(char c) noexcept { return c == ' ' || c == '\t'; }
bool is_ws(char c) noexcept { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

char ascii_lower_ch(char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

bool iequals_at(std::string_view s, std::size_t pos, std::string_view lit) noexcept {
  if (pos + lit.size() > s.size()) return false;
  for (std::size_t i = 0; i < lit.size(); ++i) {
    if (ascii_lower_ch(s[pos + i]) != ascii_lower_ch(lit[i])) return false;
  }
  return true;
}

bool followed_by_ampm(std::string_view s, std::size_t pos) noexcept {
  std::size_t p = pos;
  while (p < s.size() && is_hspace(s[p])) ++p;
  if (iequals_at(s, p, "am") || iequals_at(s, p, "pm")) {
    const std::size_t after = p + 2;
    return after >= s.size() || !is_ascii_alnum(s[after]);
  }
  return false;
}

bool parse_uint_digits(std::string_view s, std::size_t pos, int min_d, int max_d, int& out_val,
                       std::size_t& out_end) noexcept {
  std::size_t p = pos;
  int val = 0;
  int count = 0;
  while (p < s.size() && is_ascii_digit(s[p]) && count < max_d) {
    val = val * 10 + (s[p] - '0');
    ++p;
    ++count;
  }
  if (count < min_d) return false;
  if (p < s.size() && is_ascii_digit(s[p])) return false;
  out_val = val;
  out_end = p;
  return true;
}

bool parse_frac(std::string_view s, std::size_t pos, double& out_frac, int& out_digits,
                std::size_t& out_end) noexcept {
  out_frac = 0.0;
  out_digits = 0;
  out_end = pos;
  if (pos >= s.size() || s[pos] != '.') return true;
  std::size_t p = pos + 1;
  double scale = 0.1;
  double acc = 0.0;
  int digits = 0;
  while (p < s.size() && is_ascii_digit(s[p])) {
    if (digits < 6) {
      acc += double(s[p] - '0') * scale;
      scale *= 0.1;
    }
    ++digits;
    ++p;
  }
  if (digits == 0) return false;
  out_frac = acc;
  out_digits = std::min(digits, 3);
  out_end = p;
  return true;
}

bool parse_clock(std::string_view s, std::size_t pos, ParsedTime& out) noexcept {
  int a = 0, b = 0;
  std::size_t p1 = 0, p2 = 0;
  if (!parse_uint_digits(s, pos, 1, 2, a, p1)) return false;
  if (p1 >= s.size() || s[p1] != ':') return false;
  if (!parse_uint_digits(s, p1 + 1, 2, 2, b, p2)) return false;

  TimeFmt fmt = TimeFmt::mm_ss;
  double total_sec = 0.0;
  std::size_t p_end = p2;
  int c = 0;
  std::size_t p3 = 0;
  if (p2 < s.size() && s[p2] == ':' && parse_uint_digits(s, p2 + 1, 2, 2, c, p3)) {
    if (b >= 60 || c >= 60) return false;
    fmt = TimeFmt::hh_mm_ss;
    total_sec = double(a) * 3600.0 + double(b) * 60.0 + double(c);
    p_end = p3;
  } else {
    if (b >= 60) return false;
    total_sec = double(a) * 60.0 + double(b);
  }

  double frac = 0.0;
  int frac_digits = 0;
  std::size_t pf = p_end;
  if (!parse_frac(s, p_end, frac, frac_digits, pf)) return false;
  if (pf < s.size() && is_ascii_alnum(s[pf])) return false;
  if (followed_by_ampm(s, pf)) return false;

  out.seconds = total_sec + frac;
  out.fmt = fmt;
  out.frac_digits = frac_digits;
  out.begin = pos;
  out.end = pf;
  out.unit_suffix.clear();
  return true;
}

bool parse_seconds(std::string_view s, std::size_t pos, ParsedTime& out) noexcept {
  int whole = 0;
  std::size_t p = 0;
  if (!parse_uint_digits(s, pos, 1, 5, whole, p)) return false;
  double frac = 0.0;
  int frac_digits = 0;
  std::size_t pf = p;
  if (!parse_frac(s, p, frac, frac_digits, pf)) return false;

  std::size_t pu = pf;
  while (pu < s.size() && is_hspace(s[pu])) ++pu;
  static constexpr std::string_view k_units[] = {"seconds", "second", "secs", "sec", "s"};
  std::size_t unit_end = 0;
  for (std::string_view u : k_units) {
    if (iequals_at(s, pu, u)) {
      const std::size_t cand = pu + u.size();
      if (cand >= s.size() || !is_ascii_alnum(s[cand])) {
        unit_end = cand;
        break;
      }
    }
  }
  if (unit_end == 0) return false;

  out.seconds = double(whole) + frac;
  out.fmt = TimeFmt::seconds;
  out.frac_digits = frac_digits;
  out.begin = pos;
  out.end = unit_end;
  out.unit_suffix = std::string(s.substr(pf, unit_end - pf));
  return true;
}

bool parse_time(std::string_view s, std::size_t pos, ParsedTime& out) noexcept {
  return parse_clock(s, pos, out) || parse_seconds(s, pos, out);
}

bool parse_range_sep(std::string_view s, std::size_t pos, std::size_t& out_end) noexcept {
  std::size_t p = pos;
  while (p < s.size() && is_hspace(s[p])) ++p;
  if (p >= s.size()) return false;
  if (s[p] == '-') {
    ++p;
  } else if (p + 3 <= s.size() && s[p] == '\xe2' && s[p + 1] == '\x80' &&
             (s[p + 2] == '\x93' || s[p + 2] == '\x94')) {
    p += 3;
  } else if (iequals_at(s, p, "to") && (p + 2 >= s.size() || is_hspace(s[p + 2]))) {
    if (p == pos) return false;
    p += 2;
  } else {
    return false;
  }
  while (p < s.size() && is_hspace(s[p])) ++p;
  out_end = p;
  return true;
}

bool valid_cue_terminator(std::string_view s, std::size_t pos) noexcept {
  if (pos >= s.size()) return true;
  const char c = s[pos];
  if (c == ',' || c == ':' || c == ';' || c == '-' || is_ws(c)) return true;
  if (pos + 3 <= s.size() && s[pos] == '\xe2' && s[pos + 1] == '\x80' &&
      (s[pos + 2] == '\x93' || s[pos + 2] == '\x94')) {
    return true;
  }
  return false;
}

bool try_match_cue(std::string_view s, std::size_t pos, bool at_line_start, bool at_sentence_start,
                   CueMatch& out) noexcept {
  if (pos >= s.size()) return false;
  const char ch = s[pos];

  if (ch == '(' || ch == '[') {
    const char close_ch = (ch == '(') ? ')' : ']';
    std::size_t p = pos + 1;
    while (p < s.size() && is_hspace(s[p])) ++p;
    bool has_at = false;
    if (iequals_at(s, p, "at") && p + 2 < s.size() && is_hspace(s[p + 2])) {
      has_at = true;
      p += 2;
      while (p < s.size() && is_hspace(s[p])) ++p;
    }
    ParsedTime t1{};
    const bool is_clk = parse_clock(s, p, t1);
    const bool is_sec = !is_clk && parse_seconds(s, p, t1);
    if (!is_clk && !is_sec) return false;

    bool has_t2 = false;
    ParsedTime t2{};
    std::size_t sep_end = 0;
    if (parse_range_sep(s, t1.end, sep_end)) {
      if (parse_time(s, sep_end, t2) && t2.seconds >= t1.seconds) {
        has_t2 = true;
      }
    }
    if (!has_at && is_sec && !has_t2) return false;

    std::size_t end_p = has_t2 ? t2.end : t1.end;
    while (end_p < s.size() && is_hspace(s[end_p])) ++end_p;
    if (end_p >= s.size() || s[end_p] != close_ch) return false;

    out = CueMatch{pos, end_p + 1, std::move(t1), has_t2, std::move(t2)};
    return true;
  }

  if (at_sentence_start && iequals_at(s, pos, "at") && pos + 2 < s.size() && is_hspace(s[pos + 2])) {
    std::size_t p = pos + 2;
    while (p < s.size() && is_hspace(s[p])) ++p;
    ParsedTime t1{};
    if (!parse_time(s, p, t1)) return false;
    bool has_t2 = false;
    ParsedTime t2{};
    std::size_t sep_end = 0;
    if (parse_range_sep(s, t1.end, sep_end) && parse_time(s, sep_end, t2) && t2.seconds >= t1.seconds) {
      has_t2 = true;
    }
    const std::size_t end_p = has_t2 ? t2.end : t1.end;
    if (!valid_cue_terminator(s, end_p)) return false;
    out = CueMatch{pos, end_p, std::move(t1), has_t2, std::move(t2)};
    return true;
  }

  if (at_sentence_start && iequals_at(s, pos, "from") && pos + 4 < s.size() && is_hspace(s[pos + 4])) {
    std::size_t p = pos + 4;
    while (p < s.size() && is_hspace(s[p])) ++p;
    ParsedTime t1{}, t2{};
    std::size_t sep_end = 0;
    if (!parse_time(s, p, t1)) return false;
    if (!parse_range_sep(s, t1.end, sep_end)) return false;
    if (!parse_time(s, sep_end, t2) || t2.seconds < t1.seconds) return false;
    if (!valid_cue_terminator(s, t2.end)) return false;
    out = CueMatch{pos, t2.end, std::move(t1), true, std::move(t2)};
    return true;
  }

  if (at_line_start) {
    ParsedTime t1{};
    if (parse_clock(s, pos, t1)) {
      bool has_t2 = false;
      ParsedTime t2{};
      std::size_t sep_end = 0;
      if (parse_range_sep(s, t1.end, sep_end) && parse_clock(s, sep_end, t2) && t2.seconds >= t1.seconds) {
        has_t2 = true;
      }
      const std::size_t end_p = has_t2 ? t2.end : t1.end;
      if (valid_cue_terminator(s, end_p)) {
        out = CueMatch{pos, end_p, std::move(t1), has_t2, std::move(t2)};
        return true;
      }
    }
  }
  return false;
}

std::string format_time(double sec, const ParsedTime& proto) {
  const double clamped = std::max(0.0, sec);
  if (proto.fmt == TimeFmt::seconds) {
    const bool near_int = std::abs(clamped - std::round(clamped)) < 0.005;
    if (proto.frac_digits == 0 && near_int) {
      return std::to_string(static_cast<long long>(std::llround(clamped))) + proto.unit_suffix;
    }
    const int d = std::max(1, proto.frac_digits);
    const double pow10 = (d == 1) ? 10.0 : (d == 2 ? 100.0 : 1000.0);
    const long long scaled = static_cast<long long>(std::llround(clamped * pow10));
    const long long whole = scaled / static_cast<long long>(pow10);
    const long long frac = scaled % static_cast<long long>(pow10);
    if (d == 1) return std::format("{}.{:01d}{}", whole, frac, proto.unit_suffix);
    if (d == 2) return std::format("{}.{:02d}{}", whole, frac, proto.unit_suffix);
    return std::format("{}.{:03d}{}", whole, frac, proto.unit_suffix);
  }

  const bool near_int = std::abs(clamped - std::round(clamped)) < 0.005;
  const int d = (proto.frac_digits > 0) ? proto.frac_digits : (near_int ? 0 : 1);
  const long long mult = (d == 0) ? 1 : (d == 1 ? 10 : (d == 2 ? 100 : 1000));
  const long long ticks = static_cast<long long>(std::llround(clamped * double(mult)));
  const long long total_s = ticks / mult;
  const long long frac = ticks % mult;
  const long long ss = total_s % 60;
  const long long mm = (proto.fmt == TimeFmt::hh_mm_ss) ? ((total_s / 60) % 60) : (total_s / 60);
  const long long hh = (proto.fmt == TimeFmt::hh_mm_ss) ? (total_s / 3600) : 0;

  std::string head = (proto.fmt == TimeFmt::hh_mm_ss) ? std::format("{:02d}:{:02d}:{:02d}", hh, mm, ss)
                                                      : std::format("{:02d}:{:02d}", mm, ss);
  if (d == 0) return head;
  if (d == 1) return std::format("{}.{:01d}", head, frac);
  if (d == 2) return std::format("{}.{:02d}", head, frac);
  return std::format("{}.{:03d}", head, frac);
}

bool is_section_header(std::string_view line) noexcept {
  const std::string_view t = parse::trim(line);
  if (t.size() < 2 || t.back() != ':') return false;
  if (!is_ascii_alpha(t.front()) && t.front() != '_') return false;
  int words = 1;
  for (std::size_t i = 0; i + 1 < t.size(); ++i) {
    const char c = t[i];
    if (c == ' ') {
      ++words;
      if (words > 4) return false;
    } else if (!is_ascii_alpha(c) && c != '_' && c != '-') {
      return false;
    }
  }
  return true;
}

std::string_view extract_shot_prefix(std::string_view s) noexcept {
  std::size_t p = 0;
  while (p < s.size() && is_hspace(s[p])) ++p;
  if (p >= s.size() || s[p] != '[') return {};
  const std::size_t close = s.find(']', p + 1);
  if (close == std::string_view::npos || close - p > 24) return {};
  if (!iequals_at(s, p + 1, "shot")) return {};
  return s.substr(p, close - p + 1);
}

std::size_t line_start_of(std::string_view text, std::size_t pos) noexcept {
  const std::size_t nl = text.rfind('\n', pos == 0 ? 0 : pos - 1);
  return (pos == 0 || nl == std::string_view::npos) ? 0 : (nl + 1);
}

bool is_line_led_pos(std::string_view text, std::size_t pos) noexcept {
  const std::size_t ls = line_start_of(text, pos);
  std::size_t p = ls;
  while (p < pos && is_hspace(text[p])) ++p;
  if (p == pos) return true;
  if (const std::string_view shot = extract_shot_prefix(text.substr(p, pos - p)); !shot.empty()) {
    p += shot.size();
    while (p < pos && is_hspace(text[p])) ++p;
    return p == pos;
  }
  return false;
}

std::vector<CueMatch> scan_cues(std::string_view text) {
  std::vector<CueMatch> cues;
  bool at_line_start = true;
  bool at_sentence_start = true;
  for (std::size_t i = 0; i < text.size();) {
    CueMatch m{};
    if (try_match_cue(text, i, at_line_start, at_sentence_start, m)) {
      cues.push_back(std::move(m));
      i = cues.back().marker_end;
      at_line_start = false;
      at_sentence_start = false;
      continue;
    }
    const char c = text[i];
    if (c == '\n') {
      at_line_start = true;
      at_sentence_start = true;
    } else if (c == '\r' || is_hspace(c)) {
    } else if (c == '.' || c == '!' || c == '?' || c == ';' || c == ':' || c == ']') {
      const bool is_decimal = (c == '.' && i > 0 && is_ascii_digit(text[i - 1]) && i + 1 < text.size() &&
                               is_ascii_digit(text[i + 1]));
      at_line_start = false;
      at_sentence_start = !is_decimal;
    } else {
      at_line_start = false;
      at_sentence_start = false;
    }
    ++i;
  }
  return cues;
}

int count_sentences(std::string_view s) noexcept {
  int n = 0;
  for (std::size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (c != '.' && c != '!' && c != '?') continue;
    if (c == '.' && i > 0 && is_ascii_digit(s[i - 1]) && i + 1 < s.size() && is_ascii_digit(s[i + 1])) continue;
    if (i + 1 >= s.size() || is_ws(s[i + 1]) || s[i + 1] == '"' || s[i + 1] == '\'' || s[i + 1] == ')') {
      ++n;
    }
  }
  return n;
}

std::size_t find_sentence_end(std::string_view text, std::size_t from) noexcept {
  for (std::size_t i = from; i < text.size(); ++i) {
    const char c = text[i];
    if (c != '.' && c != '!' && c != '?') continue;
    if (c == '.' && i > 0 && is_ascii_digit(text[i - 1]) && i + 1 < text.size() && is_ascii_digit(text[i + 1])) {
      continue;
    }
    std::size_t end_p = i + 1;
    while (end_p < text.size() && (text[end_p] == '"' || text[end_p] == '\'' || text[end_p] == ')')) ++end_p;
    if (end_p >= text.size() || is_ws(text[end_p])) return end_p;
  }
  return text.size();
}

std::size_t find_inline_t0_start(std::string_view prefix) noexcept {
  for (std::size_t p = prefix.size(); p > 0; --p) {
    if (prefix[p - 1] == '[' && !extract_shot_prefix(prefix.substr(p - 1)).empty()) return p - 1;
  }
  std::size_t trimmed_end = prefix.size();
  while (trimmed_end > 0 && is_ws(prefix[trimmed_end - 1])) --trimmed_end;
  if (trimmed_end == 0) return prefix.size();
  std::size_t search = trimmed_end - 1;
  if (search > 0 && (prefix[search] == '.' || prefix[search] == '!' || prefix[search] == '?')) --search;
  for (std::size_t i = search; i > 0; --i) {
    const char c = prefix[i - 1];
    if (c == '.' || c == '!' || c == '?') {
      if (c == '.' && i >= 2 && is_ascii_digit(prefix[i - 2]) && is_ascii_digit(prefix[i])) continue;
      if (is_ws(prefix[i])) {
        std::size_t s = i;
        while (s < prefix.size() && is_ws(prefix[s])) ++s;
        return s;
      }
    }
  }
  return 0;
}

std::string render_rebased_segment(std::string_view text, const TimedSegment& seg, double win_start, double win_end) {
  const std::string_view raw = text.substr(seg.text_begin, seg.text_end - seg.text_begin);
  if (!seg.has_cue) return std::string(raw);
  const CueMatch& c = seg.cue;
  const double win_dur = std::max(0.0, win_end - win_start);
  const double new_t1 = std::max(0.0, c.t1.seconds - win_start);
  const std::string rep1 = format_time(new_t1, c.t1);

  std::string out;
  out.reserve(raw.size() + 16);
  const std::size_t r1_b = c.t1.begin - seg.text_begin;
  const std::size_t r1_e = c.t1.end - seg.text_begin;
  out.append(raw.substr(0, r1_b));
  out.append(rep1);
  if (c.has_t2) {
    const std::size_t r2_b = c.t2.begin - seg.text_begin;
    const std::size_t r2_e = c.t2.end - seg.text_begin;
    const double new_t2 = std::clamp(c.t2.seconds - win_start, new_t1, std::max(new_t1, win_dur));
    out.append(raw.substr(r1_e, r2_b - r1_e));
    out.append(format_time(new_t2, c.t2));
    out.append(raw.substr(r2_e));
  } else {
    out.append(raw.substr(r1_e));
  }
  return out;
}

struct TimedParagraph {
  std::string_view text;
  bool has_cues = false;
  bool is_line_led = false;
  std::size_t preamble_end = 0;
  std::size_t suffix_begin = 0;
  std::string shot_prefix;
  std::vector<TimedSegment> segments;
};

TimedParagraph parse_timed_paragraph(std::string_view text) {
  TimedParagraph tp;
  tp.text = text;
  tp.suffix_begin = text.size();

  const std::vector<CueMatch> cues = scan_cues(text);
  if (cues.empty()) return tp;

  bool all_line_led = true;
  for (const CueMatch& c : cues) {
    if (!is_line_led_pos(text, c.marker_begin)) {
      all_line_led = false;
      break;
    }
  }
  tp.has_cues = true;
  tp.is_line_led = all_line_led;

  if (all_line_led) {
    const std::size_t first_ls = line_start_of(text, cues.front().marker_begin);
    if (first_ls > 0 && cues.front().t1.seconds > k_time_eps) {
      tp.preamble_end = 0;
      tp.shot_prefix = std::string(extract_shot_prefix(text.substr(0, first_ls)));
      tp.segments.push_back({0.0, cues.front().t1.seconds, 0, first_ls, false, {}});
    } else {
      tp.preamble_end = first_ls;
    }
    for (std::size_t i = 0; i < cues.size(); ++i) {
      const std::size_t sb = line_start_of(text, cues[i].marker_begin);
      const std::size_t se = (i + 1 < cues.size()) ? line_start_of(text, cues[i + 1].marker_begin) : text.size();
      const double end_s = cues[i].has_t2
                               ? cues[i].t2.seconds
                               : ((i + 1 < cues.size()) ? cues[i + 1].t1.seconds
                                                        : std::numeric_limits<double>::infinity());
      tp.segments.push_back({cues[i].t1.seconds, end_s, sb, se, true, cues[i]});
    }
    return tp;
  }

  const std::size_t first_m = cues.front().marker_begin;
  if (first_m > 0 && cues.front().t1.seconds > k_time_eps) {
    const std::size_t t0_start = find_inline_t0_start(text.substr(0, first_m));
    tp.preamble_end = t0_start;
    tp.shot_prefix = std::string(extract_shot_prefix(text.substr(t0_start, first_m - t0_start)));
    tp.segments.push_back({0.0, cues.front().t1.seconds, t0_start, first_m, false, {}});
  } else {
    tp.preamble_end = first_m;
  }

  bool prior_single_sentence = (cues.size() >= 2);
  for (std::size_t i = 0; i + 1 < cues.size(); ++i) {
    const std::string_view body = text.substr(cues[i].marker_end, cues[i + 1].marker_begin - cues[i].marker_end);
    if (count_sentences(body) > 1) prior_single_sentence = false;
  }

  for (std::size_t i = 0; i < cues.size(); ++i) {
    const std::size_t sb = cues[i].marker_begin;
    std::size_t se = (i + 1 < cues.size()) ? cues[i + 1].marker_begin : text.size();
    if (i + 1 == cues.size() && prior_single_sentence) {
      const std::size_t sent_end = find_sentence_end(text, cues[i].marker_end);
      if (sent_end < text.size()) {
        se = sent_end;
        tp.suffix_begin = sent_end;
      }
    }
    const double end_s = cues[i].has_t2
                             ? cues[i].t2.seconds
                             : ((i + 1 < cues.size()) ? cues[i + 1].t1.seconds
                                                      : std::numeric_limits<double>::infinity());
    tp.segments.push_back({cues[i].t1.seconds, end_s, sb, se, true, cues[i]});
  }
  return tp;
}

std::string render_paragraph_for_window(const TimedParagraph& tp, double win_start, double win_end) {
  if (!tp.has_cues || tp.segments.empty()) return std::string(tp.text);

  std::vector<std::size_t> kept;
  for (std::size_t i = 0; i < tp.segments.size(); ++i) {
    const TimedSegment& seg = tp.segments[i];
    const bool overlaps = (seg.end_s > seg.start_s + 1e-6)
                              ? (seg.start_s < win_end - k_time_eps && seg.end_s > win_start + k_time_eps)
                              : (seg.start_s >= win_start - k_time_eps && seg.start_s < win_end - k_time_eps);
    if (overlaps) kept.push_back(i);
  }
  if (kept.empty()) {
    std::size_t fallback = 0;
    for (std::size_t i = 0; i < tp.segments.size(); ++i) {
      if (tp.segments[i].start_s <= win_start + k_time_eps) fallback = i;
    }
    kept.push_back(fallback);
  }

  const bool dropped_implicit_shot =
      !tp.shot_prefix.empty() && !tp.segments.front().has_cue && kept.front() > 0;

  std::string out(tp.text.substr(0, tp.preamble_end));
  for (std::size_t ki = 0; ki < kept.size(); ++ki) {
    std::string piece = render_rebased_segment(tp.text, tp.segments[kept[ki]], win_start, win_end);
    if (ki == 0 && dropped_implicit_shot && extract_shot_prefix(piece).empty()) {
      std::size_t lead = 0;
      while (lead < piece.size() && is_hspace(piece[lead])) ++lead;
      piece.insert(lead, tp.shot_prefix + " ");
    }
    if (!tp.is_line_led && !out.empty() && !is_ws(out.back()) && !piece.empty() && !is_ws(piece.front())) {
      out.push_back(' ');
    }
    out.append(piece);
  }

  if (tp.is_line_led) {
    const bool orig_ended_nl = !tp.text.empty() && tp.text.back() == '\n';
    if (orig_ended_nl && (out.empty() || out.back() != '\n')) {
      if (tp.text.size() >= 2 && tp.text[tp.text.size() - 2] == '\r') out.push_back('\r');
      out.push_back('\n');
    } else if (!orig_ended_nl) {
      while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
    }
  } else {
    const std::string_view suf = tp.text.substr(tp.suffix_begin);
    if (!suf.empty()) {
      if (!out.empty() && !is_ws(out.back()) && !is_ws(suf.front())) out.push_back(' ');
      else if (!out.empty() && is_ws(out.back()) && is_ws(suf.front())) {
        while (!out.empty() && is_hspace(out.back())) out.pop_back();
      }
      out.append(suf);
    } else {
      while (!out.empty() && is_hspace(out.back())) out.pop_back();
    }
  }
  return out;
}

struct PromptBlock {
  bool is_paragraph = false;
  std::string_view raw;
  TimedParagraph parsed;
};

std::vector<PromptBlock> split_into_blocks(std::string_view prompt) {
  std::vector<PromptBlock> blocks;
  std::size_t para_begin = std::string_view::npos;
  std::size_t para_end = 0;

  auto flush_para = [&] {
    if (para_begin == std::string_view::npos) return;
    const std::string_view view = prompt.substr(para_begin, para_end - para_begin);
    blocks.push_back({true, view, parse_timed_paragraph(view)});
    para_begin = std::string_view::npos;
  };

  for (std::size_t pos = 0; pos < prompt.size();) {
    const std::size_t nl = prompt.find('\n', pos);
    const std::size_t end = (nl == std::string_view::npos) ? prompt.size() : (nl + 1);
    const std::string_view line = prompt.substr(pos, end - pos);
    const bool blank = parse::trim(line).empty();
    const bool header = !blank && is_section_header(line);
    if (blank || header) {
      flush_para();
      blocks.push_back({false, line, {}});
    } else {
      if (para_begin == std::string_view::npos) para_begin = pos;
      para_end = end;
    }
    pos = end;
  }
  flush_para();
  return blocks;
}

struct RawBeats {
  std::vector<std::string> parts;
  bool had_separator = false;
};

RawBeats parse_raw_beats(std::string_view prompt, bool allow_single_pipe) {
  auto next_sep = [&](std::size_t from, bool single_pipe) -> std::pair<std::size_t, std::size_t> {
    if (single_pipe) {
      const std::size_t p = prompt.find(" | ", from);
      return p == std::string_view::npos ? std::pair{p, std::size_t(0)} : std::pair{p, std::size_t(3)};
    }
    for (std::size_t i = std::max(from, std::size_t(1)); i + 2 < prompt.size(); ++i) {
      if (prompt[i] == '|' && prompt[i + 1] == '|' && is_ws(prompt[i - 1]) && is_ws(prompt[i + 2])) {
        return {i, std::size_t(2)};
      }
    }
    return {std::string_view::npos, std::size_t(0)};
  };

  bool has_sep = false;
  bool single_pipe = false;
  if (next_sep(0, false).first != std::string_view::npos) {
    has_sep = true;
  } else if (allow_single_pipe && prompt.find('\n') == std::string_view::npos &&
             prompt.find('\r') == std::string_view::npos && next_sep(0, true).first != std::string_view::npos) {
    has_sep = true;
    single_pipe = true;
  }
  if (!has_sep) return {};

  RawBeats out;
  out.had_separator = true;
  for (std::size_t pos = 0; pos <= prompt.size();) {
    const auto [at, len] = next_sep(pos, single_pipe);
    const std::string_view seg =
        parse::trim(at == std::string_view::npos ? prompt.substr(pos) : prompt.substr(pos, at - pos));
    if (!seg.empty()) out.parts.emplace_back(seg);
    if (at == std::string_view::npos) break;
    pos = at + len;
  }
  return out;
}

}

std::vector<std::string> split_beats(std::string_view prompt, bool allow_single_pipe) {
  if (prompt.empty()) return {std::string(prompt)};
  RawBeats raw = parse_raw_beats(prompt, allow_single_pipe);
  if (!raw.had_separator || raw.parts.size() < 2) return {std::string(prompt)};
  return std::move(raw.parts);
}

SplitResult split(std::string_view prompt, std::span<const TimeSpan> windows, bool allow_single_pipe) {
  const std::size_t n_win = windows.size();
  if (n_win <= 1 || prompt.empty()) return {};

  const RawBeats raw = parse_raw_beats(prompt, allow_single_pipe);
  if (raw.had_separator) {
    SplitResult out{{}, static_cast<int>(raw.parts.size()), true, false};
    if (raw.parts.size() < 2) return out;
    out.texts.resize(n_win);
    for (std::size_t wi = 0; wi < n_win; ++wi) out.texts[wi] = raw.parts[std::min(wi, raw.parts.size() - 1)];
    return out;
  }

  const std::vector<PromptBlock> blocks = split_into_blocks(prompt);
  const bool any_timed = std::any_of(blocks.begin(), blocks.end(),
                                     [](const PromptBlock& b) { return b.is_paragraph && b.parsed.has_cues; });
  if (!any_timed) return {};

  std::vector<std::string> per_win(n_win);
  bool any_diff = false;
  for (std::size_t wi = 0; wi < n_win; ++wi) {
    std::string& dst = per_win[wi];
    dst.reserve(prompt.size());
    for (const PromptBlock& b : blocks) {
      if (b.is_paragraph && b.parsed.has_cues) {
        dst.append(render_paragraph_for_window(b.parsed, windows[wi].start_s, windows[wi].end_s));
      } else {
        dst.append(b.raw);
      }
    }
    if (dst != prompt) any_diff = true;
  }
  if (!any_diff) return {};
  return {std::move(per_win), static_cast<int>(n_win), false, true};
}

}
