#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tela::engine::media_detail {

std::string unique_tmp_tag();
bool probe_png_rgba_dimensions(const std::filesystem::path& src, int& width, int& height);
std::vector<int> pick_clip_frames(int source_frames, double src_fps, double target_fps);
bool resample_clip_frames(std::vector<std::uint8_t>& source, int source_frames, std::size_t frame_bytes,
                          std::span<const int> picked, std::vector<std::uint8_t>& out);
void embed_webp_metadata(const std::filesystem::path& file, int width, int height, std::string_view metadata_json);
std::optional<std::string> read_webp_metadata(const std::filesystem::path& file);

}
