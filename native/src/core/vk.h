#pragma once

#include <vulkan/vulkan.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tela::vk {

enum class MemoryUsage : std::uint8_t {
  device_local,
  host_upload,
  host_readback,
  unified,
};

struct MemoryInfo {
  std::size_t free_bytes = 0;
  std::size_t total_bytes = 0;
  std::size_t used_bytes = 0;
  bool has_budget_ext = false;
};

struct DeviceInfo {
  int index = 0;
  std::string name;
  std::string driver_name;
  std::string driver_info;
  std::uint32_t vendor_id = 0;
  std::uint32_t device_id = 0;
  std::uint32_t api_version = 0;
  std::uint32_t driver_version = 0;
  std::uint32_t device_type = 0;
  std::uint32_t subgroup_size = 0;
  std::uint32_t min_subgroup_size = 0;
  std::uint32_t max_subgroup_size = 0;
  std::uint32_t max_shared_mem_bytes = 0;
  std::uint32_t max_workgroup_invocations = 0;
  std::uint32_t max_push_constant_bytes = 0;
  std::uint32_t min_storage_buffer_align = 256;
  std::uint32_t compute_queue_family = 0;
  float timestamp_period_ns = 0.0f;
  std::uint32_t timestamp_valid_bits = 0;
  std::size_t device_local_bytes = 0;
  std::size_t host_visible_bytes = 0;
  std::size_t vram_free_bytes = 0;
  std::size_t vram_total_bytes = 0;
  bool is_integrated = false;
  bool has_fp16 = false;
  bool has_int8 = false;
  bool has_storage_16bit = false;
  bool has_storage_8bit = false;
  bool has_coop_mat = false;
  bool has_coop_mat_fp16 = false;
  bool has_coop_mat_bf16 = false;
  bool has_coop_mat_int8 = false;
  bool has_coop_mat_bf16_xmx = false;  // Intel: 8x16 * 16x16 in BF16 with FP32 sums, subgroup 16
  bool has_coop_mat_int8_xmx = false;  // Intel: 8x32 * 32x16, subgroup 16
  bool has_subgroup_size_control = false;
  bool has_compute_full_subgroups = false;
  bool has_host_visible_device_local = false;
  bool has_bda = false;
  bool has_timeline_semaphore = false;
  bool has_sync2 = false;
  bool has_memory_budget = false;
  bool has_push_descriptor = false;
  bool coop_mat_enabled = false;
  bool fp16_enabled = false;
  bool push_descriptor_enabled = false;
  bool subgroup_size_control_enabled = false;
  bool timeline_semaphore_enabled = false;
  bool sync2_enabled = false;
  bool bda_enabled = false;
  bool prefer_attn_reg_accum = false;
  std::uint32_t preferred_coop_subgroup_size = 0;
};

const char* result_name(VkResult result) noexcept;
void check_vk(VkResult result, const char* expr, const char* file, int line);
std::string format_api_version(std::uint32_t version);
const char* device_type_name(std::uint32_t device_type) noexcept;

std::vector<DeviceInfo> enumerate_devices();

class Buffer;

class Context {
 public:
  Context() noexcept = default;
  explicit Context(int device_index, bool enable_validation = false);
  ~Context() noexcept;
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
  Context(Context&& other) noexcept;
  Context& operator=(Context&& other) noexcept;

  static Context create(int device_index = 0, bool enable_validation = false);
  void reset() noexcept;

  const DeviceInfo& info() const noexcept { return info_; }
  VkInstance instance() const noexcept { return instance_; }
  VkPhysicalDevice physical_device() const noexcept { return physical_; }
  VkDevice device() const noexcept { return device_; }
  VkQueue queue() const noexcept { return queue_; }
  std::uint32_t queue_family() const noexcept { return info_.compute_queue_family; }
  VkCommandPool command_pool() const noexcept { return pool_; }
  VkCommandBuffer command_buffer() const noexcept { return cmd_ring_[ring_idx_].cmd; }
  VkPipelineCache pipeline_cache() const noexcept { return pipeline_cache_; }
  PFN_vkCmdPushDescriptorSetKHR cmd_push_descriptor_set() const noexcept { return pfn_push_desc_; }
  bool validation_enabled() const noexcept { return validation_active_; }
  bool profile_enabled() const noexcept { return profile_active_; }
  bool has_in_flight() const noexcept { return in_flight_count_ > 0; }
  bool valid() const noexcept { return device_ != VK_NULL_HANDLE; }
  explicit operator bool() const noexcept { return valid(); }

  std::uint32_t find_memory_type(std::uint32_t type_bits, VkMemoryPropertyFlags required,
                                 VkMemoryPropertyFlags preferred = 0) const;
  bool memory_type_has_flags(std::uint32_t mem_type, VkMemoryPropertyFlags flags) const noexcept;
  MemoryInfo memory_info() const noexcept;

  struct UploadScope {
    Context* ctx = nullptr;
    int uncaught = 0;
    UploadScope() noexcept = default;
    explicit UploadScope(Context* c) noexcept : ctx(c), uncaught(std::uncaught_exceptions()) {}
    UploadScope(const UploadScope&) = delete;
    UploadScope& operator=(const UploadScope&) = delete;
    UploadScope(UploadScope&& o) noexcept : ctx(std::exchange(o.ctx, nullptr)), uncaught(o.uncaught) {}
    UploadScope& operator=(UploadScope&& o) noexcept {
      if (this != &o) {
        finish_noexcept();
        ctx = std::exchange(o.ctx, nullptr);
        uncaught = o.uncaught;
      }
      return *this;
    }
    void flush();
    ~UploadScope() noexcept { finish_noexcept(); }

   private:
    void finish_noexcept() noexcept;
  };

  [[nodiscard]] UploadScope batch_uploads();
  void flush_uploads();
  void abort_uploads() noexcept;
  void staged_upload(VkBuffer dst, std::size_t dst_offset, const void* src, std::size_t bytes);
  void staged_download(VkBuffer src, std::size_t src_offset, void* dst, std::size_t bytes);
  void record_profile_sample(std::string_view label, double ms) noexcept;
  void dump_profile(std::string_view header = {}) noexcept;
  std::uint32_t profile_begin_span(const char* label);
  void profile_end_span(std::uint32_t span_idx) noexcept;

  void begin_commands();
  void compute_barrier();
  void transfer_to_compute_barrier();
  void compute_to_transfer_barrier();
  void compute_to_host_barrier();
  void abort_commands() noexcept;
  void submit_async(std::vector<class ComputePipeline*> tracked = {}, std::vector<Buffer> keep_alive = {});
  void submit_and_wait();
  void wait_idle();

  struct Slab;
  struct SlabAlloc {
    std::shared_ptr<Slab> slab;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    bool host_coherent = false;
    bool host_cached = false;
  };
  bool try_slab_alloc(std::uint32_t mem_type, VkDeviceSize size, VkDeviceSize align, bool map_memory, SlabAlloc& out);
  static void release_slab_alloc(SlabAlloc& alloc) noexcept;

  template <class Fn>
  void run_commands(Fn&& fn) {
    begin_commands();
    try {
      fn(command_buffer());
    } catch (...) {
      abort_commands();
      throw;
    }
    submit_and_wait();
  }

 private:
  struct StagingBuf {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    std::size_t size = 0;
  };

  struct ProfileEntry {
    std::string label;
    double total_ms = 0.0;
    std::uint64_t calls = 0;
  };

  static constexpr std::size_t k_cmd_ring = 2;
  static constexpr std::uint32_t k_profile_queries = 512;

  struct ProfileSpan {
    const char* label = nullptr;
    std::uint32_t begin_q = 0;
    std::uint32_t end_q = 0;
  };

  struct CmdSlot {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool profile_pool = VK_NULL_HANDLE;
    bool in_flight = false;
    std::vector<class ComputePipeline*> tracked;
    std::vector<Buffer> keep_alive;
    std::vector<ProfileSpan> profile_spans;
    std::uint32_t profile_next_q = 0;
  };

  void ensure_staging(StagingBuf& sb, std::size_t min_bytes, bool readback);
  void destroy_staging(StagingBuf& sb) noexcept;
  void wait_slot(CmdSlot& slot);
  void finish_slot_tracks(CmdSlot& slot) noexcept;
  void prune_empty_slabs() noexcept;
  void load_pipeline_cache();
  void save_pipeline_cache() noexcept;

  VkInstance instance_ = VK_NULL_HANDLE;
  VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
  VkPhysicalDevice physical_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueue queue_ = VK_NULL_HANDLE;
  VkCommandPool pool_ = VK_NULL_HANDLE;
  VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
  std::filesystem::path pipeline_cache_path_;
  std::array<CmdSlot, k_cmd_ring> cmd_ring_{};
  std::size_t ring_idx_ = 0;
  std::size_t in_flight_count_ = 0;
  PFN_vkCmdPushDescriptorSetKHR pfn_push_desc_ = nullptr;
  StagingBuf upload_staging_{};
  StagingBuf readback_staging_{};
  std::size_t upload_cursor_ = 0;
  int upload_batch_depth_ = 0;
  bool upload_cmd_open_ = false;
  std::vector<std::shared_ptr<Slab>> slabs_;
  DeviceInfo info_{};
  bool validation_active_ = false;
  bool profile_active_ = false;
  bool cmd_recording_ = false;
  std::vector<ProfileEntry> profile_entries_;
};

class Buffer {
 public:
  Buffer() noexcept = default;
  Buffer(Context& ctx, std::size_t bytes, MemoryUsage usage = MemoryUsage::device_local);
  ~Buffer() noexcept;
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept;
  Buffer& operator=(Buffer&& other) noexcept;

  static Buffer create(Context& ctx, std::size_t bytes, MemoryUsage usage = MemoryUsage::device_local) {
    return Buffer(ctx, bytes, usage);
  }

  void reset() noexcept;
  void upload(Context& ctx, const void* src, std::size_t bytes, std::size_t dst_offset = 0);
  void download(Context& ctx, void* dst, std::size_t bytes, std::size_t src_offset = 0) const;
  void copy_from(Context& ctx, const Buffer& src, std::size_t bytes, std::size_t dst_offset = 0,
                 std::size_t src_offset = 0);
  void fill_zero(Context& ctx, std::size_t bytes = 0, std::size_t offset = 0);

  VkBuffer handle() const noexcept { return buffer_; }
  VkDeviceMemory memory() const noexcept { return memory_; }
  std::size_t size_bytes() const noexcept { return size_bytes_; }
  MemoryUsage usage() const noexcept { return usage_; }
  void* mapped() const noexcept { return mapped_; }
  bool is_host_visible() const noexcept { return mapped_ != nullptr; }
  bool valid() const noexcept { return buffer_ != VK_NULL_HANDLE; }
  explicit operator bool() const noexcept { return valid(); }

 private:
  VkDevice device_ = VK_NULL_HANDLE;
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory memory_ = VK_NULL_HANDLE;
  Context::SlabAlloc slab_alloc_{};
  void* mapped_ = nullptr;
  std::size_t size_bytes_ = 0;
  MemoryUsage usage_ = MemoryUsage::device_local;
  bool host_coherent_ = false;
  bool host_cached_ = false;
  bool owns_memory_ = false;
};

struct BufferBinding {
  const Buffer* buffer = nullptr;
  std::size_t offset = 0;
  std::size_t range = VK_WHOLE_SIZE;
};

class ComputePipeline {
 public:
  ComputePipeline() noexcept = default;
  ComputePipeline(Context& ctx, std::span<const std::uint32_t> spirv_words, std::uint32_t storage_buffer_count,
                  std::uint32_t push_constant_bytes = 0, std::string_view entry = "main",
                  std::uint32_t max_sets = 64, std::uint32_t spec_local_x = 0,
                  std::uint32_t required_subgroup_size = 0);
  ~ComputePipeline() noexcept;
  ComputePipeline(const ComputePipeline&) = delete;
  ComputePipeline& operator=(const ComputePipeline&) = delete;
  ComputePipeline(ComputePipeline&& other) noexcept;
  ComputePipeline& operator=(ComputePipeline&& other) noexcept;

  void reset() noexcept;
  void reset_descriptors();
  VkDescriptorSet write_descriptors(std::span<const BufferBinding> bindings);

  void record_dispatch(VkCommandBuffer cmd, std::span<const BufferBinding> bindings, std::uint32_t group_x,
                       std::uint32_t group_y = 1, std::uint32_t group_z = 1, const void* push_data = nullptr,
                       std::uint32_t push_bytes = 0, VkPipeline* bound_cache = nullptr);

  void dispatch(Context& ctx, std::span<const BufferBinding> bindings, std::uint32_t group_x,
                std::uint32_t group_y = 1, std::uint32_t group_z = 1, const void* push_data = nullptr,
                std::uint32_t push_bytes = 0);

  VkPipeline handle() const noexcept { return pipeline_; }
  bool valid() const noexcept { return pipeline_ != VK_NULL_HANDLE; }
  explicit operator bool() const noexcept { return valid(); }

 private:
  void allocate_descriptor_slab(std::uint32_t count);

  VkDevice device_ = VK_NULL_HANDLE;
  PFN_vkCmdPushDescriptorSetKHR pfn_push_desc_ = nullptr;
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout layout_ = VK_NULL_HANDLE;
  VkShaderModule shader_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  std::vector<VkDescriptorPool> desc_pools_;
  std::vector<VkDescriptorSet> sets_;
  std::uint32_t slab_sets_ = 64;
  std::uint32_t next_set_ = 0;
  std::uint32_t binding_count_ = 0;
  std::uint32_t push_bytes_ = 0;
  bool use_push_desc_ = false;
};

class Arena {
 public:
  Arena() noexcept = default;
  Arena(Context& ctx, std::size_t bytes, MemoryUsage usage = MemoryUsage::device_local);
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;
  Arena(Arena&& other) noexcept = default;
  Arena& operator=(Arena&& other) noexcept = default;

  void resize(Context& ctx, std::size_t bytes, MemoryUsage usage = MemoryUsage::device_local);
  void release() noexcept;
  void rewind(std::size_t offset = 0);
  BufferBinding alloc(std::size_t bytes);

  struct Scope {
    Arena* arena = nullptr;
    std::size_t saved = 0;
    Scope() noexcept = default;
    Scope(Arena* a, std::size_t off) noexcept : arena(a), saved(off) {}
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    Scope(Scope&& o) noexcept : arena(std::exchange(o.arena, nullptr)), saved(o.saved) {}
    ~Scope() noexcept {
      if (arena && saved <= arena->offset_) arena->offset_ = saved;
    }
  };

  [[nodiscard]] Scope scope() noexcept { return {this, offset_}; }
  const Buffer& buffer() const noexcept { return buffer_; }
  Buffer& buffer_mut() noexcept { return buffer_; }
  std::size_t capacity() const noexcept { return buffer_.size_bytes(); }
  std::size_t used() const noexcept { return offset_; }
  std::size_t align_bytes() const noexcept { return align_; }

 private:
  Buffer buffer_{};
  std::size_t offset_ = 0;
  std::size_t align_ = 256;
};

class Timer {
 public:
  Timer() noexcept = default;
  explicit Timer(Context& ctx);
  ~Timer() noexcept;
  Timer(const Timer&) = delete;
  Timer& operator=(const Timer&) = delete;
  Timer(Timer&& other) noexcept;
  Timer& operator=(Timer&& other) noexcept;

  void reset() noexcept;
  void begin(VkCommandBuffer cmd);
  void end(VkCommandBuffer cmd);
  double elapsed_ms() const;
  bool valid() const noexcept { return pool_ != VK_NULL_HANDLE; }

 private:
  VkDevice device_ = VK_NULL_HANDLE;
  VkQueryPool pool_ = VK_NULL_HANDLE;
  float period_ns_ = 0.0f;
  bool valid_bits_ = false;
};

class Batch {
 public:
  explicit Batch(Context& ctx, Timer* timer = nullptr);
  ~Batch() noexcept;
  Batch(const Batch&) = delete;
  Batch& operator=(const Batch&) = delete;

  VkCommandBuffer cmd() const noexcept { return ctx_.command_buffer(); }
  VkPipeline* bound_pipeline_cache() noexcept { return &bound_pipeline_; }
  std::uint64_t id() const noexcept { return id_; }
  std::uint64_t barrier_epoch() const noexcept { return barrier_epoch_; }
  void barrier();
  void compute_to_transfer_barrier();
  void transfer_to_compute_barrier();
  void copy_buffer(BufferBinding src, BufferBinding dst, std::size_t bytes);
  void copy_buffer_raw(BufferBinding src, BufferBinding dst, std::size_t bytes);
  void fill_zero(BufferBinding dst, std::size_t bytes);
  void track(ComputePipeline* pipeline);
  void keep_alive(Buffer buf);
  void submit();
  void submit_async();
  bool active() const noexcept { return active_; }

  struct ProfileScope {
    Context* ctx = nullptr;
    std::uint32_t idx = UINT32_MAX;
    ProfileScope(Batch& b, const char* label) : ctx(&b.ctx_), idx(b.ctx_.profile_begin_span(label)) {}
    ~ProfileScope() noexcept {
      if (ctx && idx != UINT32_MAX) ctx->profile_end_span(idx);
    }
    ProfileScope(const ProfileScope&) = delete;
    ProfileScope& operator=(const ProfileScope&) = delete;
  };

 private:
  void finish_tracks() noexcept;

  Context& ctx_;
  Timer* timer_ = nullptr;
  std::vector<ComputePipeline*> tracked_;
  std::vector<Buffer> keep_alive_;
  VkPipeline bound_pipeline_ = VK_NULL_HANDLE;
  std::uint64_t id_ = 0;
  std::uint64_t barrier_epoch_ = 0;
  bool active_ = false;
};

}

#define TELA_VK_CHECK(expr) ::tela::vk::check_vk((expr), #expr, __FILE__, __LINE__)
