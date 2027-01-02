#include "core/dtype.h"
#include "core/os.h"
#include "core/vk.h"
#include "kernels/vk/ops.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using tela::vk::Buffer;
using tela::vk::Context;
using tela::vk::MemoryUsage;
using tela::vk_ops::Kernels;
using tela::vk_ops::pack_bf16;
using tela::vk_ops::pack_fp16;
using tela::vk_ops::unpack_bf16;
using tela::vk_ops::unpack_fp16;

float decode_e2m1_ref(std::uint8_t code) {
  const std::uint32_t sign = (std::uint32_t(code) & 0x8u) << 28u;
  const std::uint32_t mag = std::uint32_t(code) & 0x7u;
  const std::uint32_t exp = mag >> 1u;
  const std::uint32_t mant = mag & 1u;
  const std::uint32_t bits = exp == 0u ? (mant ? 0x3F000000u : 0u) : (((exp + 126u) << 23u) | (mant << 22u));
  return tela::host_dtype::bits_f32(sign | bits);
}

void check_cond(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}

std::vector<std::uint16_t> rand_bf16(std::mt19937& rng, std::size_t n, float lo = -1.5f, float hi = 1.5f) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<std::uint16_t> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = pack_bf16(dist(rng));
  return out;
}

std::vector<float> rand_f32(std::mt19937& rng, std::size_t n, float lo = -1.0f, float hi = 1.0f) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = dist(rng);
  return out;
}

std::vector<std::int8_t> rand_i8(std::mt19937& rng, std::size_t n) {
  std::uniform_int_distribution<int> dist(-127, 127);
  std::vector<std::int8_t> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<std::int8_t>(dist(rng));
  return out;
}

void check_close_bf16(const char* name, const std::vector<std::uint16_t>& got, const std::vector<double>& ref,
                      double max_abs_tol, double rel_l2_tol) {
  check_cond(got.size() == ref.size(), name);
  double max_abs = 0.0;
  double num = 0.0;
  double den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double g = double(unpack_bf16(got[i]));
    const double r = ref[i];
    const double d = std::abs(g - r);
    max_abs = std::max(max_abs, d);
    num += d * d;
    den += r * r;
  }
  const double rel_l2 = std::sqrt(num / std::max(den, 1e-30));
  if (max_abs > max_abs_tol || rel_l2 > rel_l2_tol) {
    std::fprintf(stderr, "FAIL %s: max_abs=%.6g (tol %.6g) rel_l2=%.6g (tol %.6g)\n", name, max_abs, max_abs_tol,
                 rel_l2, rel_l2_tol);
    throw std::runtime_error(name);
  }
  std::printf("  PASS %-32s max_abs=%.5f rel_l2=%.5f\n", name, max_abs, rel_l2);
}

void test_gemm_bf16(Context& ctx, Kernels& k, std::mt19937& rng, int m, int n, int cols_k, bool with_bias,
                    const char* label) {
  const auto a = rand_bf16(rng, std::size_t(m) * std::size_t(cols_k), -1.0f, 1.0f);
  const auto b = rand_bf16(rng, std::size_t(n) * std::size_t(cols_k), -1.0f, 1.0f);
  const auto bias = with_bias ? rand_bf16(rng, std::size_t(n), -0.5f, 0.5f) : std::vector<std::uint16_t>{};

  std::vector<double> ref(std::size_t(m) * std::size_t(n), 0.0);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      double acc = with_bias ? double(unpack_bf16(bias[std::size_t(c)])) : 0.0;
      for (int i = 0; i < cols_k; ++i) {
        acc += double(unpack_bf16(a[std::size_t(r) * cols_k + i])) *
               double(unpack_bf16(b[std::size_t(c) * cols_k + i]));
      }
      ref[std::size_t(r) * n + c] = acc;
    }
  }

  Buffer da(ctx, a.size() * 2, MemoryUsage::device_local);
  Buffer db(ctx, b.size() * 2, MemoryUsage::device_local);
  Buffer dc(ctx, ref.size() * 2, MemoryUsage::device_local);
  Buffer dbias;
  da.upload(ctx, a.data(), a.size() * 2);
  db.upload(ctx, b.data(), b.size() * 2);
  if (with_bias) {
    dbias = Buffer(ctx, bias.size() * 2, MemoryUsage::device_local);
    dbias.upload(ctx, bias.data(), bias.size() * 2);
  }

  k.gemm_bf16(ctx, da, db, with_bias ? &dbias : nullptr, dc, m, n, cols_k);
  std::vector<std::uint16_t> got(ref.size());
  dc.download(ctx, got.data(), got.size() * 2);
  check_close_bf16(label, got, ref, 0.12, 0.008);
}

void test_gemm_int8(Context& ctx, Kernels& k, std::mt19937& rng, int m, int n, int cols_k, bool with_bias,
                    const char* label) {
  const auto a = rand_bf16(rng, std::size_t(m) * std::size_t(cols_k), -1.0f, 1.0f);
  const auto b = rand_i8(rng, std::size_t(n) * std::size_t(cols_k));
  const auto scale = rand_f32(rng, std::size_t(n), 0.005f, 0.02f);
  const auto bias = with_bias ? rand_bf16(rng, std::size_t(n), -0.5f, 0.5f) : std::vector<std::uint16_t>{};

  std::vector<double> ref(std::size_t(m) * std::size_t(n), 0.0);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      double acc = 0.0;
      for (int i = 0; i < cols_k; ++i) {
        acc += double(unpack_bf16(a[std::size_t(r) * cols_k + i])) * double(b[std::size_t(c) * cols_k + i]);
      }
      acc *= double(scale[std::size_t(c)]);
      if (with_bias) acc += double(unpack_bf16(bias[std::size_t(c)]));
      ref[std::size_t(r) * n + c] = acc;
    }
  }

  Buffer da(ctx, a.size() * 2, MemoryUsage::device_local);
  Buffer db(ctx, b.size(), MemoryUsage::device_local);
  Buffer ds(ctx, scale.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dc(ctx, ref.size() * 2, MemoryUsage::device_local);
  Buffer dbias;
  da.upload(ctx, a.data(), a.size() * 2);
  db.upload(ctx, b.data(), b.size());
  ds.upload(ctx, scale.data(), scale.size() * sizeof(float));
  if (with_bias) {
    dbias = Buffer(ctx, bias.size() * 2, MemoryUsage::device_local);
    dbias.upload(ctx, bias.data(), bias.size() * 2);
  }

  k.gemm_int8(ctx, da, db, ds, with_bias ? &dbias : nullptr, dc, m, n, cols_k);
  std::vector<std::uint16_t> got(ref.size());
  dc.download(ctx, got.data(), got.size() * 2);
  check_close_bf16(label, got, ref, 0.12, 0.008);
}

void test_rmsnorm(Context& ctx, Kernels& k, std::mt19937& rng, int rows, int cols, bool with_w, bool with_ada,
                  bool with_res, const char* label) {
  constexpr float k_eps = 1e-5f;
  const auto x = rand_bf16(rng, std::size_t(rows) * std::size_t(cols), -2.0f, 2.0f);
  const auto w = with_w ? rand_bf16(rng, std::size_t(cols), 0.25f, 2.0f) : std::vector<std::uint16_t>{};
  const auto shift = with_ada ? rand_f32(rng, std::size_t(cols), -0.5f, 0.5f) : std::vector<float>{};
  const auto scale = with_ada ? rand_f32(rng, std::size_t(cols), -0.5f, 0.5f) : std::vector<float>{};
  const auto res = with_res ? rand_bf16(rng, std::size_t(rows) * std::size_t(cols), -1.0f, 1.0f)
                            : std::vector<std::uint16_t>{};
  const auto gate = with_res ? rand_f32(rng, std::size_t(cols), 0.1f, 1.2f) : std::vector<float>{};

  std::vector<double> ref(x.size(), 0.0);
  for (int r = 0; r < rows; ++r) {
    double sum_sq = 0.0;
    for (int c = 0; c < cols; ++c) {
      double xv = double(unpack_bf16(x[std::size_t(r) * cols + c]));
      if (with_res) xv += double(unpack_bf16(res[std::size_t(r) * cols + c])) * double(gate[std::size_t(c)]);
      sum_sq += xv * xv;
    }
    const double inv_rms = 1.0 / std::sqrt(sum_sq / double(cols) + double(k_eps));
    for (int c = 0; c < cols; ++c) {
      double xv = double(unpack_bf16(x[std::size_t(r) * cols + c]));
      if (with_res) xv += double(unpack_bf16(res[std::size_t(r) * cols + c])) * double(gate[std::size_t(c)]);
      double y = xv * inv_rms;
      if (with_w) y *= double(unpack_bf16(w[std::size_t(c)]));
      if (with_ada) y = y * (1.0 + double(scale[std::size_t(c)])) + double(shift[std::size_t(c)]);
      ref[std::size_t(r) * cols + c] = y;
    }
  }

  Buffer dx(ctx, x.size() * 2, MemoryUsage::device_local);
  Buffer dout(ctx, x.size() * 2, MemoryUsage::device_local);
  dx.upload(ctx, x.data(), x.size() * 2);
  Buffer dw, dshift, dscale, dres, dgate;
  if (with_w) {
    dw = Buffer(ctx, w.size() * 2, MemoryUsage::device_local);
    dw.upload(ctx, w.data(), w.size() * 2);
  }
  if (with_ada) {
    dshift = Buffer(ctx, shift.size() * sizeof(float), MemoryUsage::device_local);
    dscale = Buffer(ctx, scale.size() * sizeof(float), MemoryUsage::device_local);
    dshift.upload(ctx, shift.data(), shift.size() * sizeof(float));
    dscale.upload(ctx, scale.data(), scale.size() * sizeof(float));
  }
  if (with_res) {
    dres = Buffer(ctx, res.size() * 2, MemoryUsage::device_local);
    dgate = Buffer(ctx, gate.size() * sizeof(float), MemoryUsage::device_local);
    dres.upload(ctx, res.data(), res.size() * 2);
    dgate.upload(ctx, gate.data(), gate.size() * sizeof(float));
  }

  k.rmsnorm_bf16(ctx, dx, with_w ? &dw : nullptr, with_ada ? &dshift : nullptr, with_ada ? &dscale : nullptr,
                 with_res ? &dres : nullptr, with_res ? &dgate : nullptr, dout, rows, cols, k_eps);
  std::vector<std::uint16_t> got(ref.size());
  dout.download(ctx, got.data(), got.size() * 2);
  check_close_bf16(label, got, ref, 0.05, 0.006);
}

void test_swiglu(Context& ctx, Kernels& k, std::mt19937& rng, int rows, int cols) {
  const auto in = rand_bf16(rng, std::size_t(rows) * std::size_t(cols) * 2u, -3.0f, 3.0f);
  std::vector<double> ref(std::size_t(rows) * std::size_t(cols));
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const double g = double(unpack_bf16(in[std::size_t(r) * cols * 2 + c]));
      const double u = double(unpack_bf16(in[std::size_t(r) * cols * 2 + cols + c]));
      ref[std::size_t(r) * cols + c] = (g / (1.0 + std::exp(-g))) * u;
    }
  }
  Buffer din(ctx, in.size() * 2, MemoryUsage::device_local);
  Buffer dout(ctx, ref.size() * 2, MemoryUsage::device_local);
  din.upload(ctx, in.data(), in.size() * 2);
  k.swiglu_bf16(ctx, din, dout, rows, cols);
  std::vector<std::uint16_t> got(ref.size());
  dout.download(ctx, got.data(), got.size() * 2);
  check_close_bf16("swiglu_bf16", got, ref, 0.08, 0.006);
}

void test_gelu_tanh(Context& ctx, Kernels& k, std::mt19937& rng, std::size_t count, const char* label) {
  const auto in = rand_bf16(rng, count, -4.0f, 4.0f);
  std::vector<double> ref(count);
  constexpr double k_c = 0.7978845608028654;
  for (std::size_t i = 0; i < count; ++i) {
    const double x = double(unpack_bf16(in[i]));
    ref[i] = 0.5 * x * (1.0 + std::tanh(k_c * (x + 0.044715 * x * x * x)));
  }
  const std::size_t buf_bytes = ((count + 1u) / 2u) * sizeof(std::uint32_t);
  std::vector<std::uint16_t> padded(buf_bytes / 2u, 0u);
  std::copy(in.begin(), in.end(), padded.begin());

  Buffer dx(ctx, buf_bytes, MemoryUsage::device_local);
  dx.upload(ctx, padded.data(), buf_bytes);
  k.gelu_tanh_bf16(ctx, dx, count);
  std::vector<std::uint16_t> got_padded(buf_bytes / 2u, 0u);
  dx.download(ctx, got_padded.data(), buf_bytes);
  std::vector<std::uint16_t> got(got_padded.begin(), got_padded.begin() + std::ptrdiff_t(count));
  check_close_bf16(label, got, ref, 0.04, 0.006);
}

void test_rope(Context& ctx, Kernels& k, std::mt19937& rng) {
  constexpr int k_tokens = 11;
  constexpr int k_q_heads = 4;
  constexpr int k_kv_heads = 2;
  constexpr int k_head_dim = 64;
  constexpr int k_rotary_dim = 48;
  constexpr float k_theta = 10000.0f;
  constexpr int k_pos_offset = 7;

  auto q = rand_bf16(rng, std::size_t(k_tokens) * k_q_heads * k_head_dim, -1.5f, 1.5f);
  auto kv = rand_bf16(rng, std::size_t(k_tokens) * k_kv_heads * k_head_dim, -1.5f, 1.5f);
  std::vector<double> q_ref(q.size()), k_ref(kv.size());
  for (std::size_t i = 0; i < q.size(); ++i) q_ref[i] = double(unpack_bf16(q[i]));
  for (std::size_t i = 0; i < kv.size(); ++i) k_ref[i] = double(unpack_bf16(kv[i]));

  const int half = k_rotary_dim / 2;
  const double log_theta = std::log(double(k_theta));
  auto apply_ref = [&](std::vector<double>& buf, int heads) {
    for (int t = 0; t < k_tokens; ++t) {
      const double pos = double(k_pos_offset + t);
      for (int h = 0; h < heads; ++h) {
        const std::size_t base = (std::size_t(t) * heads + h) * k_head_dim;
        for (int p = 0; p < half; ++p) {
          const double inv_freq = std::exp(double(p) * (-2.0 * log_theta / double(k_rotary_dim)));
          const double ang = pos * inv_freq;
          const double c = std::cos(ang);
          const double s = std::sin(ang);
          const double x0 = buf[base + p];
          const double x1 = buf[base + p + half];
          buf[base + p] = x0 * c - x1 * s;
          buf[base + p + half] = x0 * s + x1 * c;
        }
      }
    }
  };
  apply_ref(q_ref, k_q_heads);
  apply_ref(k_ref, k_kv_heads);

  Buffer dq(ctx, q.size() * 2, MemoryUsage::device_local);
  Buffer dk(ctx, kv.size() * 2, MemoryUsage::device_local);
  dq.upload(ctx, q.data(), q.size() * 2);
  dk.upload(ctx, kv.data(), kv.size() * 2);

  tela::vk_ops::RopeParams rp;
  rp.theta = k_theta;
  rp.head_dim = k_head_dim;
  rp.rotary_dim = k_rotary_dim;
  rp.pos_offset = k_pos_offset;
  k.rope_neox_bf16(ctx, dq, &dk, k_tokens, k_q_heads, k_kv_heads, rp);

  std::vector<std::uint16_t> q_got(q.size()), k_got(kv.size());
  dq.download(ctx, q_got.data(), q_got.size() * 2);
  dk.download(ctx, k_got.data(), k_got.size() * 2);
  check_close_bf16("rope_neox_bf16 (Q partial)", q_got, q_ref, 0.03, 0.005);
  check_close_bf16("rope_neox_bf16 (K partial)", k_got, k_ref, 0.03, 0.005);
}

float g_attn_amp = 1.0f;

void test_attn(Context& ctx, Kernels& k, std::mt19937& rng, int q_len, int kv_len, int q_heads, int kv_heads,
               int head_dim, bool causal, const char* label) {
  const auto q = rand_bf16(rng, std::size_t(q_len) * q_heads * head_dim, -g_attn_amp, g_attn_amp);
  const auto kk = rand_bf16(rng, std::size_t(kv_len) * kv_heads * head_dim, -g_attn_amp, g_attn_amp);
  const auto v = rand_bf16(rng, std::size_t(kv_len) * kv_heads * head_dim, -1.0f, 1.0f);
  const double scale = 1.0 / std::sqrt(double(head_dim));
  const int group = q_heads / kv_heads;

  std::vector<double> ref(q.size(), 0.0);
  std::vector<double> scores(std::size_t(kv_len), 0.0);
  for (int qi = 0; qi < q_len; ++qi) {
    const int limit = causal ? std::min(kv_len, qi + (kv_len >= q_len ? kv_len - q_len : 0) + 1) : kv_len;
    for (int qh = 0; qh < q_heads; ++qh) {
      const int kh = qh / group;
      const std::size_t q_base = (std::size_t(qi) * q_heads + qh) * head_dim;
      double m = -1e300;
      for (int ki = 0; ki < limit; ++ki) {
        const std::size_t kv_base = (std::size_t(ki) * kv_heads + kh) * head_dim;
        double dot = 0.0;
        for (int d = 0; d < head_dim; ++d) {
          dot += double(unpack_bf16(q[q_base + d])) * double(unpack_bf16(kk[kv_base + d]));
        }
        scores[std::size_t(ki)] = dot * scale;
        m = std::max(m, scores[std::size_t(ki)]);
      }
      double sum = 0.0;
      for (int ki = 0; ki < limit; ++ki) {
        scores[std::size_t(ki)] = std::exp(scores[std::size_t(ki)] - m);
        sum += scores[std::size_t(ki)];
      }
      for (int d = 0; d < head_dim; ++d) {
        double acc = 0.0;
        for (int ki = 0; ki < limit; ++ki) {
          const std::size_t kv_base = (std::size_t(ki) * kv_heads + kh) * head_dim;
          acc += scores[std::size_t(ki)] * double(unpack_bf16(v[kv_base + d]));
        }
        ref[q_base + d] = sum > 0.0 ? acc / sum : 0.0;
      }
    }
  }

  Buffer dq(ctx, q.size() * 2, MemoryUsage::device_local);
  Buffer dk(ctx, kk.size() * 2, MemoryUsage::device_local);
  Buffer dv(ctx, v.size() * 2, MemoryUsage::device_local);
  Buffer do_buf(ctx, ref.size() * 2, MemoryUsage::device_local);
  dq.upload(ctx, q.data(), q.size() * 2);
  dk.upload(ctx, kk.data(), kk.size() * 2);
  dv.upload(ctx, v.data(), v.size() * 2);

  tela::vk_ops::AttnParams ap;
  ap.q_len = q_len;
  ap.kv_len = kv_len;
  ap.q_heads = q_heads;
  ap.kv_heads = kv_heads;
  ap.head_dim = head_dim;
  ap.causal = causal;
  k.attn_bf16(ctx, dq, dk, dv, do_buf, ap);

  std::vector<std::uint16_t> got(ref.size());
  do_buf.download(ctx, got.data(), got.size() * 2);
  check_close_bf16(label, got, ref, 0.03, 0.006);
}

void test_determinism_and_errors(Context& ctx, Kernels& k, std::mt19937& rng) {
  const auto a = rand_bf16(rng, 17 * 33);
  const auto b = rand_bf16(rng, 64 * 33);
  Buffer da(ctx, a.size() * 2, MemoryUsage::device_local);
  Buffer db(ctx, b.size() * 2, MemoryUsage::device_local);
  Buffer dc(ctx, 17 * 64 * 2, MemoryUsage::device_local);
  da.upload(ctx, a.data(), a.size() * 2);
  db.upload(ctx, b.data(), b.size() * 2);

  std::vector<std::uint16_t> run0(17 * 64), run1(17 * 64);
  k.gemm_bf16(ctx, da, db, nullptr, dc, 17, 64, 33);
  dc.download(ctx, run0.data(), run0.size() * 2);
  k.gemm_bf16(ctx, da, db, nullptr, dc, 17, 64, 33);
  dc.download(ctx, run1.data(), run1.size() * 2);
  check_cond(run0 == run1, "gemm_bf16 must be bit-exact deterministic across repeats");

  bool threw = false;
  try {
    k.gemm_bf16(ctx, da, db, nullptr, dc, 17, 63, 33);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check_cond(threw, "gemm_bf16 must reject odd n");
}

void test_gemm_int4(Context& ctx, Kernels& k, std::mt19937& rng, int m, int n, int cols_k, int group_size,
                    bool with_bias, const char* label) {
  const auto a = rand_bf16(rng, std::size_t(m) * std::size_t(cols_k), -1.0f, 1.0f);
  const int groups_per_row = (cols_k + group_size - 1) / group_size;
  std::uniform_int_distribution<int> qdist(-8, 7);
  std::vector<std::int8_t> b_q(std::size_t(n) * std::size_t(cols_k));
  for (auto& x : b_q) x = static_cast<std::int8_t>(qdist(rng));

  const std::size_t row_words = (std::size_t(cols_k) + 7u) / 8u;
  std::vector<std::uint32_t> b_packed(std::size_t(n) * row_words, 0u);
  for (int row = 0; row < n; ++row) {
    for (int col = 0; col < cols_k; ++col) {
      const std::int8_t v = b_q[std::size_t(row) * cols_k + col];
      b_packed[std::size_t(row) * row_words + (std::size_t(col) >> 3u)] |=
          (std::uint32_t(v) & 0xFu) << ((std::size_t(col) & 7u) * 4u);
    }
  }
  const auto scales = rand_f32(rng, std::size_t(n) * std::size_t(groups_per_row), 0.01f, 0.08f);
  const auto bias = with_bias ? rand_bf16(rng, std::size_t(n), -0.5f, 0.5f) : std::vector<std::uint16_t>{};

  std::vector<double> ref(std::size_t(m) * std::size_t(n), 0.0);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      double acc = with_bias ? double(unpack_bf16(bias[std::size_t(c)])) : 0.0;
      for (int i = 0; i < cols_k; ++i) {
        const int g = i / group_size;
        const double w = double(b_q[std::size_t(c) * cols_k + i]) * double(scales[std::size_t(c) * groups_per_row + g]);
        acc += double(unpack_bf16(a[std::size_t(r) * cols_k + i])) * w;
      }
      ref[std::size_t(r) * n + c] = acc;
    }
  }

  Buffer da(ctx, a.size() * 2, MemoryUsage::device_local);
  Buffer db(ctx, b_packed.size() * sizeof(std::uint32_t), MemoryUsage::device_local);
  Buffer ds(ctx, scales.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dc(ctx, ref.size() * 2, MemoryUsage::device_local);
  Buffer dbias;
  da.upload(ctx, a.data(), a.size() * 2);
  db.upload(ctx, b_packed.data(), b_packed.size() * sizeof(std::uint32_t));
  ds.upload(ctx, scales.data(), scales.size() * sizeof(float));
  if (with_bias) {
    dbias = Buffer(ctx, bias.size() * 2, MemoryUsage::device_local);
    dbias.upload(ctx, bias.data(), bias.size() * 2);
  }
  k.gemm_int4(ctx, da, db, ds, with_bias ? &dbias : nullptr, dc, m, n, cols_k, group_size);
  std::vector<std::uint16_t> got(ref.size());
  dc.download(ctx, got.data(), got.size() * 2);
  check_close_bf16(label, got, ref, 0.08, 0.008);
}

void test_gemm_nvfp4(Context& ctx, Kernels& k, std::mt19937& rng, int m, int n, int cols_k, bool with_bias,
                     const char* label) {
  const auto a = rand_bf16(rng, std::size_t(m) * std::size_t(cols_k), -1.0f, 1.0f);
  const int blocks_per_row = (cols_k + 15) / 16;
  constexpr float k_global_scale = 0.025f;

  std::uniform_int_distribution<int> e2m1_dist(0, 15);
  std::uniform_int_distribution<int> ue4m3_dist(1, 96);
  std::vector<std::uint8_t> codes(std::size_t(n) * std::size_t(cols_k));
  std::vector<std::uint8_t> bscales(std::size_t(n) * std::size_t(blocks_per_row));
  for (auto& x : codes) x = static_cast<std::uint8_t>(e2m1_dist(rng));
  for (auto& x : bscales) x = static_cast<std::uint8_t>(ue4m3_dist(rng));

  const std::size_t row_words = (std::size_t(cols_k) + 7u) / 8u;
  std::vector<std::uint32_t> b_packed(std::size_t(n) * row_words, 0u);
  for (int row = 0; row < n; ++row) {
    for (int col = 0; col < cols_k; ++col) {
      const std::uint8_t v = codes[std::size_t(row) * cols_k + col];
      b_packed[std::size_t(row) * row_words + (std::size_t(col) >> 3u)] |=
          (std::uint32_t(v) & 0xFu) << ((std::size_t(col) & 7u) * 4u);
    }
  }
  const std::size_t bs_words = (bscales.size() + 3u) / 4u;
  std::vector<std::uint32_t> bs_packed(bs_words, 0u);
  for (std::size_t i = 0; i < bscales.size(); ++i) {
    bs_packed[i >> 2u] |= std::uint32_t(bscales[i]) << ((i & 3u) * 8u);
  }
  const auto bias = with_bias ? rand_bf16(rng, std::size_t(n), -0.5f, 0.5f) : std::vector<std::uint16_t>{};

  std::vector<double> ref(std::size_t(m) * std::size_t(n), 0.0);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      double acc = 0.0;
      for (int i = 0; i < cols_k; ++i) {
        const float w_e2m1 = decode_e2m1_ref(codes[std::size_t(c) * cols_k + i]);
        const float bs = tela::host_dtype::e4m3_to_float(bscales[std::size_t(c) * blocks_per_row + (i >> 4)]);
        acc += double(unpack_bf16(a[std::size_t(r) * cols_k + i])) * double(w_e2m1) * double(bs);
      }
      acc *= double(k_global_scale);
      if (with_bias) acc += double(unpack_bf16(bias[std::size_t(c)]));
      ref[std::size_t(r) * n + c] = acc;
    }
  }

  Buffer da(ctx, a.size() * 2, MemoryUsage::device_local);
  Buffer db(ctx, b_packed.size() * sizeof(std::uint32_t), MemoryUsage::device_local);
  Buffer dbs(ctx, bs_packed.size() * sizeof(std::uint32_t), MemoryUsage::device_local);
  Buffer dc(ctx, ref.size() * 2, MemoryUsage::device_local);
  Buffer dbias;
  da.upload(ctx, a.data(), a.size() * 2);
  db.upload(ctx, b_packed.data(), b_packed.size() * sizeof(std::uint32_t));
  dbs.upload(ctx, bs_packed.data(), bs_packed.size() * sizeof(std::uint32_t));
  if (with_bias) {
    dbias = Buffer(ctx, bias.size() * 2, MemoryUsage::device_local);
    dbias.upload(ctx, bias.data(), bias.size() * 2);
  }
  k.gemm_nvfp4(ctx, da, db, dbs, k_global_scale, with_bias ? &dbias : nullptr, dc, m, n, cols_k);
  std::vector<std::uint16_t> got(ref.size());
  dc.download(ctx, got.data(), got.size() * 2);
  check_close_bf16(label, got, ref, 0.12, 0.008);
}

void test_gemm_fp16_and_coop(Context& ctx, Kernels& k, std::mt19937& rng) {
  constexpr int k_m = 64, k_n = 64, k_k = 64;
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<std::uint16_t> a(k_m * k_k), b(k_n * k_k), bias(k_n);
  for (auto& x : a) x = pack_fp16(dist(rng));
  for (auto& x : b) x = pack_fp16(dist(rng));
  for (auto& x : bias) x = pack_fp16(dist(rng) * 0.5f);

  std::vector<double> ref(k_m * k_n, 0.0);
  for (int r = 0; r < k_m; ++r) {
    for (int c = 0; c < k_n; ++c) {
      double acc = double(unpack_fp16(bias[std::size_t(c)]));
      for (int i = 0; i < k_k; ++i) {
        acc += double(unpack_fp16(a[std::size_t(r) * k_k + i])) * double(unpack_fp16(b[std::size_t(c) * k_k + i]));
      }
      ref[std::size_t(r) * k_n + c] = acc;
    }
  }

  Buffer da(ctx, a.size() * 2, MemoryUsage::device_local);
  Buffer db(ctx, b.size() * 2, MemoryUsage::device_local);
  Buffer dbias(ctx, bias.size() * 2, MemoryUsage::device_local);
  Buffer dc(ctx, ref.size() * 2, MemoryUsage::device_local);
  da.upload(ctx, a.data(), a.size() * 2);
  db.upload(ctx, b.data(), b.size() * 2);
  dbias.upload(ctx, bias.data(), bias.size() * 2);

  auto verify = [&](const char* name, bool allow_coop) {
    k.gemm_fp16(ctx, da, db, &dbias, dc, k_m, k_n, k_k, allow_coop);
    std::vector<std::uint16_t> got(ref.size());
    dc.download(ctx, got.data(), got.size() * 2);
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const double d = std::abs(double(unpack_fp16(got[i])) - ref[i]);
      max_abs = std::max(max_abs, d);
      num += d * d;
      den += ref[i] * ref[i];
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    if (max_abs > 0.02 || rel > 0.002) {
      std::fprintf(stderr, "FAIL %s: max_abs=%.6g rel_l2=%.6g\n", name, max_abs, rel);
      throw std::runtime_error(name);
    }
    std::printf("  PASS %-32s max_abs=%.5f rel_l2=%.5f\n", name, max_abs, rel);
  };

  verify("gemm_fp16 portable 64x64x64", false);
  if (k.has_coop_mat_fp16()) {
    verify("gemm_fp16 coop_mat 64x64x64", true);
    constexpr int bm = 256, bn = 256, bk = 256;
    std::vector<std::uint16_t> ba(bm * bk), bb(bn * bk);
    for (auto& x : ba) x = pack_fp16(dist(rng));
    for (auto& x : bb) x = pack_fp16(dist(rng));
    Buffer dba(ctx, ba.size() * 2, MemoryUsage::device_local);
    Buffer dbb(ctx, bb.size() * 2, MemoryUsage::device_local);
    Buffer dbc(ctx, bm * bn * 2, MemoryUsage::device_local);
    dba.upload(ctx, ba.data(), ba.size() * 2);
    dbb.upload(ctx, bb.data(), bb.size() * 2);

    k.gemm_fp16(ctx, dba, dbb, nullptr, dbc, bm, bn, bk, false);
    k.gemm_fp16(ctx, dba, dbb, nullptr, dbc, bm, bn, bk, true);

    tela::vk::Timer t_port(ctx), t_coop(ctx);
    {
      tela::vk::Batch batch(ctx, &t_port);
      for (int i = 0; i < 4; ++i) {
        k.record_gemm_fp16(batch, tela::vk_ops::whole(dba), tela::vk_ops::whole(dbb), nullptr,
                           tela::vk_ops::whole(dbc), bm, bn, bk, false);
        if (i < 3) batch.barrier();
      }
      batch.submit();
    }
    {
      tela::vk::Batch batch(ctx, &t_coop);
      for (int i = 0; i < 4; ++i) {
        k.record_gemm_fp16(batch, tela::vk_ops::whole(dba), tela::vk_ops::whole(dbb), nullptr,
                           tela::vk_ops::whole(dbc), bm, bn, bk, true);
        if (i < 3) batch.barrier();
      }
      batch.submit();
    }
    const double ms_port = t_port.elapsed_ms();
    const double ms_coop = t_coop.elapsed_ms();
    std::printf("  BENCH fp16 4x(256x256x256): portable=%.3f ms | coop_mat=%.3f ms | speedup=%.2fx\n",
                ms_port, ms_coop, ms_coop > 0.0 ? (ms_port / ms_coop) : 0.0);
  }
}

void test_add_bf16(Context& ctx, Kernels& k, std::mt19937& rng) {
  constexpr std::size_t k_count = 513;
  const auto a = rand_bf16(rng, k_count, -2.0f, 2.0f);
  const auto b = rand_bf16(rng, k_count, -2.0f, 2.0f);
  std::vector<double> ref(k_count);
  for (std::size_t i = 0; i < k_count; ++i) ref[i] = double(unpack_bf16(a[i])) + double(unpack_bf16(b[i]));

  const std::size_t buf_bytes = ((k_count + 1u) / 2u) * sizeof(std::uint32_t);
  std::vector<std::uint16_t> ap(buf_bytes / 2u, 0u), bp(buf_bytes / 2u, 0u);
  std::copy(a.begin(), a.end(), ap.begin());
  std::copy(b.begin(), b.end(), bp.begin());

  Buffer da(ctx, buf_bytes, MemoryUsage::device_local);
  Buffer db(ctx, buf_bytes, MemoryUsage::device_local);
  da.upload(ctx, ap.data(), buf_bytes);
  db.upload(ctx, bp.data(), buf_bytes);
  k.add_bf16(ctx, da, db, k_count);
  std::vector<std::uint16_t> got_p(buf_bytes / 2u, 0u);
  da.download(ctx, got_p.data(), buf_bytes);
  std::vector<std::uint16_t> got(got_p.begin(), got_p.begin() + std::ptrdiff_t(k_count));
  check_close_bf16("add_bf16 odd 513", got, ref, 0.03, 0.005);
}

void test_batch_parity(Context& ctx, Kernels& k, std::mt19937& rng) {
  constexpr int m = 16, n = 64, cols_k = 64;
  const auto x = rand_bf16(rng, m * cols_k);
  const auto w = rand_bf16(rng, n * cols_k);
  Buffer dx(ctx, x.size() * 2, MemoryUsage::device_local);
  Buffer dw(ctx, w.size() * 2, MemoryUsage::device_local);
  Buffer tmp1(ctx, m * n * 2, MemoryUsage::device_local);
  Buffer tmp2(ctx, m * n * 2, MemoryUsage::device_local);
  dx.upload(ctx, x.data(), x.size() * 2);
  dw.upload(ctx, w.data(), w.size() * 2);

  k.gemm_bf16(ctx, dx, dw, nullptr, tmp1, m, n, cols_k);
  k.gelu_tanh_bf16(ctx, tmp1, m * n);
  std::vector<std::uint16_t> seq(m * n);
  tmp1.download(ctx, seq.data(), seq.size() * 2);

  {
    tela::vk::Batch batch(ctx);
    k.record_gemm_bf16(batch, tela::vk_ops::whole(dx), tela::vk_ops::whole(dw), nullptr, tela::vk_ops::whole(tmp2), m, n,
                       cols_k);
    batch.barrier();
    k.record_gelu_tanh_bf16(batch, tela::vk_ops::whole(tmp2), m * n);
    batch.submit();
  }
  std::vector<std::uint16_t> bat(m * n);
  tmp2.download(ctx, bat.data(), bat.size() * 2);
  check_cond(seq == bat, "batched dispatch must be bit-exact with sequential");
  std::printf("  PASS %-32s bit-exact\n", "batch vs sequential parity");
}

void test_gemm_int8_xmx(Context& ctx, Kernels& k, std::mt19937& rng) {
  if (!k.has_xmx_int8()) { std::printf("  SKIP gemm_int8_xmx\n"); return; }
  const int cases[][3] = {{64, 64, 64}, {8, 16, 32}, {65, 66, 96}, {127, 130, 256}, {129, 254, 160}, {71, 18, 512}, {300, 418, 1024}, {133, 1026, 5376}};
  for (const auto& d : cases) {
    const int m = d[0], n = d[1], kk = d[2];
    for (const bool wb : {false, true}) {
      const auto a = rand_i8(rng, std::size_t(m) * kk); const auto b = rand_i8(rng, std::size_t(n) * kk);
      const auto as = rand_f32(rng, std::size_t(m), 0.005f, 0.02f); const auto ws = rand_f32(rng, std::size_t(n), 0.005f, 0.02f);
      const auto bias = rand_bf16(rng, std::size_t(n), -0.5f, 0.5f);
      Buffer da(ctx, a.size(), MemoryUsage::device_local), db(ctx, b.size(), MemoryUsage::device_local), das(ctx, as.size() * 4, MemoryUsage::device_local),
          dws(ctx, ws.size() * 4, MemoryUsage::device_local), dbias(ctx, bias.size() * 2, MemoryUsage::device_local), dc(ctx, std::size_t(m) * n * 2, MemoryUsage::device_local);
      da.upload(ctx, a.data(), a.size()); db.upload(ctx, b.data(), b.size()); das.upload(ctx, as.data(), as.size() * 4); dws.upload(ctx, ws.data(), ws.size() * 4); dbias.upload(ctx, bias.data(), bias.size() * 2);
      k.gemm_int8_coop(ctx, da, db, das, dws, wb ? &dbias : nullptr, dc, m, n, kk);
      std::vector<std::uint16_t> got(std::size_t(m) * n); dc.download(ctx, got.data(), got.size() * 2);
      std::size_t bad = 0;
      for (int r = 0; r < m; ++r) for (int c = 0; c < n; ++c) {
        std::int64_t acc = 0; for (int i = 0; i < kk; ++i) acc += std::int64_t(a[std::size_t(r) * kk + i]) * b[std::size_t(c) * kk + i];
        const double want = double(acc) * as[std::size_t(r)] * ws[std::size_t(c)] + (wb ? unpack_bf16(bias[std::size_t(c)]) : 0.0);
        if (std::abs(double(unpack_bf16(got[std::size_t(r) * n + c])) - want) > std::max(1e-3, std::abs(want) * 0.0045)) ++bad;
      }
      std::printf("  gemm_int8_xmx %dx%dx%d%s: %zu wrong of %d\n", m, n, kk, wb ? "+bias" : "", bad, m * n);
      check_cond(bad == 0, "gemm_int8_xmx wrong values");
    }
  }
  constexpr int m = 2048, n = 5376, kk = 5376;
  Buffer dbf(ctx, std::size_t(m) * kk * 2, MemoryUsage::device_local), da(ctx, std::size_t(m) * kk, MemoryUsage::device_local), db(ctx, std::size_t(n) * kk, MemoryUsage::device_local),
      das(ctx, m * 4, MemoryUsage::device_local), dws(ctx, n * 4, MemoryUsage::device_local), dc(ctx, std::size_t(m) * n * 2, MemoryUsage::device_local);
  for (Buffer* x : {&dbf, &da, &db, &das, &dws}) x->fill_zero(ctx);
  tela::vk::Timer t(ctx);
  for (int it = 0; it < 12; ++it) { tela::vk::Batch batch(ctx); k.record_gemm_int8_coop(batch, tela::vk_ops::whole(da), tela::vk_ops::whole(db), tela::vk_ops::whole(das), tela::vk_ops::whole(dws), nullptr, tela::vk_ops::whole(dc), m, n, kk); batch.submit(); }
  double sum_ms = 0.0;
  for (int it = 0; it < 8; ++it) { tela::vk::Batch batch(ctx, &t); k.record_gemm_int8_coop(batch, tela::vk_ops::whole(da), tela::vk_ops::whole(db), tela::vk_ops::whole(das), tela::vk_ops::whole(dws), nullptr, tela::vk_ops::whole(dc), m, n, kk); batch.submit(); sum_ms += t.elapsed_ms(); }
  const double ms = sum_ms / 8.0; std::printf("  BENCH xmx int8 %dx%dx%d: %.2f ms = %.1f TOPS\n", m, n, kk, ms, 2.0 * m * n * kk / ms / 1e9);
}

void test_gemm_int8_coop(Context& ctx, Kernels& k, std::mt19937& rng) {
  std::mt19937 own_rng(777);
  test_gemm_int8_xmx(ctx, k, own_rng);
  test_attn(ctx, k, own_rng, 64, 64, 2, 2, 128, false, "xmx attn 64x64");
  test_attn(ctx, k, own_rng, 1, 1, 2, 1, 128, false, "xmx attn 1x1");
  test_attn(ctx, k, own_rng, 71, 97, 4, 2, 128, false, "xmx attn 71x97 gqa");
  test_attn(ctx, k, own_rng, 97, 97, 4, 4, 128, true, "xmx attn causal 97x97");
  test_attn(ctx, k, own_rng, 130, 513, 2, 2, 128, false, "xmx attn 130x513");
  g_attn_amp = 14.0f;  // scores spread over hundreds of powers of two: the moving reference has to work
  test_attn(ctx, k, own_rng, 97, 513, 2, 2, 128, false, "xmx attn sharp 97x513");
  test_attn(ctx, k, own_rng, 129, 129, 4, 2, 128, true, "xmx attn sharp causal");
  g_attn_amp = 1.0f;
  {
    constexpr int len = 4096, heads = 56, hd = 128;
    Buffer q(ctx, std::size_t(len) * heads * hd * 2, MemoryUsage::device_local), kb(ctx, q.size_bytes(), MemoryUsage::device_local), v(ctx, q.size_bytes(), MemoryUsage::device_local), o(ctx, q.size_bytes(), MemoryUsage::device_local);
    for (Buffer* x : {&q, &kb, &v}) x->fill_zero(ctx);
    tela::vk::Timer t(ctx);
    for (int it = 0; it < 2; ++it) { tela::vk::Batch batch(ctx); k.record_attn_bf16(batch, tela::vk_ops::whole(q), tela::vk_ops::whole(kb), tela::vk_ops::whole(v), tela::vk_ops::whole(o), {len, len, heads, heads, hd, 0.0f, false}); batch.submit(); }
    double sum_ms = 0.0;
    for (int it = 0; it < 3; ++it) { tela::vk::Batch batch(ctx, &t); k.record_attn_bf16(batch, tela::vk_ops::whole(q), tela::vk_ops::whole(kb), tela::vk_ops::whole(v), tela::vk_ops::whole(o), {len, len, heads, heads, hd, 0.0f, false}); batch.submit(); sum_ms += t.elapsed_ms(); }
    const double ms = sum_ms / 3.0;
    std::printf("  BENCH attn d128 %d tokens x %d heads: %.1f ms = %.1f TFLOPS\n", len, heads, ms, 4.0 * len * len * heads * hd / ms / 1e9);
  }
  if (!k.has_coop_mat_int8() && !k.has_xmx_int8()) {
    std::printf("  SKIP gemm_int8_coop (not supported on device)\n");
    return;
  }
  constexpr int m = 64, n = 64, cols_k = 64;
  const auto a = rand_i8(rng, std::size_t(m) * cols_k);
  const auto b = rand_i8(rng, std::size_t(n) * cols_k);
  const auto act_s = rand_f32(rng, std::size_t(m), 0.005f, 0.02f);
  const auto w_s = rand_f32(rng, std::size_t(n), 0.005f, 0.02f);
  const auto bias = rand_bf16(rng, std::size_t(n), -0.5f, 0.5f);

  std::vector<double> ref(std::size_t(m) * n, 0.0);
  for (int r = 0; r < m; ++r) {
    for (int c = 0; c < n; ++c) {
      int64_t acc = 0;
      for (int i = 0; i < cols_k; ++i) {
        acc += int64_t(a[std::size_t(r) * cols_k + i]) * int64_t(b[std::size_t(c) * cols_k + i]);
      }
      ref[std::size_t(r) * n + c] = double(acc) * double(act_s[std::size_t(r)]) * double(w_s[std::size_t(c)]) +
                                    double(unpack_bf16(bias[std::size_t(c)]));
    }
  }

  Buffer da(ctx, a.size(), MemoryUsage::device_local);
  Buffer db(ctx, b.size(), MemoryUsage::device_local);
  Buffer das(ctx, act_s.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dws(ctx, w_s.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dbias(ctx, bias.size() * 2, MemoryUsage::device_local);
  Buffer dc(ctx, ref.size() * 2, MemoryUsage::device_local);
  da.upload(ctx, a.data(), a.size());
  db.upload(ctx, b.data(), b.size());
  das.upload(ctx, act_s.data(), act_s.size() * sizeof(float));
  dws.upload(ctx, w_s.data(), w_s.size() * sizeof(float));
  dbias.upload(ctx, bias.data(), bias.size() * 2);

  k.gemm_int8_coop(ctx, da, db, das, dws, &dbias, dc, m, n, cols_k);
  std::vector<std::uint16_t> got(ref.size());
  dc.download(ctx, got.data(), got.size() * 2);
  check_close_bf16("gemm_int8_coop 64x64x64+bias", got, ref, 0.12, 0.006);

  constexpr int bm = 256, bn = 256, bk = 256;
  const auto ba = rand_i8(rng, std::size_t(bm) * bk);
  const auto ba_bf16 = rand_bf16(rng, std::size_t(bm) * bk);
  const auto bb = rand_i8(rng, std::size_t(bn) * bk);
  const auto bas = rand_f32(rng, bm, 0.005f, 0.02f);
  const auto bws = rand_f32(rng, bn, 0.005f, 0.02f);
  Buffer dba(ctx, ba.size(), MemoryUsage::device_local);
  Buffer dba_bf(ctx, ba_bf16.size() * 2, MemoryUsage::device_local);
  Buffer dbb(ctx, bb.size(), MemoryUsage::device_local);
  Buffer dbas(ctx, bas.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dbws(ctx, bws.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dbc(ctx, bm * bn * 2, MemoryUsage::device_local);
  dba.upload(ctx, ba.data(), ba.size());
  dba_bf.upload(ctx, ba_bf16.data(), ba_bf16.size() * 2);
  dbb.upload(ctx, bb.data(), bb.size());
  dbas.upload(ctx, bas.data(), bas.size() * sizeof(float));
  dbws.upload(ctx, bws.data(), bws.size() * sizeof(float));

  k.gemm_int8(ctx, dba_bf, dbb, dbws, nullptr, dbc, bm, bn, bk);
  k.gemm_int8_coop(ctx, dba, dbb, dbas, dbws, nullptr, dbc, bm, bn, bk);

  tela::vk::Timer t_port(ctx), t_coop(ctx);
  {
    tela::vk::Batch batch(ctx, &t_port);
    for (int i = 0; i < 4; ++i) {
      k.record_gemm_int8(batch, tela::vk_ops::whole(dba_bf), tela::vk_ops::whole(dbb), tela::vk_ops::whole(dbws),
                         nullptr, tela::vk_ops::whole(dbc), bm, bn, bk);
      if (i < 3) batch.barrier();
    }
    batch.submit();
  }
  {
    tela::vk::Batch batch(ctx, &t_coop);
    for (int i = 0; i < 4; ++i) {
      k.record_gemm_int8_coop(batch, tela::vk_ops::whole(dba), tela::vk_ops::whole(dbb), tela::vk_ops::whole(dbas),
                              tela::vk_ops::whole(dbws), nullptr, tela::vk_ops::whole(dbc), bm, bn, bk);
      if (i < 3) batch.barrier();
    }
    batch.submit();
  }
  const double ms_port = t_port.elapsed_ms();
  const double ms_coop = t_coop.elapsed_ms();
  std::printf("  BENCH int8 4x(256x256x256): portable=%.3f ms | coop_mat=%.3f ms | speedup=%.2fx\n",
              ms_port, ms_coop, ms_coop > 0.0 ? (ms_port / ms_coop) : 0.0);
}

void test_embed_and_qk_norm(Context& ctx, Kernels& k, std::mt19937& rng) {
  constexpr int vocab = 64, hidden = 128, tokens = 9;
  const auto table = rand_bf16(rng, std::size_t(vocab) * hidden, -1.0f, 1.0f);
  const std::vector<std::int32_t> ids = {0, 7, 63, 12, 12, 5, 31, 42, 3};
  Buffer d_ids(ctx, ids.size() * sizeof(std::int32_t), MemoryUsage::device_local);
  Buffer d_table(ctx, table.size() * 2, MemoryUsage::device_local);
  Buffer d_out(ctx, std::size_t(tokens) * hidden * 2, MemoryUsage::device_local);
  d_ids.upload(ctx, ids.data(), ids.size() * sizeof(std::int32_t));
  d_table.upload(ctx, table.data(), table.size() * 2);
  {
    tela::vk::Batch batch(ctx);
    k.record_embed_bf16(batch, tela::vk_ops::whole(d_ids), tela::vk_ops::whole(d_table), tela::vk_ops::whole(d_out),
                        tokens, hidden, vocab);
    batch.submit();
  }
  std::vector<std::uint16_t> got(std::size_t(tokens) * hidden);
  d_out.download(ctx, got.data(), got.size() * 2);
  for (int t = 0; t < tokens; ++t) {
    for (int c = 0; c < hidden; ++c) {
      check_cond(got[std::size_t(t) * hidden + c] == table[std::size_t(ids[std::size_t(t)]) * hidden + c],
                 "embed_bf16 bit-exact mismatch");
    }
  }
  std::printf("  PASS %-32s bit-exact\n", "embed_bf16 9x128");

  constexpr int rows = 12, hd = 64;
  constexpr float eps = 1e-5f;
  const auto q = rand_bf16(rng, std::size_t(rows) * hd, -2.0f, 2.0f);
  const auto w = rand_bf16(rng, std::size_t(hd), 0.25f, 2.0f);
  std::vector<double> ref(q.size());
  for (int r = 0; r < rows; ++r) {
    double sq = 0.0;
    for (int d = 0; d < hd; ++d) {
      const double v = double(unpack_bf16(q[std::size_t(r) * hd + d]));
      sq += v * v;
    }
    const double inv = 1.0 / std::sqrt(sq / double(hd) + double(eps));
    for (int d = 0; d < hd; ++d) {
      ref[std::size_t(r) * hd + d] =
          double(unpack_bf16(q[std::size_t(r) * hd + d])) * inv * double(unpack_bf16(w[std::size_t(d)]));
    }
  }
  Buffer dq(ctx, q.size() * 2, MemoryUsage::device_local);
  Buffer dw(ctx, w.size() * 2, MemoryUsage::device_local);
  dq.upload(ctx, q.data(), q.size() * 2);
  dw.upload(ctx, w.data(), w.size() * 2);
  {
    tela::vk::Batch batch(ctx);
    k.record_rmsnorm_heads_bf16(batch, tela::vk_ops::whole(dq), tela::vk_ops::whole(dw), rows, hd, eps);
    batch.submit();
  }
  std::vector<std::uint16_t> q_got(q.size());
  dq.download(ctx, q_got.data(), q_got.size() * 2);
  check_close_bf16("rmsnorm_heads_bf16 12x64", q_got, ref, 0.03, 0.006);
}

void test_conv1d_add_out_bias_and_add_row(Context& ctx, Kernels& k, std::mt19937& rng) {
  constexpr int streams = 2, in_c = 4, out_c = 6, len = 11, ks = 3, stride = 1, dil = 1, pad = 1;
  const auto x = rand_f32(rng, std::size_t(streams) * len * in_c, -1.0f, 1.0f);
  const auto w = rand_f32(rng, std::size_t(out_c) * in_c * ks, -0.5f, 0.5f);
  const auto b = rand_f32(rng, std::size_t(out_c), 0.25f, 1.25f);
  const auto y_init = rand_f32(rng, std::size_t(streams) * len * out_c, -0.75f, 0.75f);

  std::vector<double> ref(std::size_t(streams) * len * out_c, 0.0);
  for (int s = 0; s < streams; ++s) {
    for (int t = 0; t < len; ++t) {
      for (int oc = 0; oc < out_c; ++oc) {
        const std::size_t y_idx = (std::size_t(s) * len + t) * out_c + oc;
        double acc = double(y_init[y_idx]) + double(b[std::size_t(oc)]);
        for (int ki = 0; ki < ks; ++ki) {
          const int ti = t * stride + ki * dil - pad;
          if (ti >= 0 && ti < len) {
            for (int ic = 0; ic < in_c; ++ic) {
              const std::size_t x_idx = (std::size_t(s) * len + ti) * in_c + ic;
              const std::size_t w_idx = (std::size_t(oc) * in_c + ic) * ks + ki;
              acc += double(x[x_idx]) * double(w[w_idx]);
            }
          }
        }
        ref[y_idx] = acc;
      }
    }
  }

  Buffer dx(ctx, x.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dw(ctx, w.size() * sizeof(float), MemoryUsage::device_local);
  Buffer db(ctx, b.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dy(ctx, y_init.size() * sizeof(float), MemoryUsage::device_local);
  dx.upload(ctx, x.data(), x.size() * sizeof(float));
  dw.upload(ctx, w.data(), w.size() * sizeof(float));
  db.upload(ctx, b.data(), b.size() * sizeof(float));
  dy.upload(ctx, y_init.data(), y_init.size() * sizeof(float));
  {
    tela::vk::Batch batch(ctx);
    const auto bb = tela::vk_ops::whole(db);
    k.record_conv1d_f32(batch, tela::vk_ops::whole(dx), tela::vk_ops::whole(dw), &bb, tela::vk_ops::whole(dy),
                        {streams, len, in_c, len, out_c, ks, stride, dil, pad, 0, true});
    batch.submit();
  }
  std::vector<float> got_y(ref.size());
  dy.download(ctx, got_y.data(), got_y.size() * sizeof(float));
  double max_abs = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) max_abs = std::max(max_abs, std::abs(double(got_y[i]) - ref[i]));
  check_cond(max_abs < 1e-4, "conv1d_f32 add_out+bias mismatch");
  std::printf("  PASS %-32s max_abs=%.6g\n", "conv1d_f32 add_out+bias", max_abs);

  constexpr int rows = 19, cols = 64;
  const auto dst_h = rand_bf16(rng, std::size_t(rows) * cols, -1.0f, 1.0f);
  const auto row_h = rand_bf16(rng, std::size_t(cols), -0.5f, 0.5f);
  std::vector<double> rref(dst_h.size());
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      rref[std::size_t(r) * cols + c] =
          double(unpack_bf16(dst_h[std::size_t(r) * cols + c])) + double(unpack_bf16(row_h[std::size_t(c)]));
    }
  }
  Buffer dd(ctx, dst_h.size() * 2, MemoryUsage::device_local);
  Buffer dr(ctx, row_h.size() * 2, MemoryUsage::device_local);
  dd.upload(ctx, dst_h.data(), dst_h.size() * 2);
  dr.upload(ctx, row_h.data(), row_h.size() * 2);
  {
    tela::vk::Batch batch(ctx);
    k.record_add_row_bf16(batch, tela::vk_ops::whole(dd), tela::vk_ops::whole(dr), rows, cols);
    batch.submit();
  }
  std::vector<std::uint16_t> got_r(dst_h.size());
  dd.download(ctx, got_r.data(), got_r.size() * 2);
  check_close_bf16("add_row_bf16 19x64", got_r, rref, 0.02, 0.005);

  Buffer d_odd(ctx, 13u, MemoryUsage::device_local);
  const std::vector<std::uint8_t> dirty(13u, 0xA5u);
  d_odd.upload(ctx, dirty.data(), dirty.size());
  d_odd.fill_zero(ctx);
  std::vector<std::uint8_t> cleared(13u, 0xFFu);
  d_odd.download(ctx, cleared.data(), cleared.size());
  for (std::uint8_t byte : cleared) check_cond(byte == 0u, "fill_zero left trailing non-4-byte bytes unzeroed");
  std::printf("  PASS %-32s bytes=13\n", "Buffer::fill_zero unaligned tail");

  constexpr int c2_f = 2, c2_ic = 4, c2_oc = 6, c2_h = 5, c2_w = 5;
  const auto x2 = rand_f32(rng, std::size_t(c2_f) * c2_ic * c2_h * c2_w, -1.0f, 1.0f);
  const auto w2 = rand_bf16(rng, std::size_t(c2_oc) * c2_ic * 3 * 3, -0.5f, 0.5f);
  const auto b2 = rand_bf16(rng, c2_oc, -0.3f, 0.3f);
  const auto y2_init = rand_f32(rng, std::size_t(c2_f) * c2_oc * c2_h * c2_w, -0.5f, 0.5f);
  std::vector<double> ref2(y2_init.size(), 0.0);
  for (int f = 0; f < c2_f; ++f) {
    for (int oc = 0; oc < c2_oc; ++oc) {
      for (int y = 0; y < c2_h; ++y) {
        for (int xx = 0; xx < c2_w; ++xx) {
          const std::size_t oidx = ((std::size_t(f) * c2_oc + oc) * c2_h + y) * c2_w + xx;
          double acc = double(y2_init[oidx]) + double(unpack_bf16(b2[std::size_t(oc)]));
          for (int ic = 0; ic < c2_ic; ++ic) {
            for (int ky = 0; ky < 3; ++ky) {
              const int iy = y + ky - 1;
              if (iy < 0 || iy >= c2_h) continue;
              for (int kx = 0; kx < 3; ++kx) {
                const int ix = xx + kx - 1;
                if (ix < 0 || ix >= c2_w) continue;
                const std::size_t xidx = ((std::size_t(f) * c2_ic + ic) * c2_h + iy) * c2_w + ix;
                const std::size_t widx = ((std::size_t(oc) * c2_ic + ic) * 3 + ky) * 3 + kx;
                acc += double(x2[xidx]) * double(unpack_bf16(w2[widx]));
              }
            }
          }
          ref2[oidx] = std::max(0.0, acc);
        }
      }
    }
  }
  Buffer dx2(ctx, x2.size() * sizeof(float), MemoryUsage::device_local);
  Buffer dw2(ctx, w2.size() * 2, MemoryUsage::device_local);
  Buffer db2(ctx, b2.size() * 2, MemoryUsage::device_local);
  Buffer dy2(ctx, y2_init.size() * sizeof(float), MemoryUsage::device_local);
  dx2.upload(ctx, x2.data(), x2.size() * sizeof(float));
  dw2.upload(ctx, w2.data(), w2.size() * 2);
  db2.upload(ctx, b2.data(), b2.size() * 2);
  dy2.upload(ctx, y2_init.data(), y2_init.size() * sizeof(float));
  {
    tela::vk::Batch batch(ctx);
    const auto bb2 = tela::vk_ops::whole(db2);
    k.record_conv2d(batch, tela::vk_ops::whole(dx2), tela::vk_ops::whole(dw2), &bb2, tela::vk_ops::whole(dy2),
                    {c2_f, c2_ic, c2_h, c2_w, c2_oc, 3, 3, 1, 1, false, true, true});
    batch.submit();
  }
  std::vector<float> got2(ref2.size());
  dy2.download(ctx, got2.data(), got2.size() * sizeof(float));
  double max_abs2 = 0.0;
  for (std::size_t i = 0; i < ref2.size(); ++i) max_abs2 = std::max(max_abs2, std::abs(double(got2[i]) - ref2[i]));
  check_cond(max_abs2 < 1e-4, "conv2d add_out+relu mismatch");
  std::printf("  PASS %-32s max_abs=%.6g\n", "conv2d_bf16 add_out+relu", max_abs2);
}

void test_decode_wave_kernels(Context& ctx, Kernels& k, std::mt19937& rng) {
  // 1. qkv_split_bf16: head-interleaved + QK RMSNorm + 3D split-half RoPE + multi-tile tile_rows modulo
  {
    constexpr int tiles = 2, tile_rows = 11, rows = tiles * tile_rows, heads = 4, hd = 64, rot_pairs = 24;
    constexpr int dim = heads * hd;
    constexpr float eps = 1e-5f;
    const auto qkv = rand_bf16(rng, std::size_t(rows) * 3u * dim, -1.5f, 1.5f);
    const auto rope = rand_f32(rng, std::size_t(tile_rows) * rot_pairs * 2u, -1.0f, 1.0f);
    std::vector<double> rq(std::size_t(rows) * dim), rk(rq.size()), rv(rq.size());
    for (int r = 0; r < rows; ++r) {
      const int rt = r % tile_rows;
      for (int h = 0; h < heads; ++h) {
        std::vector<double> qh(hd), kh(hd), vh(hd);
        double qsq = 0.0, ksq = 0.0;
        for (int d = 0; d < hd; ++d) {
          const std::size_t base = (std::size_t(r) * heads + h) * 3u * hd;
          qh[d] = double(unpack_bf16(qkv[base + d]));
          kh[d] = double(unpack_bf16(qkv[base + hd + d]));
          vh[d] = double(unpack_bf16(qkv[base + 2u * hd + d]));
          qsq += qh[d] * qh[d];
          ksq += kh[d] * kh[d];
        }
        const double qinv = 1.0 / std::sqrt(qsq / double(hd) + double(eps));
        const double kinv = 1.0 / std::sqrt(ksq / double(hd) + double(eps));
        for (int d = 0; d < hd; ++d) {
          qh[d] *= qinv;
          kh[d] *= kinv;
        }
        for (int p = 0; p < rot_pairs; ++p) {
          const double c = double(rope[(std::size_t(rt) * rot_pairs + p) * 2u]);
          const double s = double(rope[(std::size_t(rt) * rot_pairs + p) * 2u + 1u]);
          const double q0 = qh[p], q1 = qh[p + rot_pairs];
          qh[p] = q0 * c - q1 * s;
          qh[p + rot_pairs] = q0 * s + q1 * c;
          const double k0 = kh[p], k1 = kh[p + rot_pairs];
          kh[p] = k0 * c - k1 * s;
          kh[p + rot_pairs] = k0 * s + k1 * c;
        }
        for (int d = 0; d < hd; ++d) {
          const std::size_t o = (std::size_t(r) * heads + h) * hd + d;
          rq[o] = qh[d];
          rk[o] = kh[d];
          rv[o] = vh[d];
        }
      }
    }
    Buffer d_qkv(ctx, qkv.size() * 2u, MemoryUsage::device_local);
    Buffer d_rope(ctx, rope.size() * sizeof(float), MemoryUsage::device_local);
    Buffer d_q(ctx, rq.size() * 2u, MemoryUsage::device_local);
    Buffer d_k(ctx, rk.size() * 2u, MemoryUsage::device_local);
    Buffer d_v(ctx, rv.size() * 2u, MemoryUsage::device_local);
    d_qkv.upload(ctx, qkv.data(), qkv.size() * 2u);
    d_rope.upload(ctx, rope.data(), rope.size() * sizeof(float));
    {
      tela::vk::Batch b(ctx);
      const auto rb = tela::vk_ops::whole(d_rope);
      k.record_qkv_split_bf16(b, tela::vk_ops::whole(d_qkv), &rb, tela::vk_ops::whole(d_q), tela::vk_ops::whole(d_k),
                              tela::vk_ops::whole(d_v), {rows, heads, hd, rot_pairs, tile_rows, eps, true, true, true});
      b.submit();
    }
    std::vector<std::uint16_t> gq(rq.size()), gk(rk.size()), gv(rv.size());
    d_q.download(ctx, gq.data(), gq.size() * 2u);
    d_k.download(ctx, gk.data(), gk.size() * 2u);
    d_v.download(ctx, gv.data(), gv.size() * 2u);
    check_close_bf16("qkv_split_bf16 Q norm+rope", gq, rq, 0.03, 0.008);
    check_close_bf16("qkv_split_bf16 K norm+rope", gk, rk, 0.03, 0.008);
    check_close_bf16("qkv_split_bf16 V exact", gv, rv, 1e-6, 1e-6);
  }

  // 2. mid_attn_f32 (CHW-native FP32 self-attention)
  for (auto [c, hw] : std::array<std::pair<int, int>, 2>{{{64, 37}, {256, 64}}}) {
    const auto q = rand_f32(rng, std::size_t(c) * hw, -0.5f, 0.5f);
    const auto kv_k = rand_f32(rng, std::size_t(c) * hw, -0.5f, 0.5f);
    const auto v = rand_f32(rng, std::size_t(c) * hw, -0.5f, 0.5f);
    const double scale = 1.0 / std::sqrt(double(c));
    std::vector<double> ref(std::size_t(c) * hw, 0.0);
    std::vector<double> sc(static_cast<std::size_t>(hw));
    for (int i = 0; i < hw; ++i) {
      double mx = -1e30;
      for (int j = 0; j < hw; ++j) {
        double dot = 0.0;
        for (int ch = 0; ch < c; ++ch) dot += double(q[std::size_t(ch) * hw + i]) * double(kv_k[std::size_t(ch) * hw + j]);
        sc[std::size_t(j)] = dot * scale;
        mx = std::max(mx, sc[std::size_t(j)]);
      }
      double den = 0.0;
      for (double& s : sc) {
        s = std::exp(s - mx);
        den += s;
      }
      for (int ch = 0; ch < c; ++ch) {
        double sum = 0.0;
        for (int j = 0; j < hw; ++j) sum += (sc[std::size_t(j)] / den) * double(v[std::size_t(ch) * hw + j]);
        ref[std::size_t(ch) * hw + i] = sum;
      }
    }
    Buffer dq(ctx, q.size() * sizeof(float), MemoryUsage::device_local);
    Buffer dk(ctx, kv_k.size() * sizeof(float), MemoryUsage::device_local);
    Buffer dv(ctx, v.size() * sizeof(float), MemoryUsage::device_local);
    Buffer dout(ctx, ref.size() * sizeof(float), MemoryUsage::device_local);
    dq.upload(ctx, q.data(), q.size() * sizeof(float));
    dk.upload(ctx, kv_k.data(), kv_k.size() * sizeof(float));
    dv.upload(ctx, v.data(), v.size() * sizeof(float));
    {
      tela::vk::Batch b(ctx);
      k.record_mid_attn_f32(b, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                            tela::vk_ops::whole(dout), c, hw);
      b.submit();
    }
    std::vector<float> got(ref.size());
    dout.download(ctx, got.data(), got.size() * sizeof(float));
    double max_abs = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) max_abs = std::max(max_abs, std::abs(double(got[i]) - ref[i]));
    check_cond(max_abs < 1e-4, "mid_attn_f32 mismatch");
    std::printf("  PASS mid_attn_f32 C=%-3d HW=%-3d        max_abs=%.6g\n", c, hw, max_abs);
  }

  // 3. conv2d_bf16_coop (in_c=32, out_c=32, 16x16) and conv3d_bf16_coop (in_c=16, out_c=16, 3x8x8 causal)
  {
    constexpr int ic = 32, oc = 32, h = 16, w = 16;
    const auto x = rand_f32(rng, std::size_t(ic) * h * w, -0.5f, 0.5f);
    const auto wt = rand_bf16(rng, std::size_t(oc) * ic * 9u, -0.25f, 0.25f);
    const auto bi = rand_bf16(rng, oc, -0.2f, 0.2f);
    std::vector<double> ref(std::size_t(oc) * h * w, 0.0);
    for (int o = 0; o < oc; ++o) {
      for (int y = 0; y < h; ++y) {
        for (int xx = 0; xx < w; ++xx) {
          double acc = double(unpack_bf16(bi[std::size_t(o)]));
          for (int c = 0; c < ic; ++c) {
            for (int ky = 0; ky < 3; ++ky) {
              const int iy = y + ky - 1;
              if (iy < 0 || iy >= h) continue;
              for (int kx = 0; kx < 3; ++kx) {
                const int ix = xx + kx - 1;
                if (ix < 0 || ix >= w) continue;
                acc += double(x[(std::size_t(c) * h + iy) * w + ix]) *
                       double(unpack_bf16(wt[((std::size_t(o) * ic + c) * 3u + ky) * 3u + kx]));
              }
            }
          }
          ref[(std::size_t(o) * h + y) * w + xx] = acc;
        }
      }
    }
    Buffer dx(ctx, x.size() * sizeof(float), MemoryUsage::device_local);
    Buffer dw(ctx, wt.size() * 2u, MemoryUsage::device_local);
    Buffer db(ctx, bi.size() * 2u, MemoryUsage::device_local);
    Buffer dy(ctx, ref.size() * sizeof(float), MemoryUsage::device_local);
    dx.upload(ctx, x.data(), x.size() * sizeof(float));
    dw.upload(ctx, wt.data(), wt.size() * 2u);
    db.upload(ctx, bi.data(), bi.size() * 2u);
    {
      tela::vk::Batch b(ctx);
      const auto bb = tela::vk_ops::whole(db);
      k.record_conv2d(b, tela::vk_ops::whole(dx), tela::vk_ops::whole(dw), &bb, tela::vk_ops::whole(dy),
                      {1, ic, h, w, oc, 3, 3, 1, 1, false, false, false});
      b.submit();
    }
    std::vector<float> got(ref.size());
    dy.download(ctx, got.data(), got.size() * sizeof(float));
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const double d = std::abs(double(got[i]) - ref[i]);
      max_abs = std::max(max_abs, d);
      num += d * d;
      den += ref[i] * ref[i];
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    check_cond(max_abs < 0.02 && rel < 0.002, "conv2d_bf16_coop mismatch");
    std::printf("  PASS %-32s max_abs=%.5f rel_l2=%.5f\n", "conv2d_bf16 coop 32x32 16x16", max_abs, rel);
  }
  {
    constexpr int ic = 16, oc = 16, t = 3, h = 8, w = 8;
    const auto x = rand_f32(rng, std::size_t(ic) * t * h * w, -0.5f, 0.5f);
    const auto wt = rand_bf16(rng, std::size_t(oc) * ic * 27u, -0.2f, 0.2f);
    std::vector<double> ref(std::size_t(oc) * t * h * w, 0.0);
    for (int o = 0; o < oc; ++o) {
      for (int tt = 0; tt < t; ++tt) {
        for (int y = 0; y < h; ++y) {
          for (int xx = 0; xx < w; ++xx) {
            double acc = 0.0;
            for (int c = 0; c < ic; ++c) {
              for (int kt = 0; kt < 3; ++kt) {
                int it = tt + kt - 2; // causal replicate pad_front = kt - 1 = 2
                if (it < 0) it = 0;
                if (it >= t) continue;
                for (int ky = 0; ky < 3; ++ky) {
                  const int iy = y + ky - 1;
                  if (iy < 0 || iy >= h) continue;
                  for (int kx = 0; kx < 3; ++kx) {
                    const int ix = xx + kx - 1;
                    if (ix < 0 || ix >= w) continue;
                    acc += double(x[((std::size_t(c) * t + it) * h + iy) * w + ix]) *
                           double(unpack_bf16(wt[(((std::size_t(o) * ic + c) * 3u + kt) * 3u + ky) * 3u + kx]));
                  }
                }
              }
            }
            ref[((std::size_t(o) * t + tt) * h + y) * w + xx] = acc;
          }
        }
      }
    }
    Buffer dx(ctx, x.size() * sizeof(float), MemoryUsage::device_local);
    Buffer dw(ctx, wt.size() * 2u, MemoryUsage::device_local);
    Buffer dy(ctx, ref.size() * sizeof(float), MemoryUsage::device_local);
    dx.upload(ctx, x.data(), x.size() * sizeof(float));
    dw.upload(ctx, wt.data(), wt.size() * 2u);
    {
      tela::vk::Batch b(ctx);
      k.record_conv3d(b, tela::vk_ops::whole(dx), tela::vk_ops::whole(dw), nullptr, tela::vk_ops::whole(dy),
                      {ic, t, h, w, oc, 3, 3, 3, 1, true, false});
      b.submit();
    }
    std::vector<float> got(ref.size());
    dy.download(ctx, got.data(), got.size() * sizeof(float));
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const double d = std::abs(double(got[i]) - ref[i]);
      max_abs = std::max(max_abs, d);
      num += d * d;
      den += ref[i] * ref[i];
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    check_cond(max_abs < 0.02 && rel < 0.002, "conv3d_bf16_coop mismatch");
    std::printf("  PASS %-32s max_abs=%.5f rel_l2=%.5f\n", "conv3d_bf16 coop 16x16 3x8x8", max_abs, rel);
  }

  // 4. latent_to_rgba modes 1 (CTHW) and 2 (TAE 12-ch 2x2 pixel-shuffle)
  {
    constexpr int frames = 2, h = 4, w = 6;
    const auto cthw = rand_f32(rng, std::size_t(3) * frames * h * w, -1.2f, 1.2f);
    Buffer din(ctx, cthw.size() * sizeof(float), MemoryUsage::device_local);
    Buffer dout(ctx, std::size_t(frames) * h * w * sizeof(std::uint32_t), MemoryUsage::device_local);
    din.upload(ctx, cthw.data(), cthw.size() * sizeof(float));
    {
      tela::vk::Batch b(ctx);
      k.record_latent_to_rgba(b, tela::vk_ops::whole(din), tela::vk_ops::whole(dout), frames, h, w, 1);
      b.submit();
    }
    std::vector<std::uint32_t> got(std::size_t(frames) * h * w);
    dout.download(ctx, got.data(), got.size() * sizeof(std::uint32_t));
    for (int f = 0; f < frames; ++f) {
      for (int p = 0; p < h * w; ++p) {
        for (int ch = 0; ch < 3; ++ch) {
          const float v = cthw[(std::size_t(ch) * frames + f) * (h * w) + p];
          const int exp_u8 = static_cast<int>(std::round(std::clamp(v * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f));
          const int got_u8 = static_cast<int>((got[std::size_t(f) * h * w + p] >> (8u * ch)) & 0xFFu);
          check_cond(std::abs(got_u8 - exp_u8) <= 1, "latent_to_rgba mode 1 mismatch");
        }
      }
    }
    std::printf("  PASS %-32s bit-accurate\n", "latent_to_rgba mode 1 (CTHW)");

    constexpr int oh = 4, ow = 4, out_h = 8, out_w = 8;
    const auto tae = rand_f32(rng, std::size_t(frames) * 12u * oh * ow, -0.1f, 1.1f);
    Buffer d_tae(ctx, tae.size() * sizeof(float), MemoryUsage::device_local);
    Buffer d_out2(ctx, std::size_t(frames) * out_h * out_w * sizeof(std::uint32_t), MemoryUsage::device_local);
    d_tae.upload(ctx, tae.data(), tae.size() * sizeof(float));
    {
      tela::vk::Batch b(ctx);
      k.record_latent_to_rgba(b, tela::vk_ops::whole(d_tae), tela::vk_ops::whole(d_out2), frames, out_h, out_w, 2);
      b.submit();
    }
    std::vector<std::uint32_t> got2(std::size_t(frames) * out_h * out_w);
    d_out2.download(ctx, got2.data(), got2.size() * sizeof(std::uint32_t));
    for (int f = 0; f < frames; ++f) {
      const float* fp = tae.data() + std::size_t(f) * 12u * oh * ow;
      for (int y = 0; y < out_h; ++y) {
        for (int x = 0; x < out_w; ++x) {
          const int sub = ((y & 1) << 1) | (x & 1);
          const int sp = (y >> 1) * ow + (x >> 1);
          const std::uint32_t px = got2[(std::size_t(f) * out_h + y) * out_w + x];
          for (int ch = 0; ch < 3; ++ch) {
            const float v = fp[std::size_t(ch * 4 + sub) * (oh * ow) + sp];
            const int exp_u8 = static_cast<int>(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f);
            const int got_u8 = static_cast<int>((px >> (8u * ch)) & 0xFFu);
            check_cond(std::abs(got_u8 - exp_u8) <= 1, "latent_to_rgba mode 2 (TAE) mismatch");
          }
        }
      }
    }
    std::printf("  PASS %-32s bit-accurate\n", "latent_to_rgba mode 2 (TAE)");
  }

  // 5. Batched attn_bf16 (batch_count=3, exercises attn_bf16_coop with non-unit batch)
  {
    constexpr int B = 3, S = 65, qh = 4, kvh = 2, hd = 64;
    const auto q = rand_bf16(rng, std::size_t(B) * S * qh * hd, -0.5f, 0.5f);
    const auto kv_k = rand_bf16(rng, std::size_t(B) * S * kvh * hd, -0.5f, 0.5f);
    const auto v = rand_bf16(rng, std::size_t(B) * S * kvh * hd, -0.5f, 0.5f);
    std::vector<double> ref(q.size(), 0.0);
    const double scale = 1.0 / std::sqrt(double(hd));
    const int ratio = qh / kvh;
    for (int bi = 0; bi < B; ++bi) {
      for (int h = 0; h < qh; ++h) {
        const int kh = h / ratio;
        for (int qi = 0; qi < S; ++qi) {
          std::vector<double> sc(S);
          double mx = -1e30;
          for (int ki = 0; ki < S; ++ki) {
            double dot = 0.0;
            for (int d = 0; d < hd; ++d) {
              const std::size_t qoff = ((std::size_t(bi) * S + qi) * qh + h) * hd + d;
              const std::size_t koff = ((std::size_t(bi) * S + ki) * kvh + kh) * hd + d;
              dot += double(unpack_bf16(q[qoff])) * double(unpack_bf16(kv_k[koff]));
            }
            sc[ki] = dot * scale;
            mx = std::max(mx, sc[ki]);
          }
          double den = 0.0;
          for (double& s : sc) {
            s = std::exp(s - mx);
            den += s;
          }
          for (int d = 0; d < hd; ++d) {
            double sum = 0.0;
            for (int ki = 0; ki < S; ++ki) {
              const std::size_t voff = ((std::size_t(bi) * S + ki) * kvh + kh) * hd + d;
              sum += (sc[ki] / den) * double(unpack_bf16(v[voff]));
            }
            ref[((std::size_t(bi) * S + qi) * qh + h) * hd + d] = sum;
          }
        }
      }
    }
    Buffer dq(ctx, q.size() * 2u, MemoryUsage::device_local);
    Buffer dk(ctx, kv_k.size() * 2u, MemoryUsage::device_local);
    Buffer dv(ctx, v.size() * 2u, MemoryUsage::device_local);
    Buffer dout(ctx, ref.size() * 2u, MemoryUsage::device_local);
    dq.upload(ctx, q.data(), q.size() * 2u);
    dk.upload(ctx, kv_k.data(), kv_k.size() * 2u);
    dv.upload(ctx, v.data(), v.size() * 2u);
    {
      tela::vk::Batch b(ctx);
      k.record_attn_bf16(b, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                         tela::vk_ops::whole(dout), {S, S, qh, kvh, hd, 0.0f, false, B});
      b.submit();
    }
    std::vector<std::uint16_t> got(ref.size());
    dout.download(ctx, got.data(), got.size() * 2u);
    check_close_bf16("attn_bf16 batched B=3 65x65 d=64", got, ref, 0.03, 0.008);
  }

  // 6. gemm_int8_coop non-multiple-of-16 tail (19x34x37)
  if (k.has_coop_mat_int8()) {
    constexpr int m = 19, n = 34, cols_k = 37;
    const auto a = rand_i8(rng, std::size_t(m) * cols_k);
    const auto b = rand_i8(rng, std::size_t(n) * cols_k);
    const auto act_s = rand_f32(rng, m, 0.005f, 0.02f);
    const auto w_s = rand_f32(rng, n, 0.005f, 0.02f);
    std::vector<double> ref(std::size_t(m) * n, 0.0);
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) {
        int64_t acc = 0;
        for (int i = 0; i < cols_k; ++i) acc += int64_t(a[std::size_t(r) * cols_k + i]) * int64_t(b[std::size_t(c) * cols_k + i]);
        ref[std::size_t(r) * n + c] = double(acc) * double(act_s[r]) * double(w_s[c]);
      }
    }
    Buffer da(ctx, a.size(), MemoryUsage::device_local);
    Buffer db(ctx, b.size(), MemoryUsage::device_local);
    Buffer das(ctx, act_s.size() * sizeof(float), MemoryUsage::device_local);
    Buffer dws(ctx, w_s.size() * sizeof(float), MemoryUsage::device_local);
    Buffer dc(ctx, ref.size() * 2u, MemoryUsage::device_local);
    da.upload(ctx, a.data(), a.size());
    db.upload(ctx, b.data(), b.size());
    das.upload(ctx, act_s.data(), act_s.size() * sizeof(float));
    dws.upload(ctx, w_s.data(), w_s.size() * sizeof(float));
    k.gemm_int8_coop(ctx, da, db, das, dws, nullptr, dc, m, n, cols_k);
    std::vector<std::uint16_t> got(ref.size());
    dc.download(ctx, got.data(), got.size() * 2u);
    check_close_bf16("gemm_int8_coop tail 19x34x37", got, ref, 0.08, 0.008);
  }
}

void test_dit_wave_kernels(Context& ctx, Kernels& k, std::mt19937& rng) {
  test_attn(ctx, k, rng, 65, 65, 4, 2, 128, false, "attn_bf16 coop 65x65 d=128");
  test_attn(ctx, k, rng, 65, 65, 4, 2, 128, true, "attn_bf16 coop causal 65x65 d=128");
  test_attn(ctx, k, rng, 33, 33, 2, 1, 256, false, "attn_bf16 coop 33x33 d=256");

  // Segmented BF16 AdaLN rmsnorm + gated_add (non-zero row offsets & BF16 modulation offsets)
  {
    constexpr int total_rows = 11, row0 = 3, seg_rows = 5, cols = 128;
    const auto x = rand_bf16(rng, std::size_t(total_rows) * cols, -1.0f, 1.0f);
    const auto w = rand_bf16(rng, cols, 0.5f, 1.5f);
    const auto mod = rand_bf16(rng, std::size_t(6) * cols, -0.5f, 0.5f);
    const auto src = rand_bf16(rng, std::size_t(total_rows) * cols, -0.5f, 0.5f);
    std::vector<double> ref_norm(std::size_t(seg_rows) * cols, 0.0);
    std::vector<double> ref_gate(std::size_t(seg_rows) * cols, 0.0);
    for (int r = 0; r < seg_rows; ++r) {
      double sq = 0.0;
      for (int c = 0; c < cols; ++c) {
        const double xv = double(unpack_bf16(x[std::size_t(row0 + r) * cols + c]));
        sq += xv * xv;
      }
      const double inv = 1.0 / std::sqrt(sq / double(cols) + 1e-5);
      for (int c = 0; c < cols; ++c) {
        const double xv = double(unpack_bf16(x[std::size_t(row0 + r) * cols + c]));
        const double wv = double(unpack_bf16(w[c]));
        const double sh = double(unpack_bf16(mod[std::size_t(2 * cols + c)]));
        const double sc = double(unpack_bf16(mod[std::size_t(3 * cols + c)]));
        const double gv = std::tanh(double(unpack_bf16(mod[std::size_t(4 * cols + c)])));
        const double sv = double(unpack_bf16(src[std::size_t(row0 + r) * cols + c]));
        ref_norm[std::size_t(r) * cols + c] = xv * inv * wv * (1.0 + sc) + sh;
        ref_gate[std::size_t(r) * cols + c] = xv + sv * gv;
      }
    }
    Buffer dx(ctx, x.size() * 2u, MemoryUsage::device_local);
    Buffer dw(ctx, w.size() * 2u, MemoryUsage::device_local);
    Buffer dm(ctx, mod.size() * 2u, MemoryUsage::device_local);
    Buffer dsrc(ctx, src.size() * 2u, MemoryUsage::device_local);
    Buffer dout(ctx, std::size_t(seg_rows) * cols * 2u, MemoryUsage::device_local);
    dx.upload(ctx, x.data(), x.size() * 2u);
    dw.upload(ctx, w.data(), w.size() * 2u);
    dm.upload(ctx, mod.data(), mod.size() * 2u);
    dsrc.upload(ctx, src.data(), src.size() * 2u);
    {
      tela::vk::Batch b(ctx);
      const auto wb = tela::vk_ops::whole(dw), mb = tela::vk_ops::whole(dm);
      k.record_rmsnorm_bf16_slice(b, tela::vk_ops::whole(dx), &wb, &mb, &mb, nullptr, nullptr,
                                  tela::vk_ops::whole(dout),
                                  {seg_rows, cols, 1e-5f, row0, 0, 2 * cols, 3 * cols, 0, true});
      b.barrier();
      k.record_gated_add_bf16_slice(b, tela::vk_ops::whole(dx), tela::vk_ops::whole(dsrc), mb,
                                    {seg_rows, cols, true, true, row0, row0, 4 * cols});
      b.submit();
    }
    std::vector<std::uint16_t> got_n(ref_norm.size()), got_x(x.size());
    dout.download(ctx, got_n.data(), got_n.size() * 2u);
    dx.download(ctx, got_x.data(), got_x.size() * 2u);
    std::vector<std::uint16_t> got_g(got_x.begin() + std::ptrdiff_t(row0 * cols),
                                     got_x.begin() + std::ptrdiff_t((row0 + seg_rows) * cols));
    check_close_bf16("rmsnorm_bf16_slice mod_bf16", got_n, ref_norm, 0.03, 0.006);
    check_close_bf16("gated_add_bf16_slice tanh+bf16", got_g, ref_gate, 0.03, 0.006);
  }

  // Weighted GQA qkv_split_bf16 + interleaved RoPE + dst_row_offset
  {
    constexpr int rows = 5, qh = 4, kvh = 2, hd = 64, rot_pairs = 32, dst_off = 2, rope_off = 3;
    const int q_dim = qh * hd, kv_dim = kvh * hd, qkv_dim = q_dim + 2 * kv_dim;
    const auto qkv = rand_bf16(rng, std::size_t(rows) * qkv_dim, -1.0f, 1.0f);
    const auto qw = rand_bf16(rng, hd, 0.5f, 1.5f);
    const auto kw = rand_bf16(rng, hd, 0.5f, 1.5f);
    std::vector<float> rope(std::size_t(rope_off + rows) * rot_pairs * 2u);
    for (int r = 0; r < rope_off + rows; ++r) {
      for (int p = 0; p < rot_pairs; ++p) {
        const float a = float(r + 1) * float(p + 1) * 0.07f;
        rope[(std::size_t(r) * rot_pairs + p) * 2u] = std::cos(a);
        rope[(std::size_t(r) * rot_pairs + p) * 2u + 1u] = std::sin(a);
      }
    }
    std::vector<double> ref_q(std::size_t(rows) * q_dim, 0.0);
    std::vector<double> ref_k(std::size_t(rows) * kv_dim, 0.0);
    std::vector<double> ref_v(std::size_t(rows) * kv_dim, 0.0);
    for (int r = 0; r < rows; ++r) {
      for (int h = 0; h < qh; ++h) {
        std::vector<double> vq(hd);
        double sq = 0.0;
        for (int d = 0; d < hd; ++d) {
          vq[d] = double(unpack_bf16(qkv[std::size_t(r) * qkv_dim + h * hd + d]));
          sq += vq[d] * vq[d];
        }
        const double inv = 1.0 / std::sqrt(sq / double(hd) + 1e-5);
        for (int d = 0; d < hd; ++d) vq[d] *= inv * double(unpack_bf16(qw[d]));
        for (int p = 0; p < rot_pairs; ++p) {
          const double c = rope[(std::size_t(rope_off + r) * rot_pairs + p) * 2u];
          const double s = rope[(std::size_t(rope_off + r) * rot_pairs + p) * 2u + 1u];
          const double a = vq[p * 2], b = vq[p * 2 + 1];
          vq[p * 2] = a * c - b * s;
          vq[p * 2 + 1] = a * s + b * c;
        }
        for (int d = 0; d < hd; ++d) ref_q[std::size_t(r) * q_dim + h * hd + d] = vq[d];
      }
      for (int h = 0; h < kvh; ++h) {
        std::vector<double> vk(hd);
        double sq = 0.0;
        for (int d = 0; d < hd; ++d) {
          vk[d] = double(unpack_bf16(qkv[std::size_t(r) * qkv_dim + q_dim + h * hd + d]));
          sq += vk[d] * vk[d];
          ref_v[std::size_t(r) * kv_dim + h * hd + d] =
              double(unpack_bf16(qkv[std::size_t(r) * qkv_dim + q_dim + kv_dim + h * hd + d]));
        }
        const double inv = 1.0 / std::sqrt(sq / double(hd) + 1e-5);
        for (int d = 0; d < hd; ++d) vk[d] *= inv * double(unpack_bf16(kw[d]));
        for (int p = 0; p < rot_pairs; ++p) {
          const double c = rope[(std::size_t(rope_off + r) * rot_pairs + p) * 2u];
          const double s = rope[(std::size_t(rope_off + r) * rot_pairs + p) * 2u + 1u];
          const double a = vk[p * 2], b = vk[p * 2 + 1];
          vk[p * 2] = a * c - b * s;
          vk[p * 2 + 1] = a * s + b * c;
        }
        for (int d = 0; d < hd; ++d) ref_k[std::size_t(r) * kv_dim + h * hd + d] = vk[d];
      }
    }
    Buffer dqkv(ctx, qkv.size() * 2u, MemoryUsage::device_local);
    Buffer drope(ctx, rope.size() * sizeof(float), MemoryUsage::device_local);
    Buffer dqw(ctx, qw.size() * 2u, MemoryUsage::device_local);
    Buffer dkw(ctx, kw.size() * 2u, MemoryUsage::device_local);
    Buffer dq(ctx, std::size_t(dst_off + rows) * q_dim * 2u, MemoryUsage::device_local);
    Buffer dk(ctx, std::size_t(dst_off + rows) * kv_dim * 2u, MemoryUsage::device_local);
    Buffer dv(ctx, std::size_t(dst_off + rows) * kv_dim * 2u, MemoryUsage::device_local);
    dqkv.upload(ctx, qkv.data(), qkv.size() * 2u);
    drope.upload(ctx, rope.data(), rope.size() * sizeof(float));
    dqw.upload(ctx, qw.data(), qw.size() * 2u);
    dkw.upload(ctx, kw.data(), kw.size() * 2u);
    {
      tela::vk::Batch b(ctx);
      const auto rb = tela::vk_ops::whole(drope), qwb = tela::vk_ops::whole(dqw), kwb = tela::vk_ops::whole(dkw);
      tela::vk_ops::QkvSplitParams qsp{};
      qsp.rows = rows;
      qsp.heads = qh;
      qsp.kv_heads = kvh;
      qsp.head_dim = hd;
      qsp.rot_pairs = rot_pairs;
      qsp.eps = 1e-5f;
      qsp.qk_rmsnorm = true;
      qsp.apply_rope = true;
      qsp.dst_row_offset = dst_off;
      qsp.rope_row_offset = rope_off;
      qsp.rope_interleaved = true;
      k.record_qkv_split_bf16(b, tela::vk_ops::whole(dqkv), &rb, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk),
                              tela::vk_ops::whole(dv), qsp, &qwb, &kwb);
      b.submit();
    }
    std::vector<std::uint16_t> gq(std::size_t(dst_off + rows) * q_dim), gk(std::size_t(dst_off + rows) * kv_dim),
        gv(gk.size());
    dq.download(ctx, gq.data(), gq.size() * 2u);
    dk.download(ctx, gk.data(), gk.size() * 2u);
    dv.download(ctx, gv.data(), gv.size() * 2u);
    std::vector<std::uint16_t> sq(gq.begin() + std::ptrdiff_t(dst_off * q_dim), gq.end());
    std::vector<std::uint16_t> sk(gk.begin() + std::ptrdiff_t(dst_off * kv_dim), gk.end());
    std::vector<std::uint16_t> sv(gv.begin() + std::ptrdiff_t(dst_off * kv_dim), gv.end());
    check_close_bf16("qkv_split GQA+w+rope Q", sq, ref_q, 0.03, 0.006);
    check_close_bf16("qkv_split GQA+w+rope K", sk, ref_k, 0.03, 0.006);
    check_close_bf16("qkv_split GQA+w+rope V", sv, ref_v, 1e-6, 1e-6);
  }

  // add_slice_bf16 (broadcast + offset) and pdd_blend_bf16 (multi-head blend)
  {
    constexpr int rows = 7, cols = 64, heads = 4;
    const auto a = rand_bf16(rng, std::size_t(rows) * cols, -1.0f, 1.0f);
    const auto b_vec = rand_bf16(rng, std::size_t(2) * cols, -0.5f, 0.5f);
    std::vector<double> ref_add(std::size_t(rows - 2) * cols);
    for (int r = 0; r < rows - 2; ++r) {
      for (int c = 0; c < cols; ++c) {
        ref_add[std::size_t(r) * cols + c] =
            double(unpack_bf16(a[std::size_t(r + 2) * cols + c])) + double(unpack_bf16(b_vec[std::size_t(cols + c)]));
      }
    }
    const auto pdd_in = rand_bf16(rng, std::size_t(rows) * heads * cols, -1.0f, 1.0f);
    const std::array<float, 3> pdd_w = {0.2f, 0.5f, 0.3f};
    std::vector<double> ref_pdd(std::size_t(rows) * cols, 0.0);
    for (int r = 0; r < rows; ++r) {
      for (int c = 0; c < cols; ++c) {
        double acc = 0.0;
        for (int h = 0; h < 3; ++h) {
          acc += double(pdd_w[h]) * double(unpack_bf16(pdd_in[(std::size_t(r) * heads + (1 + h)) * cols + c]));
        }
        ref_pdd[std::size_t(r) * cols + c] = acc;
      }
    }
    Buffer da(ctx, a.size() * 2u, MemoryUsage::device_local);
    Buffer db(ctx, b_vec.size() * 2u, MemoryUsage::device_local);
    Buffer dout_a(ctx, ref_add.size() * 2u, MemoryUsage::device_local);
    Buffer dp_in(ctx, pdd_in.size() * 2u, MemoryUsage::device_local);
    Buffer dp_out(ctx, ref_pdd.size() * 2u, MemoryUsage::device_local);
    da.upload(ctx, a.data(), a.size() * 2u);
    db.upload(ctx, b_vec.data(), b_vec.size() * 2u);
    dp_in.upload(ctx, pdd_in.data(), pdd_in.size() * 2u);
    {
      tela::vk::Batch b(ctx);
      k.record_add_slice_bf16(b, tela::vk_ops::whole(da), tela::vk_ops::whole(db), tela::vk_ops::whole(dout_a),
                              {std::size_t(rows - 2) * cols, std::size_t(2) * cols, std::size_t(cols), 0u, 0u,
                               std::size_t(cols)});
      k.record_pdd_blend_bf16(b, tela::vk_ops::whole(dp_in), tela::vk_ops::whole(dp_out),
                              {rows, cols, heads * cols, 1, 3, pdd_w.data()});
      b.submit();
    }
    std::vector<std::uint16_t> ga(ref_add.size()), gp(ref_pdd.size());
    dout_a.download(ctx, ga.data(), ga.size() * 2u);
    dp_out.download(ctx, gp.data(), gp.size() * 2u);
    check_close_bf16("add_slice_bf16 offset+bcast", ga, ref_add, 0.02, 0.005);
    check_close_bf16("pdd_blend_bf16 3-head blend", gp, ref_pdd, 0.02, 0.005);
  }
}

void test_coop_fp16_overflow_safety(Context& ctx, Kernels& k, std::mt19937& rng) {
  auto check_finite_and_rel = [](const char* name, const std::vector<std::uint16_t>& got,
                                 const std::vector<double>& ref, double max_rel) {
    check_cond(got.size() == ref.size(), "overflow test size mismatch");
    double num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < got.size(); ++i) {
      const float g = unpack_bf16(got[i]);
      if (!std::isfinite(g)) {
        throw std::runtime_error(std::string(name) + ": non-finite output at idx " + std::to_string(i));
      }
      const double d = double(g) - ref[i];
      num += d * d;
      den += ref[i] * ref[i];
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    if (!(rel <= max_rel)) {
      throw std::runtime_error(std::string(name) + ": rel_l2=" + std::to_string(rel) + " > " + std::to_string(max_rel));
    }
    std::printf("  PASS %-32s finite=100%% rel_l2=%.5f\n", name, rel);
  };

  // 1. gemm_bf16_coop: rows 0..15 have 1.5e6 outliers, rows 16..31 have O(1) values (exact H3 sink+video pattern).
  {
    constexpr int m = 32, n = 64, kk = 64;
    auto a = rand_bf16(rng, std::size_t(m) * kk, -1.0f, 1.0f);
    for (int r = 0; r < 16; ++r) {
      for (int c = 0; c < kk; c += 7) a[std::size_t(r) * kk + c] = pack_bf16((c % 2 == 0) ? 1.5e6f : -2.0e5f);
    }
    const auto b = rand_bf16(rng, std::size_t(n) * kk, -0.5f, 0.5f);
    std::vector<double> ref(std::size_t(m) * n, 0.0);
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) {
        double acc = 0.0;
        for (int j = 0; j < kk; ++j) acc += double(unpack_bf16(a[std::size_t(r) * kk + j])) * double(unpack_bf16(b[std::size_t(c) * kk + j]));
        ref[std::size_t(r) * n + c] = acc;
      }
    }
    Buffer da(ctx, a.size() * 2u, MemoryUsage::device_local);
    Buffer db(ctx, b.size() * 2u, MemoryUsage::device_local);
    Buffer dc(ctx, ref.size() * 2u, MemoryUsage::device_local);
    da.upload(ctx, a.data(), a.size() * 2u);
    db.upload(ctx, b.data(), b.size() * 2u);
    k.gemm_bf16(ctx, da, db, nullptr, dc, m, n, kk);
    std::vector<std::uint16_t> got(ref.size());
    dc.download(ctx, got.data(), got.size() * 2u);
    check_finite_and_rel("gemm_bf16_coop overflow 1.5e6", got, ref, 0.008);
    // Verify normal rows 16..31 kept full precision (unscaled strip).
    std::vector<std::uint16_t> g_norm(got.begin() + 16 * n, got.end());
    std::vector<double> r_norm(ref.begin() + 16 * n, ref.end());
    check_finite_and_rel("gemm_bf16_coop normal strip", g_norm, r_norm, 0.008);
  }

  // 2. gemm_w8a16_coop & gemm_w4a16_coop & gemm_nvfp4_coop with 1e6 inputs
  {
    constexpr int m = 32, n = 64, kk = 64;
    auto a = rand_bf16(rng, std::size_t(m) * kk, -1.0f, 1.0f);
    for (int r = 0; r < 16; ++r) a[std::size_t(r) * kk + (r % kk)] = pack_bf16(1.2e6f);
    Buffer da(ctx, a.size() * 2u, MemoryUsage::device_local);
    da.upload(ctx, a.data(), a.size() * 2u);

    // W8A16
    std::vector<std::int8_t> bi8(std::size_t(n) * kk);
    std::uniform_int_distribution<int> di8(-120, 120);
    for (auto& v : bi8) v = static_cast<std::int8_t>(di8(rng));
    const auto sc8 = rand_f32(rng, n, 0.002f, 0.02f);
    std::vector<double> ref8(std::size_t(m) * n, 0.0);
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) {
        double acc = 0.0;
        for (int j = 0; j < kk; ++j) acc += double(unpack_bf16(a[std::size_t(r) * kk + j])) * double(bi8[std::size_t(c) * kk + j]);
        ref8[std::size_t(r) * n + c] = acc * double(sc8[std::size_t(c)]);
      }
    }
    Buffer db8(ctx, bi8.size(), MemoryUsage::device_local);
    Buffer ds8(ctx, sc8.size() * sizeof(float), MemoryUsage::device_local);
    Buffer dc8(ctx, ref8.size() * 2u, MemoryUsage::device_local);
    db8.upload(ctx, bi8.data(), bi8.size());
    ds8.upload(ctx, sc8.data(), sc8.size() * sizeof(float));
    k.gemm_int8(ctx, da, db8, ds8, nullptr, dc8, m, n, kk);
    std::vector<std::uint16_t> got8(ref8.size());
    dc8.download(ctx, got8.data(), got8.size() * 2u);
    check_finite_and_rel("gemm_w8a16_coop overflow 1.2e6", got8, ref8, 0.008);

    // W4A16 (group_size=32)
    constexpr int gs = 32;
    const int groups = kk / gs;
    std::vector<std::uint32_t> bi4(std::size_t(n) * (kk / 8), 0u);
    std::vector<int> q4(std::size_t(n) * kk);
    std::uniform_int_distribution<int> di4(-7, 7);
    for (int c = 0; c < n; ++c) {
      for (int j = 0; j < kk; ++j) {
        const int v = di4(rng);
        q4[std::size_t(c) * kk + j] = v;
        bi4[std::size_t(c) * (kk / 8) + (j / 8)] |= (std::uint32_t(v & 0xF) << ((j & 7) * 4));
      }
    }
    const auto sc4 = rand_f32(rng, std::size_t(n) * groups, 0.01f, 0.08f);
    std::vector<double> ref4(std::size_t(m) * n, 0.0);
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) {
        double acc = 0.0;
        for (int j = 0; j < kk; ++j) {
          acc += double(unpack_bf16(a[std::size_t(r) * kk + j])) * double(q4[std::size_t(c) * kk + j]) *
                 double(sc4[std::size_t(c) * groups + (j / gs)]);
        }
        ref4[std::size_t(r) * n + c] = acc;
      }
    }
    Buffer db4(ctx, bi4.size() * sizeof(std::uint32_t), MemoryUsage::device_local);
    Buffer ds4(ctx, sc4.size() * sizeof(float), MemoryUsage::device_local);
    Buffer dc4(ctx, ref4.size() * 2u, MemoryUsage::device_local);
    db4.upload(ctx, bi4.data(), bi4.size() * sizeof(std::uint32_t));
    ds4.upload(ctx, sc4.data(), sc4.size() * sizeof(float));
    k.gemm_int4(ctx, da, db4, ds4, nullptr, dc4, m, n, kk, gs);
    std::vector<std::uint16_t> got4(ref4.size());
    dc4.download(ctx, got4.data(), got4.size() * 2u);
    check_finite_and_rel("gemm_w4a16_coop overflow 1.2e6", got4, ref4, 0.008);
  }

  // 3. gemm_w4a4_coop with BOTH x_rot > 65504 and lora_t > 65504 (the exact H3 block-49 failure mode).
  {
    constexpr int m = 32, n = 64, kk = 256, gs = 256, rank = 32;
    auto xrot = rand_f32(rng, std::size_t(m) * kk, -2.0f, 2.0f);
    for (int r = 0; r < 16; ++r) xrot[std::size_t(r) * kk + r] = 1.8e5f;
    std::vector<std::uint8_t> qw(std::size_t(n) * (kk / 2), 0u);
    std::vector<int> qv(std::size_t(n) * kk);
    std::uniform_int_distribution<int> di4(-7, 7);
    for (int c = 0; c < n; ++c) {
      for (int j = 0; j < kk; ++j) {
        const int v = di4(rng);
        qv[std::size_t(c) * kk + j] = v;
        if ((j & 1) == 0) qw[std::size_t(c) * (kk / 2) + (j / 2)] = static_cast<std::uint8_t>(v & 0xF);
        else qw[std::size_t(c) * (kk / 2) + (j / 2)] |= static_cast<std::uint8_t>((v & 0xF) << 4);
      }
    }
    std::vector<std::uint16_t> ws_f16(static_cast<std::size_t>(n));
    for (int c = 0; c < n; ++c) ws_f16[std::size_t(c)] = pack_fp16(0.05f);
    auto lt = rand_bf16(rng, std::size_t(m) * rank, -1.0f, 1.0f);
    for (int r = 0; r < 16; ++r) lt[std::size_t(r) * rank] = pack_bf16(1.2e5f);
    const auto lu = rand_bf16(rng, std::size_t(n) * rank, -0.25f, 0.25f);
    std::vector<double> ref(std::size_t(m) * n, 0.0);
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) {
        double acc = 0.0;
        const double sc = double(unpack_fp16(ws_f16[std::size_t(c)]));
        for (int j = 0; j < kk; ++j) acc += double(xrot[std::size_t(r) * kk + j]) * double(qv[std::size_t(c) * kk + j]) * sc;
        for (int rk = 0; rk < rank; ++rk) {
          acc += double(unpack_bf16(lt[std::size_t(r) * rank + rk])) * double(unpack_bf16(lu[std::size_t(c) * rank + rk]));
        }
        ref[std::size_t(r) * n + c] = acc;
      }
    }
    Buffer dx(ctx, xrot.size() * sizeof(float), MemoryUsage::device_local);
    Buffer dq(ctx, qw.size(), MemoryUsage::device_local);
    Buffer ds(ctx, ws_f16.size() * 2u, MemoryUsage::device_local);
    Buffer dlt(ctx, lt.size() * 2u, MemoryUsage::device_local);
    Buffer dlu(ctx, lu.size() * 2u, MemoryUsage::device_local);
    Buffer dout(ctx, ref.size() * 2u, MemoryUsage::device_local);
    dx.upload(ctx, xrot.data(), xrot.size() * sizeof(float));
    dq.upload(ctx, qw.data(), qw.size());
    ds.upload(ctx, ws_f16.data(), ws_f16.size() * 2u);
    dlt.upload(ctx, lt.data(), lt.size() * 2u);
    dlu.upload(ctx, lu.data(), lu.size() * 2u);
    {
      tela::vk::Batch b(ctx);
      const auto ltb = tela::vk_ops::whole(dlt), lub = tela::vk_ops::whole(dlu);
      k.record_gemm_w4a4_bf16(b, tela::vk_ops::whole(dx), tela::vk_ops::whole(dq), tela::vk_ops::whole(ds), &ltb, &lub,
                              nullptr, tela::vk_ops::whole(dout), m, n, kk, gs, rank);
      b.submit();
    }
    std::vector<std::uint16_t> got(ref.size());
    dout.download(ctx, got.data(), got.size() * 2u);
    check_finite_and_rel("gemm_w4a4_coop overflow+lora", got, ref, 0.008);
  }

  // 4. attn_bf16_coop_d128 with V exceeding FP16 max (un-normed V stream).
  {
    constexpr int len = 64, heads = 2, hd = 128;
    const auto q = rand_bf16(rng, std::size_t(len) * heads * hd, -0.5f, 0.5f);
    const auto kk = rand_bf16(rng, std::size_t(len) * heads * hd, -0.5f, 0.5f);
    auto v = rand_bf16(rng, std::size_t(len) * heads * hd, -1.0f, 1.0f);
    for (int h = 0; h < heads; ++h) v[std::size_t(h) * hd] = pack_bf16(2.5e5f);
    const double scale = 1.0 / std::sqrt(double(hd));
    std::vector<double> ref(std::size_t(len) * heads * hd, 0.0);
    for (int h = 0; h < heads; ++h) {
      for (int qi = 0; qi < len; ++qi) {
        std::vector<double> sc(len);
        double mx = -1e300;
        for (int ki = 0; ki < len; ++ki) {
          double dot = 0.0;
          for (int d = 0; d < hd; ++d) {
            dot += double(unpack_bf16(q[(std::size_t(qi) * heads + h) * hd + d])) *
                   double(unpack_bf16(kk[(std::size_t(ki) * heads + h) * hd + d]));
          }
          sc[ki] = dot * scale;
          mx = std::max(mx, sc[ki]);
        }
        double sum = 0.0;
        for (int ki = 0; ki < len; ++ki) { sc[ki] = std::exp(sc[ki] - mx); sum += sc[ki]; }
        for (int d = 0; d < hd; ++d) {
          double acc = 0.0;
          for (int ki = 0; ki < len; ++ki) acc += (sc[ki] / sum) * double(unpack_bf16(v[(std::size_t(ki) * heads + h) * hd + d]));
          ref[(std::size_t(qi) * heads + h) * hd + d] = acc;
        }
      }
    }
    Buffer dq(ctx, q.size() * 2u, MemoryUsage::device_local);
    Buffer dk(ctx, kk.size() * 2u, MemoryUsage::device_local);
    Buffer dv(ctx, v.size() * 2u, MemoryUsage::device_local);
    Buffer dout(ctx, ref.size() * 2u, MemoryUsage::device_local);
    dq.upload(ctx, q.data(), q.size() * 2u);
    dk.upload(ctx, kk.data(), kk.size() * 2u);
    dv.upload(ctx, v.data(), v.size() * 2u);
    k.attn_bf16(ctx, dq, dk, dv, dout, {len, len, heads, heads, hd, 0.0f, false});
    std::vector<std::uint16_t> got(ref.size());
    dout.download(ctx, got.data(), got.size() * 2u);
    check_finite_and_rel("attn_bf16_coop_d128 V=2.5e5", got, ref, 0.01);
  }
}

void test_opt_wave_kernels(Context& ctx, Kernels& k, std::mt19937& rng) {
  // 1. W8A8 auto-dispatch (m=64, n=64, k=64) + barrier-epoch quantization cache reuse across 2 projections.
  {
    constexpr int m = 64, n = 64, kk = 64;
    const auto a = rand_bf16(rng, std::size_t(m) * kk, -1.0f, 1.0f);
    std::vector<std::int8_t> b1(std::size_t(n) * kk), b2(std::size_t(n) * kk);
    std::uniform_int_distribution<int> di8(-110, 110);
    for (auto& v : b1) v = static_cast<std::int8_t>(di8(rng));
    for (auto& v : b2) v = static_cast<std::int8_t>(di8(rng));
    const auto s1 = rand_f32(rng, n, 0.005f, 0.02f);
    const auto s2 = rand_f32(rng, n, 0.005f, 0.02f);
    std::vector<double> r1(std::size_t(m) * n, 0.0), r2(std::size_t(m) * n, 0.0);
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) {
        double a1 = 0.0, a2 = 0.0;
        for (int j = 0; j < kk; ++j) {
          const double av = double(unpack_bf16(a[std::size_t(r) * kk + j]));
          a1 += av * double(b1[std::size_t(c) * kk + j]);
          a2 += av * double(b2[std::size_t(c) * kk + j]);
        }
        r1[std::size_t(r) * n + c] = a1 * double(s1[c]);
        r2[std::size_t(r) * n + c] = a2 * double(s2[c]);
      }
    }
    Buffer da(ctx, a.size() * 2u, MemoryUsage::device_local);
    Buffer db1(ctx, b1.size(), MemoryUsage::device_local), db2(ctx, b2.size(), MemoryUsage::device_local);
    Buffer ds1(ctx, s1.size() * 4u, MemoryUsage::device_local), ds2(ctx, s2.size() * 4u, MemoryUsage::device_local);
    Buffer dc1(ctx, r1.size() * 2u, MemoryUsage::device_local), dc2(ctx, r2.size() * 2u, MemoryUsage::device_local);
    da.upload(ctx, a.data(), a.size() * 2u);
    db1.upload(ctx, b1.data(), b1.size());
    db2.upload(ctx, b2.data(), b2.size());
    ds1.upload(ctx, s1.data(), s1.size() * 4u);
    ds2.upload(ctx, s2.data(), s2.size() * 4u);
    {
      tela::vk::Batch b(ctx);
      k.record_gemm_int8(b, tela::vk_ops::whole(da), tela::vk_ops::whole(db1), tela::vk_ops::whole(ds1), nullptr,
                         tela::vk_ops::whole(dc1), m, n, kk);
      k.record_gemm_int8(b, tela::vk_ops::whole(da), tela::vk_ops::whole(db2), tela::vk_ops::whole(ds2), nullptr,
                         tela::vk_ops::whole(dc2), m, n, kk);
      b.submit();
    }
    std::vector<std::uint16_t> g1(r1.size()), g2(r2.size());
    dc1.download(ctx, g1.data(), g1.size() * 2u);
    dc2.download(ctx, g2.data(), g2.size() * 2u);
    check_close_bf16("gemm_int8 W8A8 proj1 64x64x64", g1, r1, 0.12, 0.02);
    check_close_bf16("gemm_int8 W8A8 cached proj2", g2, r2, 0.12, 0.02);
  }

  // 2. Fused ConvRot256 + INT8 quant + W8A8 GEMM vs explicit convrot256 + gemm_int8 (single & multi-group).
  for (int kk : {256, 5376}) {
    constexpr int m = 64, n = 64;
    const auto a = rand_bf16(rng, std::size_t(m) * kk, -1.0f, 1.0f);
    std::vector<std::int8_t> b(std::size_t(n) * kk);
    std::uniform_int_distribution<int> di8(-110, 110);
    for (auto& v : b) v = static_cast<std::int8_t>(di8(rng));
    const auto sc = rand_f32(rng, n, 0.005f, 0.02f);
    Buffer da(ctx, a.size() * 2u, MemoryUsage::device_local);
    Buffer drot(ctx, a.size() * 2u, MemoryUsage::device_local);
    Buffer db(ctx, b.size(), MemoryUsage::device_local);
    Buffer ds(ctx, sc.size() * 4u, MemoryUsage::device_local);
    Buffer dc_fused(ctx, std::size_t(m) * n * 2u, MemoryUsage::device_local);
    da.upload(ctx, a.data(), a.size() * 2u);
    db.upload(ctx, b.data(), b.size());
    ds.upload(ctx, sc.data(), sc.size() * 4u);
    {
      tela::vk::Batch bat(ctx);
      k.record_convrot256_bf16(bat, tela::vk_ops::whole(da), tela::vk_ops::whole(drot), m, kk);
      bat.barrier();
      k.record_gemm_int8_convrot(bat, tela::vk_ops::whole(da), tela::vk_ops::whole(db), tela::vk_ops::whole(ds),
                                 nullptr, tela::vk_ops::whole(dc_fused), m, n, kk);
      bat.submit();
    }
    std::vector<std::uint16_t> rot_h(a.size()), got(std::size_t(m) * n);
    drot.download(ctx, rot_h.data(), rot_h.size() * 2u);
    dc_fused.download(ctx, got.data(), got.size() * 2u);
    std::vector<double> ref(std::size_t(m) * n, 0.0);
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) {
        double acc = 0.0;
        for (int j = 0; j < kk; ++j) acc += double(unpack_bf16(rot_h[std::size_t(r) * kk + j])) * double(b[std::size_t(c) * kk + j]);
        ref[std::size_t(r) * n + c] = acc * double(sc[c]);
      }
    }
    check_close_bf16(kk == 256 ? "gemm_int8_convrot 64x64x256" : "gemm_int8_convrot 64x64x5376", got, ref,
                     kk == 256 ? 0.5 : 3.0, 0.025);
  }

  // 3. Skinny-M GEMM (m=1 and m=4) across BF16, INT8, INT4, NVFP4.
  test_gemm_bf16(ctx, k, rng, 1, 64, 64, true, "gemm_skinny bf16 m=1");
  test_gemm_bf16(ctx, k, rng, 4, 64, 64, true, "gemm_skinny bf16 m=4");
  test_gemm_int8(ctx, k, rng, 1, 64, 64, true, "gemm_skinny int8 m=1");
  test_gemm_int8(ctx, k, rng, 4, 64, 64, true, "gemm_skinny int8 m=4");
  test_gemm_int4(ctx, k, rng, 1, 64, 64, 32, true, "gemm_skinny int4 m=1");
  test_gemm_nvfp4(ctx, k, rng, 1, 64, 64, true, "gemm_skinny nvfp4 m=1");

  // 4. record_gemm_bf16_add (c += alpha * (a @ b)) for skinny (m=4) and tiled (m=32).
  for (int m : {4, 32}) {
    constexpr int n = 64, kk = 64;
    const float alpha = 0.75f;
    const auto a = rand_bf16(rng, std::size_t(m) * kk, -0.5f, 0.5f);
    const auto b = rand_bf16(rng, std::size_t(n) * kk, -0.5f, 0.5f);
    const auto c0 = rand_bf16(rng, std::size_t(m) * n, -1.0f, 1.0f);
    std::vector<double> ref(std::size_t(m) * n, 0.0);
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < n; ++c) {
        double acc = 0.0;
        for (int j = 0; j < kk; ++j) acc += double(unpack_bf16(a[std::size_t(r) * kk + j])) * double(unpack_bf16(b[std::size_t(c) * kk + j]));
        ref[std::size_t(r) * n + c] = double(unpack_bf16(c0[std::size_t(r) * n + c])) + double(alpha) * acc;
      }
    }
    Buffer da(ctx, a.size() * 2u, MemoryUsage::device_local);
    Buffer db(ctx, b.size() * 2u, MemoryUsage::device_local);
    Buffer dc(ctx, c0.size() * 2u, MemoryUsage::device_local);
    da.upload(ctx, a.data(), a.size() * 2u);
    db.upload(ctx, b.data(), b.size() * 2u);
    dc.upload(ctx, c0.data(), c0.size() * 2u);
    {
      tela::vk::Batch bat(ctx);
      k.record_gemm_bf16_add(bat, tela::vk_ops::whole(da), tela::vk_ops::whole(db), tela::vk_ops::whole(dc), m, n, kk,
                             alpha);
      bat.submit();
    }
    std::vector<std::uint16_t> got(ref.size());
    dc.download(ctx, got.data(), got.size() * 2u);
    check_close_bf16(m == 4 ? "gemm_bf16_add skinny m=4" : "gemm_bf16_add tiled m=32", got, ref, 0.05, 0.008);
  }

  // 5. conv1d_bf16_coop (mode 0 standard & mode 1 transpose) vs FP64 reference ([streams, T, C] layout).
  {
    constexpr int ic = 32, oc = 32, in_len = 36, ks = 3, stride = 1, pad = 1, dil = 1;
    const int out_len = (in_len + 2 * pad - dil * (ks - 1) - 1) / stride + 1;
    const auto x = rand_f32(rng, std::size_t(in_len) * ic, -0.5f, 0.5f);
    const auto w = rand_f32(rng, std::size_t(oc) * ic * ks, -0.25f, 0.25f);
    const auto bi = rand_f32(rng, oc, -0.1f, 0.1f);
    std::vector<double> ref(std::size_t(out_len) * oc, 0.0);
    for (int t = 0; t < out_len; ++t) {
      for (int o = 0; o < oc; ++o) {
        double acc = double(bi[o]);
        for (int c = 0; c < ic; ++c) {
          for (int j = 0; j < ks; ++j) {
            const int it = t * stride - pad + j * dil;
            if (it >= 0 && it < in_len) {
              acc += double(x[std::size_t(it) * ic + c]) * double(w[(std::size_t(o) * ic + c) * ks + j]);
            }
          }
        }
        ref[std::size_t(t) * oc + o] = acc;
      }
    }
    Buffer dx(ctx, x.size() * 4u, MemoryUsage::device_local);
    Buffer dw(ctx, w.size() * 4u, MemoryUsage::device_local);
    Buffer db(ctx, bi.size() * 4u, MemoryUsage::device_local);
    Buffer dy(ctx, ref.size() * 4u, MemoryUsage::device_local);
    dx.upload(ctx, x.data(), x.size() * 4u);
    dw.upload(ctx, w.data(), w.size() * 4u);
    db.upload(ctx, bi.data(), bi.size() * 4u);
    {
      tela::vk::Batch bat(ctx);
      const auto bb = tela::vk_ops::whole(db);
      k.record_conv1d_f32(bat, tela::vk_ops::whole(dx), tela::vk_ops::whole(dw), &bb, tela::vk_ops::whole(dy),
                          {1, in_len, ic, out_len, oc, ks, stride, dil, pad, 0, false});
      bat.submit();
    }
    std::vector<float> got(ref.size());
    dy.download(ctx, got.data(), got.size() * 4u);
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const double d = std::abs(double(got[i]) - ref[i]);
      max_abs = std::max(max_abs, d);
      num += d * d;
      den += ref[i] * ref[i];
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    check_cond(max_abs < 0.025 && rel < 0.005, "conv1d_bf16_coop mode 0 mismatch");
    std::printf("  PASS %-32s max_abs=%.5f rel_l2=%.5f\n", "conv1d_bf16_coop mode 0 32x32", max_abs, rel);
  }
  {
    constexpr int ic = 32, oc = 32, in_len = 20, ks = 4, stride = 2, pad = 1, dil = 1;
    const int out_len = (in_len - 1) * stride - 2 * pad + ks;
    const auto x = rand_f32(rng, std::size_t(in_len) * ic, -0.5f, 0.5f);
    const auto w = rand_f32(rng, std::size_t(ic) * oc * ks, -0.25f, 0.25f);
    const auto bi = rand_f32(rng, oc, -0.1f, 0.1f);
    std::vector<double> ref(std::size_t(out_len) * oc, 0.0);
    for (int t = 0; t < out_len; ++t) {
      for (int o = 0; o < oc; ++o) {
        double acc = double(bi[o]);
        for (int c = 0; c < ic; ++c) {
          for (int j = 0; j < ks; ++j) {
            const int num_t = t + pad - j;
            if (num_t >= 0 && (num_t % stride) == 0) {
              const int it = num_t / stride;
              if (it < in_len) {
                acc += double(x[std::size_t(it) * ic + c]) * double(w[(std::size_t(c) * oc + o) * ks + j]);
              }
            }
          }
        }
        ref[std::size_t(t) * oc + o] = acc;
      }
    }
    Buffer dx(ctx, x.size() * 4u, MemoryUsage::device_local);
    Buffer dw(ctx, w.size() * 4u, MemoryUsage::device_local);
    Buffer db(ctx, bi.size() * 4u, MemoryUsage::device_local);
    Buffer dy(ctx, ref.size() * 4u, MemoryUsage::device_local);
    dx.upload(ctx, x.data(), x.size() * 4u);
    dw.upload(ctx, w.data(), w.size() * 4u);
    db.upload(ctx, bi.data(), bi.size() * 4u);
    {
      tela::vk::Batch bat(ctx);
      const auto bb = tela::vk_ops::whole(db);
      k.record_conv1d_f32(bat, tela::vk_ops::whole(dx), tela::vk_ops::whole(dw), &bb, tela::vk_ops::whole(dy),
                          {1, in_len, ic, out_len, oc, ks, stride, dil, pad, 1, false});
      bat.submit();
    }
    std::vector<float> got(ref.size());
    dy.download(ctx, got.data(), got.size() * 4u);
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      const double d = std::abs(double(got[i]) - ref[i]);
      max_abs = std::max(max_abs, d);
      num += d * d;
      den += ref[i] * ref[i];
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    check_cond(max_abs < 0.025 && rel < 0.005, "conv1d_bf16_coop mode 1 mismatch");
    std::printf("  PASS %-32s max_abs=%.5f rel_l2=%.5f\n", "conv1d_bf16_coop mode 1 32x32", max_abs, rel);
  }

  // 6. rmsnorm_bf16 fused write_back_x (unit gate & tanh gate).
  for (bool use_tanh : {false, true}) {
    constexpr int rows = 7, cols = 128;
    const auto x = rand_bf16(rng, std::size_t(rows) * cols, -1.0f, 1.0f);
    const auto res = rand_bf16(rng, std::size_t(rows) * cols, -0.5f, 0.5f);
    const auto w = rand_bf16(rng, cols, 0.5f, 1.5f);
    const auto gate = rand_bf16(rng, cols, -0.5f, 0.5f);
    std::vector<double> ref_x(x.size()), ref_out(x.size());
    for (int r = 0; r < rows; ++r) {
      double sq = 0.0;
      for (int c = 0; c < cols; ++c) {
        const double xv = double(unpack_bf16(x[std::size_t(r) * cols + c]));
        const double rv = double(unpack_bf16(res[std::size_t(r) * cols + c]));
        const double gv = use_tanh ? std::tanh(double(unpack_bf16(gate[c]))) : 1.0;
        const double nx = double(unpack_bf16(pack_bf16(float(xv + rv * gv))));
        ref_x[std::size_t(r) * cols + c] = nx;
        sq += nx * nx;
      }
      const double inv = 1.0 / std::sqrt(sq / double(cols) + 1e-5);
      for (int c = 0; c < cols; ++c) {
        ref_out[std::size_t(r) * cols + c] = ref_x[std::size_t(r) * cols + c] * inv * double(unpack_bf16(w[c]));
      }
    }
    Buffer dx(ctx, x.size() * 2u, MemoryUsage::device_local);
    Buffer dr(ctx, res.size() * 2u, MemoryUsage::device_local);
    Buffer dw(ctx, w.size() * 2u, MemoryUsage::device_local);
    Buffer dg(ctx, gate.size() * 2u, MemoryUsage::device_local);
    Buffer dout(ctx, x.size() * 2u, MemoryUsage::device_local);
    dx.upload(ctx, x.data(), x.size() * 2u);
    dr.upload(ctx, res.data(), res.size() * 2u);
    dw.upload(ctx, w.data(), w.size() * 2u);
    dg.upload(ctx, gate.data(), gate.size() * 2u);
    {
      tela::vk::Batch bat(ctx);
      const auto wb = tela::vk_ops::whole(dw), rb = tela::vk_ops::whole(dr), gb = tela::vk_ops::whole(dg);
      k.record_rmsnorm_bf16_slice(bat, tela::vk_ops::whole(dx), &wb, nullptr, nullptr, &rb, use_tanh ? &gb : nullptr,
                                  tela::vk_ops::whole(dout),
                                  {rows, cols, 1e-5f, 0, 0, 0, 0, 0, true, true, !use_tanh, use_tanh});
      bat.submit();
    }
    std::vector<std::uint16_t> gx(x.size()), go(x.size());
    dx.download(ctx, gx.data(), gx.size() * 2u);
    dout.download(ctx, go.data(), go.size() * 2u);
    check_close_bf16(use_tanh ? "rmsnorm write_back tanh X" : "rmsnorm write_back unit X", gx, ref_x, 0.02, 0.005);
    check_close_bf16(use_tanh ? "rmsnorm write_back tanh Y" : "rmsnorm write_back unit Y", go, ref_out, 0.03, 0.006);
  }

  // 7. W4A4 BF16 activation path (hadamard_smooth out_bf16 + gemm_w4a4_bf16 x_is_bf16).
  {
    constexpr int m = 32, n = 64, kk = 256, gs = 256;
    const auto x = rand_bf16(rng, std::size_t(m) * kk, -1.0f, 1.0f);
    const auto sm = rand_bf16(rng, kk, 0.5f, 1.5f);
    std::vector<std::uint8_t> qw(std::size_t(n) * (kk / 2), 0u);
    std::vector<int> qv(std::size_t(n) * kk);
    std::uniform_int_distribution<int> di4(-7, 7);
    for (int c = 0; c < n; ++c) {
      for (int j = 0; j < kk; ++j) {
        const int v = di4(rng);
        qv[std::size_t(c) * kk + j] = v;
        if ((j & 1) == 0) qw[std::size_t(c) * (kk / 2) + (j / 2)] = static_cast<std::uint8_t>(v & 0xF);
        else qw[std::size_t(c) * (kk / 2) + (j / 2)] |= static_cast<std::uint8_t>((v & 0xF) << 4);
      }
    }
    std::vector<std::uint16_t> ws_f16(n, pack_fp16(0.05f));
    Buffer dx(ctx, x.size() * 2u, MemoryUsage::device_local);
    Buffer dsm(ctx, sm.size() * 2u, MemoryUsage::device_local);
    Buffer drot_f32(ctx, std::size_t(m) * kk * 4u, MemoryUsage::device_local);
    Buffer drot_bf16(ctx, std::size_t(m) * kk * 2u, MemoryUsage::device_local);
    Buffer dqw(ctx, qw.size(), MemoryUsage::device_local);
    Buffer dws(ctx, ws_f16.size() * 2u, MemoryUsage::device_local);
    Buffer dy_f32(ctx, std::size_t(m) * n * 2u, MemoryUsage::device_local);
    Buffer dy_bf16(ctx, std::size_t(m) * n * 2u, MemoryUsage::device_local);
    dx.upload(ctx, x.data(), x.size() * 2u);
    dsm.upload(ctx, sm.data(), sm.size() * 2u);
    dqw.upload(ctx, qw.data(), qw.size());
    dws.upload(ctx, ws_f16.data(), ws_f16.size() * 2u);
    {
      tela::vk::Batch bat(ctx);
      const auto smb = tela::vk_ops::whole(dsm);
      k.record_hadamard_smooth_bf16(bat, tela::vk_ops::whole(dx), &smb, tela::vk_ops::whole(drot_f32), m, kk, gs, false);
      k.record_hadamard_smooth_bf16(bat, tela::vk_ops::whole(dx), &smb, tela::vk_ops::whole(drot_bf16), m, kk, gs, true);
      bat.barrier();
      k.record_gemm_w4a4_bf16(bat, tela::vk_ops::whole(drot_f32), tela::vk_ops::whole(dqw), tela::vk_ops::whole(dws),
                              nullptr, nullptr, nullptr, tela::vk_ops::whole(dy_f32), m, n, kk, gs, 0, false);
      k.record_gemm_w4a4_bf16(bat, tela::vk_ops::whole(drot_bf16), tela::vk_ops::whole(dqw), tela::vk_ops::whole(dws),
                              nullptr, nullptr, nullptr, tela::vk_ops::whole(dy_bf16), m, n, kk, gs, 0, true);
      bat.submit();
    }
    std::vector<std::uint16_t> gf(std::size_t(m) * n), gb(std::size_t(m) * n);
    dy_f32.download(ctx, gf.data(), gf.size() * 2u);
    dy_bf16.download(ctx, gb.data(), gb.size() * 2u);
    std::vector<double> ref(gf.size());
    for (std::size_t i = 0; i < gf.size(); ++i) ref[i] = double(unpack_bf16(gf[i]));
    check_close_bf16("w4a4 BF16 x_rot vs FP32 x_rot", gb, ref, 0.08, 0.01);
  }

  // 8. vae_unpatch_blend mode 3 (fused inline wsum divide + RGBA8) vs mode 2 + mode 1.
  {
    constexpr int H = 8, W = 8, frames = 2;
    const auto canvas = rand_f32(rng, std::size_t(frames) * 3u * H * W, -2.0f, 2.0f);
    const auto wsum = rand_f32(rng, std::size_t(H) * W, 0.5f, 3.0f);
    Buffer dc1(ctx, canvas.size() * 4u, MemoryUsage::device_local);
    Buffer dc3(ctx, canvas.size() * 4u, MemoryUsage::device_local);
    Buffer dw(ctx, wsum.size() * 4u, MemoryUsage::device_local);
    Buffer dr1(ctx, std::size_t(frames) * H * W * 4u, MemoryUsage::device_local);
    Buffer dr3(ctx, std::size_t(frames) * H * W * 4u, MemoryUsage::device_local);
    dc1.upload(ctx, canvas.data(), canvas.size() * 4u);
    dc3.upload(ctx, canvas.data(), canvas.size() * 4u);
    dw.upload(ctx, wsum.data(), wsum.size() * 4u);
    {
      tela::vk::Batch bat(ctx);
      const auto rb1 = tela::vk_ops::whole(dr1), rb3 = tela::vk_ops::whole(dr3);
      k.record_vae_unpatch_blend(bat, nullptr, tela::vk_ops::whole(dc1), tela::vk_ops::whole(dw), nullptr, nullptr,
                                 {2, 0, 0, 1, 1, 0, 0, 0, 0, H, W, 0, 0, 0, 0, 0, 0, 0, 0, frames});
      bat.barrier();
      k.record_vae_unpatch_blend(bat, nullptr, tela::vk_ops::whole(dc1), tela::vk_ops::whole(dw), nullptr, &rb1,
                                 {1, 0, 0, 1, 1, 0, 0, 0, 0, H, W, 0, 0, 0, 0, frames, 0, 0, frames, 0});
      k.record_vae_unpatch_blend(bat, nullptr, tela::vk_ops::whole(dc3), tela::vk_ops::whole(dw), nullptr, &rb3,
                                 {3, 0, 0, 1, 1, 0, 0, 0, 0, H, W, 0, 0, 0, 0, frames, 0, 0, frames, 0});
      bat.submit();
    }
    std::vector<std::uint32_t> g1(std::size_t(frames) * H * W), g3(std::size_t(frames) * H * W);
    dr1.download(ctx, g1.data(), g1.size() * 4u);
    dr3.download(ctx, g3.data(), g3.size() * 4u);
    check_cond(g1 == g3, "vae_unpatch_blend mode 3 differs from mode 2 + mode 1");
    std::printf("  PASS %-32s bit-exact\n", "vae_unpatch_blend mode 3 fused");
  }

  // 9. asym_w4a8_int8 (portable m=19, coopmat m=64, and fused convrot256 m=64 k=256) vs FP64 oracle.
  {
    const std::array<float, 16> cb = {
        -0.9806f, -0.7945f, -0.6382f, -0.5010f, -0.3773f, -0.2632f, -0.1552f, -0.0507f,
         0.0525f,  0.1570f,  0.2653f,  0.3795f,  0.5026f,  0.6390f,  0.7949f,  0.9807f,
    };
    auto decode_e4m3_h = [](std::uint8_t code) -> double {
      const int c = code & 0x7F;
      const int e = (c >> 3) & 0xF;
      const int mm = c & 7;
      const double v = (e == 0) ? (double(mm) / 512.0) : (1.0 + double(mm) / 8.0) * std::ldexp(1.0, e - 7);
      return (code & 0x80) ? -v : v;
    };
    Buffer dcb(ctx, cb.size() * sizeof(float), MemoryUsage::device_local);
    dcb.upload(ctx, cb.data(), cb.size() * sizeof(float));

    struct W4a8Case { int m, n, kk; bool convrot; const char* name; double tol_abs, tol_rel; };
    const W4a8Case cases[] = {
        {19, 34, 64, false, "gemm_w4a8 portable 19x34x64", 0.05, 0.008},
        {64, 64, 64, false, "gemm_w4a8 coop 64x64x64", 0.25, 0.02},
        {64, 64, 256, true, "gemm_w4a8 convrot 64x64x256", 0.5, 0.025},
    };
    std::uniform_int_distribution<int> dnib(0, 15);
    std::uniform_int_distribution<int> dsr(96, 110); // positive E4M3 in [32..112]
    for (const auto& cs : cases) {
      constexpr int gs = 16;
      const int gpr = cs.kk / gs;
      const auto a = rand_bf16(rng, std::size_t(cs.m) * cs.kk, -1.0f, 1.0f);
      std::vector<std::uint8_t> wp(std::size_t(cs.n) * (cs.kk / 2), 0u);
      std::vector<int> nibs(std::size_t(cs.n) * cs.kk);
      for (int c = 0; c < cs.n; ++c) {
        for (int j = 0; j < cs.kk; ++j) {
          const int q = dnib(rng);
          nibs[std::size_t(c) * cs.kk + j] = q;
          const std::size_t bi = std::size_t(c) * (cs.kk / 2) + (j / 2);
          if ((j & 1) == 0) wp[bi] = static_cast<std::uint8_t>(q);
          else wp[bi] |= static_cast<std::uint8_t>(q << 4);
        }
      }
      const std::size_t sr_bytes = std::size_t(cs.n) * gpr;
      const std::size_t sr_pad = (sr_bytes + 3u) & ~std::size_t(3u);
      std::vector<std::uint8_t> srel(sr_pad, 0u);
      for (std::size_t i = 0; i < sr_bytes; ++i) srel[i] = static_cast<std::uint8_t>(dsr(rng));
      const auto schan = rand_f32(rng, cs.n, 0.002f, 0.006f);
      const auto bias = rand_bf16(rng, cs.n, -0.2f, 0.2f);

      Buffer da(ctx, a.size() * 2u, MemoryUsage::device_local);
      Buffer drot(ctx, a.size() * 2u, MemoryUsage::device_local);
      Buffer dw(ctx, wp.size(), MemoryUsage::device_local);
      Buffer dsr_b(ctx, sr_pad, MemoryUsage::device_local);
      Buffer dsc_b(ctx, schan.size() * sizeof(float), MemoryUsage::device_local);
      Buffer dbi(ctx, bias.size() * 2u, MemoryUsage::device_local);
      Buffer dc(ctx, std::size_t(cs.m) * cs.n * 2u, MemoryUsage::device_local);
      da.upload(ctx, a.data(), a.size() * 2u);
      dw.upload(ctx, wp.data(), wp.size());
      dsr_b.upload(ctx, srel.data(), sr_pad);
      dsc_b.upload(ctx, schan.data(), schan.size() * sizeof(float));
      dbi.upload(ctx, bias.data(), bias.size() * 2u);
      {
        tela::vk::Batch bat(ctx);
        const auto bb = tela::vk_ops::whole(dbi);
        if (cs.convrot) {
          k.record_convrot256_bf16(bat, tela::vk_ops::whole(da), tela::vk_ops::whole(drot), cs.m, cs.kk);
          bat.barrier();
        }
        k.record_gemm_w4a8(bat, tela::vk_ops::whole(da), tela::vk_ops::whole(dw), tela::vk_ops::whole(dsr_b),
                           tela::vk_ops::whole(dsc_b), tela::vk_ops::whole(dcb), &bb, tela::vk_ops::whole(dc), cs.m,
                           cs.n, cs.kk, gs, cs.convrot);
        bat.submit();
      }
      std::vector<std::uint16_t> a_eff = a;
      if (cs.convrot) drot.download(ctx, a_eff.data(), a_eff.size() * 2u);
      std::vector<double> ref(std::size_t(cs.m) * cs.n, 0.0);
      for (int r = 0; r < cs.m; ++r) {
        for (int c = 0; c < cs.n; ++c) {
          double acc = double(unpack_bf16(bias[c]));
          for (int j = 0; j < cs.kk; ++j) {
            const double sr = decode_e4m3_h(srel[std::size_t(c) * gpr + (j / gs)]);
            const double wv = double(cb[nibs[std::size_t(c) * cs.kk + j]]) * sr * double(schan[c]);
            acc += double(unpack_bf16(a_eff[std::size_t(r) * cs.kk + j])) * wv;
          }
          ref[std::size_t(r) * cs.n + c] = acc;
        }
      }
      std::vector<std::uint16_t> got(ref.size());
      dc.download(ctx, got.data(), got.size() * 2u);
      check_close_bf16(cs.name, got, ref, cs.tol_abs, cs.tol_rel);
    }
  }
  // Test W4A4 INT8 cooperative-matrix path across group sizes 64, 128, 256 (with LoRA + bias + tail M/N).
  for (int gs : {64, 128, 256}) {
    const int m = 131, n = 134, kk = gs * 2, rank = 16;
    if (!k.can_gemm_w4a4_i8(m, n, kk, gs)) continue;
    const auto x = rand_bf16(rng, std::size_t(m) * kk, -1.2f, 1.2f);
    const auto sm = rand_bf16(rng, std::size_t(kk), 0.5f, 1.5f);
    std::uniform_int_distribution<int> s4(-8, 7);
    std::vector<std::uint8_t> qw(std::size_t(n) * (kk / 2), 0);
    for (int r = 0; r < n; ++r) {
      for (int c = 0; c < kk; c += 2) {
        const std::uint8_t lo = static_cast<std::uint8_t>(s4(rng)) & 0xFu;
        const std::uint8_t hi = static_cast<std::uint8_t>(s4(rng)) & 0xFu;
        qw[std::size_t(r) * (kk / 2) + (c / 2)] = static_cast<std::uint8_t>(lo | (hi << 4u));
      }
    }
    const int gpr = kk / gs;
    std::vector<std::uint16_t> ws_f16(std::size_t(n) * gpr);
    std::vector<float> wc_f32(std::size_t(n), 1.0f);
    for (int r = 0; r < n; ++r) {
      float mx = 0.0f;
      for (int g = 0; g < gpr; ++g) {
        const float sv = std::uniform_real_distribution<float>(0.02f, 0.08f)(rng);
        ws_f16[std::size_t(r) * gpr + g] = pack_fp16(sv);
        mx = std::max(mx, std::abs(unpack_fp16(ws_f16[std::size_t(r) * gpr + g])));
      }
      wc_f32[std::size_t(r)] = mx > 0.0f ? (mx / 15.0f) : 1.0f;
    }
    const auto lt = rand_bf16(rng, std::size_t(m) * rank, -0.3f, 0.3f);
    const auto lu = rand_bf16(rng, std::size_t(n) * rank, -0.3f, 0.3f);
    const auto bias = rand_bf16(rng, std::size_t(n), -0.5f, 0.5f);

    Buffer dx(ctx, x.size() * 2u, MemoryUsage::device_local);
    Buffer dsm(ctx, sm.size() * 2u, MemoryUsage::device_local);
    Buffer dxrot(ctx, x.size() * 2u, MemoryUsage::device_local);
    Buffer dxi8(ctx, std::size_t(m) * kk, MemoryUsage::device_local);
    Buffer dxsc(ctx, std::size_t(m) * sizeof(float), MemoryUsage::device_local);
    Buffer dqw(ctx, qw.size(), MemoryUsage::device_local);
    Buffer dws(ctx, ws_f16.size() * 2u, MemoryUsage::device_local);
    Buffer dwc(ctx, wc_f32.size() * sizeof(float), MemoryUsage::device_local);
    Buffer dlt(ctx, lt.size() * 2u, MemoryUsage::device_local);
    Buffer dlu(ctx, lu.size() * 2u, MemoryUsage::device_local);
    Buffer dbi(ctx, bias.size() * 2u, MemoryUsage::device_local);
    Buffer dy_ref(ctx, std::size_t(m) * n * 2u, MemoryUsage::device_local);
    Buffer dy_i8(ctx, std::size_t(m) * n * 2u, MemoryUsage::device_local);
    dx.upload(ctx, x.data(), dx.size_bytes());
    dsm.upload(ctx, sm.data(), dsm.size_bytes());
    dqw.upload(ctx, qw.data(), dqw.size_bytes());
    dws.upload(ctx, ws_f16.data(), dws.size_bytes());
    dwc.upload(ctx, wc_f32.data(), dwc.size_bytes());
    dlt.upload(ctx, lt.data(), dlt.size_bytes());
    dlu.upload(ctx, lu.data(), dlu.size_bytes());
    dbi.upload(ctx, bias.data(), dbi.size_bytes());

    const auto sm_b = tela::vk_ops::whole(dsm);
    const auto lt_b = tela::vk_ops::whole(dlt);
    const auto lu_b = tela::vk_ops::whole(dlu);
    const auto bi_b = tela::vk_ops::whole(dbi);
    {
      tela::vk::Batch bat(ctx);
      k.record_hadamard_smooth_bf16(bat, tela::vk_ops::whole(dx), &sm_b, tela::vk_ops::whole(dxrot), m, kk, gs, true);
      k.record_hadamard_quant_i8(bat, tela::vk_ops::whole(dx), &sm_b, tela::vk_ops::whole(dxi8),
                                 tela::vk_ops::whole(dxsc), m, kk, gs);
      bat.barrier();
      k.record_gemm_w4a4_bf16(bat, tela::vk_ops::whole(dxrot), tela::vk_ops::whole(dqw), tela::vk_ops::whole(dws),
                              &lt_b, &lu_b, &bi_b, tela::vk_ops::whole(dy_ref), m, n, kk, gs, rank, true);
      k.record_gemm_w4a4_i8(bat, tela::vk_ops::whole(dxi8), tela::vk_ops::whole(dxsc), tela::vk_ops::whole(dqw),
                            tela::vk_ops::whole(dws), tela::vk_ops::whole(dwc), &lt_b, &lu_b, &bi_b,
                            tela::vk_ops::whole(dy_i8), m, n, kk, gs, rank);
      bat.submit();
    }
    std::vector<std::uint16_t> ref_bf(std::size_t(m) * n), got_bf(std::size_t(m) * n);
    dy_ref.download(ctx, ref_bf.data(), ref_bf.size() * 2u);
    dy_i8.download(ctx, got_bf.data(), got_bf.size() * 2u);
    std::vector<double> ref_d(ref_bf.size());
    for (std::size_t i = 0; i < ref_bf.size(); ++i) ref_d[i] = double(unpack_bf16(ref_bf[i]));
    char lbl[64];
    std::snprintf(lbl, sizeof(lbl), "gemm_w4a4_i8 gs=%d 131x134", gs);
    check_close_bf16(lbl, got_bf, ref_d, 0.25, 0.012);
  }
  // Test fused swiglu_quant_i8 (mode 0 plain and mode 1 ConvRot256) vs separate swiglu + quant_act_i8.
  for (bool convrot : {false, true}) {
    const int m = 67, ffn = 512;
    const auto gu = rand_bf16(rng, std::size_t(m) * ffn * 2u, -1.5f, 1.5f);
    Buffer dgu(ctx, gu.size() * 2u, MemoryUsage::device_local);
    Buffer dmid(ctx, std::size_t(m) * ffn * 2u, MemoryUsage::device_local);
    Buffer dq_ref(ctx, std::size_t(m) * ffn, MemoryUsage::device_local);
    Buffer ds_ref(ctx, std::size_t(m) * sizeof(float), MemoryUsage::device_local);
    Buffer dq_fus(ctx, std::size_t(m) * ffn, MemoryUsage::device_local);
    Buffer ds_fus(ctx, std::size_t(m) * sizeof(float), MemoryUsage::device_local);
    dgu.upload(ctx, gu.data(), dgu.size_bytes());
    {
      tela::vk::Batch bat(ctx);
      k.record_swiglu_bf16(bat, tela::vk_ops::whole(dgu), tela::vk_ops::whole(dmid), m, ffn);
      bat.barrier();
      k.record_quant_act_i8(bat, tela::vk_ops::whole(dmid), tela::vk_ops::whole(dq_ref), tela::vk_ops::whole(ds_ref), m,
                            ffn, convrot);
      k.record_swiglu_quant_i8(bat, tela::vk_ops::whole(dgu), tela::vk_ops::whole(dq_fus), tela::vk_ops::whole(ds_fus),
                               m, ffn, convrot);
      bat.submit();
    }
    std::vector<std::int8_t> q_ref(std::size_t(m) * ffn), q_fus(std::size_t(m) * ffn);
    std::vector<float> s_ref(static_cast<std::size_t>(m)), s_fus(static_cast<std::size_t>(m));
    dq_ref.download(ctx, q_ref.data(), q_ref.size());
    ds_ref.download(ctx, s_ref.data(), s_ref.size() * sizeof(float));
    dq_fus.download(ctx, q_fus.data(), q_fus.size());
    ds_fus.download(ctx, s_fus.data(), s_fus.size() * sizeof(float));
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (int r = 0; r < m; ++r) {
      for (int c = 0; c < ffn; ++c) {
        const std::size_t idx = std::size_t(r) * ffn + c;
        const double vr = double(q_ref[idx]) * double(s_ref[r]);
        const double vf = double(q_fus[idx]) * double(s_fus[r]);
        const double d = std::abs(vf - vr);
        max_abs = std::max(max_abs, d);
        num += d * d;
        den += vr * vr;
      }
    }
    const double rel_l2 = std::sqrt(num / std::max(den, 1e-30));
    const char* lbl = convrot ? "swiglu_quant_i8 convrot 67x512" : "swiglu_quant_i8 plain 67x512";
    check_cond(max_abs < 0.05 && rel_l2 < 0.008, lbl);
    std::printf("  PASS %-32s max_abs=%.5f rel_l2=%.5f\n", lbl, max_abs, rel_l2);
  }
  // Test INT8 cooperative-matrix attention (D=128, non-causal + causal + active_q_rows tail skip).
  if (k.has_coop_mat_int8()) {
    for (bool causal : {false, true}) {
      const int ql = 129, kvl = 129, qh = 4, kvh = 2, hd = 128;
      const auto q = rand_bf16(rng, std::size_t(ql) * qh * hd, -1.0f, 1.0f);
      const auto kk = rand_bf16(rng, std::size_t(kvl) * kvh * hd, -1.0f, 1.0f);
      const auto vv = rand_bf16(rng, std::size_t(kvl) * kvh * hd, -1.0f, 1.0f);
      Buffer dq(ctx, q.size() * 2u, MemoryUsage::device_local);
      Buffer dk(ctx, kk.size() * 2u, MemoryUsage::device_local);
      Buffer dv(ctx, vv.size() * 2u, MemoryUsage::device_local);
      Buffer do_fp16(ctx, q.size() * 2u, MemoryUsage::device_local);
      Buffer do_i8(ctx, q.size() * 2u, MemoryUsage::device_local);
      dq.upload(ctx, q.data(), dq.size_bytes());
      dk.upload(ctx, kk.data(), dk.size_bytes());
      dv.upload(ctx, vv.data(), dv.size_bytes());
      tela::vk_ops::AttnParams ap_ref{ql, kvl, qh, kvh, hd, 0.0f, causal, 1, 0, false};
      tela::vk_ops::AttnParams ap_i8{ql, kvl, qh, kvh, hd, 0.0f, causal, 1, 0, true};
      {
        tela::vk::Batch bat(ctx);
        k.record_attn_bf16(bat, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                           tela::vk_ops::whole(do_fp16), ap_ref);
        k.record_attn_bf16(bat, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                           tela::vk_ops::whole(do_i8), ap_i8);
        bat.submit();
      }
      std::vector<std::uint16_t> r_bf(q.size()), g_bf(q.size());
      do_fp16.download(ctx, r_bf.data(), r_bf.size() * 2u);
      do_i8.download(ctx, g_bf.data(), g_bf.size() * 2u);
      std::vector<double> r_d(r_bf.size());
      for (std::size_t i = 0; i < r_bf.size(); ++i) r_d[i] = double(unpack_bf16(r_bf[i]));
      check_close_bf16(causal ? "attn_i8 coop causal 129 d=128" : "attn_i8 coop dense 129 d=128", g_bf, r_d, 0.04,
                       0.02);
    }
    // Tail Q-row skip test: active_q_rows=65 leaves rows 65..128 untouched and matches full attention on rows 0..64.
    {
      const int ql = 128, active = 65, kvl = 128, qh = 2, kvh = 2, hd = 128;
      const auto q = rand_bf16(rng, std::size_t(ql) * qh * hd, -1.0f, 1.0f);
      const auto kk = rand_bf16(rng, std::size_t(kvl) * kvh * hd, -1.0f, 1.0f);
      const auto vv = rand_bf16(rng, std::size_t(kvl) * kvh * hd, -1.0f, 1.0f);
      Buffer dq(ctx, q.size() * 2u, MemoryUsage::device_local);
      Buffer dk(ctx, kk.size() * 2u, MemoryUsage::device_local);
      Buffer dv(ctx, vv.size() * 2u, MemoryUsage::device_local);
      Buffer do_full(ctx, q.size() * 2u, MemoryUsage::device_local);
      Buffer do_skip(ctx, q.size() * 2u, MemoryUsage::device_local);
      dq.upload(ctx, q.data(), dq.size_bytes());
      dk.upload(ctx, kk.data(), dk.size_bytes());
      dv.upload(ctx, vv.data(), dv.size_bytes());
      const std::vector<std::uint16_t> sentinel(q.size(), pack_bf16(42.0f));
      do_skip.upload(ctx, sentinel.data(), do_skip.size_bytes());
      {
        tela::vk::Batch bat(ctx);
        k.record_attn_bf16(bat, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                           tela::vk_ops::whole(do_full), {ql, kvl, qh, kvh, hd, 0.0f, false, 1, 0, true});
        k.record_attn_bf16(bat, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                           tela::vk_ops::whole(do_skip), {ql, kvl, qh, kvh, hd, 0.0f, false, 1, active, true});
        bat.submit();
      }
      std::vector<std::uint16_t> f_bf(q.size()), s_bf(q.size());
      do_full.download(ctx, f_bf.data(), f_bf.size() * 2u);
      do_skip.download(ctx, s_bf.data(), s_bf.size() * 2u);
      const std::size_t active_elems = std::size_t(active) * qh * hd;
      for (std::size_t i = 0; i < active_elems; ++i) check_cond(f_bf[i] == s_bf[i], "active_q_rows prefix mismatch");
      for (std::size_t i = active_elems; i < q.size(); ++i)
        check_cond(s_bf[i] == sentinel[i], "active_q_rows tail modified");
      std::printf("  PASS %-32s bit-exact prefix + untouched tail\n", "attn_i8 active_q_rows tail skip");
    }
    // Spark INT8 parity test vs Spark FP16 on 256 tokens (4 tiles, topk=50% = 2 tiles).
    {
      const int ql = 256, kvl = 256, qh = 4, kvh = 2, hd = 128;
      const auto q = rand_bf16(rng, std::size_t(ql) * qh * hd, -1.0f, 1.0f);
      const auto kk = rand_bf16(rng, std::size_t(kvl) * kvh * hd, -1.0f, 1.0f);
      const auto vv = rand_bf16(rng, std::size_t(kvl) * kvh * hd, -1.0f, 1.0f);
      Buffer dq(ctx, q.size() * 2u, MemoryUsage::device_local);
      Buffer dk(ctx, kk.size() * 2u, MemoryUsage::device_local);
      Buffer dv(ctx, vv.size() * 2u, MemoryUsage::device_local);
      Buffer do_fp16(ctx, q.size() * 2u, MemoryUsage::device_local);
      Buffer do_i8(ctx, q.size() * 2u, MemoryUsage::device_local);
      dq.upload(ctx, q.data(), dq.size_bytes());
      dk.upload(ctx, kk.data(), dk.size_bytes());
      dv.upload(ctx, vv.data(), dv.size_bytes());
      tela::vk_ops::SparkParams sp{};
      sp.enabled = true;
      sp.min_rows = 128;
      sp.topk = 0.5f;
      {
        tela::vk::Batch bat(ctx);
        k.record_attn_spark_bf16(bat, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                                 tela::vk_ops::whole(do_fp16), {ql, kvl, qh, kvh, hd, 0.0f, false, 1, 0, false}, sp);
        k.record_attn_spark_bf16(bat, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                                 tela::vk_ops::whole(do_i8), {ql, kvl, qh, kvh, hd, 0.0f, false, 1, 0, true}, sp);
        bat.submit();
      }
      std::vector<std::uint16_t> r_bf(q.size()), g_bf(q.size());
      do_fp16.download(ctx, r_bf.data(), r_bf.size() * 2u);
      do_i8.download(ctx, g_bf.data(), g_bf.size() * 2u);
      std::vector<double> r_d(r_bf.size());
      for (std::size_t i = 0; i < r_bf.size(); ++i) r_d[i] = double(unpack_bf16(r_bf[i]));
      check_close_bf16("attn_spark_i8 256 d=128 topk=50%", g_bf, r_d, 0.04, 0.02);
    }
  }
}

void run_benchmarks(Context& ctx, Kernels& k, std::mt19937& rng) {
  auto bench = [&](const char* name, int iters, auto&& record_fn) {
    for (int w = 0; w < 3; ++w) {
      tela::vk::Batch warm(ctx);
      record_fn(warm);
      warm.submit();
    }
    tela::vk::Timer timer(ctx);
    tela::vk::Batch bat(ctx);
    timer.begin(bat.cmd());
    for (int i = 0; i < iters; ++i) {
      record_fn(bat);
      if (i + 1 < iters) bat.barrier();
    }
    timer.end(bat.cmd());
    bat.submit();
    const double ms = timer.elapsed_ms() / double(iters);
    std::printf("  BENCH %-36s %.3f ms\n", name, ms);
  };

  std::printf("=== Vulkan GPU Kernel Benchmarks (%s) ===\n", ctx.info().name.c_str());

  // 1. W4A4 (hadamard + gemm_w4a4, M=2048, N=3072, K=3072, gs=128, rank=32)
  {
    const int m = 2048, n = 3072, kk = 3072, gs = 128, rank = 32;
    Buffer dx(ctx, std::size_t(m) * kk * 2u, MemoryUsage::device_local);
    Buffer dsm(ctx, std::size_t(kk) * 2u, MemoryUsage::device_local);
    Buffer dxrot(ctx, std::size_t(m) * kk * 2u, MemoryUsage::device_local);
    Buffer dqw(ctx, std::size_t(n) * (kk / 2), MemoryUsage::device_local);
    Buffer dws(ctx, std::size_t(n) * (kk / gs) * 2u, MemoryUsage::device_local);
    Buffer dlt(ctx, std::size_t(m) * rank * 2u, MemoryUsage::device_local);
    Buffer dlu(ctx, std::size_t(n) * rank * 2u, MemoryUsage::device_local);
    Buffer dy(ctx, std::size_t(m) * n * 2u, MemoryUsage::device_local);
    dx.upload(ctx, rand_bf16(rng, std::size_t(m) * kk, -1.f, 1.f).data(), dx.size_bytes());
    dsm.upload(ctx, rand_bf16(rng, std::size_t(kk), 0.5f, 1.5f).data(), dsm.size_bytes());
    dqw.fill_zero(ctx);
    dws.upload(ctx, rand_bf16(rng, std::size_t(n) * (kk / gs), 0.01f, 0.05f).data(), dws.size_bytes());
    dlt.upload(ctx, rand_bf16(rng, std::size_t(m) * rank, -0.2f, 0.2f).data(), dlt.size_bytes());
    dlu.upload(ctx, rand_bf16(rng, std::size_t(n) * rank, -0.2f, 0.2f).data(), dlu.size_bytes());
    const auto sm_b = tela::vk_ops::whole(dsm);
    const auto lt_b = tela::vk_ops::whole(dlt);
    const auto lu_b = tela::vk_ops::whole(dlu);
    bench("w4a4_fp16 (had+gemm 2048x3072x3072)", 5, [&](tela::vk::Batch& b) {
      k.record_hadamard_smooth_bf16(b, tela::vk_ops::whole(dx), &sm_b, tela::vk_ops::whole(dxrot), m, kk, gs, true);
      b.barrier();
      k.record_gemm_w4a4_bf16(b, tela::vk_ops::whole(dxrot), tela::vk_ops::whole(dqw), tela::vk_ops::whole(dws), &lt_b,
                              &lu_b, nullptr, tela::vk_ops::whole(dy), m, n, kk, gs, rank, true);
    });
    if (k.can_gemm_w4a4_i8(m, n, kk, gs)) {
      Buffer dxi8(ctx, std::size_t(m) * kk, MemoryUsage::device_local);
      Buffer dxsc(ctx, std::size_t(m) * sizeof(float), MemoryUsage::device_local);
      Buffer dwc(ctx, std::size_t(n) * sizeof(float), MemoryUsage::device_local);
      dwc.upload(ctx, std::vector<float>(std::size_t(n), 0.05f / 15.0f).data(), dwc.size_bytes());
      bench("w4a4_i8   (had+gemm 2048x3072x3072)", 5, [&](tela::vk::Batch& b) {
        k.record_hadamard_quant_i8(b, tela::vk_ops::whole(dx), &sm_b, tela::vk_ops::whole(dxi8),
                                   tela::vk_ops::whole(dxsc), m, kk, gs);
        b.barrier();
        k.record_gemm_w4a4_i8(b, tela::vk_ops::whole(dxi8), tela::vk_ops::whole(dxsc), tela::vk_ops::whole(dqw),
                              tela::vk_ops::whole(dws), tela::vk_ops::whole(dwc), &lt_b, &lu_b, nullptr,
                              tela::vk_ops::whole(dy), m, n, kk, gs, rank);
      });
    }
  }

  // 2. W4A8 + ConvRot (M=2048, N=3072, K=3072, gs=128)
  {
    const int m = 2048, n = 3072, kk = 3072, gs = 128;
    Buffer da(ctx, std::size_t(m) * kk * 2u, MemoryUsage::device_local);
    Buffer dw(ctx, std::size_t(n) * (kk / 2), MemoryUsage::device_local);
    Buffer dsr(ctx, std::size_t(n) * (kk / gs), MemoryUsage::device_local);
    Buffer dsc(ctx, std::size_t(n) * sizeof(float), MemoryUsage::device_local);
    Buffer dcb(ctx, 16u * sizeof(float), MemoryUsage::device_local);
    Buffer dc(ctx, std::size_t(m) * n * 2u, MemoryUsage::device_local);
    da.upload(ctx, rand_bf16(rng, std::size_t(m) * kk, -1.f, 1.f).data(), da.size_bytes());
    dw.fill_zero(ctx);
    dsr.fill_zero(ctx);
    dsc.upload(ctx, rand_f32(rng, std::size_t(n), 0.01f, 0.05f).data(), dsc.size_bytes());
    dcb.upload(ctx, rand_f32(rng, 16u, -1.f, 1.f).data(), dcb.size_bytes());
    bench("w4a8_convrot 2048x3072x3072", 5, [&](tela::vk::Batch& b) {
      k.record_gemm_w4a8(b, tela::vk_ops::whole(da), tela::vk_ops::whole(dw), tela::vk_ops::whole(dsr),
                         tela::vk_ops::whole(dsc), tela::vk_ops::whole(dcb), nullptr, tela::vk_ops::whole(dc), m, n, kk,
                         gs, true);
    });
  }

  // 3. quant_act_i8 mode 0 + swiglu+quant (M=4096, K=3072 / 8192)
  {
    const int m = 4096, kk = 3072;
    Buffer da(ctx, std::size_t(m) * kk * 2u, MemoryUsage::device_local);
    Buffer dq(ctx, std::size_t(m) * kk, MemoryUsage::device_local);
    Buffer ds(ctx, std::size_t(m) * sizeof(float), MemoryUsage::device_local);
    da.upload(ctx, rand_bf16(rng, std::size_t(m) * kk, -1.f, 1.f).data(), da.size_bytes());
    bench("quant_act_i8 plain 4096x3072", 10, [&](tela::vk::Batch& b) {
      k.record_quant_act_i8(b, tela::vk_ops::whole(da), tela::vk_ops::whole(dq), tela::vk_ops::whole(ds), m, kk, false);
    });
    bench("quant_act_i8 convrot 4096x3072", 10, [&](tela::vk::Batch& b) {
      k.record_quant_act_i8(b, tela::vk_ops::whole(da), tela::vk_ops::whole(dq), tela::vk_ops::whole(ds), m, kk, true);
    });
  }

  // 4. swiglu + quant_act_i8 (M=2048, K=8192)
  {
    const int m = 2048, ffn = 8192;
    Buffer dgu(ctx, std::size_t(m) * ffn * 2u * 2u, MemoryUsage::device_local);
    Buffer dmid(ctx, std::size_t(m) * ffn * 2u, MemoryUsage::device_local);
    Buffer dq(ctx, std::size_t(m) * ffn, MemoryUsage::device_local);
    Buffer ds(ctx, std::size_t(m) * sizeof(float), MemoryUsage::device_local);
    dgu.upload(ctx, rand_bf16(rng, std::size_t(m) * ffn * 2u, -1.f, 1.f).data(), dgu.size_bytes());
    bench("swiglu + quant_i8 2048x8192", 10, [&](tela::vk::Batch& b) {
      k.record_swiglu_bf16(b, tela::vk_ops::whole(dgu), tela::vk_ops::whole(dmid), m, ffn);
      b.barrier();
      k.record_quant_act_i8(b, tela::vk_ops::whole(dmid), tela::vk_ops::whole(dq), tela::vk_ops::whole(ds), m, ffn,
                            false);
    });
    bench("swiglu_quant_i8 fused 2048x8192", 10, [&](tela::vk::Batch& b) {
      k.record_swiglu_quant_i8(b, tela::vk_ops::whole(dgu), tela::vk_ops::whole(dq), tela::vk_ops::whole(ds), m, ffn,
                               false);
    });
    bench("swiglu + quant_i8_convrot 2048x8192", 10, [&](tela::vk::Batch& b) {
      k.record_swiglu_bf16(b, tela::vk_ops::whole(dgu), tela::vk_ops::whole(dmid), m, ffn);
      b.barrier();
      k.record_quant_act_i8(b, tela::vk_ops::whole(dmid), tela::vk_ops::whole(dq), tela::vk_ops::whole(ds), m, ffn,
                            true);
    });
    bench("swiglu_quant_i8_rot fused 2048x8192", 10, [&](tela::vk::Batch& b) {
      k.record_swiglu_quant_i8(b, tela::vk_ops::whole(dgu), tela::vk_ops::whole(dq), tela::vk_ops::whole(ds), m, ffn,
                               true);
    });
  }

  // 5. Dense & Spark Attention (Q=2048, KV=2048, H=24, D=128)
  {
    const int ql = 2048, kvl = 2048, h = 24, d = 128;
    const std::size_t bytes = std::size_t(ql) * h * d * 2u;
    Buffer dq(ctx, bytes, MemoryUsage::device_local);
    Buffer dk(ctx, bytes, MemoryUsage::device_local);
    Buffer dv(ctx, bytes, MemoryUsage::device_local);
    Buffer dout(ctx, bytes, MemoryUsage::device_local);
    dq.upload(ctx, rand_bf16(rng, std::size_t(ql) * h * d, -1.f, 1.f).data(), bytes);
    dk.upload(ctx, rand_bf16(rng, std::size_t(kvl) * h * d, -1.f, 1.f).data(), bytes);
    dv.upload(ctx, rand_bf16(rng, std::size_t(kvl) * h * d, -1.f, 1.f).data(), bytes);
    const tela::vk_ops::AttnParams ap{ql, kvl, h, h, d, 0.0f, false, 1, 0, false};
    bench("attn_dense_fp16 2048x2048 h=24 d=128", 5, [&](tela::vk::Batch& b) {
      k.record_attn_bf16(b, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                         tela::vk_ops::whole(dout), ap);
    });
    if (k.has_coop_mat_int8()) {
      const tela::vk_ops::AttnParams ap_i8{ql, kvl, h, h, d, 0.0f, false, 1, 0, true};
      bench("attn_dense_i8   2048x2048 h=24 d=128", 5, [&](tela::vk::Batch& b) {
        k.record_attn_bf16(b, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                           tela::vk_ops::whole(dout), ap_i8);
      });
      const tela::vk_ops::AttnParams ap_tail{ql, kvl, h, h, d, 0.0f, false, 1, ql / 2, true};
      bench("attn_dense_i8   50% active_q_rows", 5, [&](tela::vk::Batch& b) {
        k.record_attn_bf16(b, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                           tela::vk_ops::whole(dout), ap_tail);
      });
    }
    tela::vk_ops::SparkParams sp{};
    sp.enabled = true;
    sp.min_rows = 1024;
    sp.topk = 0.2f;
    bench("attn_spark_fp16 2048x2048 h=24 20%", 5, [&](tela::vk::Batch& b) {
      k.record_attn_spark_bf16(b, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                               tela::vk_ops::whole(dout), ap, sp);
    });
    if (k.has_coop_mat_int8()) {
      const tela::vk_ops::AttnParams ap_i8{ql, kvl, h, h, d, 0.0f, false, 1, 0, true};
      bench("attn_spark_i8   2048x2048 h=24 20%", 5, [&](tela::vk::Batch& b) {
        k.record_attn_spark_bf16(b, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                                 tela::vk_ops::whole(dout), ap_i8, sp);
      });
    }
  }
}

}

int main(int argc, char** argv) {
  if (!tela::os::has_vulkan_driver()) {
    std::fprintf(stderr, "vk_ops: Vulkan loader not available (skip)\n");
    return 77;
  }
  const auto devices = tela::vk::enumerate_devices();
  if (devices.empty()) {
    std::fprintf(stderr, "vk_ops: no Vulkan compute devices found (skip)\n");
    return 77;
  }

  Context ctx(0, true);
  Kernels kernels(ctx);
  std::mt19937 rng(0x7E1A2026u);

  for (int i = 1; i < argc; ++i) {
    if (std::string_view(argv[i]) == "--bench") {
      run_benchmarks(ctx, kernels, rng);
      return 0;
    }
  }

  std::printf("vk_ops on %s (%s) coop_mat_fp16=%s coop_mat_int8=%s\n", ctx.info().name.c_str(),
              ctx.info().driver_name.c_str(), kernels.has_coop_mat_fp16() ? "on" : "off",
              kernels.has_coop_mat_int8() ? "on" : "off");
  test_gemm_bf16(ctx, kernels, rng, 32, 64, 64, false, "gemm_bf16 32x64x64");
  test_gemm_bf16(ctx, kernels, rng, 19, 38, 53, true, "gemm_bf16 19x38x53+bias");
  test_gemm_int8(ctx, kernels, rng, 25, 64, 49, false, "gemm_int8 25x64x49");
  test_gemm_int8(ctx, kernels, rng, 13, 34, 71, true, "gemm_int8 13x34x71+bias");
  test_gemm_int8_coop(ctx, kernels, rng);
  test_gemm_int4(ctx, kernels, rng, 21, 64, 64, 32, false, "gemm_int4 g=32 21x64x64");
  test_gemm_int4(ctx, kernels, rng, 13, 34, 72, 16, true, "gemm_int4 g=16 13x34x72+bias");
  test_gemm_int4(ctx, kernels, rng, 9, 18, 18, 6, true, "gemm_int4 odd-k 9x18x18+bias");
  test_gemm_nvfp4(ctx, kernels, rng, 19, 64, 64, false, "gemm_nvfp4 19x64x64");
  test_gemm_nvfp4(ctx, kernels, rng, 11, 34, 48, true, "gemm_nvfp4 11x34x48+bias");
  test_gemm_nvfp4(ctx, kernels, rng, 7, 16, 18, true, "gemm_nvfp4 odd-k 7x16x18+bias");
  test_gemm_fp16_and_coop(ctx, kernels, rng);
  test_rmsnorm(ctx, kernels, rng, 7, 128, false, false, false, "rmsnorm_bf16 plain");
  test_rmsnorm(ctx, kernels, rng, 9, 514, true, false, false, "rmsnorm_bf16 weighted 514");
  test_rmsnorm(ctx, kernels, rng, 5, 300, true, true, true, "rmsnorm_bf16 w+adaln+res 300");
  test_embed_and_qk_norm(ctx, kernels, rng);
  test_swiglu(ctx, kernels, rng, 11, 258);
  test_gelu_tanh(ctx, kernels, rng, 513, "gelu_tanh_bf16 odd 513");
  test_add_bf16(ctx, kernels, rng);
  test_conv1d_add_out_bias_and_add_row(ctx, kernels, rng);
  test_decode_wave_kernels(ctx, kernels, rng);
  test_dit_wave_kernels(ctx, kernels, rng);
  test_coop_fp16_overflow_safety(ctx, kernels, rng);
  test_opt_wave_kernels(ctx, kernels, rng);
  test_rope(ctx, kernels, rng);
  test_attn(ctx, kernels, rng, 17, 23, 4, 2, 64, false, "attn_bf16 gqa 17x23 d=64");
  test_attn(ctx, kernels, rng, 19, 19, 4, 4, 128, true, "attn_bf16 causal 19x19 d=128");
  test_attn(ctx, kernels, rng, 5, 13, 2, 1, 256, true, "attn_bf16 gqa causal d=256");
  test_attn(ctx, kernels, rng, 65, 65, 4, 2, 64, true, "attn_bf16 tiled 65x65 d=64");
  test_batch_parity(ctx, kernels, rng);
  test_determinism_and_errors(ctx, kernels, rng);
  {
    std::mt19937 xmx_rng(0xB70u);
    test_gemm_bf16(ctx, kernels, xmx_rng, 300, 418, 96, true, "gemm_bf16 300x418x96+bias");
    test_attn(ctx, kernels, xmx_rng, 130, 513, 2, 2, 64, false, "xmx attn d64 130x513");
    g_attn_amp = 14.0f;
    test_attn(ctx, kernels, xmx_rng, 97, 513, 2, 2, 64, false, "xmx attn d64 sharp 97x513");
    test_attn(ctx, kernels, xmx_rng, 129, 129, 4, 2, 64, true, "xmx attn d64 sharp causal");
    g_attn_amp = 1.0f;

    // Spark XMX d128 oracle (BR=64 block routing, non-causal + causal + GQA + odd lengths).
    auto test_spark_xmx = [&](int q_len, int kv_len, int q_heads, int kv_heads, bool causal, float topk,
                              const char* label) {
      constexpr int hd = 128;
      constexpr int tile = 64;
      const auto q = rand_bf16(xmx_rng, std::size_t(q_len) * q_heads * hd, -1.5f, 1.5f);
      const auto kk = rand_bf16(xmx_rng, std::size_t(kv_len) * kv_heads * hd, -1.5f, 1.5f);
      const auto v = rand_bf16(xmx_rng, std::size_t(kv_len) * kv_heads * hd, -1.0f, 1.0f);
      const double scale = 1.0 / std::sqrt(double(hd));
      const int group = q_heads / kv_heads;
      const int total_tiles = (kv_len + tile - 1) / tile;
      const int topk_tiles = std::max(1, static_cast<int>(std::ceil(double(topk) * double(total_tiles))));
      const int diag = (kv_len >= q_len) ? (kv_len - q_len) : 0;

      // Compute BF16-rounded K tile means matching spark_k_means.comp.
      std::vector<double> k_means(std::size_t(kv_heads) * total_tiles * hd, 0.0);
      for (int kh = 0; kh < kv_heads; ++kh) {
        for (int kt = 0; kt < total_tiles; ++kt) {
          const int t0 = kt * tile;
          const int t1 = std::min(kv_len, t0 + tile);
          const double inv = 1.0 / double(t1 - t0);
          for (int d = 0; d < hd; ++d) {
            double s = 0.0;
            for (int ki = t0; ki < t1; ++ki) s += double(unpack_bf16(kk[(std::size_t(ki) * kv_heads + kh) * hd + d]));
            const std::uint16_t bf = pack_bf16(float(s * inv));
            k_means[(std::size_t(kh) * total_tiles + kt) * hd + d] = double(unpack_bf16(bf));
          }
        }
      }

      std::vector<double> ref(q.size(), 0.0);
      for (int qb = 0; qb < q_len; qb += 64) {
        const int vq = std::min(64, q_len - qb);
        const int last_q = qb + vq - 1;
        const int wg_kv_lim = causal ? std::min(kv_len, last_q + diag + 1) : kv_len;
        const int num_tiles = (wg_kv_lim + tile - 1) / tile;
        const int keep = std::min(num_tiles, std::max(1, topk_tiles));
        for (int qh = 0; qh < q_heads; ++qh) {
          const int kh = qh / group;
          std::array<double, hd> qm{};
          for (int r = 0; r < vq; ++r)
            for (int d = 0; d < hd; ++d) qm[d] += double(unpack_bf16(q[(std::size_t(qb + r) * q_heads + qh) * hd + d]));
          for (int d = 0; d < hd; ++d) qm[d] /= double(vq);

          std::vector<std::pair<double, int>> sc(static_cast<std::size_t>(num_tiles));
          for (int kt = 0; kt < num_tiles; ++kt) {
            double dot = 0.0;
            for (int d = 0; d < hd; ++d) dot += qm[d] * k_means[(std::size_t(kh) * total_tiles + kt) * hd + d];
            double s = dot * scale;
            if (kt == 0) s = 1e38;
            if (causal && kt + 1 == num_tiles) s = 1e38;
            sc[std::size_t(kt)] = {s, kt};
          }
          std::vector<int> sel;
          std::vector<bool> used(static_cast<std::size_t>(num_tiles), false);
          for (int p = 0; p < keep; ++p) {
            int bi = -1;
            double bv = -1e300;
            for (int kt = 0; kt < num_tiles; ++kt) {
              if (!used[std::size_t(kt)] && sc[std::size_t(kt)].first > bv) { bv = sc[std::size_t(kt)].first; bi = kt; }
            }
            used[std::size_t(bi)] = true;
            sel.push_back(bi);
          }
          std::sort(sel.begin(), sel.end());

          for (int r = 0; r < vq; ++r) {
            const int qi = qb + r;
            const int rlim = causal ? std::min(kv_len, qi + diag + 1) : kv_len;
            const std::size_t q_base = (std::size_t(qi) * q_heads + qh) * hd;
            double mx = -1e300;
            std::vector<std::pair<int, double>> ks;
            for (int kt : sel) {
              const int t0 = kt * tile;
              const int t1 = std::min(rlim, t0 + tile);
              for (int ki = t0; ki < t1; ++ki) {
                double dot = 0.0;
                const std::size_t kb = (std::size_t(ki) * kv_heads + kh) * hd;
                for (int d = 0; d < hd; ++d) dot += double(unpack_bf16(q[q_base + d])) * double(unpack_bf16(kk[kb + d]));
                const double sv = dot * scale;
                mx = std::max(mx, sv);
                ks.push_back({ki, sv});
              }
            }
            double sum = 0.0;
            for (auto& kvp : ks) { kvp.second = std::exp(kvp.second - mx); sum += kvp.second; }
            for (int d = 0; d < hd; ++d) {
              double acc = 0.0;
              for (const auto& kvp : ks) acc += kvp.second * double(unpack_bf16(v[(std::size_t(kvp.first) * kv_heads + kh) * hd + d]));
              ref[q_base + d] = sum > 0.0 ? acc / sum : 0.0;
            }
          }
        }
      }

      Buffer dq(ctx, q.size() * 2u, MemoryUsage::device_local);
      Buffer dk(ctx, kk.size() * 2u, MemoryUsage::device_local);
      Buffer dv(ctx, v.size() * 2u, MemoryUsage::device_local);
      Buffer dout(ctx, q.size() * 2u, MemoryUsage::device_local);
      dq.upload(ctx, q.data(), q.size() * 2u);
      dk.upload(ctx, kk.data(), kk.size() * 2u);
      dv.upload(ctx, v.data(), v.size() * 2u);
      tela::vk_ops::SparkParams sp{};
      sp.enabled = true;
      sp.topk = topk;
      sp.tau = 1.0f;
      sp.min_rows = 64;
      sp.sink_first = true;
      {
        tela::vk::Batch bat(ctx);
        kernels.record_attn_spark_bf16(bat, tela::vk_ops::whole(dq), tela::vk_ops::whole(dk), tela::vk_ops::whole(dv),
                                       tela::vk_ops::whole(dout), {q_len, kv_len, q_heads, kv_heads, hd, 0.0f, causal},
                                       sp);
        bat.submit();
      }
      std::vector<std::uint16_t> got(ref.size());
      dout.download(ctx, got.data(), got.size() * 2u);
      check_close_bf16(label, got, ref, 0.02, 0.008);
    };
    test_spark_xmx(130, 513, 4, 2, false, 0.35f, "xmx spark d128 gqa 130x513");
    test_spark_xmx(129, 320, 4, 4, true, 0.40f, "xmx spark d128 causal 129x320");
  }

  std::printf("vk_ops OK (all oracle suites passed)\n");
  return 0;
}
