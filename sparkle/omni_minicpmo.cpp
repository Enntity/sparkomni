// SPDX-License-Identifier: Apache-2.0
#include "omni_minicpmo.hpp"

#include <dlfcn.h>
#include <setjmp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>

#include "kernels_minicpmo.hpp"

#if GLITTER_HAS_ZLIB
#include <zlib.h>
#endif

#if GLITTER_HAS_JPEG
#include <jpeglib.h>
#endif

#if GLITTER_HAS_CUDA
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#endif

namespace glitter::minicpmo {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr std::uint64_t kMaxImagePixels = 64ull * 1024ull * 1024ull;

inline std::uint32_t read_be32(const std::uint8_t* p) noexcept {
  return (static_cast<std::uint32_t>(p[0]) << 24) | (static_cast<std::uint32_t>(p[1]) << 16) |
         (static_cast<std::uint32_t>(p[2]) << 8) | static_cast<std::uint32_t>(p[3]);
}
inline std::uint16_t read_be16(const std::uint8_t* p) noexcept {
  return static_cast<std::uint16_t>((static_cast<std::uint16_t>(p[0]) << 8) | p[1]);
}
inline std::uint32_t read_le32(const std::uint8_t* p) noexcept {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}
inline std::uint16_t read_le16(const std::uint8_t* p) noexcept {
  return static_cast<std::uint16_t>(p[0] | (static_cast<std::uint16_t>(p[1]) << 8));
}

#if GLITTER_HAS_CUDA
inline std::uint16_t f32_to_bf16(float x) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

inline float bf16_to_f32(std::uint16_t b) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float x = 0.0f;
  std::memcpy(&x, &u, 4);
  return x;
}

inline std::size_t align256(std::size_t v) noexcept { return (v + 255u) & ~std::size_t(255u); }

struct TtsHostPinned {
  std::uint32_t tok;
  std::uint32_t pos;
  std::uint32_t out_tok;
};
#endif

// ── PNG / JPEG / WebP / PPM Decoders ────────────────────────────────────────

inline std::uint8_t paeth_pred(int a, int b, int c) noexcept {
  const int p = a + b - c;
  const int pa = std::abs(p - a);
  const int pb = std::abs(p - b);
  const int pc = std::abs(p - c);
  if (pa <= pb && pa <= pc) return static_cast<std::uint8_t>(a);
  if (pb <= pc) return static_cast<std::uint8_t>(b);
  return static_cast<std::uint8_t>(c);
}

bool png_unfilter(std::uint8_t flt, const std::uint8_t* src, const std::uint8_t* prev,
                  std::uint8_t* dst, std::size_t row_bytes, std::size_t bpp) {
  switch (flt) {
    case 0: std::memcpy(dst, src, row_bytes); return true;
    case 1:
      for (std::size_t i = 0; i < row_bytes; ++i)
        dst[i] = static_cast<std::uint8_t>(src[i] + (i >= bpp ? dst[i - bpp] : 0u));
      return true;
    case 2:
      for (std::size_t i = 0; i < row_bytes; ++i)
        dst[i] = static_cast<std::uint8_t>(src[i] + (prev ? prev[i] : 0u));
      return true;
    case 3:
      for (std::size_t i = 0; i < row_bytes; ++i) {
        const int a = (i >= bpp) ? dst[i - bpp] : 0;
        const int b = prev ? prev[i] : 0;
        dst[i] = static_cast<std::uint8_t>(src[i] + ((a + b) >> 1));
      }
      return true;
    case 4:
      for (std::size_t i = 0; i < row_bytes; ++i) {
        const int a = (i >= bpp) ? dst[i - bpp] : 0;
        const int b = prev ? prev[i] : 0;
        const int c = (prev && i >= bpp) ? prev[i - bpp] : 0;
        dst[i] = static_cast<std::uint8_t>(src[i] + paeth_pred(a, b, c));
      }
      return true;
    default: return false;
  }
}

bool decode_png_rgb(const std::uint8_t* data, std::size_t len, std::uint32_t& out_w,
                    std::uint32_t& out_h, std::vector<std::uint8_t>& rgb_out,
                    std::string* err_out) {
#if !GLITTER_HAS_ZLIB
  (void)data;
  (void)len;
  (void)out_w;
  (void)out_h;
  (void)rgb_out;
  if (err_out) *err_out = "PNG decoding requires zlib";
  return false;
#else
  if (len < 33 || std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) != 0) {
    if (err_out) *err_out = "invalid PNG signature";
    return false;
  }
  std::uint32_t w = 0, h = 0;
  std::uint8_t bd = 0, ct = 0, interlace = 0;
  bool got_ihdr = false;
  std::vector<std::uint8_t> pal, idat;
  std::size_t pos = 8;
  while (pos + 12 <= len) {
    const std::uint32_t clen = read_be32(data + pos);
    const std::uint8_t* ctype = data + pos + 4;
    if (pos + 12ull + clen > len) {
      if (err_out) *err_out = "truncated PNG chunk";
      return false;
    }
    const std::uint8_t* cdata = data + pos + 8;
    if (std::memcmp(ctype, "IHDR", 4) == 0) {
      if (clen < 13) return false;
      w = read_be32(cdata);
      h = read_be32(cdata + 4);
      bd = cdata[8];
      ct = cdata[9];
      if (cdata[10] != 0 || cdata[11] != 0) return false;
      interlace = cdata[12];
      got_ihdr = true;
    } else if (std::memcmp(ctype, "PLTE", 4) == 0) {
      pal.assign(cdata, cdata + clen);
    } else if (std::memcmp(ctype, "IDAT", 4) == 0) {
      idat.insert(idat.end(), cdata, cdata + clen);
    } else if (std::memcmp(ctype, "IEND", 4) == 0) {
      break;
    }
    pos += 12ull + clen;
  }
  if (!got_ihdr || w == 0 || h == 0 || static_cast<std::uint64_t>(w) * h > kMaxImagePixels ||
      interlace > 1) {
    if (err_out) *err_out = "invalid PNG header";
    return false;
  }
  std::size_t ch = 0;
  if (ct == 0 || ct == 3) ch = 1;
  else if (ct == 2) ch = 3;
  else if (ct == 4) ch = 2;
  else if (ct == 6) ch = 4;
  else return false;
  if (bd != 1 && bd != 2 && bd != 4 && bd != 8 && bd != 16) return false;
  if (ct == 3 && pal.size() < 3) return false;

  const std::size_t bits_pp = ch * bd;
  const std::size_t bpp = std::max<std::size_t>(1, (bits_pp + 7) / 8);
  auto pass_dims = [&](int pass, std::uint32_t& pw, std::uint32_t& ph, std::uint32_t& x0,
                       std::uint32_t& y0, std::uint32_t& dx, std::uint32_t& dy) {
    static constexpr std::uint32_t kX0[7] = {0, 4, 0, 2, 0, 1, 0};
    static constexpr std::uint32_t kY0[7] = {0, 0, 4, 0, 2, 0, 1};
    static constexpr std::uint32_t kDX[7] = {8, 8, 4, 4, 2, 2, 1};
    static constexpr std::uint32_t kDY[7] = {8, 8, 8, 4, 4, 2, 2};
    x0 = kX0[pass];
    y0 = kY0[pass];
    dx = kDX[pass];
    dy = kDY[pass];
    pw = (w > x0) ? ((w - x0 + dx - 1) / dx) : 0;
    ph = (h > y0) ? ((h - y0 + dy - 1) / dy) : 0;
  };
  std::size_t exp_raw = 0;
  if (interlace == 0) {
    exp_raw = static_cast<std::size_t>(h) * (1u + (static_cast<std::size_t>(w) * bits_pp + 7u) / 8u);
  } else {
    for (int p = 0; p < 7; ++p) {
      std::uint32_t pw, ph, x0, y0, dx, dy;
      pass_dims(p, pw, ph, x0, y0, dx, dy);
      if (pw && ph)
        exp_raw +=
            static_cast<std::size_t>(ph) * (1u + (static_cast<std::size_t>(pw) * bits_pp + 7u) / 8u);
    }
  }
  if (exp_raw > 512ull * 1024ull * 1024ull) return false;
  std::vector<std::uint8_t> raw(exp_raw);
  z_stream zs{};
  if (inflateInit(&zs) != Z_OK) return false;
  zs.next_in = const_cast<Bytef*>(idat.data());
  zs.avail_in = static_cast<uInt>(idat.size());
  zs.next_out = raw.data();
  zs.avail_out = static_cast<uInt>(raw.size());
  const int zr = inflate(&zs, Z_FINISH);
  const std::size_t got = zs.total_out;
  inflateEnd(&zs);
  if ((zr != Z_STREAM_END && zr != Z_OK) || got < exp_raw) {
    if (err_out) *err_out = "corrupt PNG IDAT stream";
    return false;
  }

  rgb_out.assign(static_cast<std::size_t>(w) * h * 3u, 0);
  auto emit_row = [&](const std::uint8_t* row, std::uint32_t pw, std::uint32_t x0,
                      std::uint32_t dx, std::uint32_t y) {
    for (std::uint32_t xi = 0; xi < pw; ++xi) {
      std::uint8_t* dst = rgb_out.data() + (static_cast<std::size_t>(y) * w + (x0 + xi * dx)) * 3u;
      if (ct == 3) {
        std::uint8_t idx = (bd == 8) ? row[xi]
                                     : static_cast<std::uint8_t>(
                                           (row[(xi * bd) >> 3] >> (8 - bd - ((xi * bd) & 7))) &
                                           ((1u << bd) - 1u));
        if (static_cast<std::size_t>(idx) * 3u + 2u < pal.size()) {
          dst[0] = pal[idx * 3u];
          dst[1] = pal[idx * 3u + 1u];
          dst[2] = pal[idx * 3u + 2u];
        }
      } else if (ct == 0) {
        std::uint8_t g = 0;
        if (bd == 16) g = static_cast<std::uint8_t>(read_be16(row + xi * 2u) >> 8);
        else if (bd == 8) g = row[xi];
        else {
          const std::uint32_t mv = (1u << bd) - 1u;
          const std::uint32_t s =
              (row[(xi * bd) >> 3] >> (8 - bd - ((xi * bd) & 7))) & mv;
          g = static_cast<std::uint8_t>((s * 255u + mv / 2u) / mv);
        }
        dst[0] = dst[1] = dst[2] = g;
      } else if (ct == 2) {
        const std::uint8_t* p = row + xi * (bd == 16 ? 6u : 3u);
        dst[0] = p[0];
        dst[1] = p[bd == 16 ? 2 : 1];
        dst[2] = p[bd == 16 ? 4 : 2];
      } else if (ct == 4) {
        dst[0] = dst[1] = dst[2] = row[xi * (bd == 16 ? 4u : 2u)];
      } else if (ct == 6) {
        const std::uint8_t* p = row + xi * (bd == 16 ? 8u : 4u);
        dst[0] = p[0];
        dst[1] = p[bd == 16 ? 2 : 1];
        dst[2] = p[bd == 16 ? 4 : 2];
      }
    }
  };
  std::size_t off = 0;
  std::vector<std::uint8_t> cur, prev;
  auto run_pass = [&](std::uint32_t pw, std::uint32_t ph, std::uint32_t x0, std::uint32_t y0,
                      std::uint32_t dx, std::uint32_t dy) -> bool {
    if (!pw || !ph) return true;
    const std::size_t rb = (static_cast<std::size_t>(pw) * bits_pp + 7u) / 8u;
    cur.assign(rb, 0);
    prev.assign(rb, 0);
    for (std::uint32_t yi = 0; yi < ph; ++yi) {
      const std::uint8_t f = raw[off++];
      if (!png_unfilter(f, raw.data() + off, yi ? prev.data() : nullptr, cur.data(), rb, bpp))
        return false;
      off += rb;
      emit_row(cur.data(), pw, x0, dx, y0 + yi * dy);
      std::swap(cur, prev);
    }
    return true;
  };
  if (interlace == 0) {
    if (!run_pass(w, h, 0, 0, 1, 1)) return false;
  } else {
    for (int p = 0; p < 7; ++p) {
      std::uint32_t pw, ph, x0, y0, dx, dy;
      pass_dims(p, pw, ph, x0, y0, dx, dy);
      if (!run_pass(pw, ph, x0, y0, dx, dy)) return false;
    }
  }
  out_w = w;
  out_h = h;
  return true;
#endif
}

#if GLITTER_HAS_JPEG
struct JpegErrWrap {
  jpeg_error_mgr pub;
  jmp_buf jb;
};
void jpeg_err_exit_cb(j_common_ptr cinfo) {
  longjmp(reinterpret_cast<JpegErrWrap*>(cinfo->err)->jb, 1);
}
void jpeg_msg_noop_cb(j_common_ptr) {}

bool decode_jpeg_rgb(const std::uint8_t* data, std::size_t len, std::uint32_t& out_w,
                     std::uint32_t& out_h, std::vector<std::uint8_t>& rgb_out,
                     std::string* err_out) {
  jpeg_decompress_struct cinfo{};
  JpegErrWrap jerr{};
  cinfo.err = jpeg_std_error(&jerr.pub);
  jerr.pub.error_exit = jpeg_err_exit_cb;
  jerr.pub.output_message = jpeg_msg_noop_cb;
  if (setjmp(jerr.jb)) {
    jpeg_destroy_decompress(&cinfo);
    if (err_out) *err_out = "JPEG decode error";
    return false;
  }
  jpeg_create_decompress(&cinfo);
  jpeg_mem_src(&cinfo, const_cast<unsigned char*>(data), static_cast<unsigned long>(len));
  if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK || cinfo.image_width == 0 ||
      cinfo.image_height == 0 ||
      static_cast<std::uint64_t>(cinfo.image_width) * cinfo.image_height > kMaxImagePixels) {
    jpeg_destroy_decompress(&cinfo);
    if (err_out) *err_out = "invalid JPEG header/dimensions";
    return false;
  }
  cinfo.out_color_space = JCS_RGB;
  jpeg_start_decompress(&cinfo);
  out_w = cinfo.output_width;
  out_h = cinfo.output_height;
  const std::size_t stride = static_cast<std::size_t>(out_w) * 3u;
  rgb_out.resize(static_cast<std::size_t>(out_h) * stride);
  while (cinfo.output_scanline < cinfo.output_height) {
    JSAMPROW row = rgb_out.data() + static_cast<std::size_t>(cinfo.output_scanline) * stride;
    jpeg_read_scanlines(&cinfo, &row, 1);
  }
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);
  return true;
}
#else
bool decode_jpeg_rgb(const std::uint8_t* data, std::size_t len, std::uint32_t& out_w,
                     std::uint32_t& out_h, std::vector<std::uint8_t>& rgb_out,
                     std::string* err_out) {
  (void)data;
  (void)len;
  (void)out_w;
  (void)out_h;
  (void)rgb_out;
  if (err_out) *err_out = "JPEG decoding unavailable (libjpeg not linked)";
  return false;
}
#endif

bool decode_webp_rgb(const std::uint8_t* data, std::size_t len, std::uint32_t& out_w,
                     std::uint32_t& out_h, std::vector<std::uint8_t>& rgb_out,
                     std::string* err_out) {
  using DecodeFn = std::uint8_t* (*)(const std::uint8_t*, std::size_t, int*, int*);
  using FreeFn = void (*)(void*);
  struct WebpApi {
    DecodeFn decode{nullptr};
    FreeFn free_fn{nullptr};
  };
  static const WebpApi api = []() -> WebpApi {
    WebpApi out;
    const char* libs[] = {"libwebp.so.7", "libwebp.so.6", "libwebp.so",
                          "/opt/homebrew/lib/libwebp.dylib", "libwebp.dylib"};
    for (const char* name : libs) {
      void* h = dlopen(name, RTLD_LAZY | RTLD_LOCAL);
      if (!h) continue;
      auto d = reinterpret_cast<DecodeFn>(dlsym(h, "WebPDecodeRGB"));
      auto f = reinterpret_cast<FreeFn>(dlsym(h, "WebPFree"));
      if (d && f) {
        out.decode = d;
        out.free_fn = f;
        break;
      }
    }
    return out;
  }();
  if (!api.decode || !api.free_fn) {
    if (err_out) *err_out = "WebP decoding unavailable";
    return false;
  }
  int w = 0, h = 0;
  std::uint8_t* ptr = api.decode(data, len, &w, &h);
  if (!ptr || w <= 0 || h <= 0) {
    if (ptr) api.free_fn(ptr);
    if (err_out) *err_out = "WebP decode failed";
    return false;
  }
  out_w = static_cast<std::uint32_t>(w);
  out_h = static_cast<std::uint32_t>(h);
  rgb_out.assign(ptr, ptr + static_cast<std::size_t>(w) * h * 3u);
  api.free_fn(ptr);
  return true;
}

bool decode_ppm_rgb(const std::uint8_t* data, std::size_t len, std::uint32_t& out_w,
                    std::uint32_t& out_h, std::vector<std::uint8_t>& rgb_out,
                    std::string* err_out) {
  if (len < 11 || data[0] != 'P' || data[1] != '6') return false;
  std::size_t p = 2;
  auto next_int = [&](std::uint32_t& v) -> bool {
    while (p < len) {
      if (data[p] == '#') {
        while (p < len && data[p] != '\n') ++p;
      } else if (data[p] <= ' ') {
        ++p;
      } else {
        break;
      }
    }
    if (p >= len || data[p] < '0' || data[p] > '9') return false;
    v = 0;
    while (p < len && data[p] >= '0' && data[p] <= '9') v = v * 10u + (data[p++] - '0');
    return true;
  };
  std::uint32_t w = 0, h = 0, mv = 0;
  if (!next_int(w) || !next_int(h) || !next_int(mv) || mv != 255u || p >= len) {
    if (err_out) *err_out = "invalid PPM header";
    return false;
  }
  ++p;  // single whitespace byte after maxval
  const std::size_t need = static_cast<std::size_t>(w) * h * 3u;
  if (p + need > len) {
    if (err_out) *err_out = "truncated PPM payload";
    return false;
  }
  out_w = w;
  out_h = h;
  rgb_out.assign(data + p, data + p + need);
  return true;
}

bool read_file_bytes(const std::string& path, std::vector<std::uint8_t>& out,
                     std::string* err_out) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    if (err_out) *err_out = "cannot open file: " + path;
    return false;
  }
  const std::streamsize sz = f.tellg();
  if (sz <= 0 || sz > 128ll * 1024ll * 1024ll) {
    if (err_out) *err_out = "invalid file size: " + path;
    return false;
  }
  f.seekg(0);
  out.resize(static_cast<std::size_t>(sz));
  if (!f.read(reinterpret_cast<char*>(out.data()), sz)) {
    if (err_out) *err_out = "failed reading file: " + path;
    return false;
  }
  return true;
}

// ── Exact Mixed-Radix `16 x 25 = 400`-point Cooley-Tukey FFT ────────────────

struct Cpx {
  float re;
  float im;
};

// 5-point Winograd/Cooley-Tukey butterfly (exact DFT-5)
inline void dft5(const Cpx in[5], Cpx out[5]) noexcept {
  constexpr float c1 = 0.30901699437494742f;   // cos(2pi/5)
  constexpr float s1 = 0.95105651629515357f;   // sin(2pi/5)
  constexpr float c2 = -0.80901699437494742f;  // cos(4pi/5)
  constexpr float s2 = 0.58778525229247313f;   // sin(4pi/5)
  const float t1r = in[1].re + in[4].re, t1i = in[1].im + in[4].im;
  const float t2r = in[2].re + in[3].re, t2i = in[2].im + in[3].im;
  const float t3r = in[1].re - in[4].re, t3i = in[1].im - in[4].im;
  const float t4r = in[2].re - in[3].re, t4i = in[2].im - in[3].im;

  out[0] = {in[0].re + t1r + t2r, in[0].im + t1i + t2i};
  const float m1r = in[0].re + c1 * t1r + c2 * t2r;
  const float m1i = in[0].im + c1 * t1i + c2 * t2i;
  const float m2r = in[0].re + c2 * t1r + c1 * t2r;
  const float m2i = in[0].im + c2 * t1i + c1 * t2i;
  const float n1r = s1 * t3i + s2 * t4i;
  const float n1i = -(s1 * t3r + s2 * t4r);
  const float n2r = s2 * t3i - s1 * t4i;
  const float n2i = -(s2 * t3r - s1 * t4r);

  out[1] = {m1r + n1r, m1i + n1i};
  out[4] = {m1r - n1r, m1i - n1i};
  out[2] = {m2r + n2r, m2i + n2i};
  out[3] = {m2r - n2r, m2i - n2i};
}

// 25-point FFT = 5 x 5 Cooley-Tukey
inline void fft25(const Cpx in[25], Cpx out[25]) noexcept {
  static const auto tw25 = []() {
    std::array<Cpx, 25> t{};
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j) {
        const double ang = -2.0 * kPi * (i * j) / 25.0;
        t[i * 5 + j] = {static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang))};
      }
    return t;
  }();
  Cpx tmp[25];
  for (int r = 0; r < 5; ++r) {
    Cpx x[5], y[5];
    for (int c = 0; c < 5; ++c) x[c] = in[c * 5 + r];
    dft5(x, y);
    for (int k = 0; k < 5; ++k) {
      const Cpx w = tw25[k * 5 + r];
      tmp[k * 5 + r] = {y[k].re * w.re - y[k].im * w.im, y[k].re * w.im + y[k].im * w.re};
    }
  }
  for (int k = 0; k < 5; ++k) {
    Cpx y[5];
    dft5(&tmp[k * 5], y);
    for (int j = 0; j < 5; ++j) out[j * 5 + k] = y[j];
  }
}

// Exact 16-point radix-2 FFT on real input (returns 16 complex outputs)
inline void fft16_real(const float in[16], Cpx out[16]) noexcept {
  static constexpr int bitrev[16] = {0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15};
  static const auto tw16 = []() {
    std::array<Cpx, 8> t{};
    for (int k = 0; k < 8; ++k) {
      const double ang = -2.0 * kPi * k / 16.0;
      t[k] = {static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang))};
    }
    return t;
  }();
  for (int i = 0; i < 16; ++i) out[i] = {in[bitrev[i]], 0.0f};
  for (int len = 2; len <= 16; len <<= 1) {
    const int half = len >> 1;
    const int step = 16 / len;
    for (int i = 0; i < 16; i += len) {
      for (int j = 0; j < half; ++j) {
        const Cpx w = tw16[j * step];
        const Cpx u = out[i + j];
        const Cpx v = out[i + j + half];
        const Cpx t = {v.re * w.re - v.im * w.im, v.re * w.im + v.im * w.re};
        out[i + j] = {u.re + t.re, u.im + t.im};
        out[i + j + half] = {u.re - t.re, u.im - t.im};
      }
    }
  }
}

// Exact 400-point real FFT (`400 = 16 x 25`), outputs `mag2[0..200]` (`~32x` faster than DFT!)
void fft400_mag2(const float frame[400], float mag2[201]) noexcept {
  static const auto tw400 = []() {
    std::array<Cpx, 400> t{};
    for (int k1 = 0; k1 < 16; ++k1)
      for (int n2 = 0; n2 < 25; ++n2) {
        const double ang = -2.0 * kPi * (k1 * n2) / 400.0;
        t[k1 * 25 + n2] = {static_cast<float>(std::cos(ang)), static_cast<float>(std::sin(ang))};
      }
    return t;
  }();
  // Step 1: 25 independent 16-pt real FFTs on `frame[25 * n1 + n2]`
  Cpx mid[16][25];
  for (int n2 = 0; n2 < 25; ++n2) {
    float col[16];
    for (int n1 = 0; n1 < 16; ++n1) col[n1] = frame[25 * n1 + n2];
    Cpx f16[16];
    fft16_real(col, f16);
    for (int k1 = 0; k1 < 16; ++k1) {
      const Cpx w = tw400[k1 * 25 + n2];
      mid[k1][n2] = {f16[k1].re * w.re - f16[k1].im * w.im,
                     f16[k1].re * w.im + f16[k1].im * w.re};
    }
  }
  // Step 2: 16 independent 25-pt complex FFTs -> output `X[16 * k2 + k1]`
  for (int k1 = 0; k1 < 16; ++k1) {
    Cpx f25[25];
    fft25(mid[k1], f25);
    for (int k2 = 0; k2 < 25; ++k2) {
      const int idx = 16 * k2 + k1;
      if (idx <= 200) mag2[idx] = f25[k2].re * f25[k2].re + f25[k2].im * f25[k2].im;
    }
  }
}

// Slaney Mel scale (matches HuggingFace WhisperFeatureExtractor verbatim)
double hz_to_mel_slaney(double f) {
  constexpr double f_sp = 200.0 / 3.0;
  constexpr double min_log_hz = 1000.0;
  constexpr double min_log_mel = min_log_hz / f_sp;
  const double logstep = std::log(6.4) / 27.0;
  if (f >= min_log_hz) return min_log_mel + std::log(f / min_log_hz) / logstep;
  return f / f_sp;
}

double mel_to_hz_slaney(double m) {
  constexpr double f_sp = 200.0 / 3.0;
  constexpr double min_log_hz = 1000.0;
  constexpr double min_log_mel = min_log_hz / f_sp;
  const double logstep = std::log(6.4) / 27.0;
  if (m >= min_log_mel) return min_log_hz * std::exp(logstep * (m - min_log_mel));
  return f_sp * m;
}

const std::vector<float>& whisper_mel_filters() {
  static const std::vector<float> filters = []() {
    constexpr int n_fft = 400;
    constexpr int n_freqs = n_fft / 2 + 1;  // 201
    constexpr int n_mels = 80;
    constexpr double sr = 16000.0;
    std::vector<double> fft_freqs(n_freqs);
    for (int i = 0; i < n_freqs; ++i) fft_freqs[i] = (sr * 0.5) * i / (n_freqs - 1);

    const double m_min = hz_to_mel_slaney(0.0);
    const double m_max = hz_to_mel_slaney(sr * 0.5);
    std::vector<double> mel_f(n_mels + 2);
    for (int i = 0; i < n_mels + 2; ++i) {
      mel_f[i] = mel_to_hz_slaney(m_min + (m_max - m_min) * i / (n_mels + 1));
    }
    std::vector<float> fb(n_mels * n_freqs, 0.0f);
    for (int m = 0; m < n_mels; ++m) {
      const double f_l = mel_f[m];
      const double f_c = mel_f[m + 1];
      const double f_r = mel_f[m + 2];
      const double enorm = 2.0 / std::max(f_r - f_l, 1e-12);
      for (int k = 0; k < n_freqs; ++k) {
        const double f = fft_freqs[k];
        const double down = (f - f_l) / std::max(f_c - f_l, 1e-12);
        const double up = (f_r - f) / std::max(f_r - f_c, 1e-12);
        fb[m * n_freqs + k] = static_cast<float>(std::max(0.0, std::min(down, up)) * enorm);
      }
    }
    return fb;
  }();
  return filters;
}

const void* resolve_tensor_ptr(const GlitFile& gf, const std::byte* payload_slab,
                               const std::string& name, std::string* err_out) {
  const auto* td = gf.find(name);
  if (!td) {
    if (err_out) *err_out = "Missing tensor in .glit: " + name;
    return nullptr;
  }
  return payload_slab + td->rel_offset;
}

// Bilinear RGB8 resize helper
void resize_rgb_bilinear(const std::uint8_t* src, std::uint32_t sw, std::uint32_t sh,
                         std::uint32_t dst_w, std::uint32_t dst_h,
                         std::vector<std::uint8_t>& dst_out) {
  dst_out.resize(static_cast<std::size_t>(dst_w) * dst_h * 3u);
  if (sw == dst_w && sh == dst_h) {
    std::memcpy(dst_out.data(), src, dst_out.size());
    return;
  }
  for (std::uint32_t y = 0; y < dst_h; ++y) {
    const float sy = (static_cast<float>(y) + 0.5f) * static_cast<float>(sh) /
                         static_cast<float>(dst_h) -
                     0.5f;
    const int y0 = std::clamp(static_cast<int>(std::floor(sy)), 0, static_cast<int>(sh) - 1);
    const int y1 = std::min(y0 + 1, static_cast<int>(sh) - 1);
    const float fy = std::clamp(sy - static_cast<float>(y0), 0.0f, 1.0f);
    for (std::uint32_t x = 0; x < dst_w; ++x) {
      const float sx = (static_cast<float>(x) + 0.5f) * static_cast<float>(sw) /
                           static_cast<float>(dst_w) -
                       0.5f;
      const int x0 = std::clamp(static_cast<int>(std::floor(sx)), 0, static_cast<int>(sw) - 1);
      const int x1 = std::min(x0 + 1, static_cast<int>(sw) - 1);
      const float fx = std::clamp(sx - static_cast<float>(x0), 0.0f, 1.0f);
      std::uint8_t* out_p = dst_out.data() + (static_cast<std::size_t>(y) * dst_w + x) * 3u;
      for (std::uint32_t c = 0; c < 3u; ++c) {
        const float v00 = src[(static_cast<std::size_t>(y0) * sw + x0) * 3u + c];
        const float v01 = src[(static_cast<std::size_t>(y0) * sw + x1) * 3u + c];
        const float v10 = src[(static_cast<std::size_t>(y1) * sw + x0) * 3u + c];
        const float v11 = src[(static_cast<std::size_t>(y1) * sw + x1) * 3u + c];
        const float v = (1.0f - fy) * ((1.0f - fx) * v00 + fx * v01) +
                        fy * ((1.0f - fx) * v10 + fx * v11);
        out_p[c] = static_cast<std::uint8_t>(std::clamp(std::lround(v), 0l, 255l));
      }
    }
  }
}

std::uint32_t ensure_divide(std::uint32_t length, std::uint32_t div) noexcept {
  return std::max(div, ((length + div / 2u) / div) * div);
}

std::pair<std::uint32_t, std::uint32_t> find_best_resize(std::uint32_t w, std::uint32_t h,
                                                         std::uint32_t scale_res,
                                                         std::uint32_t div,
                                                         bool allow_upscale) noexcept {
  double dw = static_cast<double>(w);
  double dh = static_cast<double>(h);
  const double area = dw * dh;
  const double target_area = static_cast<double>(scale_res) * static_cast<double>(scale_res);
  if (allow_upscale || area > target_area) {
    const double s = std::sqrt(target_area / std::max(area, 1.0));
    dw *= s;
    dh *= s;
  }
  const std::uint32_t rw =
      std::clamp(ensure_divide(static_cast<std::uint32_t>(std::llround(dw)), div), div, 896u);
  const std::uint32_t rh =
      std::clamp(ensure_divide(static_cast<std::uint32_t>(std::llround(dh)), div), div, 896u);
  return {rw, rh};
}

}  // namespace

// ── 0. Public Zero-Dep Media Decoders ───────────────────────────────────────

bool decode_base64(std::string_view in, std::vector<std::uint8_t>& out) {
  static constexpr std::array<std::int8_t, 256> kLut = []() {
    std::array<std::int8_t, 256> t{};
    t.fill(-1);
    for (int i = 'A'; i <= 'Z'; ++i) t[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(i - 'A');
    for (int i = 'a'; i <= 'z'; ++i)
      t[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(26 + i - 'a');
    for (int i = '0'; i <= '9'; ++i)
      t[static_cast<std::size_t>(i)] = static_cast<std::int8_t>(52 + i - '0');
    t[static_cast<std::size_t>('+')] = 62;
    t[static_cast<std::size_t>('-')] = 62;  // URL-safe
    t[static_cast<std::size_t>('/')] = 63;
    t[static_cast<std::size_t>('_')] = 63;  // URL-safe
    return t;
  }();
  out.clear();
  out.reserve((in.size() * 3u) / 4u + 4u);
  std::uint32_t buf = 0u;
  int bits = 0;
  for (char ch : in) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c == '=' || c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
    const std::int8_t v = kLut[c];
    if (v < 0) return false;
    buf = (buf << 6) | static_cast<std::uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<std::uint8_t>((buf >> bits) & 0xFFu));
    }
  }
  return !out.empty();
}

bool decode_image_bytes(const std::uint8_t* data, std::size_t len, std::uint32_t& out_w,
                        std::uint32_t& out_h, std::vector<std::uint8_t>& rgb_out,
                        std::string* err_out) {
  if (!data || len < 4) {
    if (err_out) *err_out = "empty image bytes";
    return false;
  }
  if (len >= 8 && std::memcmp(data, "\x89PNG\r\n\x1a\n", 8) == 0)
    return decode_png_rgb(data, len, out_w, out_h, rgb_out, err_out);
  if (data[0] == 0xFF && data[1] == 0xD8)
    return decode_jpeg_rgb(data, len, out_w, out_h, rgb_out, err_out);
  if (len >= 12 && std::memcmp(data, "RIFF", 4) == 0 && std::memcmp(data + 8, "WEBP", 4) == 0)
    return decode_webp_rgb(data, len, out_w, out_h, rgb_out, err_out);
  if (data[0] == 'P' && data[1] == '6')
    return decode_ppm_rgb(data, len, out_w, out_h, rgb_out, err_out);
  if (err_out) *err_out = "unsupported image format (expected PNG, JPEG, WebP, or PPM)";
  return false;
}

bool decode_image_uri_or_path(std::string_view src, std::uint32_t& out_w, std::uint32_t& out_h,
                              std::vector<std::uint8_t>& rgb_out, std::string* err_out) {
  if (src.empty()) {
    if (err_out) *err_out = "empty image source";
    return false;
  }
  std::vector<std::uint8_t> raw;
  if (src.rfind("data:", 0) == 0) {
    const auto comma = src.find(',');
    if (comma == std::string_view::npos) {
      if (err_out) *err_out = "malformed data URI";
      return false;
    }
    if (!decode_base64(src.substr(comma + 1), raw)) {
      if (err_out) *err_out = "invalid base64 in image data URI";
      return false;
    }
  } else if (src.rfind("file://", 0) == 0) {
    if (!read_file_bytes(std::string(src.substr(7)), raw, err_out)) return false;
  } else if (src.front() == '/' || src.rfind("./", 0) == 0 || src.rfind("../", 0) == 0) {
    if (!read_file_bytes(std::string(src), raw, err_out)) return false;
  } else {
    if (!decode_base64(src, raw)) {
      if (!read_file_bytes(std::string(src), raw, err_out)) return false;
    }
  }
  return decode_image_bytes(raw.data(), raw.size(), out_w, out_h, rgb_out, err_out);
}

bool decode_wav_pcm_16k(const std::uint8_t* data, std::size_t len, std::vector<float>& pcm_16k_out,
                        std::string* err_out) {
  pcm_16k_out.clear();
  if (!data || len < 44 || std::memcmp(data, "RIFF", 4) != 0 ||
      std::memcmp(data + 8, "WAVE", 4) != 0) {
    if (err_out) *err_out = "invalid RIFF/WAVE header";
    return false;
  }
  std::uint16_t audio_fmt = 0, channels = 0, bits = 0;
  std::uint32_t sr = 0;
  const std::uint8_t* pcm_ptr = nullptr;
  std::size_t pcm_bytes = 0;

  std::size_t pos = 12;
  while (pos + 8 <= len) {
    const std::uint32_t csz = read_le32(data + pos + 4);
    const std::size_t cstart = pos + 8;
    const std::size_t cend = std::min(len, cstart + static_cast<std::size_t>(csz));
    if (std::memcmp(data + pos, "fmt ", 4) == 0 && cend - cstart >= 16) {
      audio_fmt = read_le16(data + cstart);
      channels = read_le16(data + cstart + 2);
      sr = read_le32(data + cstart + 4);
      bits = read_le16(data + cstart + 14);
      if (audio_fmt == 0xFFFEu && cend - cstart >= 40) {
        audio_fmt = read_le16(data + cstart + 24);
      }
    } else if (std::memcmp(data + pos, "data", 4) == 0) {
      pcm_ptr = data + cstart;
      pcm_bytes = cend - cstart;
    }
    pos = cstart + static_cast<std::size_t>(csz) + (csz & 1u);
  }
  if (!pcm_ptr || pcm_bytes == 0 || channels == 0 || sr == 0) {
    if (err_out) *err_out = "WAV missing fmt/data chunk";
    return false;
  }
  const std::size_t bps = bits / 8u;
  if (bps == 0 || (audio_fmt != 1u && audio_fmt != 3u)) {
    if (err_out) *err_out = "unsupported WAV format (expected PCM or IEEE float)";
    return false;
  }
  const std::size_t frame_bytes = static_cast<std::size_t>(channels) * bps;
  const std::size_t n_frames = pcm_bytes / frame_bytes;
  std::vector<float> mono(n_frames, 0.0f);
  const float inv_ch = 1.0f / static_cast<float>(channels);

  for (std::size_t i = 0; i < n_frames; ++i) {
    float sum = 0.0f;
    for (std::uint16_t ch = 0; ch < channels; ++ch) {
      const std::uint8_t* p = pcm_ptr + i * frame_bytes + static_cast<std::size_t>(ch) * bps;
      if (audio_fmt == 3u && bits == 32u) {
        float v = 0.0f;
        std::memcpy(&v, p, 4);
        sum += v;
      } else if (bits == 16u) {
        const std::int16_t v = static_cast<std::int16_t>(read_le16(p));
        sum += static_cast<float>(v) * (1.0f / 32768.0f);
      } else if (bits == 24u) {
        std::int32_t v = static_cast<std::int32_t>(p[0]) | (static_cast<std::int32_t>(p[1]) << 8) |
                         (static_cast<std::int32_t>(p[2]) << 16);
        if (v & 0x800000) v |= ~0xFFFFFF;
        sum += static_cast<float>(v) * (1.0f / 8388608.0f);
      } else if (bits == 32u) {
        const std::int32_t v = static_cast<std::int32_t>(read_le32(p));
        sum += static_cast<float>(v) * (1.0f / 2147483648.0f);
      } else if (bits == 8u) {
        sum += (static_cast<float>(p[0]) - 128.0f) * (1.0f / 128.0f);
      }
    }
    mono[i] = std::clamp(sum * inv_ch, -1.0f, 1.0f);
  }

  if (sr == 16000u || n_frames <= 1u) {
    pcm_16k_out = std::move(mono);
    return true;
  }
  // Linear resample to 16 kHz
  const std::size_t out_n =
      static_cast<std::size_t>(std::llround(static_cast<double>(n_frames) * 16000.0 / sr));
  pcm_16k_out.resize(out_n);
  const double step = static_cast<double>(sr) / 16000.0;
  for (std::size_t i = 0; i < out_n; ++i) {
    const double s = static_cast<double>(i) * step;
    const std::size_t i0 = std::min<std::size_t>(static_cast<std::size_t>(s), n_frames - 1);
    const std::size_t i1 = std::min<std::size_t>(i0 + 1, n_frames - 1);
    const float frac = static_cast<float>(s - static_cast<double>(i0));
    pcm_16k_out[i] = mono[i0] * (1.0f - frac) + mono[i1] * frac;
  }
  return true;
}

bool decode_audio_uri_or_path(std::string_view src, std::vector<float>& pcm_16k_out,
                              std::string* err_out) {
  if (src.empty()) {
    if (err_out) *err_out = "empty audio source";
    return false;
  }
  std::vector<std::uint8_t> raw;
  if (src.rfind("data:", 0) == 0) {
    const auto comma = src.find(',');
    if (comma == std::string_view::npos || !decode_base64(src.substr(comma + 1), raw)) {
      if (err_out) *err_out = "invalid base64 in audio data URI";
      return false;
    }
  } else if (src.rfind("file://", 0) == 0) {
    if (!read_file_bytes(std::string(src.substr(7)), raw, err_out)) return false;
  } else if (src.front() == '/' || src.rfind("./", 0) == 0 || src.rfind("../", 0) == 0) {
    if (!read_file_bytes(std::string(src), raw, err_out)) return false;
  } else {
    if (!decode_base64(src, raw)) {
      if (!read_file_bytes(std::string(src), raw, err_out)) return false;
    }
  }
  if (raw.size() >= 12 && std::memcmp(raw.data(), "RIFF", 4) == 0 &&
      std::memcmp(raw.data() + 8, "WAVE", 4) == 0) {
    return decode_wav_pcm_16k(raw.data(), raw.size(), pcm_16k_out, err_out);
  }
  // Fallback: raw 16-bit signed little-endian 16 kHz mono PCM
  if ((raw.size() & 1u) == 0u && !raw.empty()) {
    const std::size_t n = raw.size() / 2u;
    pcm_16k_out.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
      const std::int16_t v = static_cast<std::int16_t>(read_le16(raw.data() + i * 2u));
      pcm_16k_out[i] = static_cast<float>(v) * (1.0f / 32768.0f);
    }
    return true;
  }
  if (err_out) *err_out = "unsupported audio payload (expected WAV or PCM16)";
  return false;
}

// ── 1. Canvas M-RoPE & MiniCPM-V HD Image Slicing ───────────────────────────

std::pair<std::uint32_t, std::uint32_t> compute_llm_grid(std::uint32_t n_tokens,
                                                         std::uint32_t vit_h,
                                                         std::uint32_t vit_w) noexcept {
  if (n_tokens == 0u || vit_h == 0u || vit_w == 0u) return {0u, 0u};
  const std::uint32_t vit_total = vit_h * vit_w;
  if (vit_total == n_tokens) return {vit_h, vit_w};
  if (vit_total < n_tokens) return {0u, 0u};
  const auto factor = static_cast<std::uint32_t>(
      std::llround(std::sqrt(static_cast<double>(vit_total) / static_cast<double>(n_tokens))));
  if (factor > 0u && (vit_h % factor) == 0u && (vit_w % factor) == 0u) {
    const std::uint32_t h = vit_h / factor;
    const std::uint32_t w = vit_w / factor;
    if (h * w == n_tokens) return {h, w};
  }
  const double ratio = static_cast<double>(vit_h) / static_cast<double>(vit_w);
  const auto w = std::max<std::uint32_t>(
      1u, static_cast<std::uint32_t>(std::llround(std::sqrt(static_cast<double>(n_tokens) / ratio))));
  const std::uint32_t h = n_tokens / w;
  if (h * w == n_tokens && h > 0u) return {h, w};
  return {0u, 0u};
}

std::pair<std::uint32_t, std::uint32_t> minicpmv_best_grid(
    std::uint32_t width, std::uint32_t height, std::uint32_t max_slice_nums,
    std::uint32_t scale_resolution) noexcept {
  if (width == 0u || height == 0u || max_slice_nums <= 1u) return {0u, 0u};
  const double ratio = (static_cast<double>(width) * static_cast<double>(height)) /
                       (static_cast<double>(scale_resolution) * static_cast<double>(scale_resolution));
  const std::uint32_t multiple =
      std::min<std::uint32_t>(static_cast<std::uint32_t>(std::ceil(ratio)), max_slice_nums);
  if (multiple <= 1u) return {0u, 0u};

  const double log_ratio = std::log(static_cast<double>(width) / static_cast<double>(height));
  std::uint32_t best_cols = 0u, best_rows = 0u;
  double best_err = 1e30;

  for (int dm = -1; dm <= 1; ++dm) {
    const int m = static_cast<int>(multiple) + dm;
    if (m < 2 || m > static_cast<int>(max_slice_nums)) continue;
    for (int cols = 1; cols <= m; ++cols) {
      if ((m % cols) != 0) continue;
      const int rows = m / cols;
      const double err = std::abs(log_ratio - std::log(static_cast<double>(cols) / rows));
      if (err < best_err - 1e-9 ||
          (std::abs(err - best_err) <= 1e-9 &&
           static_cast<std::uint32_t>(cols * rows) > best_cols * best_rows)) {
        best_err = err;
        best_cols = static_cast<std::uint32_t>(cols);
        best_rows = static_cast<std::uint32_t>(rows);
      }
    }
  }
  return {best_cols, best_rows};
}

SlicedImageRgb minicpmv_slice_image_rgb(const std::uint8_t* rgb, std::uint32_t width,
                                        std::uint32_t height, std::uint32_t max_slice_nums,
                                        std::uint32_t scale_resolution,
                                        std::uint32_t size_divisor) {
  SlicedImageRgb out;
  const auto [tw, th] =
      find_best_resize(width, height, scale_resolution, size_divisor, false);
  out.thumb_w = tw;
  out.thumb_h = th;
  resize_rgb_bilinear(rgb, width, height, tw, th, out.thumb_rgb);

  const auto [cols, rows] = minicpmv_best_grid(width, height, max_slice_nums, scale_resolution);
  if (cols == 0u || rows == 0u || cols * rows <= 1u) return out;

  // Compute refined total grid dimensions divisible by (cols * size_divisor, rows * size_divisor)
  const double target_total_area =
      static_cast<double>(cols * rows) * scale_resolution * scale_resolution;
  const double cur_area = static_cast<double>(width) * static_cast<double>(height);
  const double s = std::sqrt(target_total_area / std::max(cur_area, 1.0));
  const std::uint32_t sw = std::clamp(
      ensure_divide(static_cast<std::uint32_t>(std::llround(width * s / cols)), size_divisor),
      size_divisor, 896u);
  const std::uint32_t sh = std::clamp(
      ensure_divide(static_cast<std::uint32_t>(std::llround(height * s / rows)), size_divisor),
      size_divisor, 896u);
  const std::uint32_t rw = sw * cols;
  const std::uint32_t rh = sh * rows;

  std::vector<std::uint8_t> refined;
  resize_rgb_bilinear(rgb, width, height, rw, rh, refined);

  out.grid_rows = rows;
  out.grid_cols = cols;
  out.slice_w = sw;
  out.slice_h = sh;
  out.slices_rgb.resize(static_cast<std::size_t>(rows) * cols);

  for (std::uint32_t r = 0; r < rows; ++r) {
    for (std::uint32_t c = 0; c < cols; ++c) {
      auto& dst = out.slices_rgb[static_cast<std::size_t>(r) * cols + c];
      dst.resize(static_cast<std::size_t>(sw) * sh * 3u);
      for (std::uint32_t y = 0; y < sh; ++y) {
        const std::uint8_t* srow =
            refined.data() + (static_cast<std::size_t>(r * sh + y) * rw + c * sw) * 3u;
        std::uint8_t* drow = dst.data() + static_cast<std::size_t>(y) * sw * 3u;
        std::memcpy(drow, srow, static_cast<std::size_t>(sw) * 3u);
      }
    }
  }
  return out;
}

void CanvasStreamPositions::emit_text(std::uint32_t length, CanvasPos3D& out) {
  for (std::uint32_t i = 0u; i < length; ++i) {
    out.pos_t.push_back(pos_);
    out.pos_h.push_back(pos_);
    out.pos_w.push_back(pos_);
    ++pos_;
    ++text_pos_;
  }
}

void CanvasStreamPositions::emit_image(const CanvasImageSpec& spec, CanvasPos3D& out) {
  const std::uint32_t total = spec.num_tokens();
  const std::size_t off = out.pos_t.size();
  out.pos_t.resize(off + total, pos_);
  out.pos_h.resize(off + total, pos_);
  out.pos_w.resize(off + total, pos_);
  text_pos_ += total;

  const std::uint32_t base = pos_;
  const std::uint32_t halo_lo = (base > 0u) ? (base - 1u) : 0u;
  const bool has_slices = (spec.num_slices() > 0u);
  const std::uint32_t canvas_h = has_slices ? (spec.rows * spec.slice_h) : std::max(spec.thumb_h, 1u);
  const std::uint32_t canvas_w = has_slices ? (spec.cols * spec.slice_w) : std::max(spec.thumb_w, 1u);

  std::size_t cur = off;
  // <image> halo_lo
  out.pos_h[cur] = halo_lo;
  out.pos_w[cur] = halo_lo;
  ++cur;

  // Thumbnail tokens
  if (spec.thumb_h > 0u && spec.thumb_w > 0u && spec.thumb_h * spec.thumb_w == spec.thumb_tokens) {
    for (std::uint32_t r = 0u; r < spec.thumb_h; ++r) {
      const std::uint32_t hc =
          (has_slices && spec.thumb_h > 1u)
              ? static_cast<std::uint32_t>(std::llround(
                    static_cast<double>(r) * static_cast<double>(canvas_h - 1u) /
                    static_cast<double>(spec.thumb_h - 1u)))
              : r;
      for (std::uint32_t c = 0u; c < spec.thumb_w; ++c) {
        const std::uint32_t wc =
            (has_slices && spec.thumb_w > 1u)
                ? static_cast<std::uint32_t>(std::llround(
                      static_cast<double>(c) * static_cast<double>(canvas_w - 1u) /
                      static_cast<double>(spec.thumb_w - 1u)))
                : c;
        out.pos_t[cur] = base;
        out.pos_h[cur] = base + hc;
        out.pos_w[cur] = base + wc;
        ++cur;
      }
    }
  } else {
    for (std::uint32_t i = 0u; i < spec.thumb_tokens; ++i) {
      out.pos_t[cur] = base + i;
      out.pos_h[cur] = base + i;
      out.pos_w[cur] = base + i;
      ++cur;
    }
  }

  // </image> halo_hi
  out.pos_h[cur] = base + canvas_h;
  out.pos_w[cur] = base + canvas_w;
  ++cur;

  // Optional HD slices
  if (has_slices) {
    for (std::uint32_t gr = 0u; gr < spec.rows; ++gr) {
      for (std::uint32_t gc = 0u; gc < spec.cols; ++gc) {
        const std::uint32_t h_off = gr * spec.slice_h;
        const std::uint32_t w_off = gc * spec.slice_w;
        // <slice>
        out.pos_h[cur] = base + h_off;
        out.pos_w[cur] = base + w_off;
        ++cur;
        for (std::uint32_t r = 0u; r < spec.slice_h; ++r) {
          for (std::uint32_t c = 0u; c < spec.slice_w; ++c) {
            out.pos_t[cur] = base;
            out.pos_h[cur] = base + h_off + r;
            out.pos_w[cur] = base + w_off + c;
            ++cur;
          }
        }
        // </slice>
        out.pos_h[cur] = base + h_off + (spec.slice_h > 0u ? spec.slice_h - 1u : 0u);
        out.pos_w[cur] = base + w_off + (spec.slice_w > 0u ? spec.slice_w - 1u : 0u);
        ++cur;
      }
      if (gr + 1u < spec.rows) {
        const std::uint32_t boundary_h = (gr + 1u) * spec.slice_h - 1u;
        for (std::uint32_t s = 0u; s < spec.row_sep_len; ++s) {
          out.pos_h[cur] = base + boundary_h;
          out.pos_w[cur] = base + canvas_w;
          ++cur;
        }
      }
    }
  }
  pos_ = base + std::max(canvas_h, canvas_w) + 1u;
}

// ── 2. Whisper-Medium 24L Streaming Audio Encoder ───────────────────────────

WhisperAudioEncoder::~WhisperAudioEncoder() { release(); }

void WhisperAudioEncoder::release() {
#if GLITTER_HAS_CUDA
  if (d_kv_slab_) {
    cudaFree(d_kv_slab_);
    d_kv_slab_ = nullptr;
  }
  if (d_work_slab_) {
    cudaFree(d_work_slab_);
    d_work_slab_ = nullptr;
  }
#endif
  loaded_ = false;
  cached_frames_ = 0u;
}

void WhisperAudioEncoder::compute_log_mel_16k(const float* pcm_16k, std::size_t num_samples,
                                              std::vector<float>& mel_out,
                                              std::uint32_t& t_mel_out) {
  constexpr int n_fft = 400;
  constexpr int hop = 160;
  constexpr int n_freqs = n_fft / 2 + 1;
  constexpr int n_mels = 80;
  if (num_samples == 0u) {
    mel_out.clear();
    t_mel_out = 0u;
    return;
  }

  // Reflect-pad n_fft/2 on both sides like torch.stft(center=True)
  const int pad = n_fft / 2;
  const std::size_t padded_len = num_samples + static_cast<std::size_t>(2 * pad);
  std::vector<float> sig(padded_len, 0.0f);
  for (int i = 0; i < pad; ++i) {
    const std::size_t src_i = std::min<std::size_t>(static_cast<std::size_t>(pad - i), num_samples - 1);
    sig[i] = pcm_16k[src_i];
  }
  std::memcpy(sig.data() + pad, pcm_16k, num_samples * sizeof(float));
  for (int i = 0; i < pad; ++i) {
    const std::size_t src_i =
        (num_samples > static_cast<std::size_t>(i + 1)) ? (num_samples - 2u - i) : 0u;
    sig[pad + num_samples + i] = pcm_16k[src_i];
  }

  static const std::array<float, n_fft> hann = []() {
    std::array<float, n_fft> w{};
    for (int i = 0; i < n_fft; ++i)
      w[i] = static_cast<float>(0.5 - 0.5 * std::cos(2.0 * kPi * i / n_fft));
    return w;
  }();

  const std::uint32_t n_frames = static_cast<std::uint32_t>(num_samples / hop);
  t_mel_out = n_frames;
  mel_out.assign(static_cast<std::size_t>(n_mels) * n_frames, 0.0f);
  const auto& fb = whisper_mel_filters();

  float max_log = -1e30f;
  float frame[n_fft];
  float mag2[n_freqs];
  for (std::uint32_t f = 0u; f < n_frames; ++f) {
    const std::size_t base = static_cast<std::size_t>(f) * hop;
    for (int n = 0; n < n_fft; ++n) frame[n] = sig[base + n] * hann[n];
    fft400_mag2(frame, mag2);
    for (int m = 0; m < n_mels; ++m) {
      float e = 0.0f;
      const float* fr = fb.data() + m * n_freqs;
      for (int k = 0; k < n_freqs; ++k) e += fr[k] * mag2[k];
      const float lv = std::log10(std::max(e, 1e-10f));
      mel_out[static_cast<std::size_t>(m) * n_frames + f] = lv;
      if (lv > max_log) max_log = lv;
    }
  }
  const float floor_v = max_log - 8.0f;
  for (float& v : mel_out) {
    v = (std::max(v, floor_v) + 4.0f) * 0.25f;
  }
}

bool WhisperAudioEncoder::load(const GlitFile& gf, const std::byte* payload_slab,
                               std::string* err_out) {
  release();
  if (!gf.find("apm.conv1.weight")) return true;

  auto req = [&](const std::string& name, const void*& dst) -> bool {
    dst = resolve_tensor_ptr(gf, payload_slab, name, err_out);
    return dst != nullptr;
  };
  bool ok = true;
  ok = ok && req("apm.conv1.weight", conv1_w_) && req("apm.conv1.bias", conv1_b_);
  ok = ok && req("apm.conv2.weight", conv2_w_) && req("apm.conv2.bias", conv2_b_);
  ok = ok && req("apm.embed_positions.weight", embed_pos_);
  ok = ok && req("apm.layer_norm.weight", final_ln_w_) && req("apm.layer_norm.bias", final_ln_b_);
  ok = ok && req("apm.proj.linear1.weight", proj1_w_) && req("apm.proj.linear1.bias", proj1_b_);
  ok = ok && req("apm.proj.linear2.weight", proj2_w_) && req("apm.proj.linear2.bias", proj2_b_);

  for (std::uint32_t l = 0u; ok && l < kNumLayers; ++l) {
    const std::string p = "apm.layers." + std::to_string(l) + ".";
    auto& lp = layers_[l];
    ok = ok && req(p + "self_attn_layer_norm.weight", lp.ln1_w) &&
         req(p + "self_attn_layer_norm.bias", lp.ln1_b) &&
         req(p + "self_attn.q_proj.weight", lp.q_w) && req(p + "self_attn.q_proj.bias", lp.q_b) &&
         req(p + "self_attn.k_proj.weight", lp.k_w) &&
         req(p + "self_attn.v_proj.weight", lp.v_w) && req(p + "self_attn.v_proj.bias", lp.v_b) &&
         req(p + "self_attn.out_proj.weight", lp.o_w) &&
         req(p + "self_attn.out_proj.bias", lp.o_b) &&
         req(p + "final_layer_norm.weight", lp.ln2_w) &&
         req(p + "final_layer_norm.bias", lp.ln2_b) &&
         req(p + "fc1.weight", lp.fc1_w) && req(p + "fc1.bias", lp.fc1_b) &&
         req(p + "fc2.weight", lp.fc2_w) && req(p + "fc2.bias", lp.fc2_b);
  }
  if (!ok) return false;

#if GLITTER_HAS_CUDA
  const std::size_t one_kv = align256(static_cast<std::size_t>(kMaxFrames) * kDModel * 2u);
  if (cudaMalloc(&d_kv_slab_, kNumLayers * 2u * one_kv) != cudaSuccess) {
    if (err_out) *err_out = "WhisperAudioEncoder cudaMalloc KV failed";
    return false;
  }
  auto* kp = static_cast<std::uint8_t*>(d_kv_slab_);
  for (std::uint32_t l = 0u; l < kNumLayers; ++l) {
    d_k_cache_[l] = kp + (2u * l) * one_kv;
    d_v_cache_[l] = kp + (2u * l + 1u) * one_kv;
  }

  constexpr std::uint32_t kMaxMel = kMaxFrames * 2u;
  std::size_t wb = 0;
  wb += align256(static_cast<std::size_t>(kNumMels) * kMaxMel * 2u);         // mel
  wb += align256(static_cast<std::size_t>(kDModel) * kMaxMel * 2u);          // conv1
  wb += align256(static_cast<std::size_t>(kDModel) * kMaxFrames * 2u) * 5u;  // conv2, h, n, q, ao
  wb += align256(static_cast<std::size_t>(kMaxFrames) * kFfnDim * 2u);       // ffn
  wb += align256(static_cast<std::size_t>(kMaxFrames) * kOutDim * 2u) * 2u;  // proj + pooled
  if (cudaMalloc(&d_work_slab_, wb) != cudaSuccess) {
    release();
    if (err_out) *err_out = "WhisperAudioEncoder cudaMalloc scratch failed";
    return false;
  }
  auto* wp = static_cast<std::uint8_t*>(d_work_slab_);
  std::size_t wo = 0;
  auto aw = [&](std::size_t n) -> void* {
    void* p = wp + wo;
    wo += align256(n);
    return p;
  };
  d_mel_bf16_ = aw(static_cast<std::size_t>(kNumMels) * kMaxMel * 2u);
  d_conv1_out_ = aw(static_cast<std::size_t>(kDModel) * kMaxMel * 2u);
  d_conv2_out_ = aw(static_cast<std::size_t>(kDModel) * kMaxFrames * 2u);
  d_hidden_ = aw(static_cast<std::size_t>(kMaxFrames) * kDModel * 2u);
  d_norm_ = aw(static_cast<std::size_t>(kMaxFrames) * kDModel * 2u);
  d_q_ = aw(static_cast<std::size_t>(kMaxFrames) * kDModel * 2u);
  d_attn_out_ = aw(static_cast<std::size_t>(kMaxFrames) * kDModel * 2u);
  d_ffn_ = aw(static_cast<std::size_t>(kMaxFrames) * kFfnDim * 2u);
  d_proj_ = aw(static_cast<std::size_t>(kMaxFrames) * kOutDim * 2u);
  d_pooled_ = aw(static_cast<std::size_t>(kMaxFrames) * kOutDim * 2u);
#endif
  loaded_ = true;
  return true;
}

bool WhisperAudioEncoder::encode_pcm_16k(const float* pcm_16k, std::size_t num_samples,
                                         bool streaming, const void*& d_out_bf16,
                                         std::uint32_t& out_tokens, void* stream,
                                         std::string* err_out) {
  d_out_bf16 = nullptr;
  out_tokens = 0u;
  if (!loaded_) {
    if (err_out) *err_out = "WhisperAudioEncoder not loaded";
    return false;
  }
#if !GLITTER_HAS_CUDA
  (void)pcm_16k;
  (void)num_samples;
  (void)streaming;
  (void)stream;
  if (err_out) *err_out = "WhisperAudioEncoder requires CUDA";
  return false;
#else
  std::vector<float> mel_f32;
  std::uint32_t t_mel = 0u;
  compute_log_mel_16k(pcm_16k, num_samples, mel_f32, t_mel);
  if (t_mel < 2u) return true;
  t_mel = std::min(t_mel, kMaxFrames * 2u);
  const std::uint32_t t_enc = (t_mel + 1u) / 2u;

  if (!streaming || cached_frames_ + t_enc > kMaxFrames) cached_frames_ = 0u;
  const std::uint32_t past = streaming ? cached_frames_ : 0u;
  const std::uint32_t total_kv = past + t_enc;
  const std::uint32_t chunk_sz = streaming ? 0u : kOfflineChunkFrames;

  std::vector<std::uint16_t> mel_bf16(static_cast<std::size_t>(kNumMels) * t_mel);
  for (std::size_t i = 0; i < mel_bf16.size(); ++i) mel_bf16[i] = f32_to_bf16(mel_f32[i]);

  auto s = static_cast<cudaStream_t>(stream);
  cudaMemcpyAsync(d_mel_bf16_, mel_bf16.data(), mel_bf16.size() * 2u, cudaMemcpyHostToDevice, s);

  // Conv1 (80->1024, stride=1) + GELU, Conv2 (1024->1024, stride=2) + GELU
  launch_whisper_conv1d_gelu(d_mel_bf16_, conv1_w_, conv1_b_, d_conv1_out_, kNumMels, kDModel,
                             t_mel, 1u, stream);
  launch_whisper_conv1d_gelu(d_conv1_out_, conv2_w_, conv2_b_, d_conv2_out_, kDModel, kDModel,
                             t_mel, 2u, stream);

  // Pure-GPU transpose `[1024, t_enc] -> [t_enc, 1024]` + `embed_positions[past..past+t_enc)`
  launch_whisper_transpose_pos_add_bf16(d_conv2_out_, embed_pos_, d_hidden_, t_enc, kDModel, past,
                                        kMaxFrames, stream);

  for (std::uint32_t l = 0u; l < kNumLayers; ++l) {
    const auto& lp = layers_[l];
    void* k_dst = static_cast<std::uint8_t*>(d_k_cache_[l]) +
                  static_cast<std::size_t>(past) * kDModel * 2u;
    void* v_dst = static_cast<std::uint8_t*>(d_v_cache_[l]) +
                  static_cast<std::size_t>(past) * kDModel * 2u;

    launch_layer_norm_bf16(d_hidden_, lp.ln1_w, lp.ln1_b, d_norm_, t_enc, kDModel, 1e-5f, stream);
    launch_bf16_linear(d_norm_, lp.q_w, d_q_, t_enc, kDModel, kDModel, stream);
    launch_bias_add_inplace_bf16(d_q_, lp.q_b, t_enc, kDModel, stream);
    launch_bf16_linear(d_norm_, lp.k_w, k_dst, t_enc, kDModel, kDModel, stream);
    launch_bf16_linear(d_norm_, lp.v_w, v_dst, t_enc, kDModel, kDModel, stream);
    launch_bias_add_inplace_bf16(v_dst, lp.v_b, t_enc, kDModel, stream);

    launch_full_mha_bf16(d_q_, d_k_cache_[l], d_v_cache_[l], d_attn_out_, t_enc, total_kv,
                         kNumHeads, kHeadDim, false, stream, chunk_sz);
    launch_bf16_linear(d_attn_out_, lp.o_w, d_q_, t_enc, kDModel, kDModel, stream);
    launch_bias_add_residual_bf16(d_q_, lp.o_b, d_hidden_, t_enc, kDModel, stream);

    launch_layer_norm_bf16(d_hidden_, lp.ln2_w, lp.ln2_b, d_norm_, t_enc, kDModel, 1e-5f, stream);
    launch_bf16_linear(d_norm_, lp.fc1_w, d_ffn_, t_enc, kFfnDim, kDModel, stream);
    launch_bias_gelu_bf16(d_ffn_, lp.fc1_b, t_enc, kFfnDim, false, stream);
    launch_bf16_linear(d_ffn_, lp.fc2_w, d_attn_out_, t_enc, kDModel, kFfnDim, stream);
    launch_bias_add_residual_bf16(d_attn_out_, lp.fc2_b, d_hidden_, t_enc, kDModel, stream);
  }

  launch_layer_norm_bf16(d_hidden_, final_ln_w_, final_ln_b_, d_norm_, t_enc, kDModel, 1e-5f,
                         stream);
  launch_bf16_linear(d_norm_, proj1_w_, d_proj_, t_enc, kOutDim, kDModel, stream);
  launch_bias_relu_bf16(d_proj_, proj1_b_, t_enc, kOutDim, stream);
  launch_bf16_linear(d_proj_, proj2_w_, d_pooled_, t_enc, kOutDim, kOutDim, stream);
  launch_bias_add_inplace_bf16(d_pooled_, proj2_b_, t_enc, kOutDim, stream);

  const std::uint32_t n_tok = t_enc / kPoolStep;
  if (n_tok > 0u) {
    launch_avg_pool1d_bf16(d_pooled_, d_proj_, t_enc, kOutDim, kPoolStep, stream);
    d_out_bf16 = d_proj_;
    out_tokens = n_tok;
  }
  if (streaming) cached_frames_ = total_kv;
  return true;
#endif
}

// ── 3. MiniCPMV4_7 27L SigLIP + Layer-6 Window vit_merger + Resampler ───────

MiniCpmVisionEncoder::~MiniCpmVisionEncoder() { release(); }

void MiniCpmVisionEncoder::release() {
#if GLITTER_HAS_CUDA
  if (d_hd_out_) {
    cudaFree(d_hd_out_);
    d_hd_out_ = nullptr;
    hd_out_bytes_ = 0;
  }
  if (d_work_slab_) {
    cudaFree(d_work_slab_);
    d_work_slab_ = nullptr;
    work_bytes_ = 0;
  }
#endif
  loaded_ = false;
}

bool MiniCpmVisionEncoder::load(const GlitFile& gf, const std::byte* payload_slab,
                                std::string* err_out) {
  release();
  if (!gf.find("vpm.embeddings.patch_embedding.weight")) return true;

  auto req = [&](const std::string& name, const void*& dst) -> bool {
    dst = resolve_tensor_ptr(gf, payload_slab, name, err_out);
    return dst != nullptr;
  };
  bool ok = true;
  ok = ok && req("vpm.embeddings.patch_embedding.weight", patch_w_) &&
       req("vpm.embeddings.patch_embedding.bias", patch_b_) &&
       req("vpm.embeddings.position_embedding.weight", pos_emb_) &&
       req("vpm.post_layernorm.weight", post_ln_w_) &&
       req("vpm.post_layernorm.bias", post_ln_b_);

  for (std::uint32_t l = 0u; ok && l < kNumLayers; ++l) {
    const std::string p = "vpm.encoder.layers." + std::to_string(l) + ".";
    auto& lp = layers_[l];
    ok = ok && req(p + "layer_norm1.weight", lp.ln1_w) && req(p + "layer_norm1.bias", lp.ln1_b) &&
         req(p + "self_attn.q_proj.weight", lp.q_w) && req(p + "self_attn.q_proj.bias", lp.q_b) &&
         req(p + "self_attn.k_proj.weight", lp.k_w) && req(p + "self_attn.k_proj.bias", lp.k_b) &&
         req(p + "self_attn.v_proj.weight", lp.v_w) && req(p + "self_attn.v_proj.bias", lp.v_b) &&
         req(p + "self_attn.out_proj.weight", lp.o_w) &&
         req(p + "self_attn.out_proj.bias", lp.o_b) &&
         req(p + "layer_norm2.weight", lp.ln2_w) && req(p + "layer_norm2.bias", lp.ln2_b) &&
         req(p + "mlp.fc1.weight", lp.fc1_w) && req(p + "mlp.fc1.bias", lp.fc1_b) &&
         req(p + "mlp.fc2.weight", lp.fc2_w) && req(p + "mlp.fc2.bias", lp.fc2_b);
  }

  ok = ok && req("vpm.vit_merger.pre_norm.weight", vm_pre_ln_w_) &&
       req("vpm.vit_merger.pre_norm.bias", vm_pre_ln_b_) &&
       req("vpm.vit_merger.linear_1.weight", vm_lin1_w_) &&
       req("vpm.vit_merger.linear_1.bias", vm_lin1_b_) &&
       req("vpm.vit_merger.linear_2.weight", vm_lin2_w_) &&
       req("vpm.vit_merger.linear_2.bias", vm_lin2_b_) &&
       req("vpm.vit_merger.layer_norm1.weight", vm_ln1_w_) &&
       req("vpm.vit_merger.layer_norm1.bias", vm_ln1_b_) &&
       req("vpm.vit_merger.self_attn.q_proj.weight", vm_q_w_) &&
       req("vpm.vit_merger.self_attn.q_proj.bias", vm_q_b_) &&
       req("vpm.vit_merger.self_attn.k_proj.weight", vm_k_w_) &&
       req("vpm.vit_merger.self_attn.k_proj.bias", vm_k_b_) &&
       req("vpm.vit_merger.self_attn.v_proj.weight", vm_v_w_) &&
       req("vpm.vit_merger.self_attn.v_proj.bias", vm_v_b_) &&
       req("vpm.vit_merger.self_attn.out_proj.weight", vm_o_w_) &&
       req("vpm.vit_merger.self_attn.out_proj.bias", vm_o_b_);

  ok = ok && req("resampler.mlp.0.pre_norm.weight", res_pre_ln_w_) &&
       req("resampler.mlp.0.pre_norm.bias", res_pre_ln_b_) &&
       req("resampler.mlp.0.linear_1.weight", res_lin1_w_) &&
       req("resampler.mlp.0.linear_1.bias", res_lin1_b_) &&
       req("resampler.mlp.0.linear_2.weight", res_lin2_w_) &&
       req("resampler.mlp.0.linear_2.bias", res_lin2_b_);

  if (!ok) return false;
  loaded_ = true;
  return true;
}

bool MiniCpmVisionEncoder::encode_rgb(const std::uint8_t* rgb, std::uint32_t width,
                                      std::uint32_t height, const void*& d_out_bf16,
                                      std::uint32_t& out_tokens, std::uint32_t& out_grid_h,
                                      std::uint32_t& out_grid_w, void* stream,
                                      std::string* err_out) {
  d_out_bf16 = nullptr;
  out_tokens = 0u;
  out_grid_h = 0u;
  out_grid_w = 0u;
  if (!loaded_) {
    if (err_out) *err_out = "MiniCpmVisionEncoder not loaded";
    return false;
  }
#if !GLITTER_HAS_CUDA
  (void)rgb;
  (void)width;
  (void)height;
  (void)stream;
  if (err_out) *err_out = "MiniCpmVisionEncoder requires CUDA";
  return false;
#else
  constexpr std::uint32_t kUnit = kPatchSize * 4u;  // 56
  const std::uint32_t dst_w = std::clamp(((width + kUnit / 2u) / kUnit) * kUnit, kUnit, 896u);
  const std::uint32_t dst_h = std::clamp(((height + kUnit / 2u) / kUnit) * kUnit, kUnit, 896u);
  const std::uint32_t ph = dst_h / kPatchSize;
  const std::uint32_t pw = dst_w / kPatchSize;
  const std::uint32_t n_patches = ph * pw;

  // Bilinear resize + SigLIP normalize `(px/255 - 0.5) / 0.5` into `[n_patches, 588]`
  constexpr std::uint32_t kPatchDim = 3u * kPatchSize * kPatchSize;  // 588
  std::vector<std::uint16_t> h_patches(static_cast<std::size_t>(n_patches) * kPatchDim);
  if (width == dst_w && height == dst_h) {
    for (std::uint32_t py = 0u; py < ph; ++py) {
      for (std::uint32_t px = 0u; px < pw; ++px) {
        std::uint16_t* dst =
            h_patches.data() + (static_cast<std::size_t>(py) * pw + px) * kPatchDim;
        for (std::uint32_t dy = 0u; dy < kPatchSize; ++dy) {
          const std::uint8_t* row =
              rgb + (static_cast<std::size_t>(py * kPatchSize + dy) * width + px * kPatchSize) * 3u;
          for (std::uint32_t dx = 0u; dx < kPatchSize; ++dx) {
            dst[(0u * kPatchSize + dy) * kPatchSize + dx] =
                f32_to_bf16((row[dx * 3u + 0u] / 255.0f - 0.5f) * 2.0f);
            dst[(1u * kPatchSize + dy) * kPatchSize + dx] =
                f32_to_bf16((row[dx * 3u + 1u] / 255.0f - 0.5f) * 2.0f);
            dst[(2u * kPatchSize + dy) * kPatchSize + dx] =
                f32_to_bf16((row[dx * 3u + 2u] / 255.0f - 0.5f) * 2.0f);
          }
        }
      }
    }
  } else {
    std::vector<std::uint8_t> resized;
    resize_rgb_bilinear(rgb, width, height, dst_w, dst_h, resized);
    for (std::uint32_t py = 0u; py < ph; ++py) {
      for (std::uint32_t px = 0u; px < pw; ++px) {
        std::uint16_t* dst =
            h_patches.data() + (static_cast<std::size_t>(py) * pw + px) * kPatchDim;
        for (std::uint32_t dy = 0u; dy < kPatchSize; ++dy) {
          const std::uint8_t* row = resized.data() +
                                    (static_cast<std::size_t>(py * kPatchSize + dy) * dst_w +
                                     px * kPatchSize) *
                                        3u;
          for (std::uint32_t dx = 0u; dx < kPatchSize; ++dx) {
            dst[(0u * kPatchSize + dy) * kPatchSize + dx] =
                f32_to_bf16((row[dx * 3u + 0u] / 255.0f - 0.5f) * 2.0f);
            dst[(1u * kPatchSize + dy) * kPatchSize + dx] =
                f32_to_bf16((row[dx * 3u + 1u] / 255.0f - 0.5f) * 2.0f);
            dst[(2u * kPatchSize + dy) * kPatchSize + dx] =
                f32_to_bf16((row[dx * 3u + 2u] / 255.0f - 0.5f) * 2.0f);
          }
        }
      }
    }
  }

  const std::uint32_t mh1 = ph / 2u, mw1 = pw / 2u, n_m1 = mh1 * mw1;
  const std::uint32_t mh2 = mh1 / 2u, mw2 = mw1 / 2u, n_m2 = mh2 * mw2;

  const std::size_t need =
      align256(static_cast<std::size_t>(n_patches) * kPatchDim * 2u) +
      align256(static_cast<std::size_t>(n_patches) * kHidden * 2u) * 8u +
      align256(static_cast<std::size_t>(n_patches) * kMlpDim * 2u) +
      align256(static_cast<std::size_t>(n_m1) * kMergerInter * 2u) +
      align256(static_cast<std::size_t>(n_m1) * 4u * kHidden * 2u) * 2u +
      align256(static_cast<std::size_t>(n_m2) * kOutDim * 2u);
  if (need > work_bytes_) {
    if (d_work_slab_) cudaFree(d_work_slab_);
    if (cudaMalloc(&d_work_slab_, need) != cudaSuccess) {
      work_bytes_ = 0;
      if (err_out) *err_out = "MiniCpmVisionEncoder cudaMalloc failed";
      return false;
    }
    work_bytes_ = need;
  }

  auto* wp = static_cast<std::uint8_t*>(d_work_slab_);
  std::size_t wo = 0;
  auto aw = [&](std::size_t n) -> void* {
    void* p = wp + wo;
    wo += align256(n);
    return p;
  };
  void* d_patches = aw(static_cast<std::size_t>(n_patches) * kPatchDim * 2u);
  void* d_h = aw(static_cast<std::size_t>(n_patches) * kHidden * 2u);
  void* d_n = aw(static_cast<std::size_t>(n_patches) * kHidden * 2u);
  void* d_q = aw(static_cast<std::size_t>(n_patches) * kHidden * 2u);
  void* d_k = aw(static_cast<std::size_t>(n_patches) * kHidden * 2u);
  void* d_v = aw(static_cast<std::size_t>(n_patches) * kHidden * 2u);
  void* d_ao = aw(static_cast<std::size_t>(n_patches) * kHidden * 2u);
  void* d_tmp = aw(static_cast<std::size_t>(n_patches) * kHidden * 2u);
  void* d_win_res = aw(static_cast<std::size_t>(n_patches) * kHidden * 2u);
  void* d_mlp = aw(static_cast<std::size_t>(n_patches) * kMlpDim * 2u);
  void* d_vm_inter = aw(static_cast<std::size_t>(n_m1) * kMergerInter * 2u);
  void* d_m4 = aw(static_cast<std::size_t>(n_m1) * 4u * kHidden * 2u);
  void* d_m4n = aw(static_cast<std::size_t>(n_m1) * 4u * kHidden * 2u);
  void* d_out = aw(static_cast<std::size_t>(n_m2) * kOutDim * 2u);

  auto s = static_cast<cudaStream_t>(stream);
  cudaMemcpyAsync(d_patches, h_patches.data(), h_patches.size() * 2u, cudaMemcpyHostToDevice, s);

  // Patch embedding + exact nearest-neighbor 70x70 position embedding (pure GPU, ZERO host sync!)
  launch_bf16_linear(d_patches, patch_w_, d_h, n_patches, kHidden, kPatchDim, stream);
  launch_bias_add_inplace_bf16(d_h, patch_b_, n_patches, kHidden, stream);
  launch_siglip_nearest_pos_embed_add_bf16(d_h, pos_emb_, ph, pw, kHidden, kPosSide, stream);

  auto run_full_attn = [&](void* x, std::uint32_t n_tok, const LayerPtrs& lp) {
    launch_layer_norm_bf16(x, lp.ln1_w, lp.ln1_b, d_n, n_tok, kHidden, 1e-6f, stream);
    launch_bf16_linear(d_n, lp.q_w, d_q, n_tok, kHidden, kHidden, stream);
    launch_bias_add_inplace_bf16(d_q, lp.q_b, n_tok, kHidden, stream);
    launch_bf16_linear(d_n, lp.k_w, d_k, n_tok, kHidden, kHidden, stream);
    launch_bias_add_inplace_bf16(d_k, lp.k_b, n_tok, kHidden, stream);
    launch_bf16_linear(d_n, lp.v_w, d_v, n_tok, kHidden, kHidden, stream);
    launch_bias_add_inplace_bf16(d_v, lp.v_b, n_tok, kHidden, stream);
    launch_full_mha_bf16(d_q, d_k, d_v, d_ao, n_tok, n_tok, kNumHeads, kHeadDim, false, stream, 0u);
    launch_bf16_linear(d_ao, lp.o_w, d_tmp, n_tok, kHidden, kHidden, stream);
    launch_bias_add_residual_bf16(d_tmp, lp.o_b, x, n_tok, kHidden, stream);
  };

  std::uint32_t cur_tok = n_patches;
  for (std::uint32_t l = 0u; l < kNumLayers; ++l) {
    const auto& lp = layers_[l];
    run_full_attn(d_h, cur_tok, lp);
    launch_layer_norm_bf16(d_h, lp.ln2_w, lp.ln2_b, d_n, cur_tok, kHidden, 1e-6f, stream);
    launch_bf16_linear(d_n, lp.fc1_w, d_mlp, cur_tok, kMlpDim, kHidden, stream);
    launch_bias_gelu_bf16(d_mlp, lp.fc1_b, cur_tok, kMlpDim, true, stream);
    launch_bf16_linear(d_mlp, lp.fc2_w, d_tmp, cur_tok, kHidden, kMlpDim, stream);
    launch_bias_add_residual_bf16(d_tmp, lp.fc2_b, d_h, cur_tok, kHidden, stream);

    // Exact upstream `MiniCPMV4_7ViTWindowAttentionMerger` applied AFTER layer index 6!
    if (l == kInsertLayer) {
      // 1. layer_norm1 + 2x2 window reorder on both normed & residual -> [n_m1 * 4, 1152]
      launch_layer_norm_bf16(d_h, vm_ln1_w_, vm_ln1_b_, d_n, n_patches, kHidden, 1e-6f, stream);
      launch_vit_window_2x2_reorder_bf16(d_n, d_tmp, ph, pw, kHidden, stream);
      launch_vit_window_2x2_reorder_bf16(d_h, d_win_res, ph, pw, kHidden, stream);

      // 2. Local 4-token window self-attention + residual
      launch_bf16_linear(d_tmp, vm_q_w_, d_q, n_patches, kHidden, kHidden, stream);
      launch_bias_add_inplace_bf16(d_q, vm_q_b_, n_patches, kHidden, stream);
      launch_bf16_linear(d_tmp, vm_k_w_, d_k, n_patches, kHidden, kHidden, stream);
      launch_bias_add_inplace_bf16(d_k, vm_k_b_, n_patches, kHidden, stream);
      launch_bf16_linear(d_tmp, vm_v_w_, d_v, n_patches, kHidden, kHidden, stream);
      launch_bias_add_inplace_bf16(d_v, vm_v_b_, n_patches, kHidden, stream);
      launch_vit_window4_mha_bf16(d_q, d_k, d_v, d_ao, n_m1, kNumHeads, kHeadDim, stream);
      launch_bf16_linear(d_ao, vm_o_w_, d_tmp, n_patches, kHidden, kHidden, stream);
      launch_bias_add_residual_bf16(d_tmp, vm_o_b_, d_win_res, n_patches, kHidden, stream);

      // 3. d_win_res IS already flat `[n_m1, 4608]` -> pre_norm -> lin1+gelu_tanh -> lin2 + mean_4!
      launch_layer_norm_bf16(d_win_res, vm_pre_ln_w_, vm_pre_ln_b_, d_m4n, n_m1, 4u * kHidden,
                             1e-6f, stream);
      launch_bf16_linear(d_m4n, vm_lin1_w_, d_vm_inter, n_m1, kMergerInter, 4u * kHidden, stream);
      launch_bias_gelu_bf16(d_vm_inter, vm_lin1_b_, n_m1, kMergerInter, true, stream);
      launch_bf16_linear(d_vm_inter, vm_lin2_w_, d_tmp, n_m1, kHidden, kMergerInter, stream);
      launch_vit_window4_mean_add_bf16(d_tmp, vm_lin2_b_, d_win_res, d_h, n_m1, kHidden, stream);
      cur_tok = n_m1;
    }
  }

  // Post LayerNorm + Resampler 2x2 merge (1152 -> 4608 -> 4608 -> 2048)
  launch_layer_norm_bf16(d_h, post_ln_w_, post_ln_b_, d_n, n_m1, kHidden, 1e-6f, stream);
  launch_spatial_merge_2x2_bf16(d_n, d_m4, mh1, mw1, kHidden, stream);
  launch_layer_norm_bf16(d_m4, res_pre_ln_w_, res_pre_ln_b_, d_m4n, n_m2, 4u * kHidden, 1e-6f,
                         stream);
  launch_bf16_linear(d_m4n, res_lin1_w_, d_m4, n_m2, 4u * kHidden, 4u * kHidden, stream);
  launch_bias_gelu_bf16(d_m4, res_lin1_b_, n_m2, 4u * kHidden, false, stream);
  launch_bf16_linear(d_m4, res_lin2_w_, d_out, n_m2, kOutDim, 4u * kHidden, stream);
  launch_bias_add_inplace_bf16(d_out, res_lin2_b_, n_m2, kOutDim, stream);

  d_out_bf16 = d_out;
  out_tokens = n_m2;
  out_grid_h = mh2;
  out_grid_w = mw2;
  return true;
#endif
}

bool MiniCpmVisionEncoder::encode_rgb_hd(const std::uint8_t* rgb, std::uint32_t width,
                                         std::uint32_t height, std::uint32_t max_slice_nums,
                                         const void*& d_out_bf16, std::uint32_t& total_tokens,
                                         CanvasImageSpec& spec_out, void* stream,
                                         std::string* err_out) {
  d_out_bf16 = nullptr;
  total_tokens = 0u;
  spec_out = CanvasImageSpec{};
  if (!loaded_) {
    if (err_out) *err_out = "MiniCpmVisionEncoder not loaded";
    return false;
  }
#if !GLITTER_HAS_CUDA
  (void)rgb;
  (void)width;
  (void)height;
  (void)max_slice_nums;
  (void)stream;
  if (err_out) *err_out = "MiniCpmVisionEncoder requires CUDA";
  return false;
#else
  auto sliced = minicpmv_slice_image_rgb(rgb, width, height, max_slice_nums, 448u, 56u);
  const std::uint32_t n_slices = static_cast<std::uint32_t>(sliced.slices_rgb.size());
  if (n_slices == 0u) {
    const void* d_vis = nullptr;
    std::uint32_t nt = 0, gh = 0, gw = 0;
    if (!encode_rgb(sliced.thumb_rgb.data(), sliced.thumb_w, sliced.thumb_h, d_vis, nt, gh, gw,
                    stream, err_out))
      return false;
    spec_out.thumb_tokens = nt;
    spec_out.thumb_h = gh;
    spec_out.thumb_w = gw;
    d_out_bf16 = d_vis;
    total_tokens = nt;
    return true;
  }

  // Estimate upper bound output tokens and grow persistent `d_hd_out_` slab if needed
  const std::uint32_t thumb_est = (sliced.thumb_h / 56u) * (sliced.thumb_w / 56u);
  const std::uint32_t slice_est = (sliced.slice_h / 56u) * (sliced.slice_w / 56u);
  const std::size_t need_bytes =
      align256(static_cast<std::size_t>(thumb_est + n_slices * slice_est) * kOutDim * 2u);
  if (need_bytes > hd_out_bytes_) {
    if (d_hd_out_) cudaFree(d_hd_out_);
    if (cudaMalloc(&d_hd_out_, need_bytes) != cudaSuccess) {
      hd_out_bytes_ = 0;
      if (err_out) *err_out = "MiniCpmVisionEncoder cudaMalloc HD output slab failed";
      return false;
    }
    hd_out_bytes_ = need_bytes;
  }

  auto s = static_cast<cudaStream_t>(stream);
  auto* dst = static_cast<std::uint8_t*>(d_hd_out_);
  std::size_t dst_off = 0;

  // 1. Encode thumbnail
  {
    const void* d_vis = nullptr;
    std::uint32_t nt = 0, gh = 0, gw = 0;
    if (!encode_rgb(sliced.thumb_rgb.data(), sliced.thumb_w, sliced.thumb_h, d_vis, nt, gh, gw,
                    stream, err_out))
      return false;
    const std::size_t nb = static_cast<std::size_t>(nt) * kOutDim * 2u;
    cudaMemcpyAsync(dst + dst_off, d_vis, nb, cudaMemcpyDeviceToDevice, s);
    dst_off += nb;
    spec_out.thumb_tokens = nt;
    spec_out.thumb_h = gh;
    spec_out.thumb_w = gw;
    total_tokens += nt;
  }
  // 2. Encode each HD slice
  spec_out.rows = sliced.grid_rows;
  spec_out.cols = sliced.grid_cols;
  for (std::uint32_t i = 0u; i < n_slices; ++i) {
    const void* d_vis = nullptr;
    std::uint32_t nt = 0, gh = 0, gw = 0;
    if (!encode_rgb(sliced.slices_rgb[i].data(), sliced.slice_w, sliced.slice_h, d_vis, nt, gh, gw,
                    stream, err_out))
      return false;
    const std::size_t nb = static_cast<std::size_t>(nt) * kOutDim * 2u;
    cudaMemcpyAsync(dst + dst_off, d_vis, nb, cudaMemcpyDeviceToDevice, s);
    dst_off += nb;
    spec_out.slice_tokens = nt;
    spec_out.slice_h = gh;
    spec_out.slice_w = gw;
    total_tokens += nt;
  }
  d_out_bf16 = d_hd_out_;
  return true;
#endif
}

// ── 4. MiniCPMTTS 20L Llama-768 Acoustic LM (CUDA-Graphed K=1!) ────────────

MiniCpmTtsHead::~MiniCpmTtsHead() { release(); }

void MiniCpmTtsHead::release() {
#if GLITTER_HAS_CUDA
  if (decode_graph_) {
    cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(decode_graph_));
    decode_graph_ = nullptr;
  }
  decode_graph_failed_ = false;
  decode_warmup_ = 0u;
  if (h_pinned_) {
    cudaFreeHost(h_pinned_);
    h_pinned_ = nullptr;
  }
  if (d_kv_slab_) {
    cudaFree(d_kv_slab_);
    d_kv_slab_ = nullptr;
  }
  if (d_work_slab_) {
    cudaFree(d_work_slab_);
    d_work_slab_ = nullptr;
  }
#endif
  loaded_ = false;
  kv_len_ = 0u;
}

bool MiniCpmTtsHead::load(const GlitFile& gf, const std::byte* payload_slab, std::string* err_out) {
  release();
  if (!gf.find("tts.emb_code.0.weight")) return true;

  auto req = [&](const std::string& name, const void*& dst) -> bool {
    dst = resolve_tensor_ptr(gf, payload_slab, name, err_out);
    return dst != nullptr;
  };
  bool ok = true;
  ok = ok && req("tts.emb_text.weight", emb_text_) && req("tts.emb_code.0.weight", emb_code_) &&
       req("tts.head_code.0.weight", head_code_) &&
       req("tts.projector_semantic.linear1.weight", proj_sem_1_w_) &&
       req("tts.projector_semantic.linear1.bias", proj_sem_1_b_) &&
       req("tts.projector_semantic.linear2.weight", proj_sem_2_w_) &&
       req("tts.projector_semantic.linear2.bias", proj_sem_2_b_) &&
       req("tts.model.norm.weight", final_norm_);

  // Optional zero-shot speaker voice-cloning projector (`tts.projector_spk.*`)
  if (gf.find("tts.projector_spk.linear1.weight")) {
    proj_spk_1_w_ = resolve_tensor_ptr(gf, payload_slab, "tts.projector_spk.linear1.weight", nullptr);
    proj_spk_1_b_ = resolve_tensor_ptr(gf, payload_slab, "tts.projector_spk.linear1.bias", nullptr);
    proj_spk_2_w_ = resolve_tensor_ptr(gf, payload_slab, "tts.projector_spk.linear2.weight", nullptr);
    proj_spk_2_b_ = resolve_tensor_ptr(gf, payload_slab, "tts.projector_spk.linear2.bias", nullptr);
  }

  for (std::uint32_t l = 0u; ok && l < kNumLayers; ++l) {
    const std::string p = "tts.model.layers." + std::to_string(l) + ".";
    auto& lp = layers_[l];
    ok = ok && req(p + "input_layernorm.weight", lp.in_norm) &&
         req(p + "self_attn.q_proj.weight", lp.q_w) &&
         req(p + "self_attn.k_proj.weight", lp.k_w) &&
         req(p + "self_attn.v_proj.weight", lp.v_w) &&
         req(p + "self_attn.o_proj.weight", lp.o_w) &&
         req(p + "post_attention_layernorm.weight", lp.post_norm) &&
         req(p + "mlp.gate_proj.weight", lp.gate_w) && req(p + "mlp.up_proj.weight", lp.up_w) &&
         req(p + "mlp.down_proj.weight", lp.down_w);
  }
  if (!ok) return false;

#if GLITTER_HAS_CUDA
  const std::size_t one_kv = align256(static_cast<std::size_t>(kMaxCtx) * kHidden * 2u);
  if (cudaMalloc(&d_kv_slab_, kNumLayers * 2u * one_kv) != cudaSuccess) {
    if (err_out) *err_out = "MiniCpmTtsHead cudaMalloc KV failed";
    return false;
  }
  auto* kp = static_cast<std::uint8_t*>(d_kv_slab_);
  for (std::uint32_t l = 0u; l < kNumLayers; ++l) {
    d_k_cache_[l] = kp + (2u * l) * one_kv;
    d_v_cache_[l] = kp + (2u * l + 1u) * one_kv;
  }
  if (cudaMalloc(&d_work_slab_, 32ull * 1024ull * 1024ull) != cudaSuccess ||
      cudaMallocHost(&h_pinned_, sizeof(TtsHostPinned)) != cudaSuccess) {
    release();
    if (err_out) *err_out = "MiniCpmTtsHead cudaMalloc scratch/pinned failed";
    return false;
  }
#endif
  loaded_ = true;
  return true;
}

bool MiniCpmTtsHead::generate_codes(const std::vector<std::uint32_t>& text_ids,
                                    const void* d_llm_hidden_bf16, std::uint32_t max_audio_tokens,
                                    float temperature, std::vector<std::uint32_t>& codes_out,
                                    void* stream, std::string* err_out,
                                    const void* d_spk_hidden_bf16, std::uint32_t n_spk_tokens,
                                    bool end_of_turn, std::uint32_t min_audio_tokens,
                                    std::uint32_t top_k, float top_p, float repetition_penalty) {
  codes_out.clear();
  if (!loaded_) {
    if (err_out) *err_out = "MiniCpmTtsHead not loaded";
    return false;
  }
#if !GLITTER_HAS_CUDA
  (void)text_ids;
  (void)d_llm_hidden_bf16;
  (void)max_audio_tokens;
  (void)temperature;
  (void)stream;
  (void)d_spk_hidden_bf16;
  (void)n_spk_tokens;
  (void)end_of_turn;
  (void)min_audio_tokens;
  (void)top_k;
  (void)top_p;
  (void)repetition_penalty;
  if (err_out) *err_out = "MiniCpmTtsHead requires CUDA";
  return false;
#else
  constexpr std::uint32_t kMaxBatch = 512u;
  const std::uint32_t extra_ctrl = end_of_turn ? 2u : 1u;  // [text_eos?] + audio_bos
  const std::uint32_t spk_n =
      (d_spk_hidden_bf16 != nullptr && proj_spk_1_w_ != nullptr)
          ? std::min(n_spk_tokens, 256u)
          : 0u;
  const std::uint32_t txt_n = std::min<std::uint32_t>(
      static_cast<std::uint32_t>(text_ids.size()), kMaxBatch - spk_n - extra_ctrl);
  const std::uint32_t total_cond = spk_n + txt_n + extra_ctrl;
  // Allow empty text on final turn flush when KV cache already has active chunks
  if ((txt_n == 0u && !(end_of_turn && kv_len_ > 0u)) ||
      kv_len_ + total_cond + max_audio_tokens >= kMaxCtx) {
    if (end_of_turn) reset();
    return true;
  }

  auto s = static_cast<cudaStream_t>(stream);
  auto* hp = static_cast<TtsHostPinned*>(h_pinned_);
  auto* wp = static_cast<std::uint8_t*>(d_work_slab_);
  std::size_t wo = 0;
  auto aw = [&](std::size_t n) -> void* {
    void* p = wp + wo;
    wo += align256(n);
    return p;
  };

  auto* d_toks = static_cast<std::uint32_t*>(aw(kMaxBatch * 4u));
  auto* d_dec_pos = static_cast<std::uint32_t*>(aw(64u));
  auto* d_out_tok = static_cast<std::uint32_t*>(aw(64u));
  void* d_h = aw(kMaxBatch * kHidden * 2u);
  void* d_sem = aw(kMaxBatch * kHidden * 2u);
  void* d_n = aw(kMaxBatch * kHidden * 2u);
  void* d_q = aw(kMaxBatch * kHidden * 2u);
  void* d_k1 = aw(kHidden * 2u);
  void* d_v1 = aw(kHidden * 2u);
  void* d_ao = aw(kMaxBatch * kHidden * 2u);
  void* d_tmp = aw(kMaxBatch * kHidden * 2u);
  void* d_g = aw(kMaxBatch * kInter * 2u);
  void* d_u = aw(kMaxBatch * kInter * 2u);
  void* d_act = aw(kMaxBatch * kInter * 2u);
  void* d_logits = aw(kNumAudioTokens * 2u);

  // 1. Build exact upstream conditioning sequence:
  //    `[spk_embeds | emb_text[ids] + L2Norm(proj_semantic(llm_hidden)) | text_eos | audio_bos]`
  std::size_t h_off = 0u;
  if (spk_n > 0u) {
    void* d_spk_dst = static_cast<std::uint8_t*>(d_h) + h_off;
    launch_bf16_linear(d_spk_hidden_bf16, proj_spk_1_w_, d_tmp, spk_n, kHidden, 2048u, stream);
    launch_bias_relu_bf16(d_tmp, proj_spk_1_b_, spk_n, kHidden, stream);
    launch_bf16_linear(d_tmp, proj_spk_2_w_, d_spk_dst, spk_n, kHidden, kHidden, stream);
    launch_bias_add_inplace_bf16(d_spk_dst, proj_spk_2_b_, spk_n, kHidden, stream);
    launch_l2_norm_rows_bf16(d_spk_dst, spk_n, kHidden, stream);
    h_off += static_cast<std::size_t>(spk_n) * kHidden * 2u;
  }

  std::vector<std::uint32_t> cond_ids(txt_n + extra_ctrl);
  if (txt_n > 0u) std::memcpy(cond_ids.data(), text_ids.data(), txt_n * 4u);
  if (end_of_turn) {
    cond_ids[txt_n] = kTextEosToken;
    cond_ids[txt_n + 1u] = kAudioBosToken;
  } else {
    cond_ids[txt_n] = kAudioBosToken;
  }

  void* d_txt_dst = static_cast<std::uint8_t*>(d_h) + h_off;
  cudaMemcpyAsync(d_toks, cond_ids.data(), cond_ids.size() * 4u, cudaMemcpyHostToDevice, s);
  launch_embed_gather(d_toks, emb_text_, d_txt_dst, txt_n + extra_ctrl, kHidden, kNumTextTokens,
                      stream);

  if (txt_n > 0u && d_llm_hidden_bf16 != nullptr) {
    launch_bf16_linear(d_llm_hidden_bf16, proj_sem_1_w_, d_tmp, txt_n, kHidden, 2048u, stream);
    launch_bias_relu_bf16(d_tmp, proj_sem_1_b_, txt_n, kHidden, stream);
    launch_bf16_linear(d_tmp, proj_sem_2_w_, d_sem, txt_n, kHidden, kHidden, stream);
    launch_bias_add_inplace_bf16(d_sem, proj_sem_2_b_, txt_n, kHidden, stream);
    launch_l2_norm_rows_bf16(d_sem, txt_n, kHidden, stream);
    launch_bf16_residual_add_inplace(d_txt_dst, d_sem, txt_n * kHidden, stream);
  }

  // 2. Prefill conditioning tokens into TTS KV cache
  {
    const std::uint32_t pos0 = kv_len_;
    const std::uint32_t new_kv = pos0 + total_cond;
    for (std::uint32_t l = 0u; l < kNumLayers; ++l) {
      const auto& lp = layers_[l];
      void* k_dst = static_cast<std::uint8_t*>(d_k_cache_[l]) +
                    static_cast<std::size_t>(pos0) * kHidden * 2u;
      void* v_dst = static_cast<std::uint8_t*>(d_v_cache_[l]) +
                    static_cast<std::size_t>(pos0) * kHidden * 2u;
      launch_rms_norm_plain_bf16(d_h, lp.in_norm, d_n, total_cond, kHidden, kRmsEps, stream);
      launch_bf16_linear(d_n, lp.q_w, d_q, total_cond, kHidden, kHidden, stream);
      launch_bf16_linear(d_n, lp.k_w, k_dst, total_cond, kHidden, kHidden, stream);
      launch_bf16_linear(d_n, lp.v_w, v_dst, total_cond, kHidden, kHidden, stream);
      launch_llama_rope_bf16(d_q, k_dst, pos0, total_cond, kNumHeads, kNumHeads, kHeadDim,
                             kRopeTheta, stream);
      launch_full_mha_bf16(d_q, d_k_cache_[l], d_v_cache_[l], d_ao, total_cond, new_kv, kNumHeads,
                           kHeadDim, true, stream, 0u);
      launch_bf16_linear(d_ao, lp.o_w, d_tmp, total_cond, kHidden, kHidden, stream);
      launch_bf16_residual_add_inplace(d_h, d_tmp, total_cond * kHidden, stream);

      launch_rms_norm_plain_bf16(d_h, lp.post_norm, d_n, total_cond, kHidden, kRmsEps, stream);
      launch_bf16_linear(d_n, lp.gate_w, d_g, total_cond, kInter, kHidden, stream);
      launch_bf16_linear(d_n, lp.up_w, d_u, total_cond, kInter, kHidden, stream);
      launch_swiglu_bf16(d_g, d_u, d_act, total_cond * kInter, stream);
      launch_bf16_linear(d_act, lp.down_w, d_tmp, total_cond, kHidden, kInter, stream);
      launch_bf16_residual_add_inplace(d_h, d_tmp, total_cond * kHidden, stream);
    }
    kv_len_ = new_kv;
    const void* last_h = static_cast<const std::uint8_t*>(d_h) +
                         static_cast<std::size_t>(total_cond - 1u) * kHidden * 2u;
    launch_rms_norm_plain_bf16(last_h, final_norm_, d_n, 1u, kHidden, kRmsEps, stream);
    launch_bf16_linear(d_n, head_code_, d_logits, 1u, kNumAudioTokens, kHidden, stream);
    launch_argmax_bf16_u32(d_logits, d_out_tok, kNumAudioTokens, stream);
  }

  // 3. CUDA-graphed K=1 acoustic decode step (all 20 layers + head + GPU argmax in ONE graph!)
  auto emit_k1_step = [&]() {
    launch_embed_gather(d_toks, emb_code_, d_h, 1u, kHidden, kNumAudioTokens, stream);
    for (std::uint32_t l = 0u; l < kNumLayers; ++l) {
      const auto& lp = layers_[l];
      launch_rms_norm_plain_bf16(d_h, lp.in_norm, d_n, 1u, kHidden, kRmsEps, stream);
      launch_bf16_linear(d_n, lp.q_w, d_q, 1u, kHidden, kHidden, stream);
      launch_bf16_linear(d_n, lp.k_w, d_k1, 1u, kHidden, kHidden, stream);
      launch_bf16_linear(d_n, lp.v_w, d_v1, 1u, kHidden, kHidden, stream);
      launch_tts_decode_rope_cache_bf16(d_q, d_k1, d_v1, d_k_cache_[l], d_v_cache_[l], d_dec_pos,
                                        kNumHeads, kHeadDim, kRopeTheta, stream);
      launch_tts_decode_mha_bf16(d_q, d_k_cache_[l], d_v_cache_[l], d_ao, d_dec_pos, kNumHeads,
                                 kHeadDim, stream);
      launch_bf16_linear(d_ao, lp.o_w, d_tmp, 1u, kHidden, kHidden, stream);
      launch_bf16_residual_add_inplace(d_h, d_tmp, kHidden, stream);

      launch_rms_norm_plain_bf16(d_h, lp.post_norm, d_n, 1u, kHidden, kRmsEps, stream);
      launch_bf16_linear(d_n, lp.gate_w, d_g, 1u, kInter, kHidden, stream);
      launch_bf16_linear(d_n, lp.up_w, d_u, 1u, kInter, kHidden, stream);
      launch_swiglu_bf16(d_g, d_u, d_act, kInter, stream);
      launch_bf16_linear(d_act, lp.down_w, d_tmp, 1u, kHidden, kInter, stream);
      launch_bf16_residual_add_inplace(d_h, d_tmp, kHidden, stream);
    }
    launch_rms_norm_plain_bf16(d_h, final_norm_, d_n, 1u, kHidden, kRmsEps, stream);
    launch_bf16_linear(d_n, head_code_, d_logits, 1u, kNumAudioTokens, kHidden, stream);
    launch_argmax_bf16_u32(d_logits, d_out_tok, kNumAudioTokens, stream);
  };

  std::vector<std::uint16_t> h_logits;
  std::mt19937 rng(static_cast<std::uint32_t>(0x9e3779b9u ^ (rng_step_++ * 2654435761u)));
  const bool greedy = (temperature <= 0.01f);
  if (!greedy) h_logits.resize(kNumAudioTokens);

  auto read_next_code = [&](std::uint32_t step) -> std::uint32_t {
    if (greedy && step >= min_audio_tokens) {
      cudaMemcpyAsync(&hp->out_tok, d_out_tok, 4u, cudaMemcpyDeviceToHost, s);
      cudaStreamSynchronize(s);
      return hp->out_tok;
    }
    if (h_logits.empty()) h_logits.resize(kNumAudioTokens);
    cudaMemcpyAsync(h_logits.data(), d_logits, kNumAudioTokens * 2u, cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);

    const float inv_t = (temperature > 0.01f) ? (1.0f / temperature) : 1.0f;
    std::vector<float> logits(kNumAudioTokens);
    for (std::uint32_t i = 0u; i < kNumAudioTokens; ++i) {
      logits[i] = bf16_to_f32(h_logits[i]) * inv_t;
    }

    // Match upstream `CustomRepetitionPenaltyLogitsProcessorRepeat(rep_pen, num_code, window=16)`
    if (step > 0u && repetition_penalty > 1.0001f && !recent_codes_.empty()) {
      const std::size_t win_start =
          (recent_codes_.size() > 16u) ? (recent_codes_.size() - 16u) : 0u;
      for (std::size_t j = win_start; j < recent_codes_.size(); ++j) {
        const std::uint32_t cid = recent_codes_[j];
        if (cid < kNumAudioTokens) {
          logits[cid] = (logits[cid] > 0.0f) ? (logits[cid] / repetition_penalty)
                                             : (logits[cid] * repetition_penalty);
        }
      }
    }

    // Block EOS during non-final streaming chunk (matching `min_new_tokens` in utils.py)
    if (step < min_audio_tokens) {
      logits[kAudioEosToken] = -1e30f;
    }

    if (greedy) {
      std::uint32_t best_i = 0u;
      float best_v = logits[0];
      for (std::uint32_t i = 1u; i < kNumAudioTokens; ++i) {
        if (logits[i] > best_v) {
          best_v = logits[i];
          best_i = i;
        }
      }
      return best_i;
    }

    // Upstream `gen_logits`: Top-K (20) + Top-P (0.7, min_tokens_to_keep=3)
    const std::uint32_t k_lim =
        (top_k > 0u && top_k < kNumAudioTokens) ? std::max(top_k, 3u) : kNumAudioTokens;
    std::vector<std::uint32_t> idx(kNumAudioTokens);
    for (std::uint32_t i = 0u; i < kNumAudioTokens; ++i) idx[i] = i;
    if (k_lim < kNumAudioTokens) {
      std::nth_element(idx.begin(), idx.begin() + k_lim, idx.end(),
                       [&](std::uint32_t a, std::uint32_t b) { return logits[a] > logits[b]; });
      idx.resize(k_lim);
    }
    std::sort(idx.begin(), idx.end(),
              [&](std::uint32_t a, std::uint32_t b) { return logits[a] > logits[b]; });

    const float max_v = logits[idx[0]];
    std::vector<double> probs(idx.size());
    double total = 0.0;
    for (std::size_t i = 0; i < idx.size(); ++i) {
      probs[i] = std::exp(static_cast<double>(logits[idx[i]] - max_v));
      total += probs[i];
    }
    std::size_t keep = idx.size();
    if (top_p > 0.0f && top_p < 0.9999f && total > 0.0) {
      double cum = 0.0;
      keep = 0u;
      for (std::size_t i = 0; i < idx.size(); ++i) {
        cum += probs[i] / total;
        ++keep;
        if (keep >= 3u && cum >= static_cast<double>(top_p)) break;
      }
    }
    double sum_keep = 0.0;
    for (std::size_t i = 0; i < keep; ++i) sum_keep += probs[i];
    std::uniform_real_distribution<double> u(0.0, sum_keep);
    double r = u(rng);
    for (std::size_t i = 0; i < keep; ++i) {
      r -= probs[i];
      if (r <= 0.0) return idx[i];
    }
    return idx[0];
  };

  static const bool allow_graphs = []() {
    const char* e = std::getenv("GLITTER_MINICPMO_CUDA_GRAPHS");
    return !(e && std::strcmp(e, "0") == 0);
  }();

  for (std::uint32_t step = 0u; step < max_audio_tokens; ++step) {
    const std::uint32_t next_code = read_next_code(step);
    if (next_code == kAudioEosToken) break;
    // Match `modeling_minicpmo.py:2451`: for non-final streaming chunks, do not return
    // the final un-fed token so `kv_len_` stays 100% synchronized with returned audio codes!
    if (!end_of_turn && step + 1u >= max_audio_tokens) break;
    codes_out.push_back(next_code);
    recent_codes_.push_back(next_code);
    if (step + 1u >= max_audio_tokens) break;

    hp->tok = next_code;
    hp->pos = kv_len_;
    ++kv_len_;
    cudaMemcpyAsync(d_toks, &hp->tok, 4u, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(d_dec_pos, &hp->pos, 4u, cudaMemcpyHostToDevice, s);

    if (allow_graphs && !decode_graph_failed_) {
      if (decode_graph_) {
        if (cudaGraphLaunch(static_cast<cudaGraphExec_t>(decode_graph_), s) != cudaSuccess) {
          (void)cudaGetLastError();
          decode_graph_failed_ = true;
          emit_k1_step();
        }
      } else if (decode_warmup_ < 1u) {
        ++decode_warmup_;
        emit_k1_step();
      } else {
        cudaGraph_t g = nullptr;
        if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
          emit_k1_step();
          if (cudaStreamEndCapture(s, &g) == cudaSuccess && g != nullptr) {
            cudaGraphExec_t exec = nullptr;
            if (cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0) == cudaSuccess) {
              decode_graph_ = exec;
              cudaGraphDestroy(g);
              cudaGraphLaunch(exec, s);
            } else {
              cudaGraphDestroy(g);
              decode_graph_failed_ = true;
              emit_k1_step();
            }
          } else {
            (void)cudaGetLastError();
            decode_graph_failed_ = true;
            emit_k1_step();
          }
        } else {
          (void)cudaGetLastError();
          decode_graph_failed_ = true;
          emit_k1_step();
        }
      }
    } else {
      emit_k1_step();
    }
  }
  if (end_of_turn) {
    reset();
  }
  return true;
#endif
}

// ── 5. Full-Duplex TDM Session State Machine ────────────────────────────────

bool FullDuplexSession::decide_speak(float logit_listen, float logit_speak, float speak_threshold,
                                     float& p_speak_out, float listen_prob_scale) noexcept {
  const float scale = std::max(listen_prob_scale, 1e-6f);
  const float diff = logit_speak - logit_listen - std::log(scale);
  p_speak_out = 1.0f / (1.0f + std::exp(-std::clamp(diff, -40.0f, 40.0f)));
  if (interrupted_) {
    speaking_ = false;
    return false;
  }
  if (remaining_force_listen_ > 0u) {
    --remaining_force_listen_;
    speaking_ = false;
    return false;
  }
  if (speaking_) return true;  // Locked speak while finishing current spoken turn
  const bool speak = (p_speak_out > speak_threshold);
  speaking_ = speak;
  return speak;
}

void FullDuplexSession::on_unit_complete(bool spoke, bool ended_turn) noexcept {
  ++unit_idx_;
  if (!spoke || ended_turn) speaking_ = false;
}

}  // namespace glitter::minicpmo
