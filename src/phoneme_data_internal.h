#pragma once

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#if !defined(_WIN32)
#include <sys/types.h>
#endif

namespace brosoundml::detail {

[[noreturn]] inline void fail(const std::string& where, const std::string& msg) {
    throw std::runtime_error("brosoundml: " + where + ": " + msg);
}

inline std::uint64_t remaining_file_bytes(std::FILE* f) {
#ifdef _WIN32
    const std::int64_t pos = _ftelli64(f);
    if (pos < 0 || _fseeki64(f, 0, SEEK_END) != 0) return 0;
    const std::int64_t end = _ftelli64(f);
    if (_fseeki64(f, pos, SEEK_SET) != 0) return 0;
#else
    const off_t pos = ftello(f);
    if (pos < 0 || fseeko(f, 0, SEEK_END) != 0) return 0;
    const off_t end = ftello(f);
    if (fseeko(f, pos, SEEK_SET) != 0) return 0;
#endif
    return (end > pos) ? static_cast<std::uint64_t>(end - pos) : 0;
}

// Frame count for an N-sample clip under the mel.h framing formula:
//   n_frames(N) = 1 + (N - win) / hop   (floor; 0 if N < win)
inline int framing_n_frames(int n_samples, int win_length, int hop_length) {
    if (win_length <= 0 || hop_length <= 0)
        fail("framing", "win_length and hop_length must be positive");
    if (n_samples < win_length) return 0;
    return 1 + (n_samples - win_length) / hop_length;
}

inline void w_u32(std::FILE* f, std::uint32_t v) {
    if (std::fwrite(&v, sizeof(v), 1, f) != 1)
        fail("write", "short write (u32)");
}

inline void w_i32(std::FILE* f, std::int32_t v) {
    if (std::fwrite(&v, sizeof(v), 1, f) != 1)
        fail("write", "short write (i32)");
}

inline std::uint32_t r_u32(std::FILE* f, const char* where) {
    std::uint32_t v = 0;
    if (std::fread(&v, sizeof(v), 1, f) != 1)
        fail(where, "unexpected EOF (u32)");
    return v;
}

inline std::int32_t r_i32(std::FILE* f, const char* where) {
    std::int32_t v = 0;
    if (std::fread(&v, sizeof(v), 1, f) != 1)
        fail(where, "unexpected EOF (i32)");
    return v;
}

}  // namespace brosoundml::detail
