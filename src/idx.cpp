#include "dnn/idx.hpp"

#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace dnn {
namespace {

constexpr std::uint32_t kImageMagic = 2051U;  // 0x00000803
constexpr std::uint32_t kLabelMagic = 2049U;  // 0x00000801
constexpr std::size_t kImageHeaderBytes = 16;
constexpr std::size_t kLabelHeaderBytes = 8;

std::uint32_t read_u32_be(const std::uint8_t* p) noexcept {
    return (static_cast<std::uint32_t>(p[0]) << 24) |
           (static_cast<std::uint32_t>(p[1]) << 16) |
           (static_cast<std::uint32_t>(p[2]) << 8) |
           static_cast<std::uint32_t>(p[3]);
}

std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        throw std::runtime_error("IDX: failed to open '" + path.string() + "'");
    }
    const std::streampos end = file.tellg();
    if (end < 0) {
        throw std::runtime_error("IDX: failed to determine size of '" +
                                 path.string() + "'");
    }
    const auto size = static_cast<std::size_t>(end);
    file.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(size);
    if (size > 0 && !file.read(reinterpret_cast<char*>(bytes.data()),
                               static_cast<std::streamsize>(size))) {
        throw std::runtime_error("IDX: failed to read '" + path.string() + "'");
    }
    return bytes;
}

}  // namespace

Matrix load_idx_images(const std::filesystem::path& path) {
    const std::vector<std::uint8_t> bytes = read_file(path);
    if (bytes.size() < kImageHeaderBytes) {
        throw std::runtime_error("IDX images: file too short for header");
    }
    if (read_u32_be(bytes.data()) != kImageMagic) {
        throw std::runtime_error("IDX images: unexpected magic number");
    }
    const std::uint64_t count = read_u32_be(bytes.data() + 4);
    const std::uint64_t rows = read_u32_be(bytes.data() + 8);
    const std::uint64_t cols = read_u32_be(bytes.data() + 12);
    if (count == 0 || rows == 0 || cols == 0) {
        throw std::runtime_error(
            "IDX images: header contains a zero dimension");
    }
    // Guard the header arithmetic against overflow from malformed files.
    if (rows > std::numeric_limits<std::uint64_t>::max() / cols) {
        throw std::runtime_error("IDX images: image dimensions overflow");
    }
    const std::uint64_t image_pixels = rows * cols;
    if (count >
        (std::numeric_limits<std::uint64_t>::max() - kImageHeaderBytes) /
            image_pixels) {
        throw std::runtime_error("IDX images: image count overflows");
    }
    const std::uint64_t expected = kImageHeaderBytes + count * image_pixels;
    if (expected != static_cast<std::uint64_t>(bytes.size())) {
        throw std::runtime_error(
            "IDX images: payload size does not match header");
    }

    const std::size_t pixels_per_image = static_cast<std::size_t>(image_pixels);
    Matrix images(static_cast<Index>(count), pixels_per_image);
    constexpr Real kScale = 1.0F / 255.0F;
    const std::uint8_t* pixels = bytes.data() + kImageHeaderBytes;
    Real* dst = images.data();
    const std::size_t total_pixels =
        static_cast<std::size_t>(count) * pixels_per_image;
    for (std::size_t i = 0; i < total_pixels; ++i) {
        dst[i] = static_cast<Real>(pixels[i]) * kScale;
    }
    return images;
}

std::vector<std::uint8_t> load_idx_labels(const std::filesystem::path& path) {
    const std::vector<std::uint8_t> bytes = read_file(path);
    if (bytes.size() < kLabelHeaderBytes) {
        throw std::runtime_error("IDX labels: file too short for header");
    }
    if (read_u32_be(bytes.data()) != kLabelMagic) {
        throw std::runtime_error("IDX labels: unexpected magic number");
    }
    const std::uint64_t count = read_u32_be(bytes.data() + 4);
    if (kLabelHeaderBytes + count != static_cast<std::uint64_t>(bytes.size())) {
        throw std::runtime_error(
            "IDX labels: payload size does not match header");
    }
    return {bytes.begin() + static_cast<std::ptrdiff_t>(kLabelHeaderBytes),
            bytes.end()};
}

Matrix one_hot(const std::vector<std::uint8_t>& labels, Index classes) {
    if (labels.empty()) {
        throw std::invalid_argument("one_hot: labels must not be empty");
    }
    if (classes == 0) {
        throw std::invalid_argument("one_hot: classes must be positive");
    }
    Matrix result(labels.size(), classes, 0.0F);
    for (Index i = 0; i < labels.size(); ++i) {
        const Index label = static_cast<Index>(labels[i]);
        if (label >= classes) {
            throw std::invalid_argument(
                "one_hot: label " + std::to_string(label) +
                " is out of range for " + std::to_string(classes) + " classes");
        }
        result(i, label) = 1.0F;
    }
    return result;
}

}  // namespace dnn
