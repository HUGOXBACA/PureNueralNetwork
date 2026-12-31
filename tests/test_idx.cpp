#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "dnn/idx.hpp"
#include "test_framework.hpp"

namespace {

void write_u32_be(std::ofstream& out, std::uint32_t value) {
    const char bytes[4] = {
        static_cast<char>((value >> 24) & 0xFFU),
        static_cast<char>((value >> 16) & 0xFFU),
        static_cast<char>((value >> 8) & 0xFFU),
        static_cast<char>(value & 0xFFU),
    };
    out.write(bytes, 4);
}

std::filesystem::path test_directory() {
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() / "dnn_idx_test";
    std::filesystem::create_directories(dir);
    return dir;
}

}  // namespace

DNN_TEST(IdxImagesRoundTrip) {
    const std::filesystem::path dir = test_directory();
    const std::filesystem::path path = dir / "images.idx3-ubyte";

    {
        std::ofstream out(path, std::ios::binary);
        write_u32_be(out, 2051U);
        write_u32_be(out, 2U);  // count
        write_u32_be(out, 2U);  // rows
        write_u32_be(out, 2U);  // cols
        const unsigned char pixels[8] = {0, 51, 102, 255, 10, 20, 30, 40};
        for (const unsigned char pixel : pixels) {
            out.put(static_cast<char>(pixel));
        }
    }

    const dnn::Matrix images = dnn::load_idx_images(path);
    DNN_CHECK_EQ(images.rows(), 2U);
    DNN_CHECK_EQ(images.cols(), 4U);
    DNN_CHECK_NEAR(images(0, 0), 0.0F, 1e-6);
    DNN_CHECK_NEAR(images(0, 1), 51.0F / 255.0F, 1e-6);
    DNN_CHECK_NEAR(images(0, 2), 102.0F / 255.0F, 1e-6);
    DNN_CHECK_NEAR(images(0, 3), 1.0F, 1e-6);
    DNN_CHECK_NEAR(images(1, 0), 10.0F / 255.0F, 1e-6);
    DNN_CHECK_NEAR(images(1, 3), 40.0F / 255.0F, 1e-6);

    std::filesystem::remove_all(dir);
}

DNN_TEST(IdxLabelsAndOneHot) {
    const std::filesystem::path dir = test_directory();
    const std::filesystem::path path = dir / "labels.idx1-ubyte";

    {
        std::ofstream out(path, std::ios::binary);
        write_u32_be(out, 2049U);
        write_u32_be(out, 3U);
        out.put(static_cast<char>(1));
        out.put(static_cast<char>(3));
        out.put(static_cast<char>(0));
    }

    const std::vector<std::uint8_t> labels = dnn::load_idx_labels(path);
    DNN_REQUIRE(labels.size() == 3U);
    DNN_CHECK_EQ(labels[0], 1U);
    DNN_CHECK_EQ(labels[1], 3U);
    DNN_CHECK_EQ(labels[2], 0U);

    const dnn::Matrix one_hot = dnn::one_hot(labels, 4);
    DNN_CHECK_EQ(one_hot.rows(), 3U);
    DNN_CHECK_EQ(one_hot.cols(), 4U);
    const dnn::Matrix expected =
        dnn::Matrix::from_rows({{0.0F, 1.0F, 0.0F, 0.0F},
                                {0.0F, 0.0F, 0.0F, 1.0F},
                                {1.0F, 0.0F, 0.0F, 0.0F}});
    DNN_CHECK(dnn::all_close(one_hot, expected, 0.0F));

    DNN_CHECK_THROWS(dnn::one_hot(std::vector<std::uint8_t>{5U}, 3U),
                     std::invalid_argument);
    DNN_CHECK_THROWS(dnn::one_hot(labels, 0U), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::one_hot(std::vector<std::uint8_t>{}, 3U),
                     std::invalid_argument);

    std::filesystem::remove_all(dir);
}

DNN_TEST(IdxMalformedFilesThrow) {
    const std::filesystem::path dir = test_directory();

    // Wrong magic number for images.
    const std::filesystem::path bad_magic = dir / "bad_magic.idx";
    {
        std::ofstream out(bad_magic, std::ios::binary);
        write_u32_be(out, 9999U);
        write_u32_be(out, 1U);
        write_u32_be(out, 1U);
        write_u32_be(out, 1U);
        out.put(static_cast<char>(0));
    }
    DNN_CHECK_THROWS(dnn::load_idx_images(bad_magic), std::runtime_error);

    // Truncated payload for images.
    const std::filesystem::path truncated = dir / "truncated.idx";
    {
        std::ofstream out(truncated, std::ios::binary);
        write_u32_be(out, 2051U);
        write_u32_be(out, 2U);
        write_u32_be(out, 2U);
        write_u32_be(out, 2U);  // claims 8 pixels, provides 2
        out.put(static_cast<char>(0));
        out.put(static_cast<char>(1));
    }
    DNN_CHECK_THROWS(dnn::load_idx_images(truncated), std::runtime_error);

    // Truncated label payload.
    const std::filesystem::path bad_labels = dir / "bad_labels.idx";
    {
        std::ofstream out(bad_labels, std::ios::binary);
        write_u32_be(out, 2049U);
        write_u32_be(out, 3U);
        out.put(static_cast<char>(1));
    }
    DNN_CHECK_THROWS(dnn::load_idx_labels(bad_labels), std::runtime_error);

    DNN_CHECK_THROWS(dnn::load_idx_images(dir / "does_not_exist.idx"),
                     std::runtime_error);

    std::filesystem::remove_all(dir);
}
