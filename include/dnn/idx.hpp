#pragma once

#include <cstdint>
#include <filesystem>
#include <vector>

#include "dnn/matrix.hpp"
#include "dnn/types.hpp"

namespace dnn {

/// Loads an IDX3 image file (e.g. MNIST train-images-idx3-ubyte) into a matrix
/// of shape (count, rows * cols) with pixel values scaled to [0, 1].
/// @throws std::runtime_error on I/O errors or malformed files.
[[nodiscard]] Matrix load_idx_images(const std::filesystem::path& path);

/// Loads an IDX1 label file (e.g. MNIST train-labels-idx1-ubyte) into a vector
/// of class indices in [0, 255].
/// @throws std::runtime_error on I/O errors or malformed files.
[[nodiscard]] std::vector<std::uint8_t> load_idx_labels(
    const std::filesystem::path& path);

/// Converts integer class labels into a one-hot matrix (count x classes).
/// @throws std::invalid_argument if `labels` is empty, `classes` is zero, or a
///         label is outside [0, classes).
[[nodiscard]] Matrix one_hot(const std::vector<std::uint8_t>& labels,
                             Index classes);

}  // namespace dnn
