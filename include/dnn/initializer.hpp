#pragma once

#include "dnn/matrix.hpp"
#include "dnn/random.hpp"

namespace dnn {

/// Weight-initialization schemes.
enum class Init {
    XavierUniform,  ///< Glorot uniform on [-sqrt(6 / (fan_in + fan_out)),
                    ///< +...].
    XavierNormal,   ///< Glorot normal with stddev sqrt(2 / (fan_in + fan_out)).
    HeUniform,  ///< Kaiming uniform on [-sqrt(6 / fan_in), +sqrt(6 / fan_in)].
    HeNormal,   ///< Kaiming normal with stddev sqrt(2 / fan_in).
};

/// Fills `weights` in place according to `scheme`.
///
/// `fan_in` is the number of inputs feeding each neuron (weights.cols() for an
/// (out_features x in_features) matrix); `fan_out` is the number of neurons.
///
/// @throws std::invalid_argument if `weights` is empty, a fan count is zero,
///         or `scheme` is not a valid enumerator.
void initialize_weights(Matrix& weights, Init scheme, Index fan_in,
                        Index fan_out, Random& rng);

}  // namespace dnn
