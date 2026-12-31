#include "dnn/initializer.hpp"

#include <cmath>
#include <stdexcept>

namespace dnn {

void initialize_weights(Matrix& weights, Init scheme, Index fan_in,
                        Index fan_out, Random& rng) {
    if (weights.empty()) {
        throw std::invalid_argument(
            "initialize_weights: weights must not be empty");
    }
    if (fan_in == 0 || fan_out == 0) {
        throw std::invalid_argument(
            "initialize_weights: fan counts must be positive");
    }

    const Real fan_sum = static_cast<Real>(fan_in + fan_out);
    Real* data = weights.data();
    const Index count = weights.size();

    switch (scheme) {
        case Init::XavierUniform: {
            const Real limit = std::sqrt(6.0F / fan_sum);
            for (Index i = 0; i < count; ++i) {
                data[i] = rng.uniform(-limit, limit);
            }
            return;
        }
        case Init::XavierNormal: {
            const Real stddev = std::sqrt(2.0F / fan_sum);
            for (Index i = 0; i < count; ++i) {
                data[i] = rng.normal(0.0F, stddev);
            }
            return;
        }
        case Init::HeUniform: {
            const Real limit = std::sqrt(6.0F / static_cast<Real>(fan_in));
            for (Index i = 0; i < count; ++i) {
                data[i] = rng.uniform(-limit, limit);
            }
            return;
        }
        case Init::HeNormal: {
            const Real stddev = std::sqrt(2.0F / static_cast<Real>(fan_in));
            for (Index i = 0; i < count; ++i) {
                data[i] = rng.normal(0.0F, stddev);
            }
            return;
        }
    }
    throw std::invalid_argument(
        "initialize_weights: unknown initialization scheme");
}

}  // namespace dnn
