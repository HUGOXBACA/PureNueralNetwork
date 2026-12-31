#include "dnn/random.hpp"

#include <algorithm>
#include <stdexcept>

namespace dnn {

Random::Random(std::uint64_t seed)
    : engine_(seed), unit_(0.0F, 1.0F), standard_normal_(0.0F, 1.0F) {}

Real Random::uniform(Real low, Real high) {
    if (!(low <= high)) {
        throw std::invalid_argument("Random::uniform: require low <= high");
    }
    return low + (high - low) * unit_(engine_);
}

Real Random::normal(Real mean, Real stddev) {
    if (!(stddev >= 0.0F)) {
        throw std::invalid_argument(
            "Random::normal: stddev must be non-negative");
    }
    return mean + stddev * standard_normal_(engine_);
}

void Random::shuffle(std::vector<Index>& values) {
    std::shuffle(values.begin(), values.end(), engine_);
}

}  // namespace dnn
