#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "dnn/types.hpp"

namespace dnn {

/// Deterministic pseudo-random generator owned by the caller.
///
/// The library never uses hidden global RNG state: callers pass an explicit
/// `Random` instance wherever randomness is required, which makes runs
/// reproducible and tests hermetic. Sequences are reproducible for a given
/// seed on a fixed standard-library implementation.
class Random {
   public:
    /// Seeds the underlying Mersenne Twister engine.
    explicit Random(std::uint64_t seed);

    /// Returns a uniformly distributed value in [low, high).
    /// @throws std::invalid_argument if low > high (or either is NaN).
    [[nodiscard]] Real uniform(Real low, Real high);

    /// Returns a normally distributed value with the given mean and stddev.
    /// @throws std::invalid_argument if stddev < 0 (or inputs are NaN).
    [[nodiscard]] Real normal(Real mean, Real stddev);

    /// Shuffles a vector of indices in place (Fisher-Yates via std::shuffle).
    void shuffle(std::vector<Index>& values);

   private:
    std::mt19937_64 engine_;
    std::uniform_real_distribution<Real> unit_;
    std::normal_distribution<Real> standard_normal_;
};

}  // namespace dnn
