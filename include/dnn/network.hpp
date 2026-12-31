#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "dnn/layer.hpp"

namespace dnn {

/// Feed-forward neural network: an ordered stack of layers.
///
/// `forward` runs layers front to back; `backward` runs them back to front.
/// The network owns its layers and is move-only. It performs no hidden
/// gradient descent: training is an explicit loop of
/// forward -> loss -> backward -> optimizer step -> zero_grad.
class Sequential {
   public:
    Sequential() = default;
    Sequential(Sequential&&) noexcept = default;
    Sequential& operator=(Sequential&&) noexcept = default;
    Sequential(const Sequential&) = delete;
    Sequential& operator=(const Sequential&) = delete;

    /// Appends a layer and returns *this for chaining.
    /// @throws std::invalid_argument if `layer` is null.
    Sequential& add(std::unique_ptr<Layer> layer);

    /// Runs a forward pass through every layer in order.
    /// @throws std::logic_error if the network has no layers.
    [[nodiscard]] Matrix forward(const Matrix& input);

    /// Backpropagates dL/d(output) through every layer in reverse order.
    /// @throws std::logic_error if the network has no layers.
    [[nodiscard]] Matrix backward(const Matrix& grad_output);

    /// Collects trainable parameters from every layer, in layer order.
    [[nodiscard]] std::vector<Parameter*> parameters();

    /// Zeroes the gradients of every parameter.
    void zero_grad();

    [[nodiscard]] std::size_t layer_count() const noexcept {
        return layers_.size();
    }
    [[nodiscard]] bool empty() const noexcept { return layers_.empty(); }
    /// Total number of scalar parameters across all layers.
    [[nodiscard]] std::size_t parameter_count();

   private:
    std::vector<std::unique_ptr<Layer>> layers_;
};

}  // namespace dnn
