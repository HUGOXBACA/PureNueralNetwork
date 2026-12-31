#pragma once

#include <string_view>
#include <vector>

#include "dnn/initializer.hpp"
#include "dnn/matrix.hpp"
#include "dnn/random.hpp"

namespace dnn {

/// A trainable tensor owned by a Layer: its value plus the gradient of the
/// loss with respect to that value.
struct Parameter {
    Matrix value;
    Matrix grad;

    /// Creates a parameter of shape (rows, cols) filled with `init` and a
    /// matching zero-initialised gradient buffer.
    Parameter(Index rows, Index cols, Real init = 0.0F);

    /// Zeroes `grad` without reallocating.
    void zero_grad() noexcept;
};

/// Abstract base class of every feed-forward layer.
///
/// Layers are stateful: `forward` caches whatever `backward` needs, so a
/// forward pass must precede its matching backward pass. A layer maps a batch
/// of row vectors (batch_size x features) to another batch of row vectors.
///
/// Layers are neither copyable nor movable; networks own them through
/// `std::unique_ptr<Layer>`.
class Layer {
   public:
    virtual ~Layer() = default;

    Layer(const Layer&) = delete;
    Layer& operator=(const Layer&) = delete;
    Layer(Layer&&) = delete;
    Layer& operator=(Layer&&) = delete;

    /// Computes the layer output for a non-empty batch of row vectors.
    [[nodiscard]] virtual Matrix forward(const Matrix& input) = 0;

    /// Given dL/d(output), returns dL/d(input) and accumulates the gradient of
    /// the loss with respect to every parameter into `parameters()`.
    [[nodiscard]] virtual Matrix backward(const Matrix& grad_output) = 0;

    /// Trainable parameters; stateless layers return an empty vector.
    [[nodiscard]] virtual std::vector<Parameter*> parameters() { return {}; }

    /// Human-readable layer name (for diagnostics and tests).
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;

   protected:
    Layer() = default;
};

/// Fully connected layer computing y = x * W^T + b for a batch of row vectors.
///
/// Weights are stored as (out_features x in_features) so that every output
/// neuron's weights are contiguous; bias is stored as (out_features x 1).
class Dense final : public Layer {
   public:
    /// Creates a Dense layer with weights drawn from `init` using `rng` and a
    /// zero-initialised bias.
    /// @throws std::invalid_argument if a feature count is zero.
    Dense(Index in_features, Index out_features, Init init, Random& rng);

    /// Creates a Dense layer from explicit weights (out_features x in_features)
    /// and bias (out_features x 1), e.g. for loading a checkpoint or tests.
    /// @throws std::invalid_argument if shapes are inconsistent.
    Dense(Matrix weights, Matrix bias);

    [[nodiscard]] Matrix forward(const Matrix& input) override;
    [[nodiscard]] Matrix backward(const Matrix& grad_output) override;
    [[nodiscard]] std::vector<Parameter*> parameters() override;
    [[nodiscard]] std::string_view name() const noexcept override;

    [[nodiscard]] Index in_features() const noexcept { return in_features_; }
    [[nodiscard]] Index out_features() const noexcept { return out_features_; }
    [[nodiscard]] const Matrix& weights() const noexcept {
        return weights_.value;
    }
    [[nodiscard]] const Matrix& bias() const noexcept { return bias_.value; }

   private:
    Index in_features_;
    Index out_features_;
    Parameter weights_;
    Parameter bias_;
    Matrix input_;  // cached from the most recent forward pass
};

/// Rectified linear unit: max(0, x).
class ReLU final : public Layer {
   public:
    [[nodiscard]] Matrix forward(const Matrix& input) override;
    [[nodiscard]] Matrix backward(const Matrix& grad_output) override;
    [[nodiscard]] std::string_view name() const noexcept override;

   private:
    Matrix cache_;  // input from the most recent forward pass
};

/// Leaky rectified linear unit: x if x > 0, else negative_slope * x.
class LeakyReLU final : public Layer {
   public:
    /// @throws std::invalid_argument if `negative_slope` is not finite.
    explicit LeakyReLU(Real negative_slope = 0.01F);

    [[nodiscard]] Matrix forward(const Matrix& input) override;
    [[nodiscard]] Matrix backward(const Matrix& grad_output) override;
    [[nodiscard]] std::string_view name() const noexcept override;

    [[nodiscard]] Real negative_slope() const noexcept {
        return negative_slope_;
    }

   private:
    Real negative_slope_;
    Matrix cache_;  // input from the most recent forward pass
};

/// Logistic sigmoid: 1 / (1 + exp(-x)), computed in a numerically stable way.
class Sigmoid final : public Layer {
   public:
    [[nodiscard]] Matrix forward(const Matrix& input) override;
    [[nodiscard]] Matrix backward(const Matrix& grad_output) override;
    [[nodiscard]] std::string_view name() const noexcept override;

   private:
    Matrix cache_;  // output activations from the most recent forward pass
};

/// Hyperbolic tangent.
class Tanh final : public Layer {
   public:
    [[nodiscard]] Matrix forward(const Matrix& input) override;
    [[nodiscard]] Matrix backward(const Matrix& grad_output) override;
    [[nodiscard]] std::string_view name() const noexcept override;

   private:
    Matrix cache_;  // output activations from the most recent forward pass
};

}  // namespace dnn
