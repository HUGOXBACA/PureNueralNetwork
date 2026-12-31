#pragma once

#include <string_view>

#include "dnn/matrix.hpp"

namespace dnn {

/// Abstract base class for training objectives.
///
/// `forward` computes the scalar mean loss for a batch and caches its gradient;
/// `backward` returns dL/d(predictions), which is fed to the network's backward
/// pass. Calling `backward` before `forward` is a logic error.
///
/// Losses are stateless with respect to parameters and are neither copyable nor
/// movable.
class Loss {
   public:
    virtual ~Loss() = default;

    Loss(const Loss&) = delete;
    Loss& operator=(const Loss&) = delete;
    Loss(Loss&&) = delete;
    Loss& operator=(Loss&&) = delete;

    /// Computes the mean loss over the batch and caches dL/d(predictions).
    [[nodiscard]] virtual Real forward(const Matrix& predictions,
                                       const Matrix& targets) = 0;

    /// Returns the cached gradient dL/d(predictions), valid until the next
    /// call to `forward`.
    [[nodiscard]] virtual const Matrix& backward() const = 0;

    /// Human-readable loss name (for diagnostics and tests).
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;

   protected:
    Loss() = default;
};

/// Mean squared error averaged over every element: mean((pred - target)^2).
class MeanSquaredError final : public Loss {
   public:
    /// @throws std::invalid_argument if the shapes differ.
    [[nodiscard]] Real forward(const Matrix& predictions,
                               const Matrix& targets) override;
    [[nodiscard]] const Matrix& backward() const override;
    [[nodiscard]] std::string_view name() const noexcept override;

   private:
    Matrix grad_;
};

/// Softmax cross-entropy over raw logits (no separate Softmax layer needed).
///
/// `predictions` holds unnormalised logits of shape (batch, classes).
/// `targets` has the same shape; rows are one-hot vectors for hard labels or
/// probability distributions for soft labels.
///
/// The forward pass is numerically stable (log-sum-exp with max subtraction),
/// and the gradient wrt the logits is (softmax(logits) - targets) / batch.
class CrossEntropyLoss final : public Loss {
   public:
    /// @throws std::invalid_argument if the shapes differ.
    [[nodiscard]] Real forward(const Matrix& predictions,
                               const Matrix& targets) override;
    [[nodiscard]] const Matrix& backward() const override;
    [[nodiscard]] std::string_view name() const noexcept override;

   private:
    Matrix grad_;
};

}  // namespace dnn
