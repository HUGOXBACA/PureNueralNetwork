#pragma once

#include <cstddef>
#include <vector>

#include "dnn/layer.hpp"

namespace dnn {

/// Base class for parameter-update rules (non-virtual interface).
///
/// An optimizer holds non-owning pointers to the parameters of a model. The
/// model must outlive the optimizer and its parameter addresses must stay
/// stable (true while layers remain owned by their `Sequential`, as layers are
/// heap-allocated and never removed).
///
/// `step()` increments the step counter before calling `update()`, so the first
/// update observes `step_count() == 1`.
class Optimizer {
   public:
    /// @throws std::invalid_argument if `parameters` is empty or contains null.
    explicit Optimizer(std::vector<Parameter*> parameters);
    virtual ~Optimizer() = default;

    Optimizer(const Optimizer&) = delete;
    Optimizer& operator=(const Optimizer&) = delete;
    Optimizer(Optimizer&&) = delete;
    Optimizer& operator=(Optimizer&&) = delete;

    /// Performs one optimisation step over all parameters.
    void step();

    /// Resets every parameter gradient to zero.
    void zero_grad() noexcept;

    /// Number of completed optimisation steps.
    [[nodiscard]] std::size_t step_count() const noexcept {
        return step_count_;
    }

   protected:
    [[nodiscard]] const std::vector<Parameter*>& parameters() const noexcept {
        return parameters_;
    }

   private:
    virtual void update() = 0;

    std::vector<Parameter*> parameters_;
    std::size_t step_count_ = 0;
};

/// Stochastic gradient descent with optional classical momentum and L2 decay.
///
/// velocity <- momentum * velocity + (grad + weight_decay * value)
/// value    <- value - learning_rate * velocity
class SGD final : public Optimizer {
   public:
    /// @throws std::invalid_argument for invalid hyperparameters.
    SGD(std::vector<Parameter*> parameters, Real learning_rate,
        Real momentum = 0.0F, Real weight_decay = 0.0F);

    [[nodiscard]] Real learning_rate() const noexcept { return learning_rate_; }
    [[nodiscard]] Real momentum() const noexcept { return momentum_; }
    [[nodiscard]] Real weight_decay() const noexcept { return weight_decay_; }

   private:
    void update() override;

    Real learning_rate_;
    Real momentum_;
    Real weight_decay_;
    std::vector<Matrix> velocity_;  // one buffer per parameter
};

/// Adam optimiser (Kingma & Ba, 2015) with optional coupled L2 decay.
///
/// grad <- grad + weight_decay * value
/// m    <- beta1 * m + (1 - beta1) * grad
/// v    <- beta2 * v + (1 - beta2) * grad^2
/// m_hat <- m / (1 - beta1^t),  v_hat <- v / (1 - beta2^t)
/// value <- value - learning_rate * m_hat / (sqrt(v_hat) + epsilon)
class Adam final : public Optimizer {
   public:
    /// @throws std::invalid_argument for invalid hyperparameters.
    Adam(std::vector<Parameter*> parameters, Real learning_rate = 1.0e-3F,
         Real beta1 = 0.9F, Real beta2 = 0.999F, Real epsilon = 1.0e-8F,
         Real weight_decay = 0.0F);

    [[nodiscard]] Real learning_rate() const noexcept { return learning_rate_; }
    [[nodiscard]] Real beta1() const noexcept { return beta1_; }
    [[nodiscard]] Real beta2() const noexcept { return beta2_; }
    [[nodiscard]] Real epsilon() const noexcept { return epsilon_; }
    [[nodiscard]] Real weight_decay() const noexcept { return weight_decay_; }

   private:
    void update() override;

    Real learning_rate_;
    Real beta1_;
    Real beta2_;
    Real epsilon_;
    Real weight_decay_;
    std::vector<Matrix> first_moment_;   // m
    std::vector<Matrix> second_moment_;  // v
};

}  // namespace dnn
