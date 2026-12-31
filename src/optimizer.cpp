#include "dnn/optimizer.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace dnn {
namespace {

bool is_finite(Real value) noexcept {
    return std::isfinite(value);
}

std::vector<Matrix> make_zero_buffers(
    const std::vector<Parameter*>& parameters) {
    std::vector<Matrix> buffers;
    buffers.reserve(parameters.size());
    for (const Parameter* parameter : parameters) {
        buffers.emplace_back(parameter->value.rows(), parameter->value.cols(),
                             0.0F);
    }
    return buffers;
}

}  // namespace

// ---------------------------------------------------------------------------
// Optimizer
// ---------------------------------------------------------------------------

Optimizer::Optimizer(std::vector<Parameter*> parameters)
    : parameters_(std::move(parameters)) {
    if (parameters_.empty()) {
        throw std::invalid_argument(
            "Optimizer: at least one parameter is required");
    }
    for (const Parameter* parameter : parameters_) {
        if (parameter == nullptr) {
            throw std::invalid_argument(
                "Optimizer: parameters must not be null");
        }
    }
}

void Optimizer::step() {
    ++step_count_;
    update();
}

void Optimizer::zero_grad() noexcept {
    for (Parameter* parameter : parameters_) {
        parameter->zero_grad();
    }
}

// ---------------------------------------------------------------------------
// SGD
// ---------------------------------------------------------------------------

SGD::SGD(std::vector<Parameter*> parameters, Real learning_rate, Real momentum,
         Real weight_decay)
    : Optimizer(std::move(parameters)),
      learning_rate_(learning_rate),
      momentum_(momentum),
      weight_decay_(weight_decay) {
    if (!(learning_rate_ > 0.0F) || !is_finite(learning_rate_)) {
        throw std::invalid_argument(
            "SGD: learning_rate must be positive and finite");
    }
    if (!(momentum_ >= 0.0F && momentum_ < 1.0F)) {
        throw std::invalid_argument("SGD: momentum must be in [0, 1)");
    }
    if (!(weight_decay_ >= 0.0F) || !is_finite(weight_decay_)) {
        throw std::invalid_argument(
            "SGD: weight_decay must be non-negative and finite");
    }
    velocity_ = make_zero_buffers(this->parameters());
}

void SGD::update() {
    const auto& params = parameters();
    for (std::size_t p = 0; p < params.size(); ++p) {
        Real* value = params[p]->value.data();
        const Real* grad = params[p]->grad.data();
        Real* velocity = velocity_[p].data();
        const Index count = params[p]->value.size();
        for (Index i = 0; i < count; ++i) {
            Real g = grad[i];
            if (weight_decay_ > 0.0F) {
                g += weight_decay_ * value[i];
            }
            const Real v = momentum_ * velocity[i] + g;
            velocity[i] = v;
            value[i] -= learning_rate_ * v;
        }
    }
}

// ---------------------------------------------------------------------------
// Adam
// ---------------------------------------------------------------------------

Adam::Adam(std::vector<Parameter*> parameters, Real learning_rate, Real beta1,
           Real beta2, Real epsilon, Real weight_decay)
    : Optimizer(std::move(parameters)),
      learning_rate_(learning_rate),
      beta1_(beta1),
      beta2_(beta2),
      epsilon_(epsilon),
      weight_decay_(weight_decay) {
    if (!(learning_rate_ > 0.0F) || !is_finite(learning_rate_)) {
        throw std::invalid_argument(
            "Adam: learning_rate must be positive and finite");
    }
    if (!(beta1_ >= 0.0F && beta1_ < 1.0F)) {
        throw std::invalid_argument("Adam: beta1 must be in [0, 1)");
    }
    if (!(beta2_ >= 0.0F && beta2_ < 1.0F)) {
        throw std::invalid_argument("Adam: beta2 must be in [0, 1)");
    }
    if (!(epsilon_ > 0.0F) || !is_finite(epsilon_)) {
        throw std::invalid_argument(
            "Adam: epsilon must be positive and finite");
    }
    if (!(weight_decay_ >= 0.0F) || !is_finite(weight_decay_)) {
        throw std::invalid_argument(
            "Adam: weight_decay must be non-negative and finite");
    }
    first_moment_ = make_zero_buffers(this->parameters());
    second_moment_ = make_zero_buffers(this->parameters());
}

void Adam::update() {
    const auto& params = parameters();
    const double step = static_cast<double>(step_count());
    const Real bias_correction1 =
        static_cast<Real>(1.0 - std::pow(static_cast<double>(beta1_), step));
    const Real bias_correction2 =
        static_cast<Real>(1.0 - std::pow(static_cast<double>(beta2_), step));
    const Real inv_bc1 = 1.0F / bias_correction1;
    const Real inv_bc2 = 1.0F / bias_correction2;
    const Real one_minus_beta1 = 1.0F - beta1_;
    const Real one_minus_beta2 = 1.0F - beta2_;

    for (std::size_t p = 0; p < params.size(); ++p) {
        Real* value = params[p]->value.data();
        const Real* grad = params[p]->grad.data();
        Real* m = first_moment_[p].data();
        Real* v = second_moment_[p].data();
        const Index count = params[p]->value.size();
        for (Index i = 0; i < count; ++i) {
            Real g = grad[i];
            if (weight_decay_ > 0.0F) {
                g += weight_decay_ * value[i];
            }
            const Real mi = beta1_ * m[i] + one_minus_beta1 * g;
            const Real vi = beta2_ * v[i] + one_minus_beta2 * g * g;
            m[i] = mi;
            v[i] = vi;
            const Real m_hat = mi * inv_bc1;
            const Real v_hat = vi * inv_bc2;
            value[i] -= learning_rate_ * m_hat / (std::sqrt(v_hat) + epsilon_);
        }
    }
}

}  // namespace dnn
