#include "dnn/layer.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace dnn {
namespace {

Index require_positive(Index value, const char* what) {
    if (value == 0) {
        throw std::invalid_argument(std::string("Dense: ") + what +
                                    " must be positive");
    }
    return value;
}

void require_grad_shape(const Matrix& cache, const Matrix& grad_output,
                        const char* op) {
    if (cache.empty()) {
        throw std::logic_error(std::string(op) +
                               "::backward: forward must be called first");
    }
    if (grad_output.rows() != cache.rows() ||
        grad_output.cols() != cache.cols()) {
        throw std::invalid_argument(std::string(op) +
                                    "::backward: grad_output shape mismatch (" +
                                    std::to_string(grad_output.rows()) + "x" +
                                    std::to_string(grad_output.cols()) +
                                    " vs " + std::to_string(cache.rows()) +
                                    "x" + std::to_string(cache.cols()) + ")");
    }
}

/// Numerically stable logistic sigmoid for a scalar.
Real sigmoid_scalar(Real x) noexcept {
    if (x >= 0.0F) {
        const Real z = std::exp(-x);
        return 1.0F / (1.0F + z);
    }
    const Real z = std::exp(x);
    return z / (1.0F + z);
}

}  // namespace

// ---------------------------------------------------------------------------
// Parameter
// ---------------------------------------------------------------------------

Parameter::Parameter(Index rows, Index cols, Real init)
    : value(rows, cols, init), grad(rows, cols, 0.0F) {}

void Parameter::zero_grad() noexcept {
    grad.fill(0.0F);
}

// ---------------------------------------------------------------------------
// Dense
// ---------------------------------------------------------------------------

Dense::Dense(Index in_features, Index out_features, Init init, Random& rng)
    : in_features_(require_positive(in_features, "in_features")),
      out_features_(require_positive(out_features, "out_features")),
      weights_(out_features_, in_features_),
      bias_(out_features_, 1) {
    initialize_weights(weights_.value, init, in_features_, out_features_, rng);
}

Dense::Dense(Matrix weights, Matrix bias)
    : in_features_(require_positive(weights.cols(), "weights.cols()")),
      out_features_(require_positive(weights.rows(), "weights.rows()")),
      weights_(out_features_, in_features_),
      bias_(out_features_, 1) {
    if (bias.rows() != out_features_ || bias.cols() != 1) {
        throw std::invalid_argument(
            "Dense: bias must have shape (out_features, 1)");
    }
    weights_.value = std::move(weights);
    bias_.value = std::move(bias);
}

Matrix Dense::forward(const Matrix& input) {
    if (input.cols() != in_features_) {
        throw std::invalid_argument("Dense::forward: expected input with " +
                                    std::to_string(in_features_) +
                                    " columns, got " +
                                    std::to_string(input.cols()));
    }
    input_ = input;
    Matrix output;
    matmul_bt(input, weights_.value, output);
    const Real* bias = bias_.value.data();
    for (Index n = 0; n < output.rows(); ++n) {
        Real* out_row = output.row(n);
        for (Index o = 0; o < out_features_; ++o) {
            out_row[o] += bias[o];
        }
    }
    return output;
}

Matrix Dense::backward(const Matrix& grad_output) {
    if (input_.empty()) {
        throw std::logic_error("Dense::backward: forward must be called first");
    }
    if (grad_output.rows() != input_.rows() ||
        grad_output.cols() != out_features_) {
        throw std::invalid_argument(
            "Dense::backward: grad_output shape mismatch (" +
            std::to_string(grad_output.rows()) + "x" +
            std::to_string(grad_output.cols()) + " vs " +
            std::to_string(input_.rows()) + "x" +
            std::to_string(out_features_) + ")");
    }

    Matrix grad_input;
    matmul(grad_output, weights_.value, grad_input);
    matmul_at(grad_output, input_, weights_.grad);

    Real* bias_grad = bias_.grad.data();
    std::fill(bias_grad, bias_grad + out_features_, 0.0F);
    for (Index n = 0; n < grad_output.rows(); ++n) {
        const Real* row = grad_output.row(n);
        for (Index o = 0; o < out_features_; ++o) {
            bias_grad[o] += row[o];
        }
    }
    return grad_input;
}

std::vector<Parameter*> Dense::parameters() {
    return {&weights_, &bias_};
}

std::string_view Dense::name() const noexcept {
    return "Dense";
}

// ---------------------------------------------------------------------------
// ReLU
// ---------------------------------------------------------------------------

Matrix ReLU::forward(const Matrix& input) {
    cache_ = input;
    Matrix output(input.rows(), input.cols());
    const Real* src = cache_.data();
    Real* dst = output.data();
    for (Index i = 0; i < output.size(); ++i) {
        dst[i] = src[i] > 0.0F ? src[i] : 0.0F;
    }
    return output;
}

Matrix ReLU::backward(const Matrix& grad_output) {
    require_grad_shape(cache_, grad_output, "ReLU");
    Matrix grad_input(grad_output.rows(), grad_output.cols());
    const Real* mask = cache_.data();
    const Real* go = grad_output.data();
    Real* gi = grad_input.data();
    for (Index i = 0; i < grad_input.size(); ++i) {
        gi[i] = mask[i] > 0.0F ? go[i] : 0.0F;
    }
    return grad_input;
}

std::string_view ReLU::name() const noexcept {
    return "ReLU";
}

// ---------------------------------------------------------------------------
// LeakyReLU
// ---------------------------------------------------------------------------

LeakyReLU::LeakyReLU(Real negative_slope) : negative_slope_(negative_slope) {
    if (!std::isfinite(negative_slope)) {
        throw std::invalid_argument("LeakyReLU: negative_slope must be finite");
    }
}

Matrix LeakyReLU::forward(const Matrix& input) {
    cache_ = input;
    Matrix output(input.rows(), input.cols());
    const Real* src = cache_.data();
    Real* dst = output.data();
    for (Index i = 0; i < output.size(); ++i) {
        dst[i] = src[i] > 0.0F ? src[i] : negative_slope_ * src[i];
    }
    return output;
}

Matrix LeakyReLU::backward(const Matrix& grad_output) {
    require_grad_shape(cache_, grad_output, "LeakyReLU");
    Matrix grad_input(grad_output.rows(), grad_output.cols());
    const Real* mask = cache_.data();
    const Real* go = grad_output.data();
    Real* gi = grad_input.data();
    for (Index i = 0; i < grad_input.size(); ++i) {
        gi[i] = mask[i] > 0.0F ? go[i] : negative_slope_ * go[i];
    }
    return grad_input;
}

std::string_view LeakyReLU::name() const noexcept {
    return "LeakyReLU";
}

// ---------------------------------------------------------------------------
// Sigmoid
// ---------------------------------------------------------------------------

Matrix Sigmoid::forward(const Matrix& input) {
    Matrix output(input.rows(), input.cols());
    const Real* src = input.data();
    Real* dst = output.data();
    for (Index i = 0; i < output.size(); ++i) {
        dst[i] = sigmoid_scalar(src[i]);
    }
    cache_ = output;
    return output;
}

Matrix Sigmoid::backward(const Matrix& grad_output) {
    require_grad_shape(cache_, grad_output, "Sigmoid");
    Matrix grad_input(grad_output.rows(), grad_output.cols());
    const Real* y = cache_.data();
    const Real* go = grad_output.data();
    Real* gi = grad_input.data();
    for (Index i = 0; i < grad_input.size(); ++i) {
        gi[i] = go[i] * y[i] * (1.0F - y[i]);
    }
    return grad_input;
}

std::string_view Sigmoid::name() const noexcept {
    return "Sigmoid";
}

// ---------------------------------------------------------------------------
// Tanh
// ---------------------------------------------------------------------------

Matrix Tanh::forward(const Matrix& input) {
    Matrix output(input.rows(), input.cols());
    const Real* src = input.data();
    Real* dst = output.data();
    for (Index i = 0; i < output.size(); ++i) {
        dst[i] = std::tanh(src[i]);
    }
    cache_ = output;
    return output;
}

Matrix Tanh::backward(const Matrix& grad_output) {
    require_grad_shape(cache_, grad_output, "Tanh");
    Matrix grad_input(grad_output.rows(), grad_output.cols());
    const Real* y = cache_.data();
    const Real* go = grad_output.data();
    Real* gi = grad_input.data();
    for (Index i = 0; i < grad_input.size(); ++i) {
        gi[i] = go[i] * (1.0F - y[i] * y[i]);
    }
    return grad_input;
}

std::string_view Tanh::name() const noexcept {
    return "Tanh";
}

}  // namespace dnn
