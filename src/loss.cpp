#include "dnn/loss.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace dnn {
namespace {

void require_matching_shapes(const Matrix& predictions, const Matrix& targets,
                             const char* op) {
    if (predictions.rows() != targets.rows() ||
        predictions.cols() != targets.cols()) {
        throw std::invalid_argument(std::string(op) + ": shape mismatch (" +
                                    std::to_string(predictions.rows()) + "x" +
                                    std::to_string(predictions.cols()) +
                                    " vs " + std::to_string(targets.rows()) +
                                    "x" + std::to_string(targets.cols()) + ")");
    }
}

void prepare_grad(Matrix& grad, Index rows, Index cols) {
    if (grad.rows() != rows || grad.cols() != cols) {
        grad = Matrix(rows, cols);
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// MeanSquaredError
// ---------------------------------------------------------------------------

Real MeanSquaredError::forward(const Matrix& predictions,
                               const Matrix& targets) {
    require_matching_shapes(predictions, targets, "MeanSquaredError::forward");
    prepare_grad(grad_, predictions.rows(), predictions.cols());

    const Index count = predictions.size();
    const Real inv_count = 1.0F / static_cast<Real>(count);
    const Real grad_scale = 2.0F * inv_count;
    const Real* p = predictions.data();
    const Real* t = targets.data();
    Real* g = grad_.data();

    Real total = 0.0F;
    for (Index i = 0; i < count; ++i) {
        const Real diff = p[i] - t[i];
        total += diff * diff;
        g[i] = grad_scale * diff;
    }
    return total * inv_count;
}

const Matrix& MeanSquaredError::backward() const {
    if (grad_.empty()) {
        throw std::logic_error(
            "MeanSquaredError::backward: forward must be called first");
    }
    return grad_;
}

std::string_view MeanSquaredError::name() const noexcept {
    return "MeanSquaredError";
}

// ---------------------------------------------------------------------------
// CrossEntropyLoss
// ---------------------------------------------------------------------------

Real CrossEntropyLoss::forward(const Matrix& predictions,
                               const Matrix& targets) {
    require_matching_shapes(predictions, targets, "CrossEntropyLoss::forward");
    const Index batch = predictions.rows();
    const Index classes = predictions.cols();
    prepare_grad(grad_, batch, classes);

    const Real inv_batch = 1.0F / static_cast<Real>(batch);
    Real total_loss = 0.0F;

    for (Index n = 0; n < batch; ++n) {
        const Real* x = predictions.row(n);
        const Real* t = targets.row(n);
        Real* g = grad_.row(n);

        const Real max_logit = *std::max_element(x, x + classes);
        Real sum_exp = 0.0F;
        for (Index c = 0; c < classes; ++c) {
            g[c] = std::exp(x[c] - max_logit);
            sum_exp += g[c];
        }
        const Real log_sum_exp = std::log(sum_exp);
        const Real inv_sum_exp = 1.0F / sum_exp;

        Real row_loss = 0.0F;
        for (Index c = 0; c < classes; ++c) {
            const Real prob = g[c] * inv_sum_exp;
            const Real log_prob = x[c] - max_logit - log_sum_exp;
            row_loss -= t[c] * log_prob;
            g[c] = (prob - t[c]) * inv_batch;
        }
        total_loss += row_loss;
    }
    return total_loss * inv_batch;
}

const Matrix& CrossEntropyLoss::backward() const {
    if (grad_.empty()) {
        throw std::logic_error(
            "CrossEntropyLoss::backward: forward must be called first");
    }
    return grad_;
}

std::string_view CrossEntropyLoss::name() const noexcept {
    return "CrossEntropyLoss";
}

}  // namespace dnn
