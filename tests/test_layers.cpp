#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "dnn/layer.hpp"
#include "dnn/loss.hpp"
#include "dnn/network.hpp"
#include "dnn/optimizer.hpp"
#include "dnn/random.hpp"
#include "test_framework.hpp"

namespace {

dnn::Matrix random_matrix(dnn::Index rows, dnn::Index cols, dnn::Random& rng,
                          float low = -1.0F, float high = 1.0F) {
    dnn::Matrix m(rows, cols);
    for (dnn::Index i = 0; i < m.size(); ++i) {
        m.data()[i] = rng.uniform(low, high);
    }
    return m;
}

/// Central-difference derivative of the loss wrt one parameter element.
float numeric_gradient(dnn::Sequential& model, dnn::Parameter& parameter,
                       dnn::Index flat_index, dnn::Loss& loss,
                       const dnn::Matrix& inputs, const dnn::Matrix& targets,
                       float epsilon = 1.0e-3F) {
    float* data = parameter.value.data();
    const float original = data[flat_index];

    data[flat_index] = original + epsilon;
    const float loss_plus = loss.forward(model.forward(inputs), targets);
    data[flat_index] = original - epsilon;
    const float loss_minus = loss.forward(model.forward(inputs), targets);
    data[flat_index] = original;

    return (loss_plus - loss_minus) / (2.0F * epsilon);
}

/// Compares analytic gradients (from backward) with central differences for
/// every parameter element of the network.
void check_gradients(dnn::Sequential& model, dnn::Loss& loss,
                     const dnn::Matrix& inputs, const dnn::Matrix& targets,
                     float tolerance = 2.0e-2F) {
    static_cast<void>(loss.forward(model.forward(inputs), targets));
    model.zero_grad();
    static_cast<void>(model.backward(loss.backward()));

    for (dnn::Parameter* parameter : model.parameters()) {
        const dnn::Matrix analytic = parameter->grad;  // copy before perturbing
        for (dnn::Index i = 0; i < parameter->value.size(); ++i) {
            const float numeric =
                numeric_gradient(model, *parameter, i, loss, inputs, targets);
            const float expected = analytic.data()[i];
            const float diff = std::abs(expected - numeric);
            const float scale =
                std::max({std::abs(expected), std::abs(numeric), 1.0F});
            ++dnn::test::g_checks;
            if (diff > tolerance * scale) {
                std::ostringstream message;
                message << "gradient mismatch at flat index " << i
                        << ": analytic=" << expected << ", numeric=" << numeric;
                dnn::test::report_failure(__FILE__, __LINE__, message.str());
                return;
            }
        }
    }
}

dnn::Matrix one_hot_targets(std::initializer_list<dnn::Index> labels,
                            dnn::Index classes) {
    dnn::Matrix targets(labels.size(), classes, 0.0F);
    dnn::Index row = 0;
    for (const dnn::Index label : labels) {
        targets(row, label) = 1.0F;
        ++row;
    }
    return targets;
}

}  // namespace

DNN_TEST(DenseForwardAndBackwardByHand) {
    dnn::Dense dense(dnn::Matrix::from_rows({{1.0F, 2.0F}, {3.0F, 4.0F}}),
                     dnn::Matrix::from_rows({{0.5F}, {-0.5F}}));
    const dnn::Matrix x = dnn::Matrix::from_rows({{1.0F, 0.0F}, {0.0F, 1.0F}});

    // Row 0 = first column of W + b, row 1 = second column of W + b.
    const dnn::Matrix y = dense.forward(x);
    DNN_CHECK(dnn::all_close(
        y, dnn::Matrix::from_rows({{1.5F, 2.5F}, {2.5F, 3.5F}}), 1e-6F));

    const dnn::Matrix grad_out(2, 2, 1.0F);
    const dnn::Matrix grad_in = dense.backward(grad_out);
    DNN_CHECK(dnn::all_close(
        grad_in, dnn::Matrix::from_rows({{4.0F, 6.0F}, {4.0F, 6.0F}}), 1e-6F));

    const std::vector<dnn::Parameter*> params = dense.parameters();
    DNN_REQUIRE(params.size() == 2U);
    DNN_CHECK(dnn::all_close(
        params[0]->grad, dnn::Matrix::from_rows({{1.0F, 1.0F}, {1.0F, 1.0F}}),
        1e-6F));
    DNN_CHECK(dnn::all_close(params[1]->grad,
                             dnn::Matrix::from_rows({{2.0F}, {2.0F}}), 1e-6F));
    DNN_CHECK_EQ(dense.name(), std::string_view("Dense"));
    DNN_CHECK_EQ(dense.in_features(), 2U);
    DNN_CHECK_EQ(dense.out_features(), 2U);
}

DNN_TEST(DenseErrors) {
    dnn::Random rng(7);
    dnn::Dense dense(3, 2, dnn::Init::HeNormal, rng);

    DNN_CHECK_THROWS(dense.forward(dnn::Matrix(4, 5)), std::invalid_argument);
    DNN_CHECK_THROWS(dense.backward(dnn::Matrix(4, 2)), std::logic_error);

    static_cast<void>(dense.forward(dnn::Matrix(4, 3)));
    DNN_CHECK_THROWS(dense.backward(dnn::Matrix(4, 3)), std::invalid_argument);
    DNN_CHECK_THROWS(dense.backward(dnn::Matrix(3, 2)), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::Dense(0, 2, dnn::Init::HeNormal, rng),
                     std::invalid_argument);
    DNN_CHECK_THROWS(dnn::Dense(dnn::Matrix(2, 2), dnn::Matrix(3, 1)),
                     std::invalid_argument);
}

DNN_TEST(ActivationForwardAndBackwardByHand) {
    const dnn::Matrix x = dnn::Matrix::from_rows({{-2.0F, 0.5F}, {0.0F, 3.0F}});
    const dnn::Matrix ones(2, 2, 1.0F);

    dnn::ReLU relu;
    const dnn::Matrix relu_y = relu.forward(x);
    DNN_CHECK(dnn::all_close(
        relu_y, dnn::Matrix::from_rows({{0.0F, 0.5F}, {0.0F, 3.0F}}), 1e-6F));
    DNN_CHECK(dnn::all_close(
        relu.backward(ones),
        dnn::Matrix::from_rows({{0.0F, 1.0F}, {0.0F, 1.0F}}), 1e-6F));
    DNN_CHECK_THROWS(relu.backward(dnn::Matrix(3, 2)), std::invalid_argument);

    dnn::ReLU fresh_relu;
    DNN_CHECK_THROWS(fresh_relu.backward(ones), std::logic_error);

    dnn::LeakyReLU leaky(0.1F);
    DNN_CHECK(
        dnn::all_close(leaky.forward(dnn::Matrix::from_rows({{-2.0F, 0.5F}})),
                       dnn::Matrix::from_rows({{-0.2F, 0.5F}}), 1e-6F));
    DNN_CHECK(
        dnn::all_close(leaky.backward(dnn::Matrix::from_rows({{1.0F, 1.0F}})),
                       dnn::Matrix::from_rows({{0.1F, 1.0F}}), 1e-6F));
    DNN_CHECK_THROWS(dnn::LeakyReLU(std::numeric_limits<float>::quiet_NaN()),
                     std::invalid_argument);

    dnn::Sigmoid sigmoid;
    const dnn::Matrix sigmoid_y =
        sigmoid.forward(dnn::Matrix::from_rows({{0.0F, 1000.0F, -1000.0F}}));
    DNN_CHECK_NEAR(sigmoid_y(0, 0), 0.5F, 1e-6);
    DNN_CHECK_NEAR(sigmoid_y(0, 1), 1.0F, 1e-6);
    DNN_CHECK_NEAR(sigmoid_y(0, 2), 0.0F, 1e-6);
    DNN_CHECK(dnn::all_close(sigmoid.backward(dnn::Matrix(1, 3, 1.0F)),
                             dnn::Matrix::from_rows({{0.25F, 0.0F, 0.0F}}),
                             1e-6F));

    dnn::Tanh tanh_layer;
    const dnn::Matrix tanh_y =
        tanh_layer.forward(dnn::Matrix::from_rows({{0.0F, 1000.0F, -1000.0F}}));
    DNN_CHECK_NEAR(tanh_y(0, 0), 0.0F, 1e-6);
    DNN_CHECK_NEAR(tanh_y(0, 1), 1.0F, 1e-6);
    DNN_CHECK_NEAR(tanh_y(0, 2), -1.0F, 1e-6);
    DNN_CHECK(dnn::all_close(tanh_layer.backward(dnn::Matrix(1, 3, 2.0F)),
                             dnn::Matrix::from_rows({{2.0F, 0.0F, 0.0F}}),
                             1e-6F));
}

DNN_TEST(MeanSquaredErrorByHand) {
    dnn::MeanSquaredError mse;
    const dnn::Matrix predictions =
        dnn::Matrix::from_rows({{1.0F, 2.0F}, {3.0F, 4.0F}});
    const dnn::Matrix targets(2, 2, 0.0F);

    const float value = mse.forward(predictions, targets);
    DNN_CHECK_NEAR(value, 7.5, 1e-5);  // (1 + 4 + 9 + 16) / 4
    DNN_CHECK(dnn::all_close(
        mse.backward(), dnn::Matrix::from_rows({{0.5F, 1.0F}, {1.5F, 2.0F}}),
        1e-6F));
    DNN_CHECK_EQ(mse.name(), std::string_view("MeanSquaredError"));

    DNN_CHECK_THROWS(mse.forward(predictions, dnn::Matrix(2, 3)),
                     std::invalid_argument);
    dnn::MeanSquaredError fresh;
    DNN_CHECK_THROWS(fresh.backward(), std::logic_error);
}

DNN_TEST(CrossEntropyByHand) {
    dnn::CrossEntropyLoss loss;
    const dnn::Matrix logits = dnn::Matrix::from_rows({{1.0F, 2.0F, 3.0F}});
    const dnn::Matrix targets = one_hot_targets({2}, 3);

    const double e1 = std::exp(-1.0);
    const double e2 = std::exp(-2.0);
    const double expected_loss = std::log(1.0 + e1 + e2);
    DNN_CHECK_NEAR(loss.forward(logits, targets), expected_loss, 1e-5);

    const double sum = 1.0 + e1 + e2;
    DNN_CHECK_NEAR(loss.backward()(0, 0), e2 / sum, 1e-5);
    DNN_CHECK_NEAR(loss.backward()(0, 1), e1 / sum, 1e-5);
    DNN_CHECK_NEAR(loss.backward()(0, 2), (1.0 / sum) - 1.0, 1e-5);
    DNN_CHECK_NEAR(dnn::sum(loss.backward()), 0.0, 1e-5);
    DNN_CHECK_EQ(loss.name(), std::string_view("CrossEntropyLoss"));

    // Uniform logits with uniform soft targets: loss = log(2), gradient = 0.
    dnn::Matrix uniform_logits = dnn::Matrix::from_rows({{0.0F, 0.0F}});
    dnn::Matrix soft_targets = dnn::Matrix::from_rows({{0.5F, 0.5F}});
    DNN_CHECK_NEAR(loss.forward(uniform_logits, soft_targets), std::log(2.0),
                   1e-5);
    DNN_CHECK(dnn::all_close(loss.backward(), dnn::Matrix(1, 2, 0.0F), 1e-6F));

    DNN_CHECK_THROWS(loss.forward(logits, dnn::Matrix(1, 4)),
                     std::invalid_argument);
    dnn::CrossEntropyLoss fresh;
    DNN_CHECK_THROWS(fresh.backward(), std::logic_error);
}

DNN_TEST(CrossEntropyNumericallyStable) {
    dnn::CrossEntropyLoss loss;
    const dnn::Matrix correct =
        dnn::Matrix::from_rows({{1000.0F, 0.0F, -1000.0F}});
    const dnn::Matrix targets = one_hot_targets({0}, 3);

    const float low = loss.forward(correct, targets);
    DNN_CHECK(std::isfinite(low));
    DNN_CHECK_NEAR(low, 0.0, 1e-6);
    for (dnn::Index i = 0; i < loss.backward().size(); ++i) {
        DNN_CHECK(std::isfinite(loss.backward().data()[i]));
    }

    const dnn::Matrix wrong =
        dnn::Matrix::from_rows({{-1000.0F, 0.0F, 1000.0F}});
    const float high = loss.forward(wrong, targets);
    DNN_CHECK(std::isfinite(high));
    DNN_CHECK_NEAR(high, 2000.0, 1e-3);  // log-sum-exp dominance is exact
    for (dnn::Index i = 0; i < loss.backward().size(); ++i) {
        DNN_CHECK(std::isfinite(loss.backward().data()[i]));
    }
}

DNN_TEST(GradientCheckDenseWithMSE) {
    dnn::Random rng(11);
    dnn::Sequential model;
    model.add(std::make_unique<dnn::Dense>(4, 3, dnn::Init::HeNormal, rng));
    dnn::MeanSquaredError loss;
    const dnn::Matrix inputs = random_matrix(5, 4, rng);
    const dnn::Matrix targets = random_matrix(5, 3, rng);
    check_gradients(model, loss, inputs, targets);
}

DNN_TEST(GradientCheckMLPReLUCrossEntropy) {
    dnn::Random rng(21);
    dnn::Sequential model;
    model.add(std::make_unique<dnn::Dense>(3, 6, dnn::Init::HeNormal, rng))
        .add(std::make_unique<dnn::ReLU>())
        .add(std::make_unique<dnn::Dense>(6, 5, dnn::Init::HeNormal, rng))
        .add(std::make_unique<dnn::ReLU>())
        .add(std::make_unique<dnn::Dense>(5, 3, dnn::Init::HeNormal, rng));
    dnn::CrossEntropyLoss loss;
    const dnn::Matrix inputs = random_matrix(4, 3, rng);
    const dnn::Matrix targets = one_hot_targets({0, 2, 1, 1}, 3);
    check_gradients(model, loss, inputs, targets);
}

DNN_TEST(GradientCheckMLPTanhSigmoidMSE) {
    dnn::Random rng(31);
    dnn::Sequential model;
    model.add(std::make_unique<dnn::Dense>(2, 5, dnn::Init::XavierNormal, rng))
        .add(std::make_unique<dnn::Tanh>())
        .add(std::make_unique<dnn::Dense>(5, 4, dnn::Init::XavierNormal, rng))
        .add(std::make_unique<dnn::Tanh>())
        .add(std::make_unique<dnn::Dense>(4, 1, dnn::Init::XavierNormal, rng))
        .add(std::make_unique<dnn::Sigmoid>());
    dnn::MeanSquaredError loss;
    const dnn::Matrix inputs = random_matrix(6, 2, rng);
    const dnn::Matrix targets = dnn::Matrix::from_rows(
        {{1.0F}, {0.0F}, {1.0F}, {0.0F}, {1.0F}, {0.0F}});
    check_gradients(model, loss, inputs, targets);
}

DNN_TEST(GradientCheckMLPLeakyReLUCrossEntropy) {
    dnn::Random rng(41);
    dnn::Sequential model;
    model.add(std::make_unique<dnn::Dense>(4, 5, dnn::Init::XavierUniform, rng))
        .add(std::make_unique<dnn::LeakyReLU>(0.05F))
        .add(std::make_unique<dnn::Dense>(5, 4, dnn::Init::XavierUniform, rng))
        .add(std::make_unique<dnn::LeakyReLU>(0.05F))
        .add(std::make_unique<dnn::Dense>(4, 2, dnn::Init::HeUniform, rng));
    dnn::CrossEntropyLoss loss;
    const dnn::Matrix inputs = random_matrix(5, 4, rng);
    const dnn::Matrix targets = one_hot_targets({1, 0, 1, 0, 1}, 2);
    check_gradients(model, loss, inputs, targets);
}

DNN_TEST(SequentialStructureAndErrors) {
    static_assert(!std::is_copy_constructible_v<dnn::Sequential>);
    static_assert(!std::is_copy_assignable_v<dnn::Sequential>);
    static_assert(std::is_move_constructible_v<dnn::Sequential>);
    static_assert(std::is_move_assignable_v<dnn::Sequential>);
    static_assert(!std::is_copy_constructible_v<dnn::Dense>);
    static_assert(!std::is_copy_constructible_v<dnn::SGD>);

    dnn::Sequential empty;
    DNN_CHECK(empty.empty());
    DNN_CHECK_THROWS(empty.forward(dnn::Matrix(1, 2)), std::logic_error);
    DNN_CHECK_THROWS(empty.backward(dnn::Matrix(1, 2)), std::logic_error);
    DNN_CHECK_THROWS(empty.add(nullptr), std::invalid_argument);

    dnn::Random rng(51);
    dnn::Sequential model;
    model.add(std::make_unique<dnn::Dense>(4, 8, dnn::Init::HeNormal, rng))
        .add(std::make_unique<dnn::ReLU>())
        .add(std::make_unique<dnn::Dense>(8, 3, dnn::Init::HeNormal, rng));
    DNN_CHECK_EQ(model.layer_count(), 3U);
    DNN_CHECK(!model.empty());
    DNN_CHECK_EQ(model.parameters().size(), 4U);
    DNN_CHECK_EQ(model.parameter_count(), 4U * 8U + 8U + 8U * 3U + 3U);

    static_cast<void>(model.forward(dnn::Matrix(2, 4)));
    static_cast<void>(model.backward(dnn::Matrix(2, 3)));
    model.zero_grad();
    for (dnn::Parameter* parameter : model.parameters()) {
        DNN_CHECK_NEAR(dnn::sum(parameter->grad), 0.0, 1e-6);
    }

    // Moving a network preserves its layers and parameters.
    dnn::Sequential moved = std::move(model);
    DNN_CHECK(moved.layer_count() == 3U);
    DNN_CHECK(model.empty());
}
