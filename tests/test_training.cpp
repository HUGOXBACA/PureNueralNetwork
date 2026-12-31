#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "dnn/layer.hpp"
#include "dnn/loss.hpp"
#include "dnn/network.hpp"
#include "dnn/optimizer.hpp"
#include "dnn/random.hpp"
#include "test_framework.hpp"

namespace {

using ParameterList = std::vector<dnn::Parameter*>;

float accuracy(dnn::Sequential& model, const dnn::Matrix& inputs,
               const dnn::Matrix& one_hot_targets) {
    const dnn::Matrix logits = model.forward(inputs);
    std::size_t correct = 0;
    for (dnn::Index n = 0; n < logits.rows(); ++n) {
        dnn::Index predicted = 0;
        dnn::Index actual = 0;
        for (dnn::Index c = 1; c < logits.cols(); ++c) {
            if (logits(n, c) > logits(n, predicted)) {
                predicted = c;
            }
            if (one_hot_targets(n, c) > one_hot_targets(n, actual)) {
                actual = c;
            }
        }
        if (predicted == actual) {
            ++correct;
        }
    }
    return static_cast<float>(correct) / static_cast<float>(logits.rows());
}

bool all_parameters_finite(dnn::Sequential& model) {
    for (dnn::Parameter* parameter : model.parameters()) {
        for (dnn::Index i = 0; i < parameter->value.size(); ++i) {
            if (!std::isfinite(parameter->value.data()[i])) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

DNN_TEST(OptimizerValidation) {
    dnn::Parameter parameter(2, 2, 1.0F);
    const ParameterList valid{&parameter};
    const ParameterList with_null{nullptr};

    DNN_CHECK_THROWS(dnn::SGD(ParameterList{}, 0.1F), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::SGD(with_null, 0.1F), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::SGD(valid, 0.0F), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::SGD(valid, -0.1F), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::SGD(valid, std::numeric_limits<float>::quiet_NaN()),
                     std::invalid_argument);
    DNN_CHECK_THROWS(dnn::SGD(valid, std::numeric_limits<float>::infinity()),
                     std::invalid_argument);
    DNN_CHECK_THROWS(dnn::SGD(valid, 0.1F, 1.0F), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::SGD(valid, 0.1F, -0.1F), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::SGD(valid, 0.1F, 0.0F, -1.0F), std::invalid_argument);

    DNN_CHECK_THROWS(dnn::Adam(ParameterList{}), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::Adam(with_null), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::Adam(valid, 0.0F), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::Adam(valid, 0.1F, 1.0F), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::Adam(valid, 0.1F, -0.1F), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::Adam(valid, 0.1F, 0.9F, 1.0F), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::Adam(valid, 0.1F, 0.9F, 0.999F, 0.0F),
                     std::invalid_argument);
    DNN_CHECK_THROWS(dnn::Adam(valid, 0.1F, 0.9F, 0.999F, 1.0e-8F, -0.1F),
                     std::invalid_argument);
}

DNN_TEST(SGDMinimisesQuadratic) {
    // Minimise f(w) = 0.5 * w^2 starting from w = 5: grad = w.
    dnn::Parameter parameter(1, 1, 5.0F);
    dnn::SGD optimizer({&parameter}, 0.1F);

    for (int step = 0; step < 100; ++step) {
        parameter.grad(0, 0) = parameter.value(0, 0);
        optimizer.step();
        optimizer.zero_grad();
    }

    // Exact fixed point of w <- w - 0.1 * w is w * 0.9^step.
    const float expected = 5.0F * static_cast<float>(std::pow(0.9, 100));
    DNN_CHECK_NEAR(parameter.value(0, 0), expected, 1e-5);
    DNN_CHECK_NEAR(parameter.grad(0, 0), 0.0F, 0.0);
    DNN_CHECK_EQ(optimizer.step_count(), 100U);
}

DNN_TEST(SGDMomentumAndWeightDecay) {
    {
        dnn::Parameter parameter(1, 1, 1.0F);
        dnn::SGD optimizer({&parameter}, 0.1F, /*momentum=*/0.5F);
        parameter.grad(0, 0) = 1.0F;
        optimizer.step();  // v = 1.0, w = 0.9
        parameter.grad(0, 0) = 1.0F;
        optimizer.step();  // v = 1.5, w = 0.75
        parameter.grad(0, 0) = 1.0F;
        optimizer.step();  // v = 1.75, w = 0.575
        DNN_CHECK_NEAR(parameter.value(0, 0), 0.575F, 1e-5);
    }
    {
        dnn::Parameter parameter(1, 1, 2.0F);
        dnn::SGD optimizer({&parameter}, 0.1F, 0.0F, /*weight_decay=*/0.5F);
        for (int step = 0; step < 10; ++step) {
            optimizer.step();  // zero gradient: pure decay by (1 - 0.05)
            optimizer.zero_grad();
        }
        const float expected = 2.0F * static_cast<float>(std::pow(0.95, 10));
        DNN_CHECK_NEAR(parameter.value(0, 0), expected, 1e-5);
    }
}

DNN_TEST(AdamFirstStepAndConvergence) {
    {
        // One hand-computed step: m_hat / (sqrt(v_hat) + eps) == sign(grad).
        dnn::Parameter parameter(1, 1, 1.0F);
        dnn::Adam optimizer({&parameter}, 0.1F);
        parameter.grad(0, 0) = 2.0F;
        optimizer.step();
        DNN_CHECK_NEAR(parameter.value(0, 0), 0.9F, 1e-5);
        DNN_CHECK_EQ(optimizer.step_count(), 1U);
    }
    {
        dnn::Parameter parameter(1, 1, 5.0F);
        dnn::Adam optimizer({&parameter}, 0.1F);
        for (int step = 0; step < 1000; ++step) {
            parameter.grad(0, 0) = parameter.value(0, 0);
            optimizer.step();
            optimizer.zero_grad();
        }
        DNN_CHECK(std::abs(parameter.value(0, 0)) < 1.0e-2F);
    }
}

DNN_TEST(XORConvergesWithAdam) {
    const dnn::Matrix inputs = dnn::Matrix::from_rows(
        {{0.0F, 0.0F}, {0.0F, 1.0F}, {1.0F, 0.0F}, {1.0F, 1.0F}});
    const dnn::Matrix targets =
        dnn::Matrix::from_rows({{0.0F}, {1.0F}, {1.0F}, {0.0F}});

    dnn::Random rng(42);
    dnn::Sequential model;
    model.add(std::make_unique<dnn::Dense>(2, 8, dnn::Init::XavierNormal, rng))
        .add(std::make_unique<dnn::Tanh>())
        .add(std::make_unique<dnn::Dense>(8, 8, dnn::Init::XavierNormal, rng))
        .add(std::make_unique<dnn::Tanh>())
        .add(std::make_unique<dnn::Dense>(8, 1, dnn::Init::XavierNormal, rng))
        .add(std::make_unique<dnn::Sigmoid>());

    dnn::MeanSquaredError loss;
    dnn::Adam optimizer(model.parameters(), 0.05F);

    float final_loss = 0.0F;
    for (int epoch = 0; epoch < 2000; ++epoch) {
        final_loss = loss.forward(model.forward(inputs), targets);
        model.zero_grad();
        static_cast<void>(model.backward(loss.backward()));
        optimizer.step();
    }
    DNN_CHECK(all_parameters_finite(model));
    DNN_CHECK(final_loss < 0.01F);

    const dnn::Matrix predictions = model.forward(inputs);
    DNN_CHECK(predictions(0, 0) < 0.1F);
    DNN_CHECK(predictions(1, 0) > 0.9F);
    DNN_CHECK(predictions(2, 0) > 0.9F);
    DNN_CHECK(predictions(3, 0) < 0.1F);
}

DNN_TEST(TwoGaussianClustersClassification) {
    constexpr dnn::Index kSamplesPerClass = 150;
    constexpr dnn::Index kClasses = 2;
    constexpr dnn::Index kFeatures = 2;
    const dnn::Index total = kSamplesPerClass * kClasses;

    dnn::Random data_rng(2024);
    dnn::Matrix inputs(total, kFeatures);
    dnn::Matrix targets(total, kClasses, 0.0F);
    for (dnn::Index n = 0; n < total; ++n) {
        const bool second = n >= kSamplesPerClass;
        const float center = second ? 2.0F : -2.0F;
        inputs(n, 0) = data_rng.normal(center, 0.7F);
        inputs(n, 1) = data_rng.normal(center, 0.7F);
        targets(n, second ? 1 : 0) = 1.0F;
    }

    dnn::Random rng(7);
    dnn::Sequential model;
    model
        .add(std::make_unique<dnn::Dense>(kFeatures, 24, dnn::Init::HeNormal,
                                          rng))
        .add(std::make_unique<dnn::ReLU>())
        .add(std::make_unique<dnn::Dense>(24, 24, dnn::Init::HeNormal, rng))
        .add(std::make_unique<dnn::ReLU>())
        .add(std::make_unique<dnn::Dense>(24, kClasses, dnn::Init::HeNormal,
                                          rng));

    dnn::CrossEntropyLoss loss;
    dnn::Adam optimizer(model.parameters(), 0.01F);

    std::vector<dnn::Index> indices(total);
    std::iota(indices.begin(), indices.end(), 0);
    constexpr dnn::Index kBatch = 32;

    float last_epoch_loss = 0.0F;
    for (int epoch = 0; epoch < 40; ++epoch) {
        rng.shuffle(indices);
        last_epoch_loss = 0.0F;
        for (dnn::Index start = 0; start < total; start += kBatch) {
            const dnn::Index batch = std::min(kBatch, total - start);
            dnn::Matrix batch_inputs(batch, kFeatures);
            dnn::Matrix batch_targets(batch, kClasses);
            for (dnn::Index b = 0; b < batch; ++b) {
                const dnn::Index source = indices[start + b];
                for (dnn::Index f = 0; f < kFeatures; ++f) {
                    batch_inputs(b, f) = inputs(source, f);
                }
                for (dnn::Index c = 0; c < kClasses; ++c) {
                    batch_targets(b, c) = targets(source, c);
                }
            }
            const float loss_value =
                loss.forward(model.forward(batch_inputs), batch_targets);
            last_epoch_loss += loss_value * static_cast<float>(batch);
            model.zero_grad();
            static_cast<void>(model.backward(loss.backward()));
            optimizer.step();
        }
        last_epoch_loss /= static_cast<float>(total);
    }

    DNN_CHECK(all_parameters_finite(model));
    DNN_CHECK(last_epoch_loss < 0.15F);
    DNN_CHECK(accuracy(model, inputs, targets) > 0.97F);
}

DNN_TEST(DeterministicInitialisationAndTraining) {
    const dnn::Matrix inputs = dnn::Matrix::from_rows(
        {{0.25F, -0.5F}, {0.5F, 0.25F}, {-0.25F, 0.75F}});
    const dnn::Matrix targets =
        dnn::Matrix::from_rows({{0.0F}, {1.0F}, {0.0F}});

    auto train = [&](std::uint64_t seed) {
        dnn::Random rng(seed);
        dnn::Sequential model;
        model.add(std::make_unique<dnn::Dense>(2, 5, dnn::Init::HeNormal, rng))
            .add(std::make_unique<dnn::Tanh>())
            .add(std::make_unique<dnn::Dense>(5, 1, dnn::Init::HeNormal, rng))
            .add(std::make_unique<dnn::Sigmoid>());
        dnn::MeanSquaredError loss;
        dnn::SGD optimizer(model.parameters(), 0.1F, 0.9F);
        for (int step = 0; step < 20; ++step) {
            static_cast<void>(loss.forward(model.forward(inputs), targets));
            model.zero_grad();
            static_cast<void>(model.backward(loss.backward()));
            optimizer.step();
        }
        return model;
    };

    dnn::Sequential first = train(1234);
    dnn::Sequential second = train(1234);
    dnn::Sequential other = train(4321);

    const auto first_params = first.parameters();
    const auto second_params = second.parameters();
    const auto other_params = other.parameters();
    DNN_REQUIRE(first_params.size() == second_params.size());
    DNN_REQUIRE(first_params.size() == other_params.size());
    bool identical = true;
    bool differs = false;
    for (std::size_t p = 0; p < first_params.size(); ++p) {
        identical = identical && dnn::all_close(first_params[p]->value,
                                                second_params[p]->value, 0.0F);
        differs = differs || !dnn::all_close(first_params[p]->value,
                                             other_params[p]->value, 0.0F);
    }
    DNN_CHECK(identical);
    DNN_CHECK(differs);

    // The trained predictive distributions match for identical seeds.
    DNN_CHECK(
        dnn::all_close(first.forward(inputs), second.forward(inputs), 0.0F));
}
