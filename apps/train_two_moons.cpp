// Trains a deep MLP on a synthetic two-moons dataset (no external data files).
//
// Demonstrates: mini-batch training with per-epoch shuffling, ReLU networks,
// softmax cross-entropy trained on raw logits, and train/test evaluation.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <vector>

#include "dnn/layer.hpp"
#include "dnn/loss.hpp"
#include "dnn/network.hpp"
#include "dnn/optimizer.hpp"
#include "dnn/random.hpp"

namespace {

constexpr float kPi = 3.14159265358979323846F;

struct Dataset {
    dnn::Matrix inputs;
    dnn::Matrix targets;
};

/// Generates interleaving upper/lower half-circles with Gaussian noise.
Dataset make_two_moons(dnn::Index samples_per_class, float noise,
                       dnn::Random& rng) {
    const dnn::Index total = samples_per_class * 2;
    dnn::Matrix inputs(total, 2);
    dnn::Matrix targets(total, 2, 0.0F);
    for (dnn::Index i = 0; i < total; ++i) {
        const float theta = rng.uniform(0.0F, kPi);
        float x = 0.0F;
        float y = 0.0F;
        if (i < samples_per_class) {
            x = std::cos(theta);
            y = std::sin(theta);
            targets(i, 0) = 1.0F;
        } else {
            x = 1.0F - std::cos(theta);
            y = 0.5F - std::sin(theta);
            targets(i, 1) = 1.0F;
        }
        inputs(i, 0) = x + rng.normal(0.0F, noise);
        inputs(i, 1) = y + rng.normal(0.0F, noise);
    }
    return Dataset{std::move(inputs), std::move(targets)};
}

/// Copies the selected rows of `source` into a new matrix.
dnn::Matrix gather_rows(const dnn::Matrix& source,
                        const std::vector<dnn::Index>& rows, dnn::Index begin,
                        dnn::Index count) {
    dnn::Matrix out(count, source.cols());
    for (dnn::Index r = 0; r < count; ++r) {
        const dnn::Index src = rows[begin + r];
        for (dnn::Index c = 0; c < source.cols(); ++c) {
            out(r, c) = source(src, c);
        }
    }
    return out;
}

float accuracy(dnn::Sequential& model, const Dataset& data) {
    const dnn::Matrix logits = model.forward(data.inputs);
    dnn::Index correct = 0;
    for (dnn::Index n = 0; n < logits.rows(); ++n) {
        const std::size_t predicted = (logits(n, 1) > logits(n, 0)) ? 1U : 0U;
        const std::size_t actual = (data.targets(n, 1) > 0.5F) ? 1U : 0U;
        correct += (predicted == actual) ? 1U : 0U;
    }
    return static_cast<float>(correct) / static_cast<float>(logits.rows());
}

}  // namespace

int main() {
    using dnn::Adam;
    using dnn::CrossEntropyLoss;
    using dnn::Dense;
    using dnn::Init;
    using dnn::Random;
    using dnn::ReLU;
    using dnn::Sequential;

    Random data_rng(2024);
    Random train_rng(7);

    constexpr dnn::Index kTrainPerClass = 240;
    constexpr dnn::Index kTestPerClass = 80;
    const Dataset train = make_two_moons(kTrainPerClass, 0.1F, data_rng);
    const Dataset test = make_two_moons(kTestPerClass, 0.1F, data_rng);

    Sequential model;
    model.add(std::make_unique<Dense>(2, 32, Init::HeNormal, train_rng))
        .add(std::make_unique<ReLU>())
        .add(std::make_unique<Dense>(32, 32, Init::HeNormal, train_rng))
        .add(std::make_unique<ReLU>())
        .add(std::make_unique<Dense>(32, 2, Init::HeNormal, train_rng));

    CrossEntropyLoss loss;
    Adam optimizer(model.parameters(), 0.01F);

    constexpr int kEpochs = 150;
    constexpr dnn::Index kBatchSize = 32;
    const dnn::Index train_size = train.inputs.rows();

    std::vector<dnn::Index> order(train_size);
    std::iota(order.begin(), order.end(), 0);
    std::vector<dnn::Index> all_rows(train_size);
    std::iota(all_rows.begin(), all_rows.end(), 0);

    std::cout << "Two moons MLP: 2 -> 32 (relu) -> 32 (relu) -> 2, "
              << model.parameter_count() << " parameters\n";
    std::cout << "train: " << train_size
              << " samples, test: " << test.inputs.rows() << " samples\n\n";
    std::cout << "epoch | train loss | train acc | test acc\n";
    std::cout << "------+------------+-----------+---------\n";

    for (int epoch = 1; epoch <= kEpochs; ++epoch) {
        train_rng.shuffle(order);
        for (dnn::Index start = 0; start < train_size; start += kBatchSize) {
            const dnn::Index count = std::min(kBatchSize, train_size - start);
            const dnn::Matrix batch_inputs =
                gather_rows(train.inputs, order, start, count);
            const dnn::Matrix batch_targets =
                gather_rows(train.targets, order, start, count);

            static_cast<void>(
                loss.forward(model.forward(batch_inputs), batch_targets));
            model.zero_grad();
            static_cast<void>(model.backward(loss.backward()));
            optimizer.step();
        }

        if (epoch == 1 || epoch % 25 == 0 || epoch == kEpochs) {
            const dnn::Matrix train_logits = model.forward(train.inputs);
            const float train_loss = loss.forward(train_logits, train.targets);
            std::cout << std::setw(5) << epoch << " | " << std::fixed
                      << std::setprecision(6) << std::setw(10) << train_loss
                      << " | " << std::setprecision(4) << std::setw(9)
                      << accuracy(model, train) * 100.0F << "% | "
                      << std::setw(7) << accuracy(model, test) * 100.0F
                      << "%\n";
        }
    }

    const float test_accuracy = accuracy(model, test);
    std::cout << "\nfinal test accuracy: " << std::fixed << std::setprecision(2)
              << test_accuracy * 100.0F << "%\n";
    return test_accuracy >= 0.95F ? EXIT_SUCCESS : EXIT_FAILURE;
}
