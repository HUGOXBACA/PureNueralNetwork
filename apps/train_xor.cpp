// Trains a small deep MLP on the XOR problem and prints the learned function.
//
// Demonstrates: Sequential model construction, full-batch training loop,
// MeanSquaredError on sigmoid outputs, and Adam.

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>

#include "dnn/layer.hpp"
#include "dnn/loss.hpp"
#include "dnn/network.hpp"
#include "dnn/optimizer.hpp"
#include "dnn/random.hpp"

int main() {
    using dnn::Adam;
    using dnn::Dense;
    using dnn::Init;
    using dnn::Matrix;
    using dnn::MeanSquaredError;
    using dnn::Random;
    using dnn::Sequential;
    using dnn::Sigmoid;
    using dnn::Tanh;

    const Matrix inputs = Matrix::from_rows(
        {{0.0F, 0.0F}, {0.0F, 1.0F}, {1.0F, 0.0F}, {1.0F, 1.0F}});
    const Matrix targets = Matrix::from_rows({{0.0F}, {1.0F}, {1.0F}, {0.0F}});

    Random rng(42);
    Sequential model;
    model.add(std::make_unique<Dense>(2, 8, Init::XavierNormal, rng))
        .add(std::make_unique<Tanh>())
        .add(std::make_unique<Dense>(8, 8, Init::XavierNormal, rng))
        .add(std::make_unique<Tanh>())
        .add(std::make_unique<Dense>(8, 1, Init::XavierNormal, rng))
        .add(std::make_unique<Sigmoid>());

    MeanSquaredError loss;
    Adam optimizer(model.parameters(), 0.05F);

    constexpr int kEpochs = 2000;
    std::cout << "XOR MLP: 2 -> 8 (tanh) -> 8 (tanh) -> 1 (sigmoid), "
              << model.parameter_count() << " parameters\n";

    float running_loss = 0.0F;
    for (int epoch = 1; epoch <= kEpochs; ++epoch) {
        running_loss = loss.forward(model.forward(inputs), targets);
        model.zero_grad();
        static_cast<void>(model.backward(loss.backward()));
        optimizer.step();
        if (epoch == 1 || epoch % 400 == 0) {
            std::cout << "epoch " << std::setw(4) << epoch << "/" << kEpochs
                      << "  loss " << std::fixed << std::setprecision(5)
                      << running_loss << '\n';
        }
    }

    const Matrix predictions = model.forward(inputs);
    const float final_loss = loss.forward(predictions, targets);
    std::cout << "\nfinal loss: " << std::fixed << std::setprecision(5)
              << final_loss << "\n\n";
    std::cout << "  x1  x2 | target | prediction | class\n";
    std::cout << "  -------+--------+------------+------\n";

    int correct = 0;
    for (dnn::Index i = 0; i < inputs.rows(); ++i) {
        const float probability = predictions(i, 0);
        const bool predicted = probability >= 0.5F;
        const bool expected = targets(i, 0) >= 0.5F;
        correct += (predicted == expected) ? 1 : 0;
        std::cout << "   " << static_cast<int>(inputs(i, 0)) << "   "
                  << static_cast<int>(inputs(i, 1)) << " |   "
                  << static_cast<int>(expected) << "    |   " << std::fixed
                  << std::setprecision(6) << probability << "   |   "
                  << predicted << '\n';
    }

    const bool success = (correct == 4) && (final_loss < 0.01F);
    std::cout << "\naccuracy: " << correct << "/4\n";
    return success ? EXIT_SUCCESS : EXIT_FAILURE;
}
