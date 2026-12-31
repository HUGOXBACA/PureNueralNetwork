// Trains a deep MLP on MNIST IDX files and reports train/test accuracy.
//
// Usage:
//   train_mnist <train-images> <train-labels> <test-images> <test-labels>
//               [epochs=5] [batch-size=64] [learning-rate=0.001]
//
// Download the dataset with scripts/download_mnist.sh.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "dnn/idx.hpp"
#include "dnn/layer.hpp"
#include "dnn/loss.hpp"
#include "dnn/network.hpp"
#include "dnn/optimizer.hpp"
#include "dnn/random.hpp"

namespace {

struct Config {
    int epochs = 5;
    dnn::Index batch_size = 64;
    dnn::Real learning_rate = 1.0e-3F;
};

void print_usage(const char* program) {
    std::cerr << "usage: " << program
              << " <train-images-idx3> <train-labels-idx1>"
                 " <test-images-idx3> <test-labels-idx1>"
                 " [epochs=5] [batch-size=64] [learning-rate=0.001]\n";
}

dnn::Index parse_positive_index(const std::string& text, const char* what) {
    std::size_t consumed = 0;
    const long long value = std::stoll(text, &consumed);
    if (consumed != text.size() || value <= 0) {
        throw std::invalid_argument(std::string(what) +
                                    " must be a positive integer");
    }
    return static_cast<dnn::Index>(value);
}

dnn::Real parse_positive_real(const std::string& text, const char* what) {
    std::size_t consumed = 0;
    const float value = std::stof(text, &consumed);
    if (consumed != text.size() || !(value > 0.0F) || !std::isfinite(value)) {
        throw std::invalid_argument(std::string(what) +
                                    " must be a positive number");
    }
    return value;
}

Config parse_config(int argc, char** argv) {
    Config config;
    try {
        if (argc > 5) {
            config.epochs =
                static_cast<int>(parse_positive_index(argv[5], "epochs"));
        }
        if (argc > 6) {
            config.batch_size = parse_positive_index(argv[6], "batch-size");
        }
        if (argc > 7) {
            config.learning_rate =
                parse_positive_real(argv[7], "learning-rate");
        }
    } catch (const std::exception& error) {
        throw std::invalid_argument(std::string("invalid argument: ") +
                                    error.what());
    }
    return config;
}

float accuracy(dnn::Sequential& model, const dnn::Matrix& images,
               const std::vector<std::uint8_t>& labels) {
    const dnn::Matrix logits = model.forward(images);
    dnn::Index correct = 0;
    for (dnn::Index n = 0; n < logits.rows(); ++n) {
        dnn::Index predicted = 0;
        for (dnn::Index c = 1; c < logits.cols(); ++c) {
            if (logits(n, c) > logits(n, predicted)) {
                predicted = c;
            }
        }
        if (predicted == static_cast<dnn::Index>(labels[n])) {
            ++correct;
        }
    }
    return static_cast<float>(correct) / static_cast<float>(logits.rows());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 5 || argc > 8) {
        print_usage(argv[0]);
        return EXIT_FAILURE;
    }

    try {
        const Config config = parse_config(argc, argv);

        const dnn::Matrix train_images = dnn::load_idx_images(argv[1]);
        const std::vector<std::uint8_t> train_labels =
            dnn::load_idx_labels(argv[2]);
        const dnn::Matrix test_images = dnn::load_idx_images(argv[3]);
        const std::vector<std::uint8_t> test_labels =
            dnn::load_idx_labels(argv[4]);

        if (train_images.rows() != train_labels.size() ||
            test_images.rows() != test_labels.size()) {
            throw std::runtime_error("image and label counts do not match");
        }
        const dnn::Index features = train_images.cols();
        if (test_images.cols() != features) {
            throw std::runtime_error(
                "train and test images have different dimensions");
        }
        if (config.batch_size > train_images.rows()) {
            throw std::invalid_argument(
                "batch-size exceeds the number of training samples");
        }

        constexpr dnn::Index kClasses = 10;
        const dnn::Matrix train_targets = dnn::one_hot(train_labels, kClasses);

        dnn::Random rng(42);
        dnn::Sequential model;
        model
            .add(std::make_unique<dnn::Dense>(features, 128,
                                              dnn::Init::HeNormal, rng))
            .add(std::make_unique<dnn::ReLU>())
            .add(
                std::make_unique<dnn::Dense>(128, 64, dnn::Init::HeNormal, rng))
            .add(std::make_unique<dnn::ReLU>())
            .add(std::make_unique<dnn::Dense>(64, kClasses, dnn::Init::HeNormal,
                                              rng));

        dnn::CrossEntropyLoss loss;
        dnn::Adam optimizer(model.parameters(), config.learning_rate);

        std::cout << "MNIST MLP: " << features
                  << " -> 128 (relu) -> 64 (relu) -> 10, "
                  << model.parameter_count() << " parameters\n";
        std::cout << "train: " << train_images.rows()
                  << " samples, test: " << test_images.rows()
                  << " samples, epochs: " << config.epochs
                  << ", batch: " << config.batch_size
                  << ", lr: " << config.learning_rate << "\n\n";
        std::cout << "epoch | train loss | train acc | test acc | time (s)\n";
        std::cout << "------+------------+-----------+----------+---------\n";

        std::vector<dnn::Index> order(train_images.rows());
        std::iota(order.begin(), order.end(), 0);

        for (int epoch = 1; epoch <= config.epochs; ++epoch) {
            const auto start_time = std::chrono::steady_clock::now();
            rng.shuffle(order);

            double loss_sum = 0.0;
            dnn::Index seen = 0;
            for (dnn::Index start = 0; start < train_images.rows();
                 start += config.batch_size) {
                const dnn::Index count =
                    std::min(config.batch_size, train_images.rows() - start);
                dnn::Matrix batch_inputs(count, features);
                dnn::Matrix batch_targets(count, kClasses);
                for (dnn::Index b = 0; b < count; ++b) {
                    const dnn::Index source = order[start + b];
                    std::copy_n(train_images.row(source), features,
                                batch_inputs.row(b));
                    std::copy_n(train_targets.row(source), kClasses,
                                batch_targets.row(b));
                }

                const float batch_loss =
                    loss.forward(model.forward(batch_inputs), batch_targets);
                loss_sum += static_cast<double>(batch_loss) *
                            static_cast<double>(count);
                seen += count;

                model.zero_grad();
                static_cast<void>(model.backward(loss.backward()));
                optimizer.step();
            }

            const double seconds =
                std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                              start_time)
                    .count();
            const float train_loss =
                static_cast<float>(loss_sum / static_cast<double>(seen));
            const float train_acc = accuracy(model, train_images, train_labels);
            const float test_acc = accuracy(model, test_images, test_labels);

            std::cout << std::setw(5) << epoch << " | " << std::fixed
                      << std::setprecision(6) << std::setw(10) << train_loss
                      << " | " << std::setprecision(2) << std::setw(8)
                      << train_acc * 100.0F << "% | " << std::setw(7)
                      << test_acc * 100.0F << "% | " << std::setprecision(2)
                      << std::setw(7) << seconds << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
