#include "dnn/network.hpp"

#include <stdexcept>
#include <utility>

namespace dnn {

Sequential& Sequential::add(std::unique_ptr<Layer> layer) {
    if (!layer) {
        throw std::invalid_argument("Sequential::add: layer must not be null");
    }
    layers_.push_back(std::move(layer));
    return *this;
}

Matrix Sequential::forward(const Matrix& input) {
    if (layers_.empty()) {
        throw std::logic_error("Sequential::forward: network has no layers");
    }
    Matrix current = layers_.front()->forward(input);
    for (std::size_t i = 1; i < layers_.size(); ++i) {
        current = layers_[i]->forward(current);
    }
    return current;
}

Matrix Sequential::backward(const Matrix& grad_output) {
    if (layers_.empty()) {
        throw std::logic_error("Sequential::backward: network has no layers");
    }
    Matrix current = layers_.back()->backward(grad_output);
    for (std::size_t i = layers_.size() - 1; i > 0; --i) {
        current = layers_[i - 1]->backward(current);
    }
    return current;
}

std::vector<Parameter*> Sequential::parameters() {
    std::vector<Parameter*> result;
    for (auto& layer : layers_) {
        std::vector<Parameter*> layer_params = layer->parameters();
        result.insert(result.end(), layer_params.begin(), layer_params.end());
    }
    return result;
}

void Sequential::zero_grad() {
    for (Parameter* parameter : parameters()) {
        parameter->zero_grad();
    }
}

std::size_t Sequential::parameter_count() {
    std::size_t count = 0;
    for (Parameter* parameter : parameters()) {
        count += parameter->value.size();
    }
    return count;
}

}  // namespace dnn
