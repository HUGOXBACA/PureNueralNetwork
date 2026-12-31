# dnn — dependency-free C++20 feed-forward neural network

A compact, production-grade deep feed-forward neural network written in modern
C++20 with **zero third-party dependencies**. It is intentionally small enough
to read end to end and structured so that the math kernels can later be ported
to CUDA while this CPU implementation acts as the correctness oracle.

## Highlights

- **Layers:** `Dense`, `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`
- **Losses:** `MeanSquaredError`, numerically stable softmax `CrossEntropyLoss`
  (takes raw logits, no separate softmax layer required)
- **Optimizers:** `SGD` (momentum, L2 weight decay), `Adam`
- **Initializers:** Xavier/He, uniform/normal
- **Training:** explicit mini-batch loop; full backpropagation with per-parameter
  value/gradient buffers
- **Data:** IDX image/label loader for MNIST
- **Performance:** contiguous row-major matrices, output-parameter GEMM kernels
  that reuse buffers, cache-friendly fallback loops, and an optional Apple
  Accelerate (`cblas_sgemm`) backend on macOS (a system framework, not a
  third-party dependency)
- **Tests:** self-contained test harness (no GoogleTest/Catch2) with 28 tests
  and 382 checks, including finite-difference gradient checks for every layer
  and loss combination, plus an ASan/UBSan target
- **Toolchain:** `-std=c++20` with `-Wall -Wextra -Wpedantic -Wconversion
  -Wsign-conversion -Wshadow -Wold-style-cast -Wnon-virtual-dtor
  -Wdouble-promotion -Werror`; `.clang-format` included

## Layout

```
dnn/
├── include/dnn/        public headers (one per concept)
│   ├── types.hpp       Real = float, Index = std::size_t
│   ├── matrix.hpp      owning row-major matrix + BLAS-like product kernels
│   ├── random.hpp      explicit, seedable RNG (no global state)
│   ├── initializer.hpp Xavier/He weight initialization
│   ├── layer.hpp       Layer base, Parameter, Dense + activations
│   ├── loss.hpp        Loss base, MSE, softmax cross-entropy
│   ├── network.hpp     Sequential container (owns layers)
│   ├── optimizer.hpp   Optimizer base (NVI), SGD, Adam
│   └── idx.hpp         MNIST IDX file reader + one-hot helper
├── src/                implementations
├── apps/
│   ├── train_xor.cpp         XOR with a 2-8-8-1 tanh MLP
│   ├── train_two_moons.cpp   synthetic two-moons classification
│   └── train_mnist.cpp       MNIST MLP from IDX files
├── tests/              dependency-free unit/property/convergence tests
├── scripts/download_mnist.sh
├── Makefile            primary build (static library, apps, tests)
└── CMakeLists.txt      alternative build for IDEs / other platforms
```

## Quick start

```bash
cd dnn
make test     # build and run the 28-test suite
make run      # run the XOR and two-moons demos
```

Expected demo output: XOR converges to loss < 1e-5 with 4/4 correct classes;
the two-moons MLP reaches 100% test accuracy.

## MNIST

```bash
./scripts/download_mnist.sh
./build/bin/train_mnist \
    data/train-images-idx3-ubyte data/train-labels-idx1-ubyte \
    data/t10k-images-idx3-ubyte data/t10k-labels-idx1-ubyte \
    5 64 0.001
```

The network is `784 -> 128 (ReLU) -> 64 (ReLU) -> 10` (109,386 parameters),
trained with softmax cross-entropy and Adam using mini-batches of 64.
Measured on an Apple M4 (macOS, Accelerate backend):

| epoch | train loss | train acc | test acc | time (s) |
|------:|-----------:|----------:|---------:|---------:|
| 1 | 0.269221 | 95.89% | 95.65% | 0.22 |
| 2 | 0.113942 | 97.47% | 96.77% | 0.22 |
| 3 | 0.078370 | 98.14% | 97.11% | 0.23 |
| 4 | 0.059343 | 98.73% | 97.78% | 0.22 |
| 5 | 0.044469 | 98.70% | 97.48% | 0.22 |

Arguments after the four file paths are optional:
`[epochs=5] [batch-size=64] [learning-rate=0.001]`.

## Library usage

```cpp
#include <memory>

#include "dnn/layer.hpp"
#include "dnn/loss.hpp"
#include "dnn/network.hpp"
#include "dnn/optimizer.hpp"
#include "dnn/random.hpp"

dnn::Random rng(42);
dnn::Sequential model;
model.add(std::make_unique<dnn::Dense>(784, 128, dnn::Init::HeNormal, rng))
     .add(std::make_unique<dnn::ReLU>())
     .add(std::make_unique<dnn::Dense>(128, 10, dnn::Init::HeNormal, rng));

dnn::CrossEntropyLoss loss;                     // expects raw logits
dnn::Adam optimizer(model.parameters(), 1e-3F);

// One training step (x: batch x 784, y: one-hot batch x 10):
const float batch_loss = loss.forward(model.forward(x), y);
model.zero_grad();
static_cast<void>(model.backward(loss.backward()));
optimizer.step();
```

Link against `build/libdnn.a` with `-Iinclude`. On macOS the Makefile enables
the Accelerate backend by default (`-DDNN_USE_ACCELERATE
-DACCELERATE_NEW_LAPACK -framework Accelerate`); omit those flags on any
platform to use the portable pure-C++ kernels.

### API overview

| Header | Key types | Responsibility |
|---|---|---|
| `matrix.hpp` | `Matrix`, `matmul`, `matmul_bt`, `matmul_at` | Contiguous float32 storage; `out`-parameter GEMMs with no alias and no reallocation when the shape is unchanged |
| `random.hpp` | `Random` | Seedable Mersenne Twister; explicit RNG passing, no hidden globals |
| `initializer.hpp` | `Init`, `initialize_weights` | Xavier/He uniform and normal schemes |
| `layer.hpp` | `Layer`, `Parameter`, `Dense`, activations | Stateful `forward`/`backward`; layers own parameters and expose raw pointers |
| `loss.hpp` | `Loss`, `MeanSquaredError`, `CrossEntropyLoss` | `forward` computes mean loss and caches dL/d(predictions) |
| `network.hpp` | `Sequential` | Move-only stack of owned layers; collects parameters |
| `optimizer.hpp` | `Optimizer`, `SGD`, `Adam` | Non-virtual interface: `step()` calls private virtual `update()` |
| `idx.hpp` | `load_idx_images`, `load_idx_labels`, `one_hot` | Big-endian IDX parsing with validation and overflow checks |

## Design principles

- **Ownership is explicit and layered.** `Sequential` owns layers through
  `std::unique_ptr<Layer>`; layers own `Parameter{value, grad}` matrices;
  optimizers hold non-owning `Parameter*` whose addresses stay stable because
  layers are heap-allocated and never relocated. Copy/move are deleted where
  identity matters (layers, losses, optimizers); `Sequential` is movable.
- **Rule of Zero/Five as appropriate.** `Matrix` relies on `std::vector` and
  needs no special members; polymorphic bases delete copying and moving.
- **Clear error-handling contract.**
  - `std::invalid_argument` — wrong shapes, invalid hyperparameters, bad
    arguments.
  - `std::logic_error` — call-order misuse (`backward` before `forward`, empty
    network).
  - `std::out_of_range` — `Matrix::at`.
  - `std::runtime_error` — I/O failure or malformed IDX files.
  - No exceptions in per-element hot paths: `operator()` is unchecked, `at()`
    is the checked variant.
- **Numerical stability by construction.** Sigmoid branches on the sign of the
  input to avoid `exp` overflow; cross-entropy uses max-subtracted log-sum-exp
  and fuses softmax into the gradient; gradients are averaged over the batch.
- **Performance without obscuring the math.** Row-major contiguous memory,
  i-k-j loop ordering for auto-vectorization, hand-blocked transpose, tight
  scalar loops inside activations (virtual dispatch happens once per layer, not
  once per element), and optional Accelerate `cblas_sgemm` for large GEMMs.
  `out`-parameter matmul overloads reuse storage across steps, so steady-state
  training does not reallocate parameter gradients.
- **Determinism is a first-class feature.** `Random` is threaded explicitly
  from the caller; there is no global RNG. Same seed produces identical
  initialization and training trajectories.
- **Extensibility.** New layers subclass `Layer` and implement four methods;
  new optimizers subclass `Optimizer` and implement `update()`; losses follow
  the `forward`/`backward` cache contract. Add a finite-difference gradient
  check in `tests/test_layers.cpp` for any new math.

## Testing

`make test` runs tests grouped by concern:

- **Matrix kernels:** products against naive triple-loop references (validates
  both the Accelerate and portable code paths), transpose, element-wise ops,
  shape and aliasing errors.
- **Hand-computed forward/backward:** `Dense`, all activations, MSE, and
  cross-entropy against explicit values.
- **Finite-difference gradient checks:** every parameter of several MLPs
  (ReLU + cross-entropy, tanh/sigmoid + MSE, leaky ReLU + cross-entropy) is
  compared against central differences.
- **Numerical stability:** extreme logits (±1000) and saturated sigmoid/tanh.
- **Optimizer correctness:** hand-computed SGD, momentum, weight decay, and Adam
  steps; quadratic minimization; hyperparameter validation.
- **Convergence and determinism:** XOR, two-cluster classification, identical
  results for identical seeds.
- **I/O:** IDX round-trip, one-hot validation, malformed files.

Platform checks:

```bash
make BUILD_DIR=build/portable DNN_USE_ACCELERATE=0 test  # portable pure-C++ GEMM path
make sanitize                                            # AddressSanitizer + UndefinedBehaviorSanitizer
```

Makefile options: `DNN_USE_ACCELERATE=0`, `WERROR=` (to disable `-Werror`),
`BUILD_DIR=...`. A `CMakeLists.txt` with the same targets is provided for
CMake-based workflows.

## Scope and next steps

This is deliberately a **dense, float32, CPU** reference implementation: no
convolutional layers, dropout, batch normalization, serialization, or threading.
The natural next step for this repository is a CUDA backend that keeps these
interfaces and uses the gradient checks, convergence tests, and MNIST accuracy
above as the parity oracle.
