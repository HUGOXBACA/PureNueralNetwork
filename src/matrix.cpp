#include "dnn/matrix.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#ifdef DNN_USE_ACCELERATE
#include <Accelerate/Accelerate.h>
#endif

namespace dnn {
namespace {

[[noreturn]] void throw_shape_mismatch(const char* op, const Matrix& a,
                                       const Matrix& b) {
    throw std::invalid_argument(
        std::string(op) + ": shape mismatch (" + std::to_string(a.rows()) +
        "x" + std::to_string(a.cols()) + " vs " + std::to_string(b.rows()) +
        "x" + std::to_string(b.cols()) + ")");
}

void require_same_shape(const Matrix& a, const Matrix& b, const char* op) {
    if (a.rows() != b.rows() || a.cols() != b.cols()) {
        throw_shape_mismatch(op, a, b);
    }
}

void check_no_alias(const Matrix& out, const Matrix& a, const Matrix& b,
                    const char* op) {
    if (&out == &a || &out == &b) {
        throw std::invalid_argument(std::string(op) +
                                    ": output matrix must not alias an input");
    }
}

/// Ensures `out` has the requested shape without reallocating when unchanged.
void prepare_output(Matrix& out, Index rows, Index cols) {
    if (out.rows() != rows || out.cols() != cols) {
        out = Matrix(rows, cols);
    }
}

#ifdef DNN_USE_ACCELERATE
int to_blas_int(Index value) {
    if (value > static_cast<Index>(std::numeric_limits<int>::max())) {
        throw std::length_error(
            "matrix dimension exceeds the Accelerate/BLAS integer limit");
    }
    return static_cast<int>(value);
}
#endif

}  // namespace

Matrix::Matrix(Index rows, Index cols, Real value) : rows_(rows), cols_(cols) {
    if (rows == 0 || cols == 0) {
        throw std::invalid_argument("Matrix: dimensions must be positive");
    }
    if (rows > std::numeric_limits<Index>::max() / cols) {
        throw std::length_error("Matrix: rows * cols overflows");
    }
    data_.assign(rows * cols, value);
}

Matrix Matrix::from_rows(
    std::initializer_list<std::initializer_list<Real>> rows) {
    if (rows.size() == 0) {
        throw std::invalid_argument("Matrix::from_rows: no rows given");
    }
    const Index cols = rows.begin()->size();
    if (cols == 0) {
        throw std::invalid_argument(
            "Matrix::from_rows: rows must not be empty");
    }
    Matrix result(rows.size(), cols);
    Index r = 0;
    for (const auto& row_values : rows) {
        if (row_values.size() != cols) {
            throw std::invalid_argument(
                "Matrix::from_rows: all rows must have the same length");
        }
        std::copy(row_values.begin(), row_values.end(), result.row(r));
        ++r;
    }
    return result;
}

Real& Matrix::at(Index r, Index c) {
    if (r >= rows_ || c >= cols_) {
        throw std::out_of_range("Matrix::at: index (" + std::to_string(r) +
                                ", " + std::to_string(c) + ") out of range");
    }
    return (*this)(r, c);
}

const Real& Matrix::at(Index r, Index c) const {
    if (r >= rows_ || c >= cols_) {
        throw std::out_of_range("Matrix::at: index (" + std::to_string(r) +
                                ", " + std::to_string(c) + ") out of range");
    }
    return (*this)(r, c);
}

void Matrix::fill(Real value) noexcept {
    std::fill(data_.begin(), data_.end(), value);
}

void Matrix::reshape(Index rows, Index cols) {
    if (rows == 0 || cols == 0) {
        throw std::invalid_argument(
            "Matrix::reshape: dimensions must be positive");
    }
    if (rows > std::numeric_limits<Index>::max() / cols ||
        rows * cols != size()) {
        throw std::invalid_argument(
            "Matrix::reshape: new shape must preserve the element count");
    }
    rows_ = rows;
    cols_ = cols;
}

void matmul(const Matrix& a, const Matrix& b, Matrix& out) {
    if (a.cols() != b.rows()) {
        throw std::invalid_argument("matmul: inner dimensions mismatch (" +
                                    std::to_string(a.cols()) + " vs " +
                                    std::to_string(b.rows()) + ")");
    }
    check_no_alias(out, a, b, "matmul");
    const Index m = a.rows();
    const Index k = a.cols();
    const Index n = b.cols();
    prepare_output(out, m, n);

#ifdef DNN_USE_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, to_blas_int(m),
                to_blas_int(n), to_blas_int(k), 1.0F, a.data(), to_blas_int(k),
                b.data(), to_blas_int(n), 0.0F, out.data(), to_blas_int(n));
#else
    std::fill(out.data(), out.data() + out.size(), 0.0F);
    for (Index i = 0; i < m; ++i) {
        Real* c_row = out.row(i);
        const Real* a_row = a.row(i);
        for (Index p = 0; p < k; ++p) {
            const Real a_ip = a_row[p];
            const Real* b_row = b.row(p);
            for (Index j = 0; j < n; ++j) {
                c_row[j] += a_ip * b_row[j];
            }
        }
    }
#endif
}

void matmul_bt(const Matrix& a, const Matrix& b, Matrix& out) {
    if (a.cols() != b.cols()) {
        throw std::invalid_argument("matmul_bt: inner dimensions mismatch (" +
                                    std::to_string(a.cols()) + " vs " +
                                    std::to_string(b.cols()) + ")");
    }
    check_no_alias(out, a, b, "matmul_bt");
    const Index m = a.rows();
    const Index n = b.rows();
    const Index k = a.cols();
    prepare_output(out, m, n);

#ifdef DNN_USE_ACCELERATE
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, to_blas_int(m),
                to_blas_int(n), to_blas_int(k), 1.0F, a.data(), to_blas_int(k),
                b.data(), to_blas_int(k), 0.0F, out.data(), to_blas_int(n));
#else
    for (Index i = 0; i < m; ++i) {
        const Real* a_row = a.row(i);
        Real* c_row = out.row(i);
        for (Index j = 0; j < n; ++j) {
            const Real* b_row = b.row(j);
            Real acc = 0.0F;
            for (Index p = 0; p < k; ++p) {
                acc += a_row[p] * b_row[p];
            }
            c_row[j] = acc;
        }
    }
#endif
}

void matmul_at(const Matrix& a, const Matrix& b, Matrix& out) {
    if (a.rows() != b.rows()) {
        throw std::invalid_argument("matmul_at: inner dimensions mismatch (" +
                                    std::to_string(a.rows()) + " vs " +
                                    std::to_string(b.rows()) + ")");
    }
    check_no_alias(out, a, b, "matmul_at");
    const Index k = a.rows();
    const Index m = a.cols();
    const Index n = b.cols();
    prepare_output(out, m, n);

#ifdef DNN_USE_ACCELERATE
    // Row-major A is (k x m) and B is (k x n); op(A) = A^T is (m x k).
    // Leading dimensions: lda = m, ldb = n, ldc = n.
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, to_blas_int(m),
                to_blas_int(n), to_blas_int(k), 1.0F, a.data(), to_blas_int(m),
                b.data(), to_blas_int(n), 0.0F, out.data(), to_blas_int(n));
#else
    std::fill(out.data(), out.data() + out.size(), 0.0F);
    for (Index p = 0; p < k; ++p) {
        const Real* a_row = a.row(p);
        const Real* b_row = b.row(p);
        for (Index i = 0; i < m; ++i) {
            const Real a_pi = a_row[i];
            Real* c_row = out.row(i);
            for (Index j = 0; j < n; ++j) {
                c_row[j] += a_pi * b_row[j];
            }
        }
    }
#endif
}

Matrix matmul(const Matrix& a, const Matrix& b) {
    Matrix out;
    matmul(a, b, out);
    return out;
}

Matrix matmul_bt(const Matrix& a, const Matrix& b) {
    Matrix out;
    matmul_bt(a, b, out);
    return out;
}

Matrix matmul_at(const Matrix& a, const Matrix& b) {
    Matrix out;
    matmul_at(a, b, out);
    return out;
}

Matrix transpose(const Matrix& a) {
    Matrix result(a.cols(), a.rows());
    // Cache-blocked to keep both source and destination rows warm.
    constexpr Index kBlock = 32;
    for (Index ii = 0; ii < a.rows(); ii += kBlock) {
        const Index i_end = std::min(ii + kBlock, a.rows());
        for (Index jj = 0; jj < a.cols(); jj += kBlock) {
            const Index j_end = std::min(jj + kBlock, a.cols());
            for (Index i = ii; i < i_end; ++i) {
                const Real* src = a.row(i);
                for (Index j = jj; j < j_end; ++j) {
                    result(j, i) = src[j];
                }
            }
        }
    }
    return result;
}

Matrix add(const Matrix& a, const Matrix& b) {
    require_same_shape(a, b, "add");
    Matrix result(a.rows(), a.cols());
    const Real* pa = a.data();
    const Real* pb = b.data();
    Real* pr = result.data();
    for (Index i = 0; i < result.size(); ++i) {
        pr[i] = pa[i] + pb[i];
    }
    return result;
}

Matrix subtract(const Matrix& a, const Matrix& b) {
    require_same_shape(a, b, "subtract");
    Matrix result(a.rows(), a.cols());
    const Real* pa = a.data();
    const Real* pb = b.data();
    Real* pr = result.data();
    for (Index i = 0; i < result.size(); ++i) {
        pr[i] = pa[i] - pb[i];
    }
    return result;
}

Matrix hadamard(const Matrix& a, const Matrix& b) {
    require_same_shape(a, b, "hadamard");
    Matrix result(a.rows(), a.cols());
    const Real* pa = a.data();
    const Real* pb = b.data();
    Real* pr = result.data();
    for (Index i = 0; i < result.size(); ++i) {
        pr[i] = pa[i] * pb[i];
    }
    return result;
}

Matrix scale(const Matrix& a, Real factor) {
    Matrix result(a.rows(), a.cols());
    const Real* pa = a.data();
    Real* pr = result.data();
    for (Index i = 0; i < result.size(); ++i) {
        pr[i] = pa[i] * factor;
    }
    return result;
}

void add_inplace(Matrix& target, const Matrix& other) {
    require_same_shape(target, other, "add_inplace");
    Real* pt = target.data();
    const Real* po = other.data();
    for (Index i = 0; i < target.size(); ++i) {
        pt[i] += po[i];
    }
}

void subtract_inplace(Matrix& target, const Matrix& other) {
    require_same_shape(target, other, "subtract_inplace");
    Real* pt = target.data();
    const Real* po = other.data();
    for (Index i = 0; i < target.size(); ++i) {
        pt[i] -= po[i];
    }
}

Real sum(const Matrix& a) noexcept {
    const Real* p = a.data();
    Real total = 0.0F;
    for (Index i = 0; i < a.size(); ++i) {
        total += p[i];
    }
    return total;
}

Real mean(const Matrix& a) noexcept {
    return a.empty() ? 0.0F : sum(a) / static_cast<Real>(a.size());
}

bool all_close(const Matrix& a, const Matrix& b, Real tolerance) noexcept {
    if (a.rows() != b.rows() || a.cols() != b.cols()) {
        return false;
    }
    const Real* pa = a.data();
    const Real* pb = b.data();
    for (Index i = 0; i < a.size(); ++i) {
        if (!(std::abs(pa[i] - pb[i]) <= tolerance)) {
            return false;  // Also rejects NaN.
        }
    }
    return true;
}

}  // namespace dnn
