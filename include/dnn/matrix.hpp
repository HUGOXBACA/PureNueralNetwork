#pragma once

#include <initializer_list>
#include <vector>

#include "dnn/types.hpp"

namespace dnn {

/// Dense, row-major, owning 2-D matrix of `Real` values.
///
/// Invariants:
///  - A default-constructed matrix is empty (`rows() == 0`, `cols() == 0`).
///  - Every non-empty matrix has positive row and column counts.
///  - Storage is contiguous: element (r, c) lives at `data()[r * cols() + c]`.
///
/// Copy and move operations are compiler-generated (Rule of Zero).
class Matrix {
   public:
    /// Constructs an empty matrix.
    Matrix() = default;

    /// Constructs a `rows x cols` matrix filled with `value`.
    /// @throws std::invalid_argument if either dimension is zero.
    /// @throws std::length_error if `rows * cols` overflows.
    Matrix(Index rows, Index cols, Real value = 0.0F);

    /// Builds a matrix from nested initializer lists, e.g. `{{1, 2}, {3, 4}}`.
    /// @throws std::invalid_argument if empty, ragged, or with zero-width rows.
    [[nodiscard]] static Matrix from_rows(
        std::initializer_list<std::initializer_list<Real>> rows);

    [[nodiscard]] Index rows() const noexcept { return rows_; }
    [[nodiscard]] Index cols() const noexcept { return cols_; }
    [[nodiscard]] Index size() const noexcept { return data_.size(); }
    [[nodiscard]] bool empty() const noexcept { return data_.empty(); }

    /// Contiguous element storage.
    [[nodiscard]] Real* data() noexcept { return data_.data(); }
    [[nodiscard]] const Real* data() const noexcept { return data_.data(); }

    /// Pointer to the first element of row `r` (unchecked).
    [[nodiscard]] Real* row(Index r) noexcept {
        return data_.data() + r * cols_;
    }
    [[nodiscard]] const Real* row(Index r) const noexcept {
        return data_.data() + r * cols_;
    }

    /// Unchecked element access (hot path).
    [[nodiscard]] Real& operator()(Index r, Index c) noexcept {
        return data_[r * cols_ + c];
    }
    [[nodiscard]] const Real& operator()(Index r, Index c) const noexcept {
        return data_[r * cols_ + c];
    }

    /// Bounds-checked element access.
    /// @throws std::out_of_range if (r, c) lies outside the matrix.
    [[nodiscard]] Real& at(Index r, Index c);
    [[nodiscard]] const Real& at(Index r, Index c) const;

    /// Overwrites every element with `value`.
    void fill(Real value) noexcept;

    /// Reinterprets the same storage with a new shape.
    /// @throws std::invalid_argument if `rows * cols != size()` or a dimension
    /// is zero.
    void reshape(Index rows, Index cols);

   private:
    Index rows_ = 0;
    Index cols_ = 0;
    std::vector<Real> data_;
};

/// @name Matrix products
/// `out`-parameter overloads write into pre-allocated storage (reusing capacity
/// when the shape is unchanged) and never alias their inputs.
/// @throws std::invalid_argument on dimension mismatch or aliasing.
/// @{
void matmul(const Matrix& a, const Matrix& b, Matrix& out);
void matmul_bt(const Matrix& a, const Matrix& b, Matrix& out);
void matmul_at(const Matrix& a, const Matrix& b, Matrix& out);

/// Allocating overloads of the products above.
[[nodiscard]] Matrix matmul(const Matrix& a, const Matrix& b);
[[nodiscard]] Matrix matmul_bt(const Matrix& a, const Matrix& b);
[[nodiscard]] Matrix matmul_at(const Matrix& a, const Matrix& b);
/// @}

/// Returns the transpose of `a`.
[[nodiscard]] Matrix transpose(const Matrix& a);

/// @name Element-wise operations (same-shape operands required)
/// @{
[[nodiscard]] Matrix add(const Matrix& a, const Matrix& b);
[[nodiscard]] Matrix subtract(const Matrix& a, const Matrix& b);
[[nodiscard]] Matrix hadamard(const Matrix& a, const Matrix& b);
[[nodiscard]] Matrix scale(const Matrix& a, Real factor);
void add_inplace(Matrix& target, const Matrix& other);
void subtract_inplace(Matrix& target, const Matrix& other);
/// @}

/// Scalar reductions over every element.
[[nodiscard]] Real sum(const Matrix& a) noexcept;
[[nodiscard]] Real mean(const Matrix& a) noexcept;

/// Element-wise approximate equality with absolute tolerance.
[[nodiscard]] bool all_close(const Matrix& a, const Matrix& b,
                             Real tolerance) noexcept;

}  // namespace dnn
