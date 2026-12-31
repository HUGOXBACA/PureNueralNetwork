#include <stdexcept>

#include "dnn/matrix.hpp"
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

dnn::Matrix naive_matmul(const dnn::Matrix& a, const dnn::Matrix& b) {
    dnn::Matrix c(a.rows(), b.cols(), 0.0F);
    for (dnn::Index i = 0; i < a.rows(); ++i) {
        for (dnn::Index j = 0; j < b.cols(); ++j) {
            float acc = 0.0F;
            for (dnn::Index k = 0; k < a.cols(); ++k) {
                acc += a(i, k) * b(k, j);
            }
            c(i, j) = acc;
        }
    }
    return c;
}

dnn::Matrix naive_matmul_bt(const dnn::Matrix& a, const dnn::Matrix& b) {
    // a: (m x k), b: (n x k) -> (m x n)
    dnn::Matrix c(a.rows(), b.rows(), 0.0F);
    for (dnn::Index i = 0; i < a.rows(); ++i) {
        for (dnn::Index j = 0; j < b.rows(); ++j) {
            float acc = 0.0F;
            for (dnn::Index k = 0; k < a.cols(); ++k) {
                acc += a(i, k) * b(j, k);
            }
            c(i, j) = acc;
        }
    }
    return c;
}

dnn::Matrix naive_matmul_at(const dnn::Matrix& a, const dnn::Matrix& b) {
    // a: (k x m), b: (k x n) -> (m x n)
    dnn::Matrix c(a.cols(), b.cols(), 0.0F);
    for (dnn::Index i = 0; i < a.cols(); ++i) {
        for (dnn::Index j = 0; j < b.cols(); ++j) {
            float acc = 0.0F;
            for (dnn::Index k = 0; k < a.rows(); ++k) {
                acc += a(k, i) * b(k, j);
            }
            c(i, j) = acc;
        }
    }
    return c;
}

}  // namespace

DNN_TEST(MatrixConstructionAndAccess) {
    dnn::Matrix m(2, 3, 1.5F);
    DNN_CHECK_EQ(m.rows(), 2U);
    DNN_CHECK_EQ(m.cols(), 3U);
    DNN_CHECK_EQ(m.size(), 6U);
    DNN_CHECK(!m.empty());
    DNN_CHECK_NEAR(m(0, 0), 1.5F, 1e-6);
    DNN_CHECK_NEAR(m(1, 2), 1.5F, 1e-6);

    m(1, 2) = 7.0F;
    m.at(0, 1) = -2.0F;
    DNN_CHECK_NEAR(m(1, 2), 7.0F, 1e-6);
    DNN_CHECK_NEAR(m.at(0, 1), -2.0F, 1e-6);
    // Row-major layout: element (r, c) at data()[r * cols + c].
    DNN_CHECK_NEAR(m.data()[1 * 3 + 2], 7.0F, 1e-6);
    DNN_CHECK_NEAR(m.row(1)[2], 7.0F, 1e-6);

    m.fill(0.25F);
    DNN_CHECK_NEAR(m(1, 0), 0.25F, 1e-6);

    DNN_CHECK_THROWS(m.at(2, 0), std::out_of_range);
    DNN_CHECK_THROWS(m.at(0, 3), std::out_of_range);
    DNN_CHECK_THROWS(dnn::Matrix(0, 3), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::Matrix(3, 0), std::invalid_argument);

    dnn::Matrix empty;
    DNN_CHECK(empty.empty());
    DNN_CHECK_EQ(empty.size(), 0U);
}

DNN_TEST(MatrixFromRows) {
    dnn::Matrix m =
        dnn::Matrix::from_rows({{1.0F, 2.0F, 3.0F}, {4.0F, 5.0F, 6.0F}});
    DNN_CHECK_EQ(m.rows(), 2U);
    DNN_CHECK_EQ(m.cols(), 3U);
    DNN_CHECK_NEAR(m(1, 1), 5.0F, 1e-6);

    DNN_CHECK_THROWS(dnn::Matrix::from_rows({{1.0F, 2.0F}, {3.0F}}),
                     std::invalid_argument);
    DNN_CHECK_THROWS(dnn::Matrix::from_rows({}), std::invalid_argument);
}

DNN_TEST(MatrixReshape) {
    dnn::Matrix m(2, 6, 1.0F);
    m.reshape(4, 3);
    DNN_CHECK_EQ(m.rows(), 4U);
    DNN_CHECK_EQ(m.cols(), 3U);
    DNN_CHECK_EQ(m.size(), 12U);
    DNN_CHECK_NEAR(m(3, 2), 1.0F, 1e-6);

    DNN_CHECK_THROWS(m.reshape(5, 3), std::invalid_argument);
    DNN_CHECK_THROWS(m.reshape(0, 12), std::invalid_argument);
}

DNN_TEST(MatrixElementwiseOps) {
    dnn::Matrix a = dnn::Matrix::from_rows({{1.0F, 2.0F}, {3.0F, 4.0F}});
    dnn::Matrix b = dnn::Matrix::from_rows({{4.0F, 3.0F}, {2.0F, 1.0F}});

    DNN_CHECK(dnn::all_close(
        dnn::add(a, b), dnn::Matrix::from_rows({{5.0F, 5.0F}, {5.0F, 5.0F}}),
        1e-6F));
    DNN_CHECK(dnn::all_close(
        dnn::subtract(a, b),
        dnn::Matrix::from_rows({{-3.0F, -1.0F}, {1.0F, 3.0F}}), 1e-6F));
    DNN_CHECK(dnn::all_close(
        dnn::hadamard(a, b),
        dnn::Matrix::from_rows({{4.0F, 6.0F}, {6.0F, 4.0F}}), 1e-6F));
    DNN_CHECK(dnn::all_close(
        dnn::scale(a, 2.0F),
        dnn::Matrix::from_rows({{2.0F, 4.0F}, {6.0F, 8.0F}}), 1e-6F));
    DNN_CHECK(dnn::all_close(
        dnn::transpose(a), dnn::Matrix::from_rows({{1.0F, 3.0F}, {2.0F, 4.0F}}),
        1e-6F));

    dnn::Matrix c = a;
    dnn::add_inplace(c, b);
    DNN_CHECK_NEAR(c(1, 1), 5.0F, 1e-6);
    dnn::subtract_inplace(c, b);
    DNN_CHECK(dnn::all_close(c, a, 1e-6F));

    DNN_CHECK_NEAR(dnn::sum(a), 10.0F, 1e-6);
    DNN_CHECK_NEAR(dnn::mean(a), 2.5F, 1e-6);
    DNN_CHECK(dnn::all_close(a, a, 0.0F));
    DNN_CHECK(!dnn::all_close(a, b, 0.0F));

    DNN_CHECK_THROWS(dnn::add(a, dnn::Matrix(3, 3)), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::hadamard(a, dnn::Matrix(2, 3)),
                     std::invalid_argument);
    dnn::Matrix wrong = dnn::Matrix(3, 3);
    DNN_CHECK_THROWS(dnn::add_inplace(wrong, a), std::invalid_argument);
}

DNN_TEST(MatrixMultiplyMatchesReference) {
    dnn::Random rng(1234);
    const dnn::Matrix a = random_matrix(7, 5, rng, -2.0F, 2.0F);
    const dnn::Matrix b = random_matrix(5, 9, rng, -2.0F, 2.0F);
    const dnn::Matrix c = random_matrix(9, 5, rng, -2.0F, 2.0F);
    const dnn::Matrix at_left = random_matrix(5, 7, rng, -2.0F, 2.0F);
    const dnn::Matrix at_right = random_matrix(5, 9, rng, -2.0F, 2.0F);

    // a * b : (7x5) * (5x9) -> 7x9
    DNN_CHECK(dnn::all_close(dnn::matmul(a, b), naive_matmul(a, b), 1e-4F));
    // a * c^T : (7x5) * (9x5)^T -> 7x9
    DNN_CHECK(
        dnn::all_close(dnn::matmul_bt(a, c), naive_matmul_bt(a, c), 1e-4F));
    // at_left^T * at_right : (5x7)^T * (5x9) -> 7x9
    DNN_CHECK(dnn::all_close(dnn::matmul_at(at_left, at_right),
                             naive_matmul_at(at_left, at_right), 1e-4F));

    // Out-parameter overload reuses storage and produces the same values.
    dnn::Matrix out;
    dnn::matmul(a, b, out);
    DNN_CHECK(dnn::all_close(out, naive_matmul(a, b), 1e-4F));
    const float* buffer_before = out.data();
    dnn::matmul(a, b, out);
    DNN_CHECK(out.data() == buffer_before);
    DNN_CHECK(dnn::all_close(out, naive_matmul(a, b), 1e-4F));

    // Larger product to exercise blocked/BLAS paths.
    const dnn::Matrix big_a = random_matrix(33, 17, rng);
    const dnn::Matrix big_b = random_matrix(17, 21, rng);
    DNN_CHECK(dnn::all_close(dnn::matmul(big_a, big_b),
                             naive_matmul(big_a, big_b), 1e-4F));
}

DNN_TEST(MatrixMultiplyErrors) {
    const dnn::Matrix a(2, 3);
    const dnn::Matrix b(4, 5);
    DNN_CHECK_THROWS(dnn::matmul(a, b), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::matmul_bt(a, b), std::invalid_argument);
    DNN_CHECK_THROWS(dnn::matmul_at(a, b), std::invalid_argument);

    dnn::Matrix out;
    DNN_CHECK_THROWS(dnn::matmul(a, a, out), std::invalid_argument);

    // Output aliasing must be rejected rather than silently corrupting data.
    dnn::Matrix square = dnn::Matrix::from_rows({{1.0F, 2.0F}, {3.0F, 4.0F}});
    DNN_CHECK_THROWS(dnn::matmul(square, square, square),
                     std::invalid_argument);
}

DNN_TEST(MatrixTransposeRectangular) {
    const dnn::Matrix a =
        dnn::Matrix::from_rows({{1.0F, 2.0F, 3.0F}, {4.0F, 5.0F, 6.0F}});
    const dnn::Matrix t = dnn::transpose(a);
    DNN_CHECK_EQ(t.rows(), 3U);
    DNN_CHECK_EQ(t.cols(), 2U);
    DNN_CHECK_NEAR(t(2, 1), 6.0F, 1e-6);
    DNN_CHECK(dnn::all_close(dnn::transpose(t), a, 0.0F));
}
