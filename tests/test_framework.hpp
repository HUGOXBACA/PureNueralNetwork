#pragma once

// Minimal dependency-free test harness: self-registering tests, readable
// assertions, and a non-zero exit code on failure. Tests live in separate
// translation units and are linked into one binary.

#include <cmath>
#include <exception>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace dnn::test {

struct TestCase {
    std::string_view name;
    void (*function)();
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

struct Registrar {
    Registrar(std::string_view name, void (*function)()) {
        registry().push_back(TestCase{name, function});
    }
};

inline int g_checks = 0;
inline int g_failures = 0;

inline void report_failure(const char* file, int line,
                           std::string_view message) {
    ++g_failures;
    std::cerr << "    " << file << ":" << line << ": " << message << '\n';
}

inline bool approx_equal(double actual, double expected, double tolerance) {
    return std::abs(actual - expected) <= tolerance;
}

inline int run_all() {
    int failed_tests = 0;
    int total_checks = 0;

    for (const TestCase& test : registry()) {
        std::cout << "[ RUN      ] " << test.name << '\n';
        g_checks = 0;
        g_failures = 0;
        try {
            test.function();
        } catch (const std::exception& error) {
            report_failure("<uncaught exception>", 0, error.what());
        } catch (...) {
            report_failure("<uncaught exception>", 0, "unknown exception type");
        }
        total_checks += g_checks;
        if (g_failures == 0) {
            std::cout << "[       OK ] " << test.name << " (" << g_checks
                      << " checks)\n";
        } else {
            ++failed_tests;
            std::cout << "[  FAILED  ] " << test.name << " (" << g_failures
                      << " of " << g_checks << " checks failed)\n";
        }
    }

    const std::size_t total_tests = registry().size();
    std::cout
        << "------------------------------------------------------------\n";
    std::cout << (failed_tests == 0 ? "PASSED" : "FAILED") << ": "
              << (total_tests - static_cast<std::size_t>(failed_tests)) << "/"
              << total_tests << " tests, " << total_checks << " checks\n";
    return failed_tests == 0 ? 0 : 1;
}

}  // namespace dnn::test

#define DNN_TEST(name)                                                  \
    static void name();                                                 \
    static const ::dnn::test::Registrar name##_registrar(#name, &name); \
    static void name()

#define DNN_CHECK(condition)                                          \
    do {                                                              \
        ++::dnn::test::g_checks;                                      \
        if (!(condition)) {                                           \
            ::dnn::test::report_failure(__FILE__, __LINE__,           \
                                        "CHECK failed: " #condition); \
        }                                                             \
    } while (false)

#define DNN_REQUIRE(condition)                                          \
    do {                                                                \
        ++::dnn::test::g_checks;                                        \
        if (!(condition)) {                                             \
            ::dnn::test::report_failure(__FILE__, __LINE__,             \
                                        "REQUIRE failed: " #condition); \
            return;                                                     \
        }                                                               \
    } while (false)

#define DNN_CHECK_NEAR(actual, expected, tolerance)                        \
    do {                                                                   \
        ++::dnn::test::g_checks;                                           \
        const double dnn_test_actual = static_cast<double>(actual);        \
        const double dnn_test_expected = static_cast<double>(expected);    \
        if (!::dnn::test::approx_equal(dnn_test_actual, dnn_test_expected, \
                                       static_cast<double>(tolerance))) {  \
            std::ostringstream dnn_test_oss;                               \
            dnn_test_oss << "CHECK_NEAR failed: " #actual " = "            \
                         << dnn_test_actual << ", expected " #expected     \
                         << " = " << dnn_test_expected << " (tolerance "   \
                         << static_cast<double>(tolerance) << ")";         \
            ::dnn::test::report_failure(__FILE__, __LINE__,                \
                                        dnn_test_oss.str());               \
        }                                                                  \
    } while (false)

#define DNN_CHECK_EQ(actual, expected)                                 \
    do {                                                               \
        ++::dnn::test::g_checks;                                       \
        const auto& dnn_test_actual = (actual);                        \
        const auto& dnn_test_expected = (expected);                    \
        if (!(dnn_test_actual == dnn_test_expected)) {                 \
            std::ostringstream dnn_test_oss;                           \
            dnn_test_oss << "CHECK_EQ failed: " #actual " = "          \
                         << dnn_test_actual << ", expected " #expected \
                         << " = " << dnn_test_expected;                \
            ::dnn::test::report_failure(__FILE__, __LINE__,            \
                                        dnn_test_oss.str());           \
        }                                                              \
    } while (false)

#define DNN_CHECK_THROWS(expression, ExceptionType)                         \
    do {                                                                    \
        ++::dnn::test::g_checks;                                            \
        bool dnn_test_caught = false;                                       \
        bool dnn_test_wrong = false;                                        \
        try {                                                               \
            static_cast<void>(expression);                                  \
        } catch (const ExceptionType&) {                                    \
            dnn_test_caught = true;                                         \
        } catch (const std::exception& dnn_test_error) {                    \
            dnn_test_wrong = true;                                          \
            ::dnn::test::report_failure(                                    \
                __FILE__, __LINE__,                                         \
                std::string("CHECK_THROWS(" #expression                     \
                            ") threw the wrong exception type: ") +         \
                    dnn_test_error.what());                                 \
        } catch (...) {                                                     \
            dnn_test_wrong = true;                                          \
            ::dnn::test::report_failure(__FILE__, __LINE__,                 \
                                        "CHECK_THROWS(" #expression         \
                                        ") threw a non-std exception");     \
        }                                                                   \
        if (!dnn_test_caught && !dnn_test_wrong) {                          \
            ::dnn::test::report_failure(__FILE__, __LINE__,                 \
                                        "CHECK_THROWS failed: " #expression \
                                        " did not throw " #ExceptionType);  \
        }                                                                   \
    } while (false)
