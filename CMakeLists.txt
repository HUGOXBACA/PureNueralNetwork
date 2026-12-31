cmake_minimum_required(VERSION 3.20)
project(dnn LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(DNN_USE_ACCELERATE "Use Apple Accelerate (system framework) for GEMM" ON)
option(DNN_BUILD_APPS "Build the training/demo apps" ON)
option(DNN_BUILD_TESTS "Build the test suite" ON)

add_library(dnn STATIC
    src/idx.cpp
    src/initializer.cpp
    src/layer.cpp
    src/loss.cpp
    src/matrix.cpp
    src/network.cpp
    src/optimizer.cpp
    src/random.cpp
)
target_include_directories(dnn PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(dnn PUBLIC cxx_std_20)

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(dnn PRIVATE
        -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
        -Wold-style-cast -Wnon-virtual-dtor -Woverloaded-virtual
        -Wnull-dereference -Wdouble-promotion -Wformat=2
    )
endif()

if(DNN_USE_ACCELERATE AND APPLE)
    target_compile_definitions(dnn PUBLIC DNN_USE_ACCELERATE ACCELERATE_NEW_LAPACK)
    target_link_libraries(dnn PUBLIC "-framework Accelerate")
endif()

if(DNN_BUILD_APPS)
    foreach(app train_xor train_two_moons train_mnist)
        add_executable(${app} apps/${app}.cpp)
        target_link_libraries(${app} PRIVATE dnn)
    endforeach()
endif()

if(DNN_BUILD_TESTS)
    enable_testing()
    add_executable(dnn_tests
        tests/test_idx.cpp
        tests/test_layers.cpp
        tests/test_main.cpp
        tests/test_matrix.cpp
        tests/test_training.cpp
    )
    target_link_libraries(dnn_tests PRIVATE dnn)
    add_test(NAME dnn_tests COMMAND dnn_tests)
endif()
