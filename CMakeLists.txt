cmake_minimum_required(VERSION 3.14.0)

# Recent macOS Command Line Tools can pair an older AppleClang with libc++
# headers that require newer compiler builtins. Prefer Homebrew LLVM when it is
# installed, while preserving explicitly supplied CMAKE_<LANG>_COMPILER values.
if(APPLE AND NOT DEFINED CMAKE_C_COMPILER AND NOT DEFINED CMAKE_CXX_COMPILER)
    find_program(LWR_EVRF_CLANG NAMES clang
        HINTS /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin
        NO_DEFAULT_PATH
    )
    find_program(LWR_EVRF_CLANGXX NAMES clang++
        HINTS /opt/homebrew/opt/llvm/bin /usr/local/opt/llvm/bin
        NO_DEFAULT_PATH
    )
    if(LWR_EVRF_CLANG AND LWR_EVRF_CLANGXX)
        set(CMAKE_C_COMPILER "${LWR_EVRF_CLANG}" CACHE FILEPATH "" FORCE)
        set(CMAKE_CXX_COMPILER "${LWR_EVRF_CLANGXX}" CACHE FILEPATH "" FORCE)
    endif()
endif()

project(lwr_evrf VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---- Dependencies ----

# 1. GMP
find_path(GMP_INCLUDE_DIR gmp.h
    HINTS /opt/homebrew/include /usr/local/include
)
find_library(GMP_LIBRARY NAMES gmp
    HINTS /opt/homebrew/lib /usr/local/lib
)
if (NOT GMP_INCLUDE_DIR OR NOT GMP_LIBRARY)
    message(FATAL_ERROR "Could not find GMP")
endif()

# 2. OpenSSL
find_package(OpenSSL REQUIRED)

# 3. BICYCL
add_subdirectory(external/bicycl ${CMAKE_BINARY_DIR}/external/bicycl)

# 4. OpenMP
find_package(OpenMP REQUIRED)

# ---- Google Test & Google Benchmark via FetchContent ----

include(FetchContent)

FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.14.0
)

FetchContent_Declare(
    googlebenchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG        v1.8.3
)

# Prevent benchmark from building its own tests
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
# Prevent googletest from overriding compiler/linker settings on Windows
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
# Google Benchmark 1.8.3's try_run-based regex probe fails with recent CMake
# releases on some toolchains. The project requires C++17, so select its
# standard-library regex backend explicitly rather than relying on that probe.
set(HAVE_STD_REGEX ON CACHE BOOL "Use the standard-library regex backend" FORCE)

FetchContent_MakeAvailable(googletest googlebenchmark)

# ---- Interface library for shared includes/links ----

add_library(lwr_evrf_common INTERFACE)

target_include_directories(lwr_evrf_common INTERFACE
    ${GMP_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/external/bicycl
    ${CMAKE_CURRENT_SOURCE_DIR}/external/go-lfs
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(lwr_evrf_common INTERFACE
    ${GMP_LIBRARY}
    OpenSSL::SSL
    OpenSSL::Crypto
    bicycl
    OpenMP::OpenMP_CXX
    ${CMAKE_CURRENT_SOURCE_DIR}/external/go-lfs/lfs_wrapper.a
)

# ---- Tests ----

enable_testing()

add_executable(lwr_evrf_tests
    test/test_all.cpp
)
target_link_libraries(lwr_evrf_tests PRIVATE lwr_evrf_common GTest::gtest_main)
target_include_directories(lwr_evrf_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

include(GoogleTest)
gtest_discover_tests(lwr_evrf_tests)

# ---- Benchmarks ----

add_executable(lwr_evrf_bench
    bench/bench_all.cpp
)
target_link_libraries(lwr_evrf_bench PRIVATE lwr_evrf_common benchmark::benchmark_main)
target_include_directories(lwr_evrf_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# ---- eVRF Demo ----

add_executable(evrf_demo examples/evrf_demo.cpp)
target_link_libraries(evrf_demo PRIVATE lwr_evrf_common)
target_include_directories(evrf_demo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
