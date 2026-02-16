cmake_minimum_required(VERSION 3.10.0)
project(lwr_evrf VERSION 0.1.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)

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

# 4. Source files
set(SOURCES
    main.cpp
    src/ops.inl
    src/proofs.inl
    src/evrf.inl
)
add_executable(lwr_evrf ${SOURCES})

target_include_directories(lwr_evrf PRIVATE
    ${GMP_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/external/bicycl
    ${CMAKE_CURRENT_SOURCE_DIR}/external/go-lfs
)

target_link_libraries(lwr_evrf PRIVATE
    ${GMP_LIBRARY}
    OpenSSL::SSL
    OpenSSL::Crypto
    bicycl
    OpenMP::OpenMP_CXX
    ${CMAKE_CURRENT_SOURCE_DIR}/external/go-lfs/lfs_wrapper.a
)

enable_testing()
