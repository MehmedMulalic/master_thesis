cmake_minimum_required(VERSION 3.20)
project(thesis LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)
FetchContent_Declare(CLI11
    GIT_REPOSITORY https://github.com/CLIUtils/CLI11.git
    GIT_TAG v2.7.2
)
FetchContent_Declare(spdlog
    GIT_REPOSITORY https://github.com/gabime/spdlog.git
    GIT_TAG v1.17.0
)
FetchContent_MakeAvailable(CLI11 spdlog)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)
find_package(AdaptiveCpp REQUIRED)

add_executable(thesis cpp/Solver.cpp cpp/sycl/SyclMethods.cpp cpp/cuda/CudaMethods.cu)
add_sycl_to_target(TARGET thesis SOURCES cpp/Solver.cpp cpp/sycl/SyclMethods.cpp)

target_include_directories(thesis PRIVATE
    "${CMAKE_SOURCE_DIR}/common"
    "${CMAKE_SOURCE_DIR}/cpp"
)

target_link_libraries(thesis PRIVATE
    CLI11::CLI11 spdlog::spdlog Threads::Threads
    CUDA::cudart CUDA::cufft CUDA::cusparse CUDA::nvml
)
