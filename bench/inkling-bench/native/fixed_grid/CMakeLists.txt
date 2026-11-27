cmake_minimum_required(VERSION 3.25)
project(inkling_metal LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(Python 3.13 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(nanobind CONFIG REQUIRED)
find_package(MLX CONFIG REQUIRED)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/libimc.a
  COMMAND rustc --edition=2021 --crate-type=staticlib -C opt-level=3
    ${CMAKE_CURRENT_SOURCE_DIR}/planner.rs -o ${CMAKE_CURRENT_BINARY_DIR}/libimc.a
  DEPENDS planner.rs VERBATIM)
add_custom_command(OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/shaders.h
  COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/shaders.py ${CMAKE_CURRENT_BINARY_DIR}/shaders.h
  DEPENDS shaders.py VERBATIM)
add_custom_target(imc_build DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/libimc.a ${CMAKE_CURRENT_BINARY_DIR}/shaders.h)
nanobind_add_module(_inkling_metal_mlx NB_STATIC NB_DOMAIN mlx bridge.cpp)
add_dependencies(_inkling_metal_mlx imc_build)
target_include_directories(_inkling_metal_mlx PRIVATE ${MLX_INCLUDE_DIRS} ${CMAKE_CURRENT_BINARY_DIR})
target_link_libraries(_inkling_metal_mlx PRIVATE mlx ${CMAKE_CURRENT_BINARY_DIR}/libimc.a "-framework Metal" "-framework Foundation")
