cmake_minimum_required(VERSION 3.22)

set(
  HAGELSLAG_LLVM_ROOT
  "${CMAKE_CURRENT_SOURCE_DIR}/.toolchains/llvm-21.1.8"
  CACHE PATH "LLVM installation used to compile and differentiate Hagelslag")
set(
  HAGELSLAG_ENZYME_ROOT
  "${CMAKE_CURRENT_SOURCE_DIR}/.toolchains/enzyme-5525ebadc8fd-llvm21-build/Enzyme"
  CACHE PATH "Directory containing LLVMEnzyme-21.so")

if(NOT DEFINED CMAKE_C_COMPILER)
  set(CMAKE_C_COMPILER "${HAGELSLAG_LLVM_ROOT}/bin/clang" CACHE FILEPATH "" FORCE)
endif()
if(NOT DEFINED CMAKE_CXX_COMPILER)
  set(CMAKE_CXX_COMPILER "${HAGELSLAG_LLVM_ROOT}/bin/clang++" CACHE FILEPATH "" FORCE)
endif()

project(hagelslag LANGUAGES C CXX)

include(CTest)

# Instruction set for every native object. "native" is right on AVX2 hosts.
# On AVX-512 hosts Enzyme cannot type the vectorised pointer loads it produces
# and the differentiation pass fails; set e.g. -DHAGELSLAG_ARCH=x86-64-v3.
set(HAGELSLAG_ARCH "native" CACHE STRING "Value passed to -march")

option(HAGELSLAG_BUILD_DOUBLE "Build the double-precision Python module" OFF)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_VARIABLE HAGELSLAG_NANOBIND_CMAKE_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
  COMMAND_ERROR_IS_FATAL ANY)
list(PREPEND CMAKE_PREFIX_PATH "${HAGELSLAG_NANOBIND_CMAKE_DIR}")
find_package(nanobind CONFIG REQUIRED)
find_package(OpenMP REQUIRED)

set(HAGELSLAG_COMPACT_NSEARCH_DIR "${CMAKE_CURRENT_SOURCE_DIR}/extern/CompactNSearch")
set(HAGELSLAG_TREE_NSEARCH_DIR "${CMAKE_CURRENT_SOURCE_DIR}/extern/TreeNSearch")
set(HAGELSLAG_LLVM_LINK "${HAGELSLAG_LLVM_ROOT}/bin/llvm-link")
set(HAGELSLAG_OPT "${HAGELSLAG_LLVM_ROOT}/bin/opt")
set(HAGELSLAG_CLANGXX "${HAGELSLAG_LLVM_ROOT}/bin/clang++")
set(HAGELSLAG_ENZYME_PLUGIN "${HAGELSLAG_ENZYME_ROOT}/LLVMEnzyme-21.so")

foreach(required_tool
    "${HAGELSLAG_LLVM_LINK}"
    "${HAGELSLAG_OPT}"
    "${HAGELSLAG_CLANGXX}"
    "${HAGELSLAG_ENZYME_PLUGIN}")
  if(NOT EXISTS "${required_tool}")
    message(FATAL_ERROR "Required native differentiation tool is missing: ${required_tool}")
  endif()
endforeach()

set(HAGELSLAG_NATIVE_CORE_SOURCES
  hagelslag/sim/_simulation.cpp
  hagelslag/sim/_scene_loader.cpp
  hagelslag/geometry/_particle_sampling.cpp
  hagelslag/geometry/_signed_distance_geometry.cpp
  hagelslag/boundaries/_rigid_boundary_model.cpp
  hagelslag/boundaries/_boundary_model_akinci2012.cpp
  hagelslag/boundaries/_boundary_no_slip.cpp
  hagelslag/boundaries/_boundary_model_bender2019.cpp
  hagelslag/boundaries/_bender_boundary_map.cpp
  hagelslag/boundaries/_bender_boundary.cpp
  hagelslag/boundaries/_box_wall_integral.cpp
  hagelslag/boundaries/_wall_face.cpp
  hagelslag/boundaries/_rigid_contact_generator.cpp
  hagelslag/boundaries/_rigid_contact_geometry.cpp
  hagelslag/boundaries/_rigid_contact_solver.cpp
  hagelslag/search/_neighborhood_search.cpp
  hagelslag/search/_tree_search.cpp
  hagelslag/solvers/sph/_time_step.cpp
  hagelslag/solvers/sph/_gradient_correction.cpp
  hagelslag/forces/viscosity/_viscosity_state.cpp
  hagelslag/forces/viscosity/_viscosity_standard.cpp
  hagelslag/forces/viscosity/_viscosity_bender2017.cpp
  hagelslag/forces/viscosity/_viscosity_weiler2018.cpp
  hagelslag/forces/viscosity/_viscosity_weiler2018_corrected.cpp
  hagelslag/forces/viscosity/_viscosity_takahashi2015.cpp
  hagelslag/forces/vorticity/_vorticity_state.cpp
  hagelslag/solvers/dfsph/_time_step_dfsph.cpp
  hagelslag/solvers/dfsph/_time_step_dfsph_divergence.cpp
  hagelslag/solvers/dfsph/_time_step_dfsph_factor.cpp
  hagelslag/solvers/dfsph/_time_step_dfsph_pressure.cpp
  hagelslag/solvers/dfsph/_time_step_dfsph_step.cpp
  hagelslag/solvers/dfsph/_time_step_divergence_free.cpp
  hagelslag/solvers/dfsph/_body_coupling.cpp
  hagelslag/solvers/dfsph/_coarse_pressure.cpp
  hagelslag/solvers/dfsph/_corrected_projection.cpp
  hagelslag/solvers/dfsph/_face_areas.cpp
  hagelslag/solvers/dfsph/_dfsph_simulation_factory.cpp
  hagelslag/solvers/dfsph/_step_record_dfsph.cpp
  extern/CompactNSearch/src/CompactNSearch.cpp)

# TreeNSearch is compiled as an ordinary object rather than through the Enzyme
# bitcode pipeline. Nothing in it carries differentiable state -- it produces
# neighbour indices, and the kernel gradients that Enzyme does differentiate
# are computed from those indices by hagelslag's own code. Running taskflow's
# thread pool and its atomics through the differentiation pass would cost
# build time and Enzyme warnings for a derivative that is identically zero.
add_library(hagelslag_tree_nsearch STATIC
  extern/TreeNSearch/TreeNSearch/source/TreeNSearch.cpp)
target_include_directories(hagelslag_tree_nsearch PUBLIC
  "${HAGELSLAG_TREE_NSEARCH_DIR}/TreeNSearch/source"
  "${HAGELSLAG_TREE_NSEARCH_DIR}/extern")
target_compile_options(hagelslag_tree_nsearch PRIVATE
  -O3 -march=${HAGELSLAG_ARCH} -fno-math-errno -Wno-ignored-attributes)
target_link_libraries(hagelslag_tree_nsearch PUBLIC OpenMP::OpenMP_CXX)
set_property(TARGET hagelslag_tree_nsearch PROPERTY CXX_STANDARD 20)

# Taskflow's thread pool parks workers on std::atomic::wait, whose out-of-line
# helpers (std::__detail::__wait_impl and friends) are GLIBCXX_3.4.35 -- newer
# than the libstdc++ that ships with many Python distributions, including the
# conda runtime this project is usually imported under. The toolchain's own
# libstdc++ has them, so the C++ runtime is linked statically into the module
# rather than resolved against whatever the interpreter happens to load first.
# Without this the extension builds cleanly and then fails at import with a
# missing-version ImportError.
set(HAGELSLAG_CXX_RUNTIME_LINK_OPTIONS -static-libstdc++ -static-libgcc)

function(hagelslag_add_native_module precision use_double)
  set(bitcode_directory "${CMAKE_CURRENT_BINARY_DIR}/bitcode/${precision}")
  set(bitcode_files)
  foreach(source IN LISTS HAGELSLAG_NATIVE_CORE_SOURCES)
    string(MD5 source_id "${source}")
    set(bitcode_file "${bitcode_directory}/${source_id}.bc")
    set(dependency_file "${bitcode_directory}/${source_id}.d")
    set(precision_flags)
    if(use_double)
      list(APPEND precision_flags -DUSE_DOUBLE)
    endif()
    add_custom_command(
      OUTPUT "${bitcode_file}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${bitcode_directory}"
      COMMAND
        "${HAGELSLAG_CLANGXX}"
        -std=c++20 -O3 -gline-tables-only -DNDEBUG
        -march=${HAGELSLAG_ARCH} -fno-math-errno -fopenmp -fPIC -emit-llvm -MMD
        "-MF${dependency_file}" -c
        ${precision_flags}
        "-I${CMAKE_CURRENT_SOURCE_DIR}"
        "-I${HAGELSLAG_COMPACT_NSEARCH_DIR}/include"
        "-I${HAGELSLAG_TREE_NSEARCH_DIR}/TreeNSearch/source"
        "-I${HAGELSLAG_TREE_NSEARCH_DIR}/extern"
        "${CMAKE_CURRENT_SOURCE_DIR}/${source}"
        -o "${bitcode_file}"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${source}"
      DEPFILE "${dependency_file}"
      VERBATIM)
    list(APPEND bitcode_files "${bitcode_file}")
  endforeach()

  set(linked_bitcode "${bitcode_directory}/hagelslag-linked.bc")
  set(differentiated_bitcode "${bitcode_directory}/hagelslag-differentiated.bc")
  set(native_object "${bitcode_directory}/hagelslag-native.o")
  add_custom_command(
    OUTPUT "${native_object}"
    COMMAND "${HAGELSLAG_LLVM_LINK}" ${bitcode_files} -o "${linked_bitcode}"
    COMMAND
      "${HAGELSLAG_OPT}"
      "-load-pass-plugin=${HAGELSLAG_ENZYME_PLUGIN}"
      -passes=enzyme
      "${linked_bitcode}"
      -o "${differentiated_bitcode}"
    COMMAND
      "${HAGELSLAG_CLANGXX}" -O3 -gline-tables-only -fPIC -c
      "${differentiated_bitcode}" -o "${native_object}"
    DEPENDS ${bitcode_files} "${HAGELSLAG_ENZYME_PLUGIN}"
    VERBATIM)
  set_source_files_properties("${native_object}" PROPERTIES EXTERNAL_OBJECT TRUE GENERATED TRUE)

  set(module_name "_native_${precision}")
  nanobind_add_module(
    "${module_name}"
    NB_STATIC
    NB_DOMAIN "hagelslag_${precision}"
    NOSTRIP
    hagelslag/sim/_bindings.cpp
    hagelslag/sim/_step_record_bindings.cpp
    "${native_object}")
  target_include_directories(
    "${module_name}" PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${HAGELSLAG_COMPACT_NSEARCH_DIR}/include"
    "${HAGELSLAG_TREE_NSEARCH_DIR}/TreeNSearch/source"
    "${HAGELSLAG_TREE_NSEARCH_DIR}/extern")
  target_compile_definitions(
    "${module_name}" PRIVATE
    HAGELSLAG_NATIVE_MODULE_NAME=${module_name})
  if(use_double)
    target_compile_definitions("${module_name}" PRIVATE USE_DOUBLE)
  endif()
  target_compile_options("${module_name}" PRIVATE -O3 -march=${HAGELSLAG_ARCH}
                                                  -fno-math-errno)
  target_link_libraries("${module_name}" PRIVATE OpenMP::OpenMP_CXX
                                                hagelslag_tree_nsearch)
  target_link_options("${module_name}" PRIVATE
                      ${HAGELSLAG_CXX_RUNTIME_LINK_OPTIONS})
  set_target_properties(
    "${module_name}" PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/hagelslag/sim")
  install(TARGETS "${module_name}" LIBRARY DESTINATION hagelslag/sim)

  if(BUILD_TESTING AND NOT use_double)
    add_executable(hagelslag_native_tests tests/native/test_solver.cpp
                   "${native_object}")
    target_include_directories(
      hagelslag_native_tests PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}")
    target_include_directories(
      hagelslag_native_tests SYSTEM PRIVATE
      "${HAGELSLAG_COMPACT_NSEARCH_DIR}/include"
      "${HAGELSLAG_TREE_NSEARCH_DIR}/TreeNSearch/source"
      "${HAGELSLAG_TREE_NSEARCH_DIR}/extern")
    target_compile_options(
      hagelslag_native_tests PRIVATE -O3 -march=${HAGELSLAG_ARCH} -fno-math-errno
                                      -Wall -Wextra
                                      -Wpedantic -Werror)
    target_link_libraries(hagelslag_native_tests PRIVATE OpenMP::OpenMP_CXX
                                                         hagelslag_tree_nsearch)
    add_test(NAME native_solver_units COMMAND hagelslag_native_tests)
  endif()
endfunction()

hagelslag_add_native_module(f32 FALSE)
if(HAGELSLAG_BUILD_DOUBLE)
  hagelslag_add_native_module(f64 TRUE)
endif()
