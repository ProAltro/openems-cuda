cmake_minimum_required(VERSION 3.18)
project(openems_cuda LANGUAGES CXX CUDA)

# ── compiler settings ────────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# RTX 4050 = Ada Lovelace SM 8.9
set(CMAKE_CUDA_ARCHITECTURES 89 CACHE STRING "CUDA compute capability")

# ── openEMS paths ─────────────────────────────────────────────────────────────
# Source tree: for internal headers (engine.h, operator.h, extensions/, etc.)
set(OPENEMS_SRC "${CMAKE_CURRENT_SOURCE_DIR}/.."
    CACHE PATH "Path to openEMS source tree")

# Install prefix of the openEMS build this tree is part of
set(OPENEMS_INSTALL "${CMAKE_BINARY_DIR}"
    CACHE PATH "Path to openEMS build/installation prefix")

# CSXCAD install prefix (default to the same prefix used for openEMS)
set(CSXCAD_INSTALL "${CMAKE_INSTALL_PREFIX}"
    CACHE PATH "Path to CSXCAD installation prefix")

# ── dependencies ─────────────────────────────────────────────────────────────
find_package(CUDAToolkit REQUIRED)
find_package(pybind11 REQUIRED)

# HDF5 (needed by openEMS; link here so our shared lib resolves it too)
find_package(HDF5 COMPONENTS C HL REQUIRED)

# ── openems_cuda shared library ───────────────────────────────────────────────
add_library(openems_cuda SHARED
    src/engine_cuda.cu
    src/batch_engine_cuda.cu
    src/batch_runner.cpp
    src/mem_batch_runner.cpp
    src/openems_cuda.cpp
    src/cuda_port_monitor.cu
    src/cuda_nf2ff.cu
    src/cuda_energy_monitor.cu
    extensions/engine_ext_cuda_pml.cu
    extensions/engine_ext_cuda_exc.cu
    extensions/engine_ext_cuda_mur_abc.cu
    extensions/engine_ext_cuda_lumpedrlc.cu
)

target_include_directories(openems_cuda PUBLIC
    include
    extensions
    # Internal openEMS source headers (engine, operator, extensions)
    ${OPENEMS_SRC}
    ${OPENEMS_SRC}/FDTD
    ${OPENEMS_SRC}/tools
    ${OPENEMS_SRC}/Common
    # Locally built openEMS public header
    ${OPENEMS_INSTALL}/include
    ${OPENEMS_INSTALL}/include/openEMS
    # CSXCAD headers (from system/opt install)
    ${CSXCAD_INSTALL}/include
    ${CSXCAD_INSTALL}/include/CSXCAD
    ${CSXCAD_INSTALL}/include
    ${HDF5_INCLUDE_DIRS}
)

if (TARGET openEMS)
    # Building as a subdirectory of openEMS — link the CMake target directly
    set(OPENEMS_LIB openEMS)
else()
    # Standalone build — link the installed library
    set(OPENEMS_LIB ${OPENEMS_INSTALL}/lib/libopenEMS.so)
endif()

target_link_libraries(openems_cuda PUBLIC
    CUDA::cudart
    ${OPENEMS_LIB}
    ${CSXCAD_INSTALL}/lib/libCSXCAD.so
    ${HDF5_LIBRARIES}
    ${HDF5_HL_LIBRARIES}
)

target_compile_options(openems_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native>
)

# ── Python extension: pyopenems_cuda ─────────────────────────────────────────
pybind11_add_module(pyopenems_cuda python/bindings.cpp)
target_include_directories(pyopenems_cuda PRIVATE
    include extensions
    ${OPENEMS_SRC} ${OPENEMS_SRC}/FDTD ${OPENEMS_SRC}/tools ${OPENEMS_SRC}/Common
    ${OPENEMS_INSTALL}/include ${OPENEMS_INSTALL}/include/openEMS
    ${CSXCAD_INSTALL}/include ${CSXCAD_INSTALL}/include/CSXCAD
    ${HDF5_INCLUDE_DIRS}
)
target_link_libraries(pyopenems_cuda PRIVATE openems_cuda)

# ── install ───────────────────────────────────────────────────────────────────
install(TARGETS openems_cuda pyopenems_cuda
        LIBRARY DESTINATION lib
        RUNTIME DESTINATION bin)
install(DIRECTORY python/openems_cuda DESTINATION lib/python3/dist-packages)
