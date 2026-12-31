# SPDX-License-Identifier: Apache-2.0
# Out-of-tree Glitter Sparkle plugin + standalone server for SparkOmni
# (MiniCPM-o 5.5 35B-A3B NVFP4 + DSpark-15 + Whisper-24L + MiniCPMV4_7 + MiniCPMTTS).
# Builds against an installed public Apache-2.0 Glitter SDK (`find_package(Glitter REQUIRED)`).
cmake_minimum_required(VERSION 3.22)
project(sparkomni_sparkle VERSION 0.3.0 LANGUAGES CXX)

find_package(Glitter REQUIRED)
if(GLITTER_HAS_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
endif()

find_package(ZLIB QUIET)
find_package(JPEG QUIET)

set(MINICPMO_SOURCES
  minicpmo_tokenizer.cpp
  minicpmo_chat.cpp
  dspark_minicpmo.cpp
  omni_minicpmo.cpp
  minicpmo.cpp
  sparkle_minicpmo.cpp
  server.cpp
)
if(GLITTER_HAS_CUDA)
  list(APPEND MINICPMO_SOURCES
    kernels_proj.cu
    kernels_gdn.cu
    kernels_attn.cu
    kernels_moe.cu
    kernels_dspark.cu
    kernels_omni.cu
  )
endif()

glitter_add_external_sparkle(minicpmo STRICT_CUDA ${MINICPMO_SOURCES})
target_include_directories(glitter_sparkle_minicpmo PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")

if(GLITTER_HAS_CUDA)
  target_compile_definitions(glitter_sparkle_minicpmo PRIVATE
    C8_H=2048u
    C8_I=512u
    QDF_REPEAT=2
  )
  target_link_libraries(glitter_sparkle_minicpmo PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)
endif()
if(ZLIB_FOUND)
  target_compile_definitions(glitter_sparkle_minicpmo PRIVATE GLITTER_HAS_ZLIB=1)
  target_link_libraries(glitter_sparkle_minicpmo PRIVATE ZLIB::ZLIB)
else()
  target_compile_definitions(glitter_sparkle_minicpmo PRIVATE GLITTER_HAS_ZLIB=0)
endif()
if(JPEG_FOUND)
  target_compile_definitions(glitter_sparkle_minicpmo PRIVATE GLITTER_HAS_JPEG=1)
  target_link_libraries(glitter_sparkle_minicpmo PRIVATE JPEG::JPEG)
else()
  target_compile_definitions(glitter_sparkle_minicpmo PRIVATE GLITTER_HAS_JPEG=0)
endif()

add_executable(sparkomni-server sparkomni_server_main.cpp)
target_compile_features(sparkomni-server PRIVATE cxx_std_20)
target_compile_options(sparkomni-server PRIVATE -Wall -Wextra -Wpedantic -O3 -fno-rtti)
target_link_libraries(sparkomni-server PRIVATE glitter_sparkle_minicpmo Glitter::runtime)
if(APPLE)
  set(_bin_rpath "@loader_path/../lib;@loader_path/../lib/glitter/sparkles;@loader_path/sparkles")
else()
  set(_bin_rpath "\$ORIGIN/../lib:\$ORIGIN/../lib/glitter/sparkles:\$ORIGIN/sparkles")
endif()
set_target_properties(sparkomni-server PROPERTIES
  BUILD_RPATH "${_bin_rpath}"
  INSTALL_RPATH "${_bin_rpath}"
)

install(TARGETS glitter_sparkle_minicpmo
  LIBRARY DESTINATION "${GLITTER_SPARKLE_INSTALL_DIR}"
)
install(TARGETS sparkomni-server
  RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
)
