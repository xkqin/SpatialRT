cmake_minimum_required(VERSION 3.18)

project(spatialrt LANGUAGES CXX)
set(SPATIALRT_NATIVE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/src/spatialrt/_csrc)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(APPLE)
  enable_language(OBJCXX)
  add_library(spatialrt_metal SHARED
    ${SPATIALRT_NATIVE_DIR}/splitspace_metal.mm
  )
  target_include_directories(spatialrt_metal PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
  )
  target_compile_options(spatialrt_metal PRIVATE -fobjc-arc -O3)
  target_link_libraries(spatialrt_metal PRIVATE
    "-framework Foundation"
    "-framework Metal"
  )
  set_target_properties(spatialrt_metal PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME "spatialrt_metal"
  )
  install(TARGETS spatialrt_metal
    LIBRARY DESTINATION spatialrt/_bin
  )
  install(FILES
    ${SPATIALRT_NATIVE_DIR}/splitspace_kernels.metal
    ${SPATIALRT_NATIVE_DIR}/splitspace_metal.h
    ${SPATIALRT_NATIVE_DIR}/splitspace_metal.mm
    DESTINATION spatialrt/_csrc
  )
else()
  enable_language(CUDA)
  # Default to NVIDIA Ampere, Ada Lovelace, and Hopper.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90")
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  add_library(spatialrt_cuda SHARED
    ${SPATIALRT_NATIVE_DIR}/splitspace_kernels.cu
  )
  target_include_directories(spatialrt_cuda PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/csrc
  )
  target_compile_definitions(spatialrt_cuda PRIVATE SPATIALRT_EXPORTS=1)
  target_compile_options(spatialrt_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
  )
  set_target_properties(spatialrt_cuda PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_RUNTIME_LIBRARY Static
    OUTPUT_NAME "spatialrt_cuda"
  )
  install(TARGETS spatialrt_cuda
    LIBRARY DESTINATION spatialrt/_bin
    RUNTIME DESTINATION spatialrt/_bin
  )
endif()
