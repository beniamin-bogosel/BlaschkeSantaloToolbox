# Optional native backend for bscvt (clipped Voronoi cells using Geogram).
#
# Using an existing Geogram build (source tree + build directory):
#   cmake -S native -B build/native -DGEOGRAM_ROOT=/path/to/geogram
#   cmake --build build/native
# or with explicit paths:
#   cmake -S native -B build/native -DGEOGRAM_INCLUDE_DIR=.../src/lib \
#         -DGEOGRAM_LIBRARY=.../lib/libgeogram.so
# Without any of these, Geogram is downloaded from GitHub and built
# (library only), which takes a few minutes.
#
# The library is copied into the bscvt package directory, where
# bscvt/_native.py finds it (or set BSCVT_NATIVE_LIB to its path).

cmake_minimum_required(VERSION 3.16)
project(bscvt_native CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(GEOGRAM_ROOT "" CACHE PATH "Geogram source tree containing a build/ directory")
set(GEOGRAM_INCLUDE_DIR "" CACHE PATH "Directory containing geogram/basic/common.h")
set(GEOGRAM_LIBRARY "" CACHE FILEPATH "Path to libgeogram")
set(GEOGRAM_GIT_TAG "v1.9.10" CACHE STRING "Geogram tag to fetch if no build is given")

if(GEOGRAM_ROOT AND NOT GEOGRAM_INCLUDE_DIR)
  set(GEOGRAM_INCLUDE_DIR "${GEOGRAM_ROOT}/src/lib")
endif()
if(GEOGRAM_ROOT AND NOT GEOGRAM_LIBRARY)
  file(GLOB _geo_libs
       "${GEOGRAM_ROOT}/build/*Release*/lib/libgeogram${CMAKE_SHARED_LIBRARY_SUFFIX}"
       "${GEOGRAM_ROOT}/build/*/lib/libgeogram${CMAKE_SHARED_LIBRARY_SUFFIX}")
  list(GET _geo_libs 0 GEOGRAM_LIBRARY)
endif()

add_library(bscvt_native SHARED bscvt_native.cpp)

if(GEOGRAM_INCLUDE_DIR AND GEOGRAM_LIBRARY)
  message(STATUS "Using Geogram: ${GEOGRAM_INCLUDE_DIR}, ${GEOGRAM_LIBRARY}")
  target_include_directories(bscvt_native PRIVATE "${GEOGRAM_INCLUDE_DIR}")
  target_link_libraries(bscvt_native PRIVATE "${GEOGRAM_LIBRARY}")
  get_filename_component(_geo_libdir "${GEOGRAM_LIBRARY}" DIRECTORY)
  set_target_properties(bscvt_native PROPERTIES
                        BUILD_RPATH "${_geo_libdir}" INSTALL_RPATH "${_geo_libdir}")
else()
  message(STATUS "Fetching Geogram ${GEOGRAM_GIT_TAG} from GitHub")
  include(FetchContent)
  set(GEOGRAM_LIB_ONLY ON CACHE BOOL "" FORCE)
  # geogram >= 1.9 links "tbb" on Linux (parallel STL): use the system TBB
  # (e.g. apt install libtbb-dev) if present, otherwise let geogram build
  # oneTBB (its target is called "tbb").
  find_library(BSCVT_SYSTEM_TBB tbb)
  if(BSCVT_SYSTEM_TBB)
    message(STATUS "Using system TBB: ${BSCVT_SYSTEM_TBB}")
    set(GEOGRAM_WITH_TBB OFF CACHE BOOL "" FORCE)
  else()
    message(STATUS "System TBB not found: building oneTBB")
    set(GEOGRAM_WITH_TBB ON CACHE BOOL "" FORCE)
  endif()
  set(GEOGRAM_WITH_GRAPHICS OFF CACHE BOOL "" FORCE)
  set(GEOGRAM_WITH_LUA OFF CACHE BOOL "" FORCE)
  set(GEOGRAM_WITH_HLBFGS OFF CACHE BOOL "" FORCE)
  set(GEOGRAM_WITH_TETGEN OFF CACHE BOOL "" FORCE)
  set(GEOGRAM_WITH_TRIANGLE OFF CACHE BOOL "" FORCE)
  set(GEOGRAM_WITH_EXPLORAGRAM OFF CACHE BOOL "" FORCE)
  set(GEOGRAM_WITH_VORPALINE OFF CACHE BOOL "" FORCE)
  set(VORPALINE_PLATFORM Linux64-gcc-dynamic CACHE STRING "" FORCE)
  FetchContent_Declare(geogram
    GIT_REPOSITORY https://github.com/BrunoLevy/geogram.git
    GIT_TAG ${GEOGRAM_GIT_TAG}
    GIT_SHALLOW TRUE
    GIT_SUBMODULES_RECURSE TRUE)
  FetchContent_MakeAvailable(geogram)
  target_link_libraries(bscvt_native PRIVATE geogram)
  set_target_properties(bscvt_native PROPERTIES
                        BUILD_RPATH "$<TARGET_FILE_DIR:geogram>")
endif()

# copy next to the Python package
add_custom_command(TARGET bscvt_native POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:bscvt_native>
          "${CMAKE_CURRENT_SOURCE_DIR}/../bscvt/$<TARGET_FILE_NAME:bscvt_native>")
