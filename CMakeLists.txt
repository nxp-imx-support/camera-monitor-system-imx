cmake_minimum_required(VERSION 3.6)

project(libcamera-apps VERSION 1.1.0)

if (NOT EXISTS ${CMAKE_BINARY_DIR}/CMakeCache.txt)
    if (NOT CMAKE_BUILD_TYPE)
        set(CMAKE_BUILD_TYPE "Release" CACHE STRING "" FORCE)
        message(STATUS "No previous build - default to Release build")
    endif()
endif()

set (CMAKE_EXPORT_COMPILE_COMMANDS ON)
set (CMAKE_CXX_STANDARD 17)
add_compile_options(-Wall -Wextra -pedantic -Wno-unused-parameter -faligned-new -Werror -Wfatal-errors)
add_definitions(-D_FILE_OFFSET_BITS=64)

set(INCLUDE_INSTALL_DIR "${CMAKE_INSTALL_PREFIX}/include")

if (CMAKE_COMPILER_IS_GNUCXX)
    add_compile_options(-Wno-psabi)
endif()

option(BUILD_SHARED_LIBS "Build using shared libraries" ON)

IF (NOT ENABLE_COMPILE_FLAGS_FOR_TARGET)
    # On a Pi this will give us armhf or arm64.
    execute_process(COMMAND dpkg-architecture -qDEB_HOST_ARCH
        OUTPUT_VARIABLE ENABLE_COMPILE_FLAGS_FOR_TARGET OUTPUT_STRIP_TRAILING_WHITESPACE)
endif()
message(STATUS "Platform: ${ENABLE_COMPILE_FLAGS_FOR_TARGET}")
if ("${ENABLE_COMPILE_FLAGS_FOR_TARGET}" STREQUAL "arm64")
    # 64-bit binaries can be fully optimised.
    add_definitions(-ftree-vectorize)
elseif ("${ENABLE_COMPILE_FLAGS_FOR_TARGET}" STREQUAL "armv8-neon")
    # Only build with 32-bit Pi 3/4 specific optimisations if requested on the command line.
    add_definitions(-mfpu=neon-fp-armv8 -ftree-vectorize)
endif()

# Source package generation setup.
set(CPACK_GENERATOR "TXZ")
set(CPACK_PACKAGE_FILE_NAME "libcamera-apps-build")
set(CPACK_SOURCE_GENERATOR "TXZ")
set(CPACK_INSTALL_SCRIPTS ${CMAKE_SOURCE_DIR}/package.cmake)
set(CPACK_SOURCE_PACKAGE_FILE_NAME "libcamera-apps-src")
set(CPACK_SOURCE_IGNORE_FILES "/\.git*;/build;")
include(CPack)

find_package(PkgConfig REQUIRED)

pkg_check_modules(LIBCAMERA REQUIRED libcamera)
message(STATUS "libcamera library found:")
message(STATUS "    version: ${LIBCAMERA_VERSION}")
message(STATUS "    libraries: ${LIBCAMERA_LINK_LIBRARIES}")
message(STATUS "    include path: ${LIBCAMERA_INCLUDE_DIRS}")
pkg_check_modules(LIBGBM REQUIRED gbm)
message(STATUS "libgbm library found:")
message(STATUS "    version: ${LIBGBM_VERSION}")
message(STATUS "    libraries: ${LIBGBM_LINK_LIBRARIES}")
message(STATUS "    include path: ${LIBGBM_INCLUDE_DIRS}")
include_directories(${CMAKE_SOURCE_DIR} ${LIBCAMERA_INCLUDE_DIRS})

set(CMS_PLATFORM "imx95" CACHE STRING "Target SoC for the CMS demo")
set_property(CACHE CMS_PLATFORM PROPERTY STRINGS imx95 imx952)
if(CMS_PLATFORM STREQUAL "imx95")
    set(CMS_NPU_MODEL_SUFFIX "95")
    set(CMS_NPU_DETECTION_INTERVAL 1)
elseif(CMS_PLATFORM STREQUAL "imx952")
    set(CMS_NPU_MODEL_SUFFIX "952")
    set(CMS_NPU_DETECTION_INTERVAL 1)
else()
    message(FATAL_ERROR "Unsupported CMS_PLATFORM '${CMS_PLATFORM}'; use imx95 or imx952")
endif()

set(CMS_MODEL_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/preview/models")
set(CMS_MODEL_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/models")
set(CMS_NPU_MODEL_STEM "ssdlite_mobilenet_v2_coco_quant_uint8_float32_no_postprocess_neutron")
configure_file("${CMS_MODEL_SOURCE_DIR}/${CMS_NPU_MODEL_STEM}_${CMS_NPU_MODEL_SUFFIX}.tflite"
               "${CMS_MODEL_OUTPUT_DIR}/${CMS_NPU_MODEL_STEM}.tflite" COPYONLY)
foreach(model_file IN ITEMS ssd_mobilenet_v1_quant.tflite coco_labels_list_cpu.txt coco_labels_list_npu.txt)
    configure_file("${CMS_MODEL_SOURCE_DIR}/${model_file}" "${CMS_MODEL_OUTPUT_DIR}/${model_file}" COPYONLY)
endforeach()
message(STATUS "CMS platform: ${CMS_PLATFORM}; NPU detection interval: ${CMS_NPU_DETECTION_INTERVAL}")

add_subdirectory(core)
add_definitions(-DCMS_NPU_DETECTION_INTERVAL=${CMS_NPU_DETECTION_INTERVAL})
add_subdirectory(preview)
add_subdirectory(apps)
