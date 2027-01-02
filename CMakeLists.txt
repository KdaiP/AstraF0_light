cmake_minimum_required(VERSION 3.18)
project(astraf0_light LANGUAGES CXX)

if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(Python REQUIRED COMPONENTS Interpreter)
find_package(Threads REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)

set(arch "${CMAKE_SYSTEM_PROCESSOR}")
if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    set(arch "${CMAKE_OSX_ARCHITECTURES}")
elseif(MSVC AND CMAKE_CXX_COMPILER_ARCHITECTURE_ID)
    set(arch "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}")
endif()
string(TOLOWER "${arch}" arch)

add_custom_command(OUTPUT weights.inc pairs.inc
    COMMAND Python::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/tools/embed.py"
            "${CMAKE_CURRENT_SOURCE_DIR}/weights/model.bin" weights.inc pairs.inc
    DEPENDS tools/embed.py weights/model.bin VERBATIM)

add_custom_target(embedded_model DEPENDS weights.inc pairs.inc)

add_library(astraf0_light SHARED
    cpp/audio.cpp
    cpp/batch.cpp
    cpp/batch_plan.cpp
    cpp/dispatch.cpp
    cpp/inference.cpp
    cpp/model/weights.cpp
    cpp/parallel.cpp
    cpp/scheduling.cpp
    cpp/windows.cpp)
add_dependencies(astraf0_light embedded_model)
target_link_libraries(astraf0_light PRIVATE Threads::Threads)
target_include_directories(astraf0_light PUBLIC include PRIVATE cpp "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_definitions(astraf0_light PRIVATE ASTRAF0_BUILD)
set_target_properties(astraf0_light PROPERTIES PREFIX "")
if(APPLE)
    set_target_properties(astraf0_light PROPERTIES BUILD_WITH_INSTALL_NAME_DIR ON INSTALL_NAME_DIR "@rpath")
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    set_source_files_properties(
        cpp/batch.cpp cpp/batch_plan.cpp cpp/dispatch.cpp cpp/inference.cpp
        cpp/model/weights.cpp cpp/scheduling.cpp cpp/windows.cpp
        PROPERTIES COMPILE_OPTIONS "$<$<CONFIG:Release>:-Os>")
    set_source_files_properties(cpp/audio.cpp PROPERTIES
        COMPILE_OPTIONS "$<$<CONFIG:Release>:-O2;-ftree-vectorize>")
endif()

include(cmake/Backends.cmake)

install(TARGETS astraf0_light LIBRARY DESTINATION astraf0_light RUNTIME DESTINATION astraf0_light)
