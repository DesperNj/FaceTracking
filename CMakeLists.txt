cmake_minimum_required(VERSION 3.16)

project(CvPlayground LANGUAGES C CXX)


set(PROJECT_TARGET Main)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set_property(GLOBAL PROPERTY USE_FOLDERS ON)
add_compile_definitions(NOMINMAX)

include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/utils.cmake)

set(PROJECT_SOURCES_DIR ${CMAKE_CURRENT_SOURCE_DIR}/sources)
set(PROJECT_LIBS_DIR ${CMAKE_CURRENT_SOURCE_DIR}/libs)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

file(GLOB_RECURSE PROJECT_SOURCES CONFIGURE_DEPENDS
    ${PROJECT_SOURCES_DIR}/*.c
    ${PROJECT_SOURCES_DIR}/*.cc
    ${PROJECT_SOURCES_DIR}/*.cpp
    ${PROJECT_SOURCES_DIR}/*.cxx
)

file(GLOB_RECURSE PROJECT_HEADERS CONFIGURE_DEPENDS
    ${PROJECT_SOURCES_DIR}/*.h
    ${PROJECT_SOURCES_DIR}/*.hh
    ${PROJECT_SOURCES_DIR}/*.hpp
    ${PROJECT_SOURCES_DIR}/*.hxx
)

if(NOT PROJECT_SOURCES)
    message(FATAL_ERROR "No source files found in: ${PROJECT_SOURCES_DIR}")
endif()

add_executable(${PROJECT_TARGET}
    ${PROJECT_SOURCES}
    ${PROJECT_HEADERS}
)

target_include_directories(${PROJECT_TARGET} PRIVATE
    ${PROJECT_SOURCES_DIR}
)


GENERATE_MODELS_PATHS()
target_include_directories(${PROJECT_TARGET} PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
)


set(AUTO_LIBRARY_TARGETS "")
set(MANUAL_LIBRARY_TARGETS "")

if(EXISTS ${PROJECT_LIBS_DIR})
    target_include_directories(${PROJECT_TARGET} PRIVATE ${PROJECT_LIBS_DIR})

    set(OpenCV_DIR "${PROJECT_LIBS_DIR}/opencv")

    find_package(OpenCV REQUIRED COMPONENTS
        core
        imgproc
        imgcodecs
        highgui
        videoio
    )

    target_link_libraries(${PROJECT_TARGET} PRIVATE
        ${OpenCV_LIBS}
    )

    set_target_properties(Main PROPERTIES
        VS_DEBUGGER_ENVIRONMENT
        "OPENCV_OPENCL_RUNTIME=disabled"
    )

    set(OPENCV_DLL_DIR "${OpenCV_DIR}/x64/vc16/bin/")

    set(REQUIRED_DLLS
        "${OPENCV_DLL_DIR}/opencv_world4120.dll"
        "${OPENCV_DLL_DIR}/opencv_world4120d.dll"
    )

    add_subdirectory(${PROJECT_LIBS_DIR}/glad)


    target_link_libraries(${PROJECT_TARGET} PRIVATE
        Glad
    )

    add_subdirectory(${PROJECT_LIBS_DIR}/imgui)

    target_link_libraries(${PROJECT_TARGET} PRIVATE
        ImGui
    )

    set(LiteRT_SDK "${PROJECT_LIBS_DIR}/litert")

    add_subdirectory(${LiteRT_SDK} ${LiteRT_SDK}/build)
    # include_directories(${LiteRT_SDK})

    list(APPEND REQUIRED_DLLS "${PROJECT_LIBS_DIR}/litert/libLiteRt.dll")

    target_link_libraries(${PROJECT_TARGET} PRIVATE
        litert_cc_api
    )

    add_custom_command(
        TARGET ${PROJECT_TARGET} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
        ${REQUIRED_DLLS}
        $<TARGET_FILE_DIR:${PROJECT_TARGET}>
    )

endif()

set(ALL_LIBRARY_TARGETS
    ${AUTO_LIBRARY_TARGETS}
    ${MANUAL_LIBRARY_TARGETS}
)

if(ALL_LIBRARY_TARGETS)
    target_link_libraries(${PROJECT_TARGET} PRIVATE
        ${ALL_LIBRARY_TARGETS}
    )
endif()
