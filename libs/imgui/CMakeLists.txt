cmake_minimum_required(VERSION 3.16)

set(ImGuiSOURCES ${CMAKE_CURRENT_SOURCE_DIR})
set(IMGUI_LIB ImGui)

file(GLOB_RECURSE BACKEND_SOURCES CONFIGURE_DEPENDS
    ${ImGuiSOURCES}/*.c
    ${ImGuiSOURCES}/*.cc
    ${ImGuiSOURCES}/*.cpp
    ${ImGuiSOURCES}/*.cxx
)
file(GLOB_RECURSE BACKEND_HEADERS CONFIGURE_DEPENDS
    ${ImGuiSOURCES}/*.h
    ${ImGuiSOURCES}/*.hh
    ${ImGuiSOURCES}/*.hpp
    ${ImGuiSOURCES}/*.hxx
)

add_library(${IMGUI_LIB} STATIC
    ${BACKEND_SOURCES}
    ${BACKEND_HEADERS}
)

target_include_directories(${IMGUI_LIB} PRIVATE
    ${ImGuiSOURCES}
    ${ImGuiSOURCES}/backend
    ${ImGuiSOURCES}/backend/libs/glfw/include
)

target_link_libraries(${IMGUI_LIB}
    PRIVATE
        "${ImGuiSOURCES}/backend/libs/glfw/lib-vc2010-64/glfw3.lib"
)

message(STATUS "ImGui Configured")