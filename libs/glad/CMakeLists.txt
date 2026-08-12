cmake_minimum_required(VERSION 3.15.0 FATAL_ERROR)

project(Glad C CXX)

add_library(Glad STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src/glad.c"
)

target_include_directories(Glad
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
)