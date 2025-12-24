cmake_minimum_required(VERSION 4.1)
project(ama_kernel)

set(CMAKE_CXX_STANDARD 14)

include_directories(.)

add_executable(ama_kernel
        main.cpp
        main.h)

