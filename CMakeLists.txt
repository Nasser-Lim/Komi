cmake_minimum_required(VERSION 3.16)
project(Komi CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

file(GLOB KC_SOURCES src/*.cpp)
add_executable(komi ${KC_SOURCES})

find_package(Threads REQUIRED)
target_link_libraries(komi PRIVATE Threads::Threads)

if(MSVC)
  target_compile_options(komi PRIVATE /O2 /arch:AVX2 /DNDEBUG /W3)
else()
  option(KC_NATIVE "Build with -march=native" ON)
  if(KC_NATIVE)
    target_compile_options(komi PRIVATE -O3 -march=native -DNDEBUG)
  else()
    target_compile_options(komi PRIVATE -O3 -mavx2 -mbmi -mpopcnt -DNDEBUG)
  endif()
endif()

# Optional developer tools
add_executable(kc-tuner EXCLUDE_FROM_ALL tools/tuner.cpp src/bitboard.cpp src/position.cpp src/movegen.cpp src/eval.cpp src/eval_params.cpp src/nnue.cpp)
target_link_libraries(kc-tuner PRIVATE Threads::Threads)
add_executable(kc-trainer EXCLUDE_FROM_ALL tools/trainer.cpp)
target_link_libraries(kc-trainer PRIVATE Threads::Threads)
add_executable(kc-pack EXCLUDE_FROM_ALL tools/pack.cpp)
