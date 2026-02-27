cmake_minimum_required(VERSION 3.21)
project(transformer_inference_explainer LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

include(FetchContent)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(BUILD_GAMES OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
  raylib
  GIT_REPOSITORY https://github.com/raysan5/raylib.git
  GIT_TAG 5.5
)
FetchContent_MakeAvailable(raylib)

FetchContent_Declare(
  imgui_src
  GIT_REPOSITORY https://github.com/ocornut/imgui.git
  GIT_TAG docking
)
FetchContent_MakeAvailable(imgui_src)

add_library(
  imgui
  STATIC
  ${imgui_src_SOURCE_DIR}/imgui.cpp
  ${imgui_src_SOURCE_DIR}/imgui_demo.cpp
  ${imgui_src_SOURCE_DIR}/imgui_draw.cpp
  ${imgui_src_SOURCE_DIR}/imgui_tables.cpp
  ${imgui_src_SOURCE_DIR}/imgui_widgets.cpp
)
target_include_directories(imgui PUBLIC ${imgui_src_SOURCE_DIR})

FetchContent_Declare(
  rlimgui_src
  GIT_REPOSITORY https://github.com/raylib-extras/rlImGui.git
  GIT_TAG main
)
FetchContent_GetProperties(rlimgui_src)
if(NOT rlimgui_src_POPULATED)
  FetchContent_Populate(rlimgui_src)
endif()

add_library(rlimgui STATIC ${rlimgui_src_SOURCE_DIR}/rlImGui.cpp)
target_include_directories(
  rlimgui
  PUBLIC
    ${rlimgui_src_SOURCE_DIR}
    ${imgui_src_SOURCE_DIR}
)
target_link_libraries(rlimgui PUBLIC raylib imgui)

set(SOURCES
  src/main.cpp
  src/app/ExplainerApp.cpp
  src/model/Tokenizer.cpp
  src/model/ToyTransformer.cpp
  src/decode/DecodeTree.cpp
  src/viz/AttentionWebRenderer.cpp
  src/viz/TreeRenderer.cpp
)

add_executable(transformer_explainer ${SOURCES})
target_include_directories(transformer_explainer PRIVATE src)
target_link_libraries(transformer_explainer PRIVATE raylib imgui rlimgui)

if(MSVC)
  target_compile_options(transformer_explainer PRIVATE /W4)
else()
  target_compile_options(transformer_explainer PRIVATE -Wall -Wextra -Wpedantic)
endif()
