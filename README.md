```markdown
# Lane Detection with AI Scene Description

This project demonstrates a C++ computer vision pipeline for detecting lane lines in driving videos and pairs it with a background worker that queries a local Ollama model (`llama3.2:latest`) over `libcurl` to generate concise road-scene notes.

The goal of this project is to explore how classical image processing and local language models can work together in a driving assistance prototype while keeping frame processing and network requests decoupled.

Repository: [https://github.com/localopensource/LaneVision-LLM.git](https://github.com/localopensource/LaneVision-LLM.git)

## Overview

The system reads driving video frame by frame and detects left and right lane markings using classical OpenCV operations. After counting and classifying candidate lane segments, it builds a short scene summary and dispatches a prompt asynchronously to a local Ollama server (`http://localhost:11434/api/generate`) while displaying live HUD telemetry on the video window.

## Key Features

- Lane detection using OpenCV (`cvtColor`, `GaussianBlur`, `Canny`, polygonal ROI masking, and `HoughLinesP`)
- Left/right lane segment classification based on line slope
- Asynchronous background AI worker thread synchronized with `std::mutex` and `std::atomic` so HTTP calls do not block frame rendering
- Live OpenCV window overlay showing FPS, frame processing latency, detected lane counts, AI roundtrip/average timing, and the latest scene note
- End-of-run console summary reporting processed frames, average FPS, frame processing latency, and AI call metrics

## Requirements

To build and run this project, you will need:

- C++17 or later
- CMake 3.10 or higher
- OpenCV library
- `libcurl` development headers and library (e.g., `libcurl4-openssl-dev` on Ubuntu/WSL)
- Ollama installed and running locally with `llama3.2:latest` pulled

## Setup Instructions

Clone the repository and enter the project folder:

```bash
git clone [https://github.com/localopensource/LaneVision-LLM.git](https://github.com/localopensource/LaneVision-LLM.git)
cd LaneVision-LLM

```

Make sure OpenCV, `libcurl`, and CMake are installed in your environment (for example, in WSL Ubuntu, install `libcurl4-openssl-dev` alongside your C++ toolchain and OpenCV). Ensure Ollama is running locally and pull the model before running:

```bash
ollama pull llama3.2

```

## Build

Configure and build the project using CMake:

```bash
cmake -B build
cmake --build build

```

## Run

Start the Ollama service/model if not already running, then run the compiled executable:

```bash
./build/lanedetection

```

A window (`Lane Detection`) will open showing overlaid lane lines and live telemetry (`q` or `Esc` exits). Every 30 frames (when the background AI worker is idle), the system queues a scene summary prompt and prints the AI response and timing metrics to the terminal.

## Input Video

The video path is configured in `detect.cpp` (and can be passed via `ROAD_VIDEO_PATH` in `CMakeLists.txt` or updated directly in `main()`):

```cpp
cv::VideoCapture cap(video_path);

```

Place your test video in the expected path or update `video_path` in `detect.cpp` / `ROAD_VIDEO_PATH` in `CMakeLists.txt` to point to:

* Another recorded driving video
* A custom test clip or dataset
* A supported camera/stream source

## How It Works

The pipeline follows these steps:

1. Video frames are read from `cv::VideoCapture`
2. Each frame is converted to grayscale (`COLOR_BGR2GRAY`)
3. Gaussian blur (`9x9`, sigma `1.0`) reduces high-frequency noise
4. Canny edge detection (`80`, `160`) extracts edge pixels
5. A convex polygonal region of interest (ROI) masks the lower road area
6. `HoughLinesP` detects line segments within the masked region
7. `analyzeLaneLines()` filters near-horizontal lines and separates left (`slope < 0`) and right (`slope > 0`) segments, drawing them on the output frame
8. `describeScene()` formats a concise summary of left/right lane visibility
9. Every 30 frames (if the worker is free), a background thread sends the prompt via `libcurl` (`POST http://localhost:11434/api/generate`) with JSON escaping
10. HUD metrics and end-of-run statistics report frame timing, FPS, and AI call timings

## Project Structure

* `detect.cpp` – lane detection pipeline, HUD telemetry, and asynchronous Ollama worker
* `CMakeLists.txt` – CMake build configuration
* `road.mp4` – sample driving video (if kept in the project directory)

## Build Configuration

```cmake
cmake_minimum_required(VERSION 3.10)
project(lanedetection_ai)

set(CMAKE_CXX_STANDARD 17)

find_package(OpenCV REQUIRED)
find_package(CURL REQUIRED)

add_executable(lanedetection detect.cpp)

target_compile_definitions(lanedetection PRIVATE
    ROAD_VIDEO_PATH="${CMAKE_CURRENT_SOURCE_DIR}/road.mp4"
)

target_link_libraries(lanedetection
    ${OpenCV_LIBS}
    CURL::libcurl
)

```

## Notes

* Ensure Ollama is running (`http://localhost:11434`) and `llama3.2:latest` is available before expecting non-error AI responses
* This is a prototype using recorded video and a text prompt built from lane counts; it is not safety-validated for real-world driving
* Performance and lane detection accuracy depend on resolution, hardware, lighting, and road markings

## Future Improvements

This project can be extended in several ways:

* More stable lane tracking and temporal smoothing across frames
* Curved lane detection for complex roads
* Proper JSON parsing library instead of string field extraction, plus safer thread/shutdown handling
* Improved prompts and vision-language inputs for richer scene context
* Performance optimization for higher frame rates

## License

This project is released under the MIT License and is free to use and modify.

```

```
