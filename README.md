# Lane Detection with AI Scene Description

A C++17 computer vision and local LLM integration prototype that detects left and right lane markings in driving video using OpenCV and asynchronously queries a locally hosted Ollama model (`llama3.2:latest`) over `libcurl` to generate concise, human-readable road-scene notes.

This project explores how classical image processing and local language models can cooperate in a real-time driving-assistance prototype while keeping frame processing decoupled from blocking network inference.

**Repository:** [https://github.com/localopensource/LaneVision-LLM.git](https://github.com/localopensource/LaneVision-LLM.git)

---

## Overview

The application processes driving video frame by frame through a deterministic OpenCV pipeline to extract candidate road-lane segments. Based on the detected left and right lane counts, it constructs a lightweight text summary of road visibility and dispatches a prompt to a background worker thread communicating with Ollama's local HTTP API (`http://localhost:11434/api/generate`).

By isolating HTTP requests on a dedicated worker thread synchronized with `std::mutex` and `std::atomic` flags, the OpenCV video loop continues rendering frames and updating live heads-up display (HUD) telemetry without stalling during model inference.

---

## Key Features

* **Classical Computer Vision Pipeline:** Performs grayscale conversion, Gaussian noise reduction, Canny edge detection, trapezoidal region-of-interest (ROI) masking, and Probabilistic Hough Line Transform (`HoughLinesP`) to isolate road lane markings.
* **Slope-Based Lane Classification:** Filters out near-horizontal lines (`|slope| < 0.35`) and separates remaining segments into left (`slope < 0`) and right (`slope > 0`) lane markings.
* **Non-Blocking Asynchronous AI Worker:** Uses a background `std::thread`, `std::mutex`, and `std::atomic<bool>` state flags (`running`, `ai_busy`) to send periodic scene prompts every 30 frames without blocking frame decoding or display.
* **Self-Contained HTTP & JSON Handling:** Communicates with Ollama via `libcurl` using JSON string escaping (`escapeJson`) and lightweight response extraction for generated text and Ollama timing metadata (`total_duration`, `eval_duration`).
* **Live HUD & End-of-Run Telemetry:** Overlays live/average FPS, frame processing latency (`ms`), left/right lane segment counts, AI roundtrip latency, and the latest scene description directly onto the video stream, followed by an end-of-run summary in the terminal.

---

## Architecture & Pipeline Walkthrough

Each frame passes through two decoupled execution paths:

### 1. Main Video & Vision Thread

1. **Frame Capture:** Reads sequential frames from `cv::VideoCapture`.
2. **Preprocessing:** Converts BGR frames to grayscale (`cv::COLOR_BGR2GRAY`) and applies a `9x9` Gaussian blur (`sigma = 1.0`) to suppress road-texture noise.
3. **Edge & ROI Isolation:** Runs Canny edge detection (`thresholds: 80, 160`) and applies a convex polygonal mask covering the lower-center road trapezoid (`12%–88%` width at bottom, `42%–58%` width at `58%` height).
4. **Line Extraction & Filtering:** Runs `cv::HoughLinesP` (`rho = 1`, `theta = pi/180`, `threshold = 40`, `minLineLength = 40`, `maxLineGap = 15`) and classifies left and right lane segments in `analyzeLaneLines()`.
5. **Scene Summarization & HUD Rendering:** Draws detected segments onto the frame, renders real-time performance metrics, and every 30 frames queues a new prompt if the AI worker is idle.

### 2. Background AI Worker Thread

1. **Prompt Polling:** Checks `pending_prompt` under `prompt_mtx` while `running` is true.
2. **HTTP Request (`askOllama`):** Sends a non-streaming JSON `POST` payload (`model: "llama3.2:latest"`, `stream: false`) to `http://localhost:11434/api/generate` with a 15-second `libcurl` timeout.
3. **Metrics & Status Update:** Extracts the `"response"` text along with `total_duration` and `eval_duration` (converted from nanoseconds to milliseconds), updates thread-safe `PipelineMetrics`, and logs the output to stdout.

---

## Requirements

* **Compiler:** C++17 or newer (`g++` or `clang++`)
* **Build System:** CMake 3.10 or higher
* **Libraries:**
* OpenCV (`core`, `imgproc`, `highgui`, `videoio`)
* `libcurl` development files (`libcurl4-openssl-dev` on Ubuntu/WSL)
* POSIX Threads (`pthread`)


* **Local LLM Runtime:** Ollama installed and running locally (`http://localhost:11434`) with `llama3.2:latest` downloaded

---

## Installation & Build (Linux / WSL Ubuntu)

1. **Install system dependencies:**
```bash
sudo apt update
sudo apt install -y build-essential cmake libopencv-dev libcurl4-openssl-dev

```


2. **Clone the repository:**
```bash
git clone https://github.com/localopensource/LaneVision-LLM.git
cd LaneVision-LLM

```


3. **Pull the local Ollama model:**
```bash
ollama pull llama3.2

```


4. **Configure and build with CMake:**
```bash
cmake -B build
cmake --build build

```



---

## Usage

1. **Ensure Ollama is serving locally** (start it with `ollama serve` if it is not already running as a background service).
2. **Run the executable:**
```bash
./build/lanedetection

```


3. **Controls & Output:**
* The `Lane Detection` OpenCV window displays highlighted red lane segments and live performance overlays.
* Press `q` or `Esc` at any time to stop playback cleanly and join the worker thread.
* When playback ends or exits, the terminal prints the full `=== Pipeline Summary ===` including processed frames, average FPS, average/max frame processing latency, and AI latency statistics.



---

## Project Structure

```text
LaneVision-LLM/
├── CMakeLists.txt    # CMake configuration, dependencies, and ROAD_VIDEO_PATH definition
├── detect.cpp        # Lane detection pipeline, HUD rendering, metrics, and Ollama worker
└── road.mp4          # Input driving video clip

```

---

## Build & Video Configuration

To avoid working-directory path issues when running from `build/`, pass the video path at compile time in `CMakeLists.txt`:

```cmake
cmake_minimum_required(VERSION 3.10)
project(lanedetection_ai)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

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

You can point `ROAD_VIDEO_PATH` (or `video_path` in `detect.cpp`) to any local `.mp4`/`.avi` dashcam clip or supported video capture device index.
