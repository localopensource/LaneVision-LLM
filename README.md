# Lane Detection with AI Scene Description

C++17 lane-detection pipeline using OpenCV paired with an asynchronous worker thread that queries a local Ollama model (`llama3.2:latest`) over `libcurl` for concise road-scene notes.

**Repository:** [https://github.com/localopensource/LaneVision-LLM.git](https://github.com/localopensource/LaneVision-LLM.git)

## Key Features & Pipeline

* **Vision pipeline (`detect.cpp`):** Grayscale conversion, `9x9` Gaussian blur, Canny edge detection (`80`, `160`), convex polygonal ROI masking, `HoughLinesP`, and slope-based left/right lane classification.
* **Async LLM worker:** Sends scene summaries every 30 frames (when idle) via `libcurl` to `http://localhost:11434/api/generate` using `std::mutex` and `std::atomic` without blocking the video loop.
* **Telemetry:** Displays live HUD stats and prints a console summary covering processed frames, average FPS, frame processing latency, and AI call timings.

## Requirements & Setup

Requires **C++17+**, **CMake 3.10+**, **OpenCV**, **libcurl** (`libcurl4-openssl-dev` on Ubuntu/WSL), and **Ollama** with `llama3.2:latest`.

```bash
git clone https://github.com/localopensource/LaneVision-LLM.git
cd LaneVision-LLM
ollama pull llama3.2
cmake -B build && cmake --build build
./build/lanedetection

```

## Configuration & Notes

* **Video input:** Configure `ROAD_VIDEO_PATH` in `CMakeLists.txt` (`target_compile_definitions`) or `video_path` in `detect.cpp` (`detect.cpp`, `CMakeLists.txt`, `road.mp4`).
* **Scope:** Prototype tested on recorded video with lane-count prompts; not validated for real-world driving. Press `q` or `Esc` to exit.
* **License:** MIT License.
