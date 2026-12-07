#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <curl/curl.h>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;

struct PipelineMetrics {
    std::mutex mtx;
    uint64_t processed_frames = 0;
    double current_fps = 0.0;
    double avg_fps = 0.0;
    double last_proc_ms = 0.0;
    double avg_proc_ms = 0.0;
    double max_proc_ms = 0.0;

    uint64_t ai_calls = 0;
    double last_ai_ms = 0.0;
    double avg_ai_ms = 0.0;
    double max_ai_ms = 0.0;
    bool has_ollama_total = false;
    double last_ollama_total_ms = 0.0;
    bool has_ollama_eval = false;
    double last_ollama_eval_ms = 0.0;
};

struct AiResult {
    std::string text;
    double roundtrip_ms = 0.0;
    bool has_ollama_total = false;
    double ollama_total_ms = 0.0;
    bool has_ollama_eval = false;
    double ollama_eval_ms = 0.0;
};

struct LaneSummary {
    int left_count = 0;
    int right_count = 0;
    std::vector<cv::Vec4i> lane_segments;
};

static std::string formatFixed(double value, int precision = 2) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << value;
    return oss.str();
}

static size_t writeCallback(void* contents, size_t size, size_t nmemb, void* userp) {
    size_t total_size = size * nmemb;
    auto* out = static_cast<std::string*>(userp);
    out->append(static_cast<const char*>(contents), total_size);
    return total_size;
}

static std::string escapeJson(const std::string& s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        switch (c) {
            case '\"': oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default:
                if (c < 0x20) {
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(c);
                } else {
                    oss << c;
                }
        }
    }
    return oss.str();
}

static bool extractJsonNumber(const std::string& json, const std::string& key, double& out_val) {
    std::string search = "\"" + key + "\"";
    size_t pos = json.find(search);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + search.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < json.size() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n' || json[pos] == '\r')) {
        ++pos;
    }
    char* end_ptr = nullptr;
    double val = std::strtod(json.c_str() + pos, &end_ptr);
    if (end_ptr == json.c_str() + pos) return false;
    out_val = val;
    return true;
}

static bool extractJsonString(const std::string& json, const std::string& key, std::string& out_str) {
    std::string search = "\"" + key + "\"";
    size_t pos = json.find(search);
    if (pos == std::string::npos) return false;
    pos = json.find(':', pos + search.size());
    if (pos == std::string::npos) return false;
    pos = json.find('\"', pos + 1);
    if (pos == std::string::npos) return false;
    ++pos;

    std::ostringstream oss;
    while (pos < json.size()) {
        char c = json[pos++];
        if (c == '\\' && pos < json.size()) {
            char esc = json[pos++];
            switch (esc) {
                case '\"': oss << '\"'; break;
                case '\\': oss << '\\'; break;
                case 'n': oss << '\n'; break;
                case 'r': oss << '\r'; break;
                case 't': oss << '\t'; break;
                default: oss << esc; break;
            }
        } else if (c == '\"') {
            out_str = oss.str();
            return true;
        } else {
            oss << c;
        }
    }
    return false;
}

static AiResult askOllama(CURL* curl, const std::string& prompt, const std::string& model = "llama3.2") {
    AiResult res;
    auto start = Clock::now();

    if (!curl) {
        res.text = "CURL handle unavailable";
        res.roundtrip_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        return res;
    }

    std::string body = "{\"model\":\"" + escapeJson(model) + "\",\"prompt\":\"" + escapeJson(prompt) + "\",\"stream\":false}";
    std::string response_buf;

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");

    curl_easy_reset(curl);
    curl_easy_setopt(curl, CURLOPT_URL, "http://localhost:11434/api/generate");
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POST, 1L);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, body.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(body.size()));
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, writeCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response_buf);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 10L);

    CURLcode rc = curl_easy_perform(curl);
    curl_slist_free_all(headers);

    res.roundtrip_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();

    if (rc != CURLE_OK) {
        res.text = std::string("Ollama request failed: ") + curl_easy_strerror(rc);
        return res;
    }

    std::string reply;
    if (extractJsonString(response_buf, "response", reply) && !reply.empty()) {
        res.text = reply;
    } else {
        res.text = "No response text parsed";
    }

    double ns_val = 0.0;
    if (extractJsonNumber(response_buf, "total_duration", ns_val)) {
        res.has_ollama_total = true;
        res.ollama_total_ms = ns_val / 1e6;
    }
    if (extractJsonNumber(response_buf, "eval_duration", ns_val)) {
        res.has_ollama_eval = true;
        res.ollama_eval_ms = ns_val / 1e6;
    }

    return res;
}

static LaneSummary analyzeLaneLines(const std::vector<cv::Vec4i>& lines) {
    LaneSummary summary;
    for (const auto& l : lines) {
        double dx = static_cast<double>(l[2] - l[0]);
        double dy = static_cast<double>(l[3] - l[1]);
        if (std::abs(dx) < 1e-5) continue;

        double slope = dy / dx;
        if (std::abs(slope) < 0.35 || std::abs(slope) > 4.0) continue;

        if (slope < 0.0) {
            ++summary.left_count;
            summary.lane_segments.push_back(l);
        } else {
            ++summary.right_count;
            summary.lane_segments.push_back(l);
        }
    }
    return summary;
}

static std::string describeScene(const LaneSummary& lane) {
    return "left_lane_lines=" + std::to_string(lane.left_count) +
           ", right_lane_lines=" + std::to_string(lane.right_count);
}

int main(int argc, char** argv) {
    std::string video_path = (argc > 1) ? argv[1] : "road.mp4";

    cv::VideoCapture cap;
    if (video_path == "0") {
        cap.open(0);
    } else {
        cap.open(video_path);
    }

    if (!cap.isOpened()) {
        std::cerr << "Error opening video stream: " << video_path << "\n";
        return -1;
    }

    const std::string win_name = "Lane Detection";
    const int max_display_width = 1280;
    const int max_display_height = 720;

    cv::namedWindow(win_name, cv::WINDOW_NORMAL);
    cv::resizeWindow(win_name, max_display_width, max_display_height);

    if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) {
        std::cerr << "Error initializing libcurl\n";
        return -1;
    }

    PipelineMetrics metrics;

    std::atomic<bool> running{true};
    std::atomic<bool> ai_busy{false};
    std::mutex prompt_mtx;
    std::string pending_prompt;
    bool has_pending_prompt = false;

    std::mutex status_mtx;
    std::string latest_ai_note = "Waiting for scene analysis...";

    std::thread ai_worker([&]() {
        CURL* curl = curl_easy_init();
        while (running.load()) {
            std::string prompt_to_send;
            {
                std::lock_guard<std::mutex> lock(prompt_mtx);
                if (has_pending_prompt) {
                    prompt_to_send = pending_prompt;
                    has_pending_prompt = false;
                }
            }

            if (!prompt_to_send.empty()) {
                ai_busy.store(true);
                AiResult ai_res = askOllama(curl, prompt_to_send);

                {
                    std::lock_guard<std::mutex> lock(status_mtx);
                    latest_ai_note = ai_res.text;
                }

                {
                    std::lock_guard<std::mutex> lock(metrics.mtx);
                    ++metrics.ai_calls;
                    metrics.last_ai_ms = ai_res.roundtrip_ms;
                    metrics.max_ai_ms = std::max(metrics.max_ai_ms, ai_res.roundtrip_ms);
                    metrics.avg_ai_ms =
                        ((metrics.avg_ai_ms * static_cast<double>(metrics.ai_calls - 1)) + ai_res.roundtrip_ms) /
                        static_cast<double>(metrics.ai_calls);
                    if (ai_res.has_ollama_total) {
                        metrics.last_ollama_total_ms = ai_res.ollama_total_ms;
                    }
                    if (ai_res.has_ollama_eval) {
                        metrics.last_ollama_eval_ms = ai_res.ollama_eval_ms;
                    }
                }

                std::cout << "\n[AI #" << metrics.ai_calls << "] roundtrip=" << formatFixed(ai_res.roundtrip_ms) << " ms";
                if (ai_res.has_ollama_total) {
                    std::cout << " | ollama_total=" << formatFixed(ai_res.ollama_total_ms) << " ms";
                }
                if (ai_res.has_ollama_eval) {
                    std::cout << " | ollama_eval=" << formatFixed(ai_res.ollama_eval_ms) << " ms";
                }
                std::cout << "\nAI: " << ai_res.text << "\n";

                ai_busy.store(false);
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(30));
            }
        }
        if (curl) curl_easy_cleanup(curl);
    });

    auto stream_start = Clock::now();
    auto fps_window_start = Clock::now();
    uint64_t fps_window_frames = 0;

    int frame_count = 0;

    while (running.load()) {
        cv::Mat frame, gray, blur, edges, mask, masked, result;

        if (!cap.read(frame) || frame.empty()) {
            break;
        }

        auto proc_start = Clock::now();

        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        cv::GaussianBlur(gray, blur, cv::Size(9, 9), 1.0);
        cv::Canny(blur, edges, 80, 160);

        int w = edges.cols;
        int h = edges.rows;

        mask = cv::Mat::zeros(edges.size(), edges.type());
        std::vector<cv::Point> roi{
            cv::Point(static_cast<int>(w * 0.12), h),
            cv::Point(static_cast<int>(w * 0.88), h),
            cv::Point(static_cast<int>(w * 0.58), static_cast<int>(h * 0.58)),
            cv::Point(static_cast<int>(w * 0.42), static_cast<int>(h * 0.58))
        };
        cv::fillConvexPoly(mask, roi, 255);
        cv::bitwise_and(edges, mask, masked);

        std::vector<cv::Vec4i> lines;
        cv::HoughLinesP(masked, lines, 1, CV_PI / 180.0, 40, 40, 15);

        LaneSummary lane = analyzeLaneLines(lines);

        result = frame.clone();
        for (const auto& l : lane.lane_segments) {
            cv::line(result, cv::Point(l[0], l[1]), cv::Point(l[2], l[3]), cv::Scalar(0, 0, 255), 3);
        }

        double proc_ms = std::chrono::duration<double, std::milli>(Clock::now() - proc_start).count();

        auto now = Clock::now();
        ++fps_window_frames;
        double window_sec = std::chrono::duration<double>(now - fps_window_start).count();
        double elapsed_stream_sec = std::chrono::duration<double>(now - stream_start).count();

        double fps_snap = 0.0;
        double avg_fps_snap = 0.0;
        double avg_proc_snap = 0.0;
        double max_proc_snap = 0.0;
        double last_ai_snap = 0.0;
        double avg_ai_snap = 0.0;

        {
            std::lock_guard<std::mutex> lock(metrics.mtx);
            ++metrics.processed_frames;
            metrics.last_proc_ms = proc_ms;
            metrics.max_proc_ms = std::max(metrics.max_proc_ms, proc_ms);
            metrics.avg_proc_ms =
                ((metrics.avg_proc_ms * static_cast<double>(metrics.processed_frames - 1)) + proc_ms) /
                static_cast<double>(metrics.processed_frames);

            if (window_sec >= 0.5) {
                metrics.current_fps = static_cast<double>(fps_window_frames) / window_sec;
                fps_window_frames = 0;
                fps_window_start = now;
            } else if (metrics.current_fps == 0.0 && elapsed_stream_sec > 0.0) {
                metrics.current_fps = static_cast<double>(metrics.processed_frames) / elapsed_stream_sec;
            }

            if (elapsed_stream_sec > 0.0) {
                metrics.avg_fps = static_cast<double>(metrics.processed_frames) / elapsed_stream_sec;
            }

            fps_snap = metrics.current_fps;
            avg_fps_snap = metrics.avg_fps;
            avg_proc_snap = metrics.avg_proc_ms;
            max_proc_snap = metrics.max_proc_ms;
            last_ai_snap = metrics.last_ai_ms;
            avg_ai_snap = metrics.avg_ai_ms;
        }

        std::string hud_text;
        {
            std::lock_guard<std::mutex> lock(status_mtx);
            hud_text = latest_ai_note;
        }

        cv::putText(result,
                    "FPS: " + formatFixed(fps_snap, 1) + " (avg " + formatFixed(avg_fps_snap, 1) +
                        ") | Proc: " + formatFixed(proc_ms, 2) + " ms (avg " + formatFixed(avg_proc_snap, 2) + " ms)",
                    cv::Point(20, 32), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0, 255, 0), 2);
        cv::putText(result,
                    "L:" + std::to_string(lane.left_count) + " R:" + std::to_string(lane.right_count) +
                        " | AI last/avg: " + formatFixed(last_ai_snap, 0) + "/" + formatFixed(avg_ai_snap, 0) + " ms",
                    cv::Point(20, 60), cv::FONT_HERSHEY_SIMPLEX, 0.65, cv::Scalar(0, 255, 255), 2);
        cv::putText(result, hud_text.substr(0, 85),
                    cv::Point(20, 90), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);

        cv::Mat display = result;
        if (result.cols > max_display_width || result.rows > max_display_height) {
            double scale_w = static_cast<double>(max_display_width) / result.cols;
            double scale_h = static_cast<double>(max_display_height) / result.rows;
            double scale = std::min(scale_w, scale_h);

            int disp_w = std::max(1, static_cast<int>(result.cols * scale));
            int disp_h = std::max(1, static_cast<int>(result.rows * scale));
            cv::resize(result, display, cv::Size(disp_w, disp_h), 0, 0, cv::INTER_AREA);
        }

        cv::imshow(win_name, display);

        if (frame_count % 30 == 0 && !ai_busy.load()) {
            std::string scene = describeScene(lane);
            std::string prompt =
                "You are a concise driving assistant. Give a one-sentence road note based on: " + scene;
            {
                std::lock_guard<std::mutex> lock(prompt_mtx);
                pending_prompt = prompt;
                has_pending_prompt = true;
            }
        }

        ++frame_count;

        int key = cv::waitKey(25);
        if (key == 27 || key == 'q') {
            running.store(false);
            break;
        }
    }

    running.store(false);
    if (ai_worker.joinable()) {
        ai_worker.join();
    }

    {
        std::lock_guard<std::mutex> lock(metrics.mtx);
        std::cout << "\n=== Pipeline Summary ===\n"
                  << "Processed Frames: " << metrics.processed_frames << "\n"
                  << "Average FPS:      " << formatFixed(metrics.avg_fps, 2) << "\n"
                  << "Frame Proc Avg:   " << formatFixed(metrics.avg_proc_ms, 2) << " ms\n"
                  << "Frame Proc Max:   " << formatFixed(metrics.max_proc_ms, 2) << " ms\n"
                  << "AI Calls:         " << metrics.ai_calls << "\n"
                  << "AI Latency Avg:   " << formatFixed(metrics.avg_ai_ms, 2) << " ms\n"
                  << "AI Latency Max:   " << formatFixed(metrics.max_ai_ms, 2) << " ms\n";
    }

    curl_global_cleanup();
    cap.release();
    cv::destroyAllWindows();

    return 0;
}
