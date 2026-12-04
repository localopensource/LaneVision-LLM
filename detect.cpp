#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
    mutable std::mutex mtx;

    double current_fps = 0.0;
    double avg_fps = 0.0;

    double last_proc_ms = 0.0;
    double avg_proc_ms = 0.0;
    double max_proc_ms = 0.0;
    uint64_t processed_frames = 0;

    double last_ai_ms = 0.0;
    double avg_ai_ms = 0.0;
    double max_ai_ms = 0.0;
    double last_ollama_total_ms = 0.0;
    double last_ollama_eval_ms = 0.0;
    uint64_t ai_calls = 0;
};

static size_t writeCallback(void* contents, size_t size, size_t nmemb, std::string* out) {
    size_t total = size * nmemb;
    out->append(static_cast<char*>(contents), total);
    return total;
}

static std::string escapeJson(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

static std::string extractJsonStringField(const std::string& json, const std::string& key) {
    std::string pattern = "\"" + key + "\"";
    size_t key_pos = json.find(pattern);
    if (key_pos == std::string::npos) return json;

    size_t colon_pos = json.find(':', key_pos + pattern.size());
    if (colon_pos == std::string::npos) return json;

    size_t start = json.find('"', colon_pos + 1);
    if (start == std::string::npos) return json;
    ++start;

    std::string result;
    for (size_t i = start; i < json.size(); ++i) {
        char c = json[i];
        if (c == '\\' && i + 1 < json.size()) {
            char next = json[++i];
            switch (next) {
                case '"':  result.push_back('"');  break;
                case '\\': result.push_back('\\'); break;
                case 'n':  result.push_back('\n'); break;
                case 'r':  result.push_back('\r'); break;
                case 't':  result.push_back('\t'); break;
                default:   result.push_back(next); break;
            }
        } else if (c == '"') {
            return result;
        } else {
            result.push_back(c);
        }
    }
    return result;
}

static bool extractJsonNumberField(const std::string& json, const std::string& key, double& out_val) {
    std::string pattern = "\"" + key + "\"";
    size_t key_pos = json.find(pattern);
    if (key_pos == std::string::npos) return false;

    size_t colon_pos = json.find(':', key_pos + pattern.size());
    if (colon_pos == std::string::npos) return false;

    size_t start = colon_pos + 1;
    while (start < json.size() && (json[start] == ' ' || json[start] == '\t' || json[start] == '\n' || json[start] == '\r')) {
        ++start;
    }
    if (start >= json.size()) return false;

    char* end_ptr = nullptr;
    double parsed = std::strtod(json.c_str() + start, &end_ptr);
    if (end_ptr == json.c_str() + start) return false;

    out_val = parsed;
    return true;
}

struct AiResult {
    std::string text;
    double roundtrip_ms = 0.0;
    double ollama_total_ms = 0.0;
    double ollama_eval_ms = 0.0;
    bool has_ollama_total = false;
    bool has_ollama_eval = false;
};

static AiResult askOllama(CURL* curl, const std::string& prompt) {
    AiResult res_out;
    auto t0 = Clock::now();
    std::string response;

    if (!curl) {
        res_out.text = "[curl init failed]";
        return res_out;
    }

    struct curl_slist* headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");

    std::string payload =
        "{\"model\":\"llama3.2:latest\",\"prompt\":\"" +
        escapeJson(prompt) +
        "\",\"stream\":false}";

    curl_easy_reset(curl);
    curl_easy_setopt(curl, CURLOPT_URL, "http://localhost:11434/api/generate");
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, payload.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(payload.size()));
    curl_easy_setopt(curl, CURLOPT_TIMEOUT, 15L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, writeCallback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);

    CURLcode res = curl_easy_perform(curl);
    curl_slist_free_all(headers);

    res_out.roundtrip_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    if (res != CURLE_OK) {
        res_out.text = "[curl error: " + std::string(curl_easy_strerror(res)) + "]";
        return res_out;
    }

    double ns_val = 0.0;
    if (extractJsonNumberField(response, "total_duration", ns_val)) {
        res_out.ollama_total_ms = ns_val / 1e6;
        res_out.has_ollama_total = true;
    }
    if (extractJsonNumberField(response, "eval_duration", ns_val)) {
        res_out.ollama_eval_ms = ns_val / 1e6;
        res_out.has_ollama_eval = true;
    }

    res_out.text = extractJsonStringField(response, "response");
    return res_out;
}

struct LaneSummary {
    int left_count = 0;
    int right_count = 0;
    std::vector<cv::Vec4i> lane_segments;
};

static LaneSummary analyzeLaneLines(const std::vector<cv::Vec4i>& lines) {
    LaneSummary summary;
    for (const auto& l : lines) {
        double dx = static_cast<double>(l[2] - l[0]);
        double dy = static_cast<double>(l[3] - l[1]);
        if (std::abs(dx) < 1e-5) continue;

        double slope = dy / dx;
        if (std::abs(slope) < 0.35) continue;

        if (slope < 0.0) {
            ++summary.left_count;
            summary.lane_segments.push_back(l);
        } else if (slope > 0.0) {
            ++summary.right_count;
            summary.lane_segments.push_back(l);
        }
    }
    return summary;
}

static std::string describeScene(const LaneSummary& lane) {
    if (lane.left_count > 0 && lane.right_count > 0) {
        return "Both left (" + std::to_string(lane.left_count) +
               ") and right (" + std::to_string(lane.right_count) +
               ") lane markings are visible; road alignment appears clear.";
    }
    if (lane.left_count > 0 || lane.right_count > 0) {
        return "Only one side of lane markings is visible (left: " +
               std::to_string(lane.left_count) + ", right: " +
               std::to_string(lane.right_count) + "); road edge may be partially obscured.";
    }
    return "No clear lane markings detected; visibility or road surface may be degraded.";
}

static std::string formatFixed(double val, int precision = 2) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << val;
    return oss.str();
}

int main() {
    const std::string video_path = "./road.mp4";
    cv::VideoCapture cap(video_path);

    if (!cap.isOpened()) {
        std::cerr << "Error opening video stream: " << video_path << "\n";
        return -1;
    }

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

        cv::imshow("Lane Detection", result);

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
