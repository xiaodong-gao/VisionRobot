#include "management/AnalysisManagement.h"
#include "management/DetectManagement.h"

#include <benchmark/benchmark.h>

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <exception>

namespace {

cv::Mat MakeFrame(int width, int height, int shift) {
    cv::Mat frame(height, width, CV_8UC3);
    cv::randu(frame, cv::Scalar::all(0), cv::Scalar::all(255));
    const int box_w = std::max(8, width / 5);
    const int box_h = std::max(8, height / 5);
    const int x = std::min(width - box_w, (shift * 17) % std::max(1, width - box_w));
    const int y = std::min(height - box_h, height / 4);
    cv::rectangle(frame, cv::Rect(x, y, box_w, box_h), cv::Scalar(40, 180, 220), cv::FILLED);
    return frame;
}

void ReportFrame(benchmark::State& state, int width, int height) {
    state.SetBytesProcessed(static_cast<int64_t>(state.iterations()) * width * height * 3);
    state.counters["fps"] = benchmark::Counter(
        static_cast<double>(state.iterations()), benchmark::Counter::kIsRate);
}

}  // namespace

static void BM_Analysis(benchmark::State& state) {
    const int width = static_cast<int>(state.range(0));
    const int height = static_cast<int>(state.range(1));
    const cv::Mat first = MakeFrame(width, height, 1);
    const cv::Mat second = MakeFrame(width, height, 8);

    AnalysisManagement analysis;
    analysis.open();
    analysis.process(first);

    bool use_second = false;
    for (auto _ : state) {
        const cv::Mat& frame = use_second ? second : first;
        use_second = !use_second;
        cv::Mat shown = analysis.process(frame);
        benchmark::DoNotOptimize(shown);
    }
    analysis.close();
    ReportFrame(state, width, height);
}

static void BM_Detect(benchmark::State& state) {
    const int width = static_cast<int>(state.range(0));
    const int height = static_cast<int>(state.range(1));
    const cv::Mat frame = MakeFrame(width, height, 3);

    DetectManagement detect;
    try {
        detect.open();
        cv::Mat warmup = detect.process(frame);
        benchmark::DoNotOptimize(warmup);
    } catch (const std::exception& error) {
        state.SkipWithError(error.what());
        return;
    }

    for (auto _ : state) {
        cv::Mat shown = detect.process(frame);
        benchmark::DoNotOptimize(shown);
    }
    detect.release();
    ReportFrame(state, width, height);
}

static void BM_DetectRoi(benchmark::State& state) {
    const int width = static_cast<int>(state.range(0));
    const int height = static_cast<int>(state.range(1));
    const cv::Mat frame = MakeFrame(width, height, 5);

    DetectManagement detect;
    try {
        detect.open();
        detect.set_roi(cv::Rect(width / 4, height / 4, width / 2, height / 2));
        cv::Mat warmup = detect.process(frame);
        benchmark::DoNotOptimize(warmup);
    } catch (const std::exception& error) {
        state.SkipWithError(error.what());
        return;
    }

    for (auto _ : state) {
        cv::Mat shown = detect.process(frame);
        benchmark::DoNotOptimize(shown);
    }
    detect.release();
    ReportFrame(state, width, height);
}

BENCHMARK(BM_Analysis)
    ->Unit(benchmark::kMillisecond)
    ->MinTime(1.0)
    ->Args({1280, 720})
    ->Args({1920, 1080});

BENCHMARK(BM_Detect)
    ->Unit(benchmark::kMillisecond)
    ->MinTime(1.0)
    ->Args({1280, 720})
    ->Args({1920, 1080});

BENCHMARK(BM_DetectRoi)
    ->Unit(benchmark::kMillisecond)
    ->MinTime(1.0)
    ->Args({1920, 1080});
