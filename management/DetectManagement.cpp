#include "DetectManagement.h"

#include <iostream>
#include <stdexcept>
#include <vector>

#include <opencv2/highgui.hpp>

namespace {

constexpr const char* kEnginePath = "./models/yolo26n.engine";
constexpr float kConfidence = 0.25f;

void print_detections(const std::vector<Yolo26OBDetection>& detections) {
    std::cout << detections.size() << " detections\n";
    for (const auto& detection : detections) {
        std::cout << "  " << Yolo26OB::coco_class_name(detection.class_id)
                  << " conf=" << detection.confidence << " box=["
                  << detection.left << ", " << detection.top << ", "
                  << detection.right << ", " << detection.bottom << "]\n";
    }
}

void print_timing(const Yolo26OBTiming& timing) {
    std::cout << "preprocess=" << timing.preprocess_ms
              << " ms, inference=" << timing.inference_ms
              << " ms, postprocess=" << timing.postprocess_ms << " ms\n";
}

}  // namespace

DetectManagement::~DetectManagement() {
    close();
}

void DetectManagement::open() {
    if (!preprocessor_)
        preprocessor_ = std::make_unique<ImagePreprocessor>();
    if (!detector_) {
        std::cout << "loading " << kEnginePath << '\n';
        detector_ = std::make_unique<Yolo26OB>(
            Yolo26OBConfig{kEnginePath, "images", "output0", kConfidence});
    }
    frame_index_ = 0;
    if (!window_open_) {
        cv::namedWindow("YOLO26", cv::WINDOW_NORMAL);
        window_open_ = true;
    }
}

void DetectManagement::close() {
    frame_index_ = 0;
    if (!window_open_) return;
    window_open_ = false;
    try {
        cv::destroyWindow("YOLO26");
    } catch (const cv::Exception&) {
    }
}

void DetectManagement::process(const cv::Mat& bgr) {
    if (!window_open_ || !preprocessor_ || !detector_)
        throw std::runtime_error("detect pipeline is not open");

    const cv::Mat prepared = preprocessor_->process(bgr);
    const auto detections = detector_->infer(prepared);

    cv::Mat visualization = prepared.clone();
    Yolo26OB::draw(visualization, detections);
    cv::imshow("YOLO26", visualization);

    if (frame_index_ % 30 == 0) {
        std::cout << "frame " << frame_index_ << ": ";
        print_detections(detections);
        print_timing(detector_->last_timing());
    }
    ++frame_index_;
}
