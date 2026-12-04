#include "DetectManagement.h"

#include <iostream>
#include <stdexcept>
#include <vector>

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
    release();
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
}

void DetectManagement::set_flip_horizontal(bool enabled) {
    if (!preprocessor_)
        preprocessor_ = std::make_unique<ImagePreprocessor>();
    preprocessor_->set_flip_horizontal(enabled);
}

void DetectManagement::set_flip_vertical(bool enabled) {
    if (!preprocessor_)
        preprocessor_ = std::make_unique<ImagePreprocessor>();
    preprocessor_->set_flip_vertical(enabled);
}

void DetectManagement::set_rotation(ImageRotation rotation) {
    if (!preprocessor_)
        preprocessor_ = std::make_unique<ImagePreprocessor>();
    preprocessor_->set_rotation(rotation);
}

void DetectManagement::set_roi(const cv::Rect& roi) {
    if (!preprocessor_)
        preprocessor_ = std::make_unique<ImagePreprocessor>();
    preprocessor_->set_roi(roi);
}

void DetectManagement::add_roi(const cv::Rect& roi) {
    if (!preprocessor_)
        preprocessor_ = std::make_unique<ImagePreprocessor>();
    preprocessor_->add_roi(roi);
}

void DetectManagement::clear_roi() {
    if (preprocessor_)
        preprocessor_->clear_roi();
}

void DetectManagement::close() {
    frame_index_ = 0;
}

void DetectManagement::release() {
    frame_index_ = 0;
    detector_.reset();
    preprocessor_.reset();
}

cv::Mat DetectManagement::process(const cv::Mat& bgr) {
    if (!preprocessor_ || !detector_)
        throw std::runtime_error("detect pipeline is not open");

    cv::Mat enhanced = preprocessor_->process(bgr);
    const auto detections = detector_->infer(enhanced);
    Yolo26OB::draw(enhanced, detections);

    if (frame_index_ % 30 == 0) {
        std::cout << "frame " << frame_index_ << ": ";
        print_detections(detections);
        print_timing(detector_->last_timing());
    }
    ++frame_index_;
    return enhanced;
}
