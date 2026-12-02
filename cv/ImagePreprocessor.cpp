#include "ImagePreprocessor.h"

#include <opencv2/imgproc.hpp>

#include <stdexcept>

ImagePreprocessor::ImagePreprocessor() {
    clahe_ = cv::createCLAHE(2.0, cv::Size(8, 8));
}

cv::Mat ImagePreprocessor::process(const cv::Mat& bgr) const {
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw std::runtime_error("detect preprocess expects a BGR image");

    cv::cvtColor(bgr, lab_, cv::COLOR_BGR2Lab);
    cv::extractChannel(lab_, luminance_, 0);
    clahe_->apply(luminance_, luminance_);
    cv::insertChannel(luminance_, lab_, 0);
    cv::Mat& enhanced = enhanced_[enhancedSlot_];
    enhancedSlot_ ^= 1;
    cv::cvtColor(lab_, enhanced, cv::COLOR_Lab2BGR);
    return enhanced;
}
