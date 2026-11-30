#include "ImagePreprocessor.h"

#include <opencv2/imgproc.hpp>

#include <stdexcept>
#include <vector>

ImagePreprocessor::ImagePreprocessor() {
    clahe_ = cv::createCLAHE(2.0, cv::Size(8, 8));
}

cv::Mat ImagePreprocessor::process(const cv::Mat& bgr) const {
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw std::runtime_error("detect preprocess expects a BGR image");

    cv::Mat lab;
    cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);
    std::vector<cv::Mat> channels;
    cv::split(lab, channels);
    clahe_->apply(channels[0], channels[0]);
    cv::merge(channels, lab);

    cv::Mat enhanced;
    cv::cvtColor(lab, enhanced, cv::COLOR_Lab2BGR);
    return enhanced;
}
