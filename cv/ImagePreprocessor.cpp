#include "ImagePreprocessor.h"
#include "../profiler/Profiler.h"

#include "ImageEnhancement.h"
#include "ImageFilter.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <stdexcept>

ImagePreprocessor::ImagePreprocessor() = default;

void ImagePreprocessor::require_roi(const cv::Rect& roi) {
    if (roi.width <= 0 || roi.height <= 0)
        throw std::invalid_argument("ROI width and height must be positive");
}

void ImagePreprocessor::set_roi(const cv::Rect& roi) {
    require_roi(roi);
    rois_.clear();
    rois_.push_back(roi);
}

void ImagePreprocessor::add_roi(const cv::Rect& roi) {
    require_roi(roi);
    rois_.push_back(roi);
}

void ImagePreprocessor::clear_roi() {
    rois_.clear();
}

const std::vector<cv::Rect>& ImagePreprocessor::rois() const {
    return rois_;
}

void ImagePreprocessor::enhance(cv::Mat& bgr_region) const {
    ZoneScopedN("ImagePreprocessor::enhance");
    const cv::Mat filtered = ImageFilter::Gaussian(bgr_region, cv::Size(3, 3));
    const int tiles_x = std::max(1, std::min(8, filtered.cols));
    const int tiles_y = std::max(1, std::min(8, filtered.rows));
    const cv::Mat enhanced = ImageEnhancement::CLAHE(
        filtered, 2.0, cv::Size(tiles_x, tiles_y));
    enhanced.copyTo(bgr_region);
}

cv::Mat ImagePreprocessor::process(const cv::Mat& bgr) const {
    ZoneScopedN("ImagePreprocessor::process");
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw std::runtime_error("detect preprocess expects a BGR image");

    cv::Mat& destination = enhanced_[enhancedSlot_];
    enhancedSlot_ ^= 1;
    const cv::Rect bounds(0, 0, bgr.cols, bgr.rows);

    if (rois_.empty()) {
        const cv::Mat filtered = ImageFilter::Gaussian(bgr, cv::Size(3, 3));
        ImageEnhancement::CLAHE(filtered, 2.0, cv::Size(8, 8)).copyTo(destination);
        return destination;
    }

    bgr.copyTo(destination);
    for (const cv::Rect& roi : rois_) {
        const cv::Rect clipped = roi & bounds;
        if (clipped.empty())
            continue;
        cv::Mat view = destination(clipped);
        cv::Mat patch = view.clone();
        enhance(patch);
        patch.copyTo(view);
    }
    return destination;
}
