#include "ImagePreprocessor.h"

#include "ImageEnhancement.h"
#include "ImageFilter.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <stdexcept>

ImagePreprocessor::ImagePreprocessor() = default;

void ImagePreprocessor::set_flip_horizontal(bool enabled) {
    flip_horizontal_ = enabled;
}

void ImagePreprocessor::set_flip_vertical(bool enabled) {
    flip_vertical_ = enabled;
}

void ImagePreprocessor::set_rotation(ImageRotation rotation) {
    switch (rotation) {
    case ImageRotation::Deg0:
    case ImageRotation::Deg90:
    case ImageRotation::Deg180:
    case ImageRotation::Deg270:
        rotation_ = rotation;
        return;
    }
    throw std::invalid_argument("rotation must be 0, 90, 180, or 270");
}

bool ImagePreprocessor::flip_horizontal() const {
    return flip_horizontal_;
}

bool ImagePreprocessor::flip_vertical() const {
    return flip_vertical_;
}

ImageRotation ImagePreprocessor::rotation() const {
    return rotation_;
}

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

cv::Mat ImagePreprocessor::orient(const cv::Mat& bgr) const {
    cv::Mat current = bgr;
    if (flip_horizontal_ || flip_vertical_) {
        const int flip_code = (flip_horizontal_ && flip_vertical_) ? -1 : (flip_horizontal_ ? 1 : 0);
        cv::flip(current, flip_buffer_, flip_code);
        current = flip_buffer_;
    }

    int rotate_code = -1;
    switch (rotation_) {
    case ImageRotation::Deg0:
        return current;
    case ImageRotation::Deg90:
        rotate_code = cv::ROTATE_90_CLOCKWISE;
        break;
    case ImageRotation::Deg180:
        rotate_code = cv::ROTATE_180;
        break;
    case ImageRotation::Deg270:
        rotate_code = cv::ROTATE_90_COUNTERCLOCKWISE;
        break;
    }
    cv::rotate(current, rotate_buffer_, rotate_code);
    return rotate_buffer_;
}

void ImagePreprocessor::enhance(cv::Mat& bgr_region) const {
    const cv::Mat filtered = ImageFilter::Gaussian(bgr_region, cv::Size(3, 3));
    const int tiles_x = std::max(1, std::min(8, filtered.cols));
    const int tiles_y = std::max(1, std::min(8, filtered.rows));
    const cv::Mat enhanced = ImageEnhancement::CLAHE(
        filtered, 2.0, cv::Size(tiles_x, tiles_y));
    enhanced.copyTo(bgr_region);
}

cv::Mat ImagePreprocessor::process(const cv::Mat& bgr) const {
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw std::runtime_error("detect preprocess expects a BGR image");

    const cv::Mat oriented = orient(bgr);
    cv::Mat& destination = enhanced_[enhancedSlot_];
    enhancedSlot_ ^= 1;
    const cv::Rect bounds(0, 0, oriented.cols, oriented.rows);

    if (rois_.empty()) {
        const cv::Mat filtered = ImageFilter::Gaussian(oriented, cv::Size(3, 3));
        ImageEnhancement::CLAHE(filtered, 2.0, cv::Size(8, 8)).copyTo(destination);
        return destination;
    }

    oriented.copyTo(destination);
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
