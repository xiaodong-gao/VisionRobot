#pragma once

#include <opencv2/core/mat.hpp>

#include <vector>

// Prepares a camera frame for detection.
// ROI rectangles use the source image coordinate system and are clipped to the frame.
// With no ROI, the whole image is filtered and enhanced.
class ImagePreprocessor {
public:
    ImagePreprocessor();

    // Replaces the ROI list with one rectangle. Width and height must be positive.
    void set_roi(const cv::Rect& roi);
    void add_roi(const cv::Rect& roi);
    void clear_roi();
    const std::vector<cv::Rect>& rois() const;

    // Full BGR frame. Only the ROI pixels are filtered and enhanced.
    // The result uses one of two buffers; the next call writes the other buffer.
    cv::Mat process(const cv::Mat& bgr) const;

private:
    static void require_roi(const cv::Rect& roi);
    void enhance(cv::Mat& bgr_region) const;

    std::vector<cv::Rect> rois_;
    mutable cv::Mat enhanced_[2];
    mutable int enhancedSlot_ = 0;
};
