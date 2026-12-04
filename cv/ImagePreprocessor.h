#pragma once

#include <opencv2/core/mat.hpp>

#include <vector>

// Clockwise rotation applied to the whole frame before ROI enhancement.
enum class ImageRotation {
    Deg0 = 0,
    Deg90 = 90,
    Deg180 = 180,
    Deg270 = 270
};

// Prepares a camera frame for detection.
// Flip and rotation run first. ROI rectangles are then in that oriented image
// and are clipped to it. With no ROI, the whole oriented image is enhanced.
class ImagePreprocessor {
public:
    ImagePreprocessor();

    void set_flip_horizontal(bool enabled);
    void set_flip_vertical(bool enabled);
    void set_rotation(ImageRotation rotation);

    bool flip_horizontal() const;
    bool flip_vertical() const;
    ImageRotation rotation() const;

    // Replaces the ROI list with one rectangle. Width and height must be positive.
    void set_roi(const cv::Rect& roi);
    void add_roi(const cv::Rect& roi);
    void clear_roi();
    const std::vector<cv::Rect>& rois() const;

    // Oriented BGR frame. Only the ROI pixels are filtered and enhanced.
    // The result uses one of two buffers; the next call writes the other buffer.
    cv::Mat process(const cv::Mat& bgr) const;

private:
    static void require_roi(const cv::Rect& roi);
    cv::Mat orient(const cv::Mat& bgr) const;
    void enhance(cv::Mat& bgr_region) const;

    bool flip_horizontal_ = false;
    bool flip_vertical_ = false;
    ImageRotation rotation_ = ImageRotation::Deg0;
    std::vector<cv::Rect> rois_;
    mutable cv::Mat flip_buffer_;
    mutable cv::Mat rotate_buffer_;
    mutable cv::Mat enhanced_[2];
    mutable int enhancedSlot_ = 0;
};
