#pragma once

#include <opencv2/core/mat.hpp>
#include <opencv2/imgproc.hpp>

// Detection preprocess: make the camera frame a continuous BGR image and run CLAHE on the luminance channel.
class ImagePreprocessor {
public:
    ImagePreprocessor();

    // Returned image shares one of two internal buffers. The other buffer is
    // written on the next call, so a caller may still read this image then.
    cv::Mat process(const cv::Mat& bgr) const;

private:
    cv::Ptr<cv::CLAHE> clahe_;
    mutable cv::Mat lab_;
    mutable cv::Mat luminance_;
    mutable cv::Mat enhanced_[2];
    mutable int enhancedSlot_ = 0;
};
