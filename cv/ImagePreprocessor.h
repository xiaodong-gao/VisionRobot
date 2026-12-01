#pragma once

#include <opencv2/core/mat.hpp>
#include <opencv2/imgproc.hpp>

// Detection preprocess: make the camera frame a continuous BGR image and run CLAHE on the luminance channel.
class ImagePreprocessor {
public:
    ImagePreprocessor();

    cv::Mat process(const cv::Mat& bgr) const;

private:
    cv::Ptr<cv::CLAHE> clahe_;
};
