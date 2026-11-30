#pragma once

#include <opencv2/core/mat.hpp>
#include <opencv2/imgproc.hpp>

// 检测前处理：把相机帧整理成连续 BGR，并在亮度通道做 CLAHE。
class ImagePreprocessor {
public:
    ImagePreprocessor();

    cv::Mat process(const cv::Mat& bgr) const;

private:
    cv::Ptr<cv::CLAHE> clahe_;
};
