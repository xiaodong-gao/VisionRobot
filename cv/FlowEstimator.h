#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

// Optical flow for one frame. flowX / flowY are pixel displacements on the reliable region; invalid points are 0.
struct FlowOutput
{
    cv::Mat workBgr;
    cv::Mat enhanced;
    cv::Mat darkMask;
    cv::Mat overMask;
    cv::Mat arrowImage;
    cv::Mat flowColor;
    cv::Mat reliableMask;
    cv::Mat flowX;
    cv::Mat flowY;

    double meanBrightness = 0;
    double darkRatio = 0;
    double overRatio = 0;
    double meanX = 0;
    double meanY = 0;
    double validRatio = 0;
    double scale = 1;
    double fps = 0;

    // The first frame only runs enhancement and illumination checks. Optical flow starts from the second frame.
    bool ready = false;
};

// CLAHE, dark/overexposed masks, DIS, forward-backward check, and photometric residual.
class FlowEstimator
{
public:

    FlowEstimator();

    FlowOutput process(const cv::Mat& bgr, const cv::Mat& gray);
    void save(const FlowOutput& output) const;

private:

    int maxWorkWidth = 1280;
    int darkThreshold = 5;
    int overexposeThreshold = 250;
    float fbThreshold = 1.5f;
    int photoThreshold = 35;
    int maskErodeSize = 5;
    float maxFlowDisplay = 10.0f;
    int arrowStep = 24;

    cv::Ptr<cv::CLAHE> clahe;
    cv::Ptr<cv::DISOpticalFlow> dis;
    cv::Mat prevEnhanced;
    cv::Mat prevValid;
    cv::Mat forwardFlow;
    cv::Mat backwardFlow;
};
