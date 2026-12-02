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

    // Large Mats share internal buffers. arrowImage uses one of two slots and
    // stays valid through the next process(); the call after that reuses it.
    FlowOutput process(const cv::Mat& bgr, const cv::Mat& gray);
    void save(const FlowOutput& output) const;

private:

    void buildIllumination(const cv::Mat& gray, cv::Mat& dark, cv::Mat& over, cv::Mat& valid) const;
    void ensureGrid(int rows, int cols);
    void buildReliableMask(const cv::Mat& prevEnhancedImage, const cv::Mat& currEnhancedImage,
        const cv::Mat& prevValidImage, const cv::Mat& currValidImage,
        const cv::Mat& flowX, const cv::Mat& flowY);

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
    cv::Mat erodeKernel_;
    cv::Mat prevEnhanced;
    cv::Mat prevValid;
    cv::Mat forwardFlow;
    cv::Mat backwardFlow;

    cv::Mat workBgr_;
    cv::Mat workGray_;
    cv::Mat enhanced_[2];
    cv::Mat valid_[2];
    cv::Mat dark_;
    cv::Mat over_;
    cv::Mat arrow_[2];
    int arrowIndex_ = 0;
    int writeIndex_ = 0;

    cv::Mat gridX_;
    cv::Mat gridY_;
    cv::Mat mapX_;
    cv::Mat mapY_;
    cv::Mat flowX_;
    cv::Mat flowY_;
    cv::Mat sampledBackward_;
    cv::Mat sampledValid_;
    cv::Mat warpedCurrent_;
    cv::Mat backX_;
    cv::Mat backY_;
    cv::Mat sumX_;
    cv::Mat sumY_;
    cv::Mat fbError_;
    cv::Mat fbOk_;
    cv::Mat residual_;
    cv::Mat photoOk_;
    cv::Mat reliable_;
};
