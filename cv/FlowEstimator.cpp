#include "FlowEstimator.h"
#include "../profiler/Profiler.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <opencv2/imgcodecs.hpp>

#include <iostream>
#include <vector>
#include <cmath>

using namespace cv;
using namespace std;

namespace {

Mat visualizeFlow(
    const Mat& flowX,
    const Mat& flowY,
    const Mat& validMask,
    float maxFlowDisplay)
{
    Mat magnitude;
    Mat angle;
    cartToPolar(flowX, flowY, magnitude, angle, true);

    Mat hsv[3];
    hsv[0] = angle * 0.5f;
    hsv[1] = Mat::ones(flowX.size(), CV_32F) * 255;
    hsv[2] = magnitude * (255.0f / maxFlowDisplay);
    threshold(hsv[2], hsv[2], 255, 255, THRESH_TRUNC);

    Mat hsvImage;
    merge(vector<Mat>{ hsv[0], hsv[1], hsv[2] }, hsvImage);
    hsvImage.convertTo(hsvImage, CV_8UC3);

    Mat result;
    cvtColor(hsvImage, result, COLOR_HSV2BGR);
    result.setTo(Scalar(0, 0, 0), validMask == 0);
    return result;
}

void drawFlowArrows(
    Mat& image,
    const Mat& flowX,
    const Mat& flowY,
    const Mat& validMask,
    int arrowStep)
{
    for (int y = arrowStep / 2; y < flowX.rows; y += arrowStep)
    {
        const float* px = flowX.ptr<float>(y);
        const float* py = flowY.ptr<float>(y);
        const uchar* mask = validMask.ptr<uchar>(y);

        for (int x = arrowStep / 2; x < flowX.cols; x += arrowStep)
        {
            if (mask[x] == 0)
                continue;

            float dx = px[x];
            float dy = py[x];
            if (sqrt(dx * dx + dy * dy) < 0.5f)
                continue;

            arrowedLine(
                image,
                Point(x, y),
                Point(cvRound(x + dx), cvRound(y + dy)),
                Scalar(0, 255, 0),
                1,
                LINE_AA,
                0,
                0.3
            );
        }
    }
}

} // namespace

FlowEstimator::FlowEstimator()
{
    clahe = createCLAHE(2.0, Size(8, 8));
    erodeKernel_ = getStructuringElement(MORPH_ELLIPSE, Size(maskErodeSize, maskErodeSize));

    dis = DISOpticalFlow::create(DISOpticalFlow::PRESET_MEDIUM);
    dis->setFinestScale(1);
    dis->setGradientDescentIterations(16);
    dis->setPatchSize(8);
    dis->setPatchStride(4);
    dis->setVariationalRefinementIterations(3);
}

void FlowEstimator::buildIllumination(const Mat& gray, Mat& dark, Mat& over, Mat& valid) const
{
    compare(gray, darkThreshold, dark, CMP_LE);
    compare(gray, overexposeThreshold, over, CMP_GE);
    bitwise_or(dark, over, valid);
    bitwise_not(valid, valid);
    erode(valid, valid, erodeKernel_);
}

void FlowEstimator::ensureGrid(int rows, int cols)
{
    if (gridX_.rows == rows && gridX_.cols == cols && gridX_.type() == CV_32F)
        return;

    gridX_.create(rows, cols, CV_32F);
    gridY_.create(rows, cols, CV_32F);
    for (int y = 0; y < rows; ++y)
    {
        float* gx = gridX_.ptr<float>(y);
        float* gy = gridY_.ptr<float>(y);
        for (int x = 0; x < cols; ++x)
        {
            gx[x] = static_cast<float>(x);
            gy[x] = static_cast<float>(y);
        }
    }
}

void FlowEstimator::buildReliableMask(
    const Mat& prevEnhancedImage,
    const Mat& currEnhancedImage,
    const Mat& prevValidImage,
    const Mat& currValidImage,
    const Mat& flowX,
    const Mat& flowY)
{
    ensureGrid(flowX.rows, flowX.cols);
    add(gridX_, flowX, mapX_);
    add(gridY_, flowY, mapY_);

    remap(backwardFlow, sampledBackward_, mapX_, mapY_, INTER_LINEAR, BORDER_CONSTANT, Scalar(0, 0));
    remap(currValidImage, sampledValid_, mapX_, mapY_, INTER_NEAREST, BORDER_CONSTANT, Scalar(0));
    remap(currEnhancedImage, warpedCurrent_, mapX_, mapY_, INTER_LINEAR, BORDER_CONSTANT, Scalar(0));

    extractChannel(sampledBackward_, backX_, 0);
    extractChannel(sampledBackward_, backY_, 1);
    add(flowX, backX_, sumX_);
    add(flowY, backY_, sumY_);
    magnitude(sumX_, sumY_, fbError_);
    compare(fbError_, fbThreshold, fbOk_, CMP_LE);

    absdiff(prevEnhancedImage, warpedCurrent_, residual_);
    compare(residual_, photoThreshold, photoOk_, CMP_LE);

    bitwise_and(prevValidImage, sampledValid_, reliable_);
    bitwise_and(reliable_, fbOk_, reliable_);
    bitwise_and(reliable_, photoOk_, reliable_);
}

FlowOutput FlowEstimator::process(const Mat& bgr, const Mat& gray)
{
    ZoneScopedN("FlowEstimator::process");
    TickMeter timer;
    timer.start();

    FlowOutput output;

    if (bgr.cols <= maxWorkWidth)
    {
        output.scale = 1.0;
        output.workBgr = bgr;
    }
    else
    {
        output.scale = static_cast<double>(maxWorkWidth) / bgr.cols;
        resize(bgr, workBgr_, Size(), output.scale, output.scale, INTER_AREA);
        output.workBgr = workBgr_;
    }

    const bool grayMatches = gray.type() == CV_8UC1
        && gray.size() == output.workBgr.size()
        && gray.isContinuous();
    Mat workGray;
    if (grayMatches)
        workGray = gray;
    else
    {
        cvtColor(output.workBgr, workGray_, COLOR_BGR2GRAY);
        workGray = workGray_;
    }

    Mat& currValid = valid_[writeIndex_];
    Mat& currEnhanced = enhanced_[writeIndex_];
    {
        ZoneScopedN("Flow.illumination");
        buildIllumination(workGray, dark_, over_, currValid);
    }

    output.darkMask = dark_;
    output.overMask = over_;
    output.meanBrightness = mean(workGray)[0];

    double total = static_cast<double>(workGray.rows * workGray.cols);
    output.darkRatio = countNonZero(dark_) * 100.0 / total;
    output.overRatio = countNonZero(over_) * 100.0 / total;

    {
        ZoneScopedN("Flow.clahe");
        clahe->apply(workGray, currEnhanced);
    }
    output.enhanced = currEnhanced;

    const bool havePrevious = !prevEnhanced.empty() && prevEnhanced.size() == currEnhanced.size();
    if (!havePrevious)
    {
        prevEnhanced = currEnhanced;
        prevValid = currValid;
        cv::Mat& arrow = arrow_[arrowIndex_];
        arrowIndex_ ^= 1;
        output.workBgr.copyTo(arrow);
        output.arrowImage = arrow;
        writeIndex_ ^= 1;
        timer.stop();
        return output;
    }

    {
        ZoneScopedN("Flow.dis");
        dis->calc(prevEnhanced, currEnhanced, forwardFlow);
        dis->calc(currEnhanced, prevEnhanced, backwardFlow);
    }

    extractChannel(forwardFlow, flowX_, 0);
    extractChannel(forwardFlow, flowY_, 1);
    {
        ZoneScopedN("Flow.reliable");
        buildReliableMask(prevEnhanced, currEnhanced, prevValid, currValid, flowX_, flowY_);
    }
    output.reliableMask = reliable_;

    forwardFlow.setTo(Scalar(0, 0), reliable_ == 0);
    flowX_.setTo(0, reliable_ == 0);
    flowY_.setTo(0, reliable_ == 0);
    output.flowX = flowX_;
    output.flowY = flowY_;

    int validCount = countNonZero(reliable_);
    if (validCount > 0)
    {
        Scalar flowMean = mean(forwardFlow, reliable_);
        output.meanX = flowMean[0];
        output.meanY = flowMean[1];
    }
    output.validRatio = validCount * 100.0 / total;

    cv::Mat& arrow = arrow_[arrowIndex_];
    arrowIndex_ ^= 1;
    {
        ZoneScopedN("Flow.draw");
        output.workBgr.copyTo(arrow);
        drawFlowArrows(arrow, flowX_, flowY_, reliable_, arrowStep);
    }
    output.arrowImage = arrow;

    timer.stop();
    double elapsed = timer.getTimeMilli();
    output.fps = elapsed > 0 ? 1000.0 / elapsed : 0;

    char line1[128];
    char line2[160];
    sprintf_s(
        line1,
        "FPS %.1f   Mean %d   Dark %.1f%%   Over %.1f%%",
        output.fps,
        static_cast<int>(output.meanBrightness),
        output.darkRatio,
        output.overRatio
    );
    sprintf_s(
        line2,
        "Flow X %+.2f   Y %+.2f   Valid %.1f%%   scale %.2f",
        output.meanX,
        output.meanY,
        output.validRatio,
        output.scale
    );

    putText(
        output.arrowImage,
        line1,
        Point(20, 30),
        FONT_HERSHEY_SIMPLEX,
        0.65,
        Scalar(0, 255, 0),
        2
    );
    putText(
        output.arrowImage,
        line2,
        Point(20, 60),
        FONT_HERSHEY_SIMPLEX,
        0.65,
        Scalar(0, 255, 255),
        2
    );

    prevEnhanced = currEnhanced;
    prevValid = currValid;
    writeIndex_ ^= 1;
    output.ready = true;
    return output;
}

void FlowEstimator::save(const FlowOutput& output) const
{
    imwrite("original.png", output.workBgr);
    imwrite("enhanced.png", output.enhanced);
    imwrite("dark_mask.png", output.darkMask);
    imwrite("over_mask.png", output.overMask);
    Mat flowColor = output.flowColor;
    if (flowColor.empty() && !output.flowX.empty() && !output.flowY.empty())
        flowColor = visualizeFlow(output.flowX, output.flowY, output.reliableMask, maxFlowDisplay);
    imwrite("flow.png", flowColor);
    imwrite("flow_mask.png", output.reliableMask);

    FileStorage fs("flow_xy.yml", FileStorage::WRITE);
    fs << "flow_x" << output.flowX;
    fs << "flow_y" << output.flowY;
    fs << "reliable_mask" << output.reliableMask;
    fs << "mean_x" << output.meanX;
    fs << "mean_y" << output.meanY;
    fs.release();

    cout << "Saved original/enhanced/mask/flow and flow_xy.yml" << endl;
}
