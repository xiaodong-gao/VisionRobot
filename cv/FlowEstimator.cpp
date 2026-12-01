#include "FlowEstimator.h"

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <opencv2/imgcodecs.hpp>

#include <iostream>
#include <vector>
#include <cmath>

using namespace cv;
using namespace std;

namespace {

struct IlluminationMasks
{
    Mat dark;
    Mat over;
    Mat valid;
};

IlluminationMasks detectIllumination(
    const Mat& gray,
    int darkThreshold,
    int overexposeThreshold,
    int maskErodeSize)
{
    IlluminationMasks result;

    compare(gray, darkThreshold, result.dark, CMP_LE);
    compare(gray, overexposeThreshold, result.over, CMP_GE);

    bitwise_or(result.dark, result.over, result.valid);
    bitwise_not(result.valid, result.valid);

    Mat kernel = getStructuringElement(
        MORPH_ELLIPSE,
        Size(maskErodeSize, maskErodeSize)
    );
    erode(result.valid, result.valid, kernel);
    return result;
}

Mat fitWorkSize(const Mat& image, int maxWorkWidth, double& scale)
{
    if (image.cols <= maxWorkWidth)
    {
        scale = 1.0;
        return image;
    }

    scale = static_cast<double>(maxWorkWidth) / image.cols;
    Mat resized;
    resize(image, resized, Size(), scale, scale, INTER_AREA);
    return resized;
}

Mat calculateReliableMask(
    const Mat& prevEnhanced,
    const Mat& currEnhanced,
    const Mat& prevValid,
    const Mat& currValid,
    const Mat& forwardFlow,
    const Mat& backwardFlow,
    float fbThreshold,
    int photoThreshold)
{
    Mat flowX;
    Mat flowY;
    extractChannel(forwardFlow, flowX, 0);
    extractChannel(forwardFlow, flowY, 1);

    Mat mapX(flowX.size(), CV_32F);
    Mat mapY(flowY.size(), CV_32F);

    for (int y = 0; y < flowX.rows; ++y)
    {
        float* mx = mapX.ptr<float>(y);
        float* my = mapY.ptr<float>(y);
        const float* fx = flowX.ptr<float>(y);
        const float* fy = flowY.ptr<float>(y);

        for (int x = 0; x < flowX.cols; ++x)
        {
            mx[x] = static_cast<float>(x) + fx[x];
            my[x] = static_cast<float>(y) + fy[x];
        }
    }

    Mat sampledBackward;
    remap(
        backwardFlow,
        sampledBackward,
        mapX,
        mapY,
        INTER_LINEAR,
        BORDER_CONSTANT,
        Scalar(0, 0)
    );

    Mat sampledCurrValid;
    remap(
        currValid,
        sampledCurrValid,
        mapX,
        mapY,
        INTER_NEAREST,
        BORDER_CONSTANT,
        Scalar(0)
    );

    Mat warpedCurrent;
    remap(
        currEnhanced,
        warpedCurrent,
        mapX,
        mapY,
        INTER_LINEAR,
        BORDER_CONSTANT,
        Scalar(0)
    );

    Mat backX;
    Mat backY;
    extractChannel(sampledBackward, backX, 0);
    extractChannel(sampledBackward, backY, 1);

    Mat fbError;
    magnitude(flowX + backX, flowY + backY, fbError);

    Mat fbOk;
    compare(fbError, fbThreshold, fbOk, CMP_LE);

    Mat residual;
    absdiff(prevEnhanced, warpedCurrent, residual);

    Mat photoOk;
    compare(residual, photoThreshold, photoOk, CMP_LE);

    Mat reliable;
    bitwise_and(prevValid, sampledCurrValid, reliable);
    bitwise_and(reliable, fbOk, reliable);
    bitwise_and(reliable, photoOk, reliable);
    return reliable;
}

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

    dis = DISOpticalFlow::create(DISOpticalFlow::PRESET_MEDIUM);
    dis->setFinestScale(1);
    dis->setGradientDescentIterations(16);
    dis->setPatchSize(8);
    dis->setPatchStride(4);
    dis->setVariationalRefinementIterations(3);
}

FlowOutput FlowEstimator::process(const Mat& bgr, const Mat& gray)
{
    TickMeter timer;
    timer.start();

    FlowOutput output;

    output.workBgr = fitWorkSize(bgr, maxWorkWidth, output.scale);

    Mat workGray;
    if (output.scale == 1.0)
        workGray = gray;
    else
        cvtColor(output.workBgr, workGray, COLOR_BGR2GRAY);

    IlluminationMasks lightMask = detectIllumination(
        workGray,
        darkThreshold,
        overexposeThreshold,
        maskErodeSize
    );

    output.darkMask = lightMask.dark;
    output.overMask = lightMask.over;
    output.meanBrightness = mean(workGray)[0];

    double total = static_cast<double>(workGray.rows * workGray.cols);
    output.darkRatio = countNonZero(lightMask.dark) * 100.0 / total;
    output.overRatio = countNonZero(lightMask.over) * 100.0 / total;

    clahe->apply(workGray, output.enhanced);

    if (prevEnhanced.empty())
    {
        prevEnhanced = output.enhanced;
        prevValid = lightMask.valid;
        output.arrowImage = output.workBgr;
        timer.stop();
        return output;
    }

    dis->calc(prevEnhanced, output.enhanced, forwardFlow);
    dis->calc(output.enhanced, prevEnhanced, backwardFlow);

    output.reliableMask = calculateReliableMask(
        prevEnhanced,
        output.enhanced,
        prevValid,
        lightMask.valid,
        forwardFlow,
        backwardFlow,
        fbThreshold,
        photoThreshold
    );

    forwardFlow.setTo(Scalar(0, 0), output.reliableMask == 0);
    extractChannel(forwardFlow, output.flowX, 0);
    extractChannel(forwardFlow, output.flowY, 1);

    int validCount = countNonZero(output.reliableMask);
    if (validCount > 0)
    {
        Scalar flowMean = mean(forwardFlow, output.reliableMask);
        output.meanX = flowMean[0];
        output.meanY = flowMean[1];
    }
    output.validRatio = validCount * 100.0 / total;

    output.flowColor = visualizeFlow(
        output.flowX,
        output.flowY,
        output.reliableMask,
        maxFlowDisplay
    );

    output.arrowImage = output.workBgr.clone();
    drawFlowArrows(
        output.arrowImage,
        output.flowX,
        output.flowY,
        output.reliableMask,
        arrowStep
    );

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

    prevEnhanced = output.enhanced;
    prevValid = lightMask.valid;
    output.ready = true;
    return output;
}

void FlowEstimator::save(const FlowOutput& output) const
{
    imwrite("original.png", output.workBgr);
    imwrite("enhanced.png", output.enhanced);
    imwrite("dark_mask.png", output.darkMask);
    imwrite("over_mask.png", output.overMask);
    imwrite("flow.png", output.flowColor);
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
