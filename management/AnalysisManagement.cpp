#include "AnalysisManagement.h"

#include <iostream>
#include <stdexcept>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

AnalysisManagement::~AnalysisManagement() {
    close();
}

void AnalysisManagement::open() {
    estimator_ = std::make_unique<FlowEstimator>();
    frame_index_ = 0;
    if (!opened_) {
        cv::namedWindow("Flow", cv::WINDOW_NORMAL);
        opened_ = true;
    }
}

void AnalysisManagement::close() {
    estimator_.reset();
    frame_index_ = 0;
    if (!opened_) return;
    opened_ = false;
    try {
        cv::destroyWindow("Flow");
    } catch (const cv::Exception&) {
    }
}

void AnalysisManagement::process(const cv::Mat& bgr) {
    if (!opened_ || !estimator_)
        throw std::runtime_error("analysis pipeline is not open");

    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    const FlowOutput flow = estimator_->process(bgr, gray);
    if (!flow.arrowImage.empty())
        cv::imshow("Flow", flow.arrowImage);

    if (flow.ready && frame_index_ % 30 == 0) {
        std::cout << "frame " << frame_index_
                  << " flow x=" << flow.meanX
                  << " y=" << flow.meanY
                  << " valid=" << flow.validRatio
                  << "% fps=" << flow.fps << '\n';
    }
    ++frame_index_;
}
