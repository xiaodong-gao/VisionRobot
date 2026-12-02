#include "AnalysisManagement.h"

#include <iostream>
#include <stdexcept>

AnalysisManagement::~AnalysisManagement() {
    close();
}

void AnalysisManagement::open() {
    estimator_ = std::make_unique<FlowEstimator>();
    frame_index_ = 0;
}

void AnalysisManagement::close() {
    estimator_.reset();
    frame_index_ = 0;
}

cv::Mat AnalysisManagement::process(const cv::Mat& bgr) {
    if (!estimator_)
        throw std::runtime_error("analysis pipeline is not open");

    // Gray is produced inside FlowEstimator at the working resolution.
    const FlowOutput flow = estimator_->process(bgr, cv::Mat());

    if (flow.ready && frame_index_ % 30 == 0) {
        std::cout << "frame " << frame_index_
                  << " flow x=" << flow.meanX
                  << " y=" << flow.meanY
                  << " valid=" << flow.validRatio
                  << "% fps=" << flow.fps << '\n';
    }
    ++frame_index_;
    return flow.arrowImage;
}
