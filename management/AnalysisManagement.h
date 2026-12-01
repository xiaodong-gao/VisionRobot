#ifndef ANALYSISMANAGEMENT_H
#define ANALYSISMANAGEMENT_H

#include "../cv/FlowEstimator.h"

#include <memory>

// Optical flow for frames supplied by TaskManagement. This class does not open the camera.
class AnalysisManagement {
public:
    AnalysisManagement() = default;
    ~AnalysisManagement();

    AnalysisManagement(const AnalysisManagement&) = delete;
    AnalysisManagement& operator=(const AnalysisManagement&) = delete;

    void open();
    void process(const cv::Mat& bgr);
    void close();

private:
    std::unique_ptr<FlowEstimator> estimator_;
    int frame_index_ = 0;
    bool opened_ = false;
};

#endif // ANALYSISMANAGEMENT_H
