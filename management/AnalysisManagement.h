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
    // Arrow image. The GUI thread may show it while the next frame is computed.
    cv::Mat process(const cv::Mat& bgr);
    void close();

private:
    std::unique_ptr<FlowEstimator> estimator_;
    int frame_index_ = 0;
};

#endif // ANALYSISMANAGEMENT_H
