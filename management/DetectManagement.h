#ifndef DETECTMANAGEMENT_H
#define DETECTMANAGEMENT_H

#include "../ai/yolo26ob.h"
#include "../cv/ImagePreprocessor.h"

#include <memory>

// Detection for frames supplied by TaskManagement. The engine stays loaded across mode switches.
class DetectManagement {
public:
    DetectManagement() = default;
    ~DetectManagement();

    DetectManagement(const DetectManagement&) = delete;
    DetectManagement& operator=(const DetectManagement&) = delete;

    void open();
    void process(const cv::Mat& bgr);
    void close();

private:
    std::unique_ptr<ImagePreprocessor> preprocessor_;
    std::unique_ptr<Yolo26OB> detector_;
    int frame_index_ = 0;
    bool window_open_ = false;
};

#endif // DETECTMANAGEMENT_H
