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
    // Annotated image. The GUI thread may show it while the next frame is computed.
    cv::Mat process(const cv::Mat& bgr);
    void close();
    // Drops the TensorRT engine. Call this on the thread that created it.
    void release();

private:
    std::unique_ptr<ImagePreprocessor> preprocessor_;
    std::unique_ptr<Yolo26OB> detector_;
    int frame_index_ = 0;
};

#endif // DETECTMANAGEMENT_H
