#ifndef DETECTMANAGEMENT_H
#define DETECTMANAGEMENT_H

#include "../ai/yolo26ob.h"
#include "../cv/ImagePreprocessor.h"

#include <memory>

// Detection for frames supplied by TaskManagement.
// Each frame is filtered, enhanced, then passed to YOLO. The engine stays loaded across mode switches.
class DetectManagement {
public:
    DetectManagement() = default;
    ~DetectManagement();

    DetectManagement(const DetectManagement&) = delete;
    DetectManagement& operator=(const DetectManagement&) = delete;

    void open();
    void set_flip_horizontal(bool enabled);
    void set_flip_vertical(bool enabled);
    void set_rotation(ImageRotation rotation);
    // ROI uses pixels of the image after flip and rotation. An empty list enhances the whole frame.
    void set_roi(const cv::Rect& roi);
    void add_roi(const cv::Rect& roi);
    void clear_roi();
    // Annotated image for the caller to show before the next process().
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
