#ifndef MVSSESSION_H
#define MVSSESSION_H

#include <opencv2/core/mat.hpp>

#include <memory>
#include <string>

// 打开一台海康相机并取出连续的 BGR 帧。
class MvsSession {
public:
    MvsSession();
    ~MvsSession();

    MvsSession(const MvsSession&) = delete;
    MvsSession& operator=(const MvsSession&) = delete;

    void open(const std::string& selector);
    // 没有新帧时返回 false。成功时 bgr 是独立的 CV_8UC3 图像。
    bool grab(cv::Mat& bgr, int timeout_ms);
    void close();

private:
    struct SdkState;
    std::unique_ptr<SdkState> sdk_;
    class MVSCamera* camera_ = nullptr;
    int width_ = 0;
    int height_ = 0;
    bool opened_ = false;
};

#endif // MVSSESSION_H
