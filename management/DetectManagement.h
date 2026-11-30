#ifndef DETECTMANAGEMENT_H
#define DETECTMANAGEMENT_H

#include <string>

// 检测流程：相机采集、CV 前处理、YOLO26 推理。
class DetectManagement {
public:
    DetectManagement() = default;
    ~DetectManagement() = default;

    DetectManagement(const DetectManagement&) = delete;
    DetectManagement& operator=(const DetectManagement&) = delete;

    int run(const std::string& camera_selector);
};

#endif // DETECTMANAGEMENT_H
