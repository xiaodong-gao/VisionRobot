#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core/mat.hpp>

struct Yolo26OBDetection {
    float left = 0.0f;
    float top = 0.0f;
    float right = 0.0f;
    float bottom = 0.0f;
    float confidence = 0.0f;
    int class_id = -1;
};

struct Yolo26OBConfig {
    std::string engine_file = "./models/yolo26n.engine";
    std::string input_name = "images";
    std::string output_name = "output0";
    float confidence_threshold = 0.25f;
};

struct Yolo26OBTiming {
    float preprocess_ms = 0.0f;
    float inference_ms = 0.0f;
    float postprocess_ms = 0.0f;
};

// TensorRT 10 + CUDA implementation for the default YOLO26 end-to-end detect
// head. Output must be [batch, max_det, 6]: x1,y1,x2,y2,confidence,class_id.
class Yolo26OB {
public:
    explicit Yolo26OB(const Yolo26OBConfig& config = {});
    ~Yolo26OB();

    Yolo26OB(Yolo26OB&&) noexcept;
    Yolo26OB& operator=(Yolo26OB&&) noexcept;
    Yolo26OB(const Yolo26OB&) = delete;
    Yolo26OB& operator=(const Yolo26OB&) = delete;

    std::vector<Yolo26OBDetection> infer(const cv::Mat& bgr_image);
    std::vector<std::vector<Yolo26OBDetection>> infer(
        const std::vector<cv::Mat>& bgr_images);

    int input_width() const noexcept;
    int input_height() const noexcept;
    int max_batch_size() const noexcept;
    const Yolo26OBTiming& last_timing() const noexcept;

    static const char* coco_class_name(int class_id) noexcept;
    static void draw(cv::Mat& image,
                     const std::vector<Yolo26OBDetection>& detections);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
