#include "DetectManagement.h"

#include "../ai/yolo26ob.h"
#include "../camera/MvsSession.h"
#include "../cv/ImagePreprocessor.h"

#include <iostream>
#include <string>
#include <vector>

#include <opencv2/highgui.hpp>

namespace {

constexpr const char* kEnginePath = "./models/yolo26n.engine";
constexpr float kConfidence = 0.25f;

bool quit_requested(int key) {
    return key == 27 || key == 'q' || key == 'Q';
}

void print_detections(const std::vector<Yolo26OBDetection>& detections) {
    std::cout << detections.size() << " detections\n";
    for (const auto& detection : detections) {
        std::cout << "  " << Yolo26OB::coco_class_name(detection.class_id)
                  << " conf=" << detection.confidence << " box=["
                  << detection.left << ", " << detection.top << ", "
                  << detection.right << ", " << detection.bottom << "]\n";
    }
}

void print_timing(const Yolo26OBTiming& timing) {
    std::cout << "preprocess=" << timing.preprocess_ms
              << " ms, inference=" << timing.inference_ms
              << " ms, postprocess=" << timing.postprocess_ms << " ms\n";
}

}  // namespace

int DetectManagement::run(const std::string& camera_selector) {
    MvsSession camera;
    camera.open(camera_selector);

    ImagePreprocessor preprocessor;
    Yolo26OB detector({kEnginePath, "images", "output0", kConfidence});
    cv::namedWindow("YOLO26", cv::WINDOW_NORMAL);

    int frame_index = 0;
    while (true) {
        cv::Mat frame;
        if (!camera.grab(frame, 1000)) {
            if (quit_requested(cv::waitKey(1))) break;
            continue;
        }

        const cv::Mat prepared = preprocessor.process(frame);
        const auto detections = detector.infer(prepared);

        cv::Mat visualization = prepared.clone();
        Yolo26OB::draw(visualization, detections);
        cv::imshow("YOLO26", visualization);

        if (frame_index % 30 == 0) {
            std::cout << "frame " << frame_index << ": ";
            print_detections(detections);
            print_timing(detector.last_timing());
        }
        ++frame_index;

        if (quit_requested(cv::waitKey(1))) break;
    }

    camera.close();
    return 0;
}
