#include "AnalysisManagement.h"

#include "../camera/MvsSession.h"
#include "../cv/FlowEstimator.h"

#include <iostream>

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

namespace {

bool quit_requested(int key) {
    return key == 27 || key == 'q' || key == 'Q';
}

}  // namespace

int AnalysisManagement::run(const std::string& camera_selector) {
    MvsSession camera;
    camera.open(camera_selector);

    FlowEstimator estimator;
    cv::namedWindow("Flow", cv::WINDOW_NORMAL);

    int frame_index = 0;
    while (true) {
        cv::Mat bgr;
        if (!camera.grab(bgr, 1000)) {
            if (quit_requested(cv::waitKey(1))) break;
            continue;
        }

        cv::Mat gray;
        cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
        const FlowOutput flow = estimator.process(bgr, gray);
        if (!flow.arrowImage.empty())
            cv::imshow("Flow", flow.arrowImage);

        if (flow.ready && frame_index % 30 == 0) {
            std::cout << "frame " << frame_index
                      << " flow x=" << flow.meanX
                      << " y=" << flow.meanY
                      << " valid=" << flow.validRatio
                      << "% fps=" << flow.fps << '\n';
        }
        ++frame_index;

        if (quit_requested(cv::waitKey(1))) break;
    }

    camera.close();
    return 0;
}
