#include "TaskManagement.h"

#include "AnalysisManagement.h"
#include "DetectManagement.h"

#include <iostream>
#include <stdexcept>
#include <string>

void TaskManagement::print_usage() const {
    std::cout
        << "Usage:\n"
        << "  mode=analysis   grab camera 0 and run optical flow\n"
        << "  mode=detect     grab camera 0, preprocess, then run YOLO26\n";
}

int TaskManagement::run(const std::string& mode) {
    try {
        const std::string camera_selector = "0";

        if (mode == "detect") {
            DetectManagement detect;
            return detect.run(camera_selector);
        }
        if (mode == "analysis") {
            AnalysisManagement analysis;
            return analysis.run(camera_selector);
        }
        throw std::runtime_error("unknown mode: " + mode);
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << '\n';
        return 1;
    }
}
