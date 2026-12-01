#include "TaskManagement.h"

#include "../camera/MVSCamera.h"
#include "../logger/Logger.h"

#include <cctype>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core/mat.hpp>
#include <opencv2/highgui.hpp>

namespace {

bool quit_requested(int key) {
    return key == 27 || key == 'q' || key == 'Q';
}

void require_camera(CameraStatusCode status, const std::string& action) {
    if (status != CameraStatusCode::SUCCESS)
        throw std::runtime_error(action + " failed");
}

std::string device_serial(const MV_CC_DEVICE_INFO& device) {
    const unsigned char* serial = nullptr;
    switch (device.nTLayerType) {
    case MV_GIGE_DEVICE:
    case MV_GENTL_GIGE_DEVICE:
        serial = device.SpecialInfo.stGigEInfo.chSerialNumber;
        break;
    case MV_USB_DEVICE:
        serial = device.SpecialInfo.stUsb3VInfo.chSerialNumber;
        break;
    default:
        return {};
    }
    return reinterpret_cast<const char*>(serial);
}

bool is_index(const std::string& text) {
    if (text.empty()) return false;
    for (unsigned char ch : text) {
        if (!std::isdigit(ch)) return false;
    }
    return true;
}

// Owns one MVSCamera for the process lifetime. Enumeration and the SDK stay here;
// pixel conversion and grabbing stay inside MVSCamera.
class OpenedCamera {
public:
    OpenedCamera() = default;
    ~OpenedCamera() {
        try {
            close();
        } catch (const std::exception& e) {
            std::cerr << "[MVS][warn] " << e.what() << '\n';
        }
    }

    OpenedCamera(const OpenedCamera&) = delete;
    OpenedCamera& operator=(const OpenedCamera&) = delete;

    void open(const std::string& selector) {
        const int init_ret = MV_CC_Initialize();
        if (init_ret != MV_OK)
            throw std::runtime_error("MVS SDK initialize failed: " + std::to_string(init_ret));
        sdk_active_ = true;

        MV_CC_DEVICE_INFO_LIST devices{};
        const int enum_ret = MV_CC_EnumDevices(
            MV_GIGE_DEVICE | MV_USB_DEVICE | MV_GENTL_GIGE_DEVICE
                | MV_GENTL_CAMERALINK_DEVICE | MV_GENTL_CXP_DEVICE | MV_GENTL_XOF_DEVICE,
            &devices);
        if (enum_ret != MV_OK)
            throw std::runtime_error("MVS device enumeration failed: " + std::to_string(enum_ret));
        if (devices.nDeviceNum == 0)
            throw std::runtime_error("no MVS camera found");

        for (unsigned int i = 0; i < devices.nDeviceNum; ++i) {
            const auto* device = devices.pDeviceInfo[i];
            if (!device) continue;
            std::cout << "camera[" << i << "] serial=" << device_serial(*device) << '\n';
        }

        int index = 0;
        if (is_index(selector)) {
            index = std::stoi(selector);
        } else {
            index = -1;
            for (unsigned int i = 0; i < devices.nDeviceNum; ++i) {
                const auto* device = devices.pDeviceInfo[i];
                if (device && device_serial(*device) == selector) {
                    index = static_cast<int>(i);
                    break;
                }
            }
        }
        if (index < 0 || static_cast<unsigned int>(index) >= devices.nDeviceNum
            || !devices.pDeviceInfo[index])
            throw std::runtime_error("camera not found: " + selector);

        camera_ = std::make_unique<MVSCamera>();
        require_camera(camera_->init(devices.pDeviceInfo[index]), "camera init");
        require_camera(camera_->open(), "camera open");
        if (camera_->set_camera_trigger("off") != CameraStatusCode::SUCCESS)
            std::cerr << "[MVS][warn] disable trigger failed, keep the current trigger mode\n";

        require_camera(camera_->frame_size(width_, height_), "query frame size");
        require_camera(camera_->grab(), "start grabbing");
        buffer_.assign(static_cast<size_t>(width_) * static_cast<size_t>(height_) * 3, 0);
        std::cout << "grabbing " << width_ << "x" << height_
                  << ", press q or Esc to quit\n";
    }

    bool grab(cv::Mat& bgr, int timeout_ms) {
        if (!camera_)
            throw std::runtime_error("camera is not opened");

        image_t frame{width_, height_, 3, buffer_.data(), buffer_.size()};
        const CameraStatusCode status = camera_->get_image(frame, timeout_ms);
        if (status == CameraStatusCode::NO_NEW_FRAME) return false;
        require_camera(status, "get image");

        cv::Mat wrapped(height_, width_, CV_8UC3, buffer_.data());
        bgr = wrapped.clone();
        return true;
    }

    void close() {
        CameraStatusCode status = CameraStatusCode::SUCCESS;
        if (camera_) {
            status = camera_->close();
            camera_.reset();
        }
        if (sdk_active_) {
            MV_CC_Finalize();
            sdk_active_ = false;
        }
        buffer_.clear();
        width_ = 0;
        height_ = 0;
        if (status == CameraStatusCode::FAILED)
            throw std::runtime_error("camera close failed");
    }

private:
    std::unique_ptr<MVSCamera> camera_;
    std::vector<unsigned char> buffer_;
    int width_ = 0;
    int height_ = 0;
    bool sdk_active_ = false;
};

}  // namespace

const char* TaskManagement::mode_name(TaskMode mode) {
    return mode == TaskMode::Detect ? "detect" : "analysis";
}

void TaskManagement::print_usage() const {
    std::cout
        << "Keys:\n"
        << "  a        analysis (optical flow)\n"
        << "  d        detect (YOLO26)\n"
        << "  q or Esc quit\n";
}

void TaskManagement::shutdown() {
    if (analysis_open_) {
        analysis_.close();
        analysis_open_ = false;
    }
    if (detect_open_) {
        detect_.close();
        detect_open_ = false;
    }
}

void TaskManagement::activate(TaskMode mode) {
    const bool already_active = (mode == TaskMode::Analysis && analysis_open_)
        || (mode == TaskMode::Detect && detect_open_);
    if (already_active) return;

    shutdown();
    active_ = mode;
    if (mode == TaskMode::Analysis) {
        analysis_.open();
        analysis_open_ = true;
    } else {
        detect_.open();
        detect_open_ = true;
    }
    std::cout << "mode=" << mode_name(mode) << '\n';
}

int TaskManagement::run(TaskMode mode) {
    try {
        Logger::instance().init("vision_robot.log");
        print_usage();

        OpenedCamera camera;
        camera.open("0");
        activate(mode);

        while (true) {
            cv::Mat frame;
            if (camera.grab(frame, 1000)) {
                if (active_ == TaskMode::Analysis) analysis_.process(frame);
                else detect_.process(frame);
            }

            const int key = cv::waitKey(1);
            if (quit_requested(key)) break;
            if (key == 'a' || key == 'A') activate(TaskMode::Analysis);
            else if (key == 'd' || key == 'D') activate(TaskMode::Detect);
        }

        shutdown();
        camera.close();
        return 0;
    } catch (const std::exception& e) {
        shutdown();
        std::cerr << "[Error] " << e.what() << '\n';
        return 1;
    }
}
