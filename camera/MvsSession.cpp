#include "MvsSession.h"

#include "MVSCamera.h"

#include <cctype>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(CameraStatusCode status, const std::string& action) {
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

}  // namespace

struct MvsSession::SdkState {
    bool active = false;
    std::vector<unsigned char> buffer;
};

MvsSession::MvsSession() : sdk_(std::make_unique<SdkState>()) {}

MvsSession::~MvsSession() {
    try {
        close();
    } catch (const std::exception& e) {
        std::cerr << "[MVS][warn] " << e.what() << '\n';
    }
}

void MvsSession::open(const std::string& selector) {
    const int init_ret = MV_CC_Initialize();
    if (init_ret != MV_OK)
        throw std::runtime_error("MVS SDK initialize failed: " + std::to_string(init_ret));
    sdk_->active = true;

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

    auto camera = std::make_unique<MVSCamera>();
    require(camera->init(devices.pDeviceInfo[index]), "camera init");
    require(camera->open(), "camera open");
    if (camera->set_camera_trigger("off") != CameraStatusCode::SUCCESS)
        std::cerr << "[MVS][warn] disable trigger failed, keep the current trigger mode\n";

    require(camera->frame_size(width_, height_), "query frame size");
    require(camera->grab(), "start grabbing");
    sdk_->buffer.assign(static_cast<size_t>(width_) * height_ * 3, 0);
    camera_ = camera.release();
    opened_ = true;
    std::cout << "grabbing " << width_ << "x" << height_
              << ", press q or Esc to quit\n";
}

bool MvsSession::grab(cv::Mat& bgr, int timeout_ms) {
    if (!opened_ || !camera_)
        throw std::runtime_error("camera is not opened");

    image_t frame{width_, height_, 3, sdk_->buffer.data(), sdk_->buffer.size()};
    const CameraStatusCode status = camera_->get_image(frame, timeout_ms);
    if (status == CameraStatusCode::NO_NEW_FRAME) return false;
    require(status, "get image");

    cv::Mat wrapped(height_, width_, CV_8UC3, sdk_->buffer.data());
    bgr = wrapped.clone();
    return true;
}

void MvsSession::close() {
    std::unique_ptr<MVSCamera> camera(camera_);
    camera_ = nullptr;
    const bool was_opened = opened_;
    opened_ = false;

    CameraStatusCode status = CameraStatusCode::SUCCESS;
    if (was_opened && camera)
        status = camera->close();
    camera.reset();

    if (sdk_ && sdk_->active) {
        MV_CC_Finalize();
        sdk_->active = false;
    }
    if (was_opened) require(status, "camera close");
}
