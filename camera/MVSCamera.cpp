#include "MVSCamera.h"
#include "../logger/Logger.h"
#include "../profiler/Profiler.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <opencv2/imgproc.hpp>

namespace {
    std::string hex_code(int code) {
        std::ostringstream stream;
        stream << "0x" << std::hex << static_cast<unsigned int>(code);
        return stream.str();
    }

    bool checkedImageBytes(unsigned int width, unsigned int height, int channels, size_t& bytes) noexcept {
        if (width == 0 || height == 0 || (channels != 1 && channels != 3)) return false;
        const size_t w = static_cast<size_t>(width);
        const size_t h = static_cast<size_t>(height);
        const size_t c = static_cast<size_t>(channels);
        if (w > std::numeric_limits<size_t>::max() / h) return false;
        const size_t pixels = w * h;
        if (pixels > std::numeric_limits<size_t>::max() / c) return false;
        bytes = pixels * c;
        return true;
    }

    class FrameBufferGuard {
    public:
        FrameBufferGuard(void* handle, MV_FRAME_OUT& frame) noexcept
            : handle_(handle), frame_(&frame) {}
        ~FrameBufferGuard() { release(); }

        FrameBufferGuard(const FrameBufferGuard&) = delete;
        FrameBufferGuard& operator=(const FrameBufferGuard&) = delete;

        int release() noexcept {
            if (!active_) return MV_OK;
            active_ = false;
            return MV_CC_FreeImageBuffer(handle_, frame_);
        }

    private:
        void* handle_{ nullptr };
        MV_FRAME_OUT* frame_{ nullptr };
        bool active_{ true };
    };

    bool convertFrameToBuffer(void* handle, const MV_FRAME_OUT& frame,
        unsigned int width, unsigned int height, int channels,
        unsigned char* dest, size_t dest_bytes)
    {
        const auto& info = frame.stFrameInfo;
        const size_t source_bytes = info.nFrameLenEx != 0
            ? static_cast<size_t>(info.nFrameLenEx) : static_cast<size_t>(info.nFrameLen);
        if (channels == 1 && info.enPixelType == PixelType_Gvsp_Mono8
            && source_bytes >= dest_bytes) {
            std::memcpy(dest, frame.pBufAddr, dest_bytes);
            return true;
        }
        if (channels == 3 && info.enPixelType == PixelType_Gvsp_BGR8_Packed
            && source_bytes >= dest_bytes) {
            std::memcpy(dest, frame.pBufAddr, dest_bytes);
            return true;
        }
        if (dest_bytes > static_cast<size_t>(std::numeric_limits<unsigned int>::max())
            || source_bytes > static_cast<size_t>(std::numeric_limits<unsigned int>::max())) {
            return false;
        }
        MV_CC_PIXEL_CONVERT_PARAM_EX params{};
        params.nWidth = width;
        params.nHeight = height;
        params.enSrcPixelType = info.enPixelType;
        params.pSrcData = frame.pBufAddr;
        params.nSrcDataLen = static_cast<unsigned int>(source_bytes);
        params.enDstPixelType = channels == 1
            ? PixelType_Gvsp_Mono8 : PixelType_Gvsp_BGR8_Packed;
        params.pDstBuffer = dest;
        params.nDstBufferSize = static_cast<unsigned int>(dest_bytes);
        return MV_CC_ConvertPixelTypeEx(handle, &params) == MV_OK;
    }
}

MVSCamera::MVSCamera()
    : CameraBase() {
    Logger::instance().info("MVSCamera created.");
}

MVSCamera::~MVSCamera() {
    Logger::instance().info("Destroying MVSCamera...");
    close();
    if (handle_) {
        MV_CC_DestroyHandle(handle_);
        Logger::instance().info("Camera handle destroyed.");
        handle_ = nullptr;
    }
}

CameraStatusCode MVSCamera::init(void* ptr, bool configuration_file_status, const std::string& configuration_file_path) {
    if (!ptr) {
        Logger::instance().error("MVSCamera init failed: device info pointer is null.");
        return CameraStatusCode::FAILED;
    }

    pDeviceInfo_ = static_cast<MV_CC_DEVICE_INFO*>(ptr);
    configuration_file_status_ = configuration_file_status;
    configuration_file_path_ = configuration_file_path;

    Logger::instance().info("Creating camera handle... Config file: " + configuration_file_path
        + ", Status: " + (configuration_file_status_ ? "true" : "false"));

    int ret = MV_CC_CreateHandle(&handle_, pDeviceInfo_);
    if (ret != MV_OK) {
        Logger::instance().error("MVSCamera create handle failed, error code: " + std::to_string(ret));
        return CameraStatusCode::FAILED;
    }

    Logger::instance().info("MVSCamera handle created successfully.");
    return CameraStatusCode::SUCCESS;
}

void MVSCamera::set_capture_size(int width, int height, int channels) {
    capture_width_ = width;
    capture_height_ = height;
    capture_channels_ = channels;
}

CameraStatusCode MVSCamera::open() {
    ZoneScopedN("MVSCamera::open");
    if (!handle_) {
        Logger::instance().error("MVSCamera open failed: handle is null.");
        return CameraStatusCode::FAILED;
    }

    if (is_opened_.load(std::memory_order_acquire)) return CameraStatusCode::SUCCESS;
    Logger::instance().info("Opening camera...");
    int ret = MV_CC_OpenDevice(handle_);
    if (ret != MV_OK) {
        Logger::instance().error("MVSCamera open device failed, error code: " + std::to_string(ret));
        return CameraStatusCode::FAILED;
    }

    if (configuration_file_status_) {
        Logger::instance().info("Loading camera configuration file: " + configuration_file_path_);
        ret = MV_CC_FeatureLoad(handle_, configuration_file_path_.c_str());
        if (ret != MV_OK) {
            Logger::instance().error("MVSCamera load configuration failed, error code: " + std::to_string(ret));
            MV_CC_CloseDevice(handle_);
            return CameraStatusCode::FAILED;
        }
    }

    if (capture_width_ > 0 && capture_height_ > 0) {
        const int ret_w = MV_CC_SetIntValueEx(handle_, "Width",
            static_cast<int64_t>(capture_width_));
        const int ret_h = MV_CC_SetIntValueEx(handle_, "Height",
            static_cast<int64_t>(capture_height_));
        if (ret_w != MV_OK || ret_h != MV_OK) {
            Logger::instance().warn("MVSCamera set capture size " + std::to_string(capture_width_) + "x"
                + std::to_string(capture_height_) + " failed (W=" + hex_code(ret_w)
                + " H=" + hex_code(ret_h) + "), frames will be resized");
        } else {
            Logger::instance().info("MVSCamera capture size set to " + std::to_string(capture_width_) + "x"
                + std::to_string(capture_height_) + "x" + std::to_string(capture_channels_));
        }
    }

    ret = MV_CC_SetGrabStrategy(handle_, MV_GrabStrategy_LatestImagesOnly);
    if (ret != MV_OK) {
        Logger::instance().warn("MVSCamera latest-frame strategy unavailable, error code: " + std::to_string(ret));
    }

    is_opened_.store(true, std::memory_order_release);
    Logger::instance().info("MVSCamera opened successfully.");
    return CameraStatusCode::SUCCESS;
}

CameraStatusCode MVSCamera::is_opened() const {
    return is_opened_.load(std::memory_order_acquire)
        ? CameraStatusCode::SUCCESS : CameraStatusCode::NOT_CONNECTED;
}

CameraStatusCode MVSCamera::close() {
    ZoneScopedN("MVSCamera::close");
    if (!is_opened_.load(std::memory_order_acquire)) return CameraStatusCode::SUCCESS;

    const CameraStatusCode stop_status = stop();
    Logger::instance().info("Closing camera device...");
    const int ret = MV_CC_CloseDevice(handle_);
    is_opened_.store(false, std::memory_order_release);
    is_grabbing_.store(false, std::memory_order_release);
    if (ret != MV_OK) {
        Logger::instance().error("MVSCamera close failed, error code: " + std::to_string(ret));
        return CameraStatusCode::FAILED;
    }
    Logger::instance().info("MVSCamera closed successfully.");
    return stop_status == CameraStatusCode::FAILED ? CameraStatusCode::FAILED
                                                   : CameraStatusCode::SUCCESS;
}

CameraStatusCode MVSCamera::grab() {
    ZoneScopedN("MVSCamera::grab");
    if (!handle_ || !is_opened_.load(std::memory_order_acquire)) {
        return CameraStatusCode::NOT_CONNECTED;
    }
    if (is_grabbing_.load(std::memory_order_acquire)) return CameraStatusCode::SUCCESS;
    const int ret = MV_CC_StartGrabbing(handle_);
    if (ret != MV_OK) return CameraStatusCode::FAILED;
    is_grabbing_.store(true, std::memory_order_release);
    return CameraStatusCode::SUCCESS;
}

CameraStatusCode MVSCamera::stop() {
    if (!handle_) return CameraStatusCode::NOT_CONNECTED;
    if (!is_grabbing_.load(std::memory_order_acquire)) {
        return CameraStatusCode::SUCCESS;
    }
    const int ret = MV_CC_StopGrabbing(handle_);
    if (ret != MV_OK) return CameraStatusCode::FAILED;
    is_grabbing_.store(false, std::memory_order_release);
    return CameraStatusCode::SUCCESS;
}

CameraStatusCode MVSCamera::get_image(image_t& image) {
    return get_image(image, 0);
}

CameraStatusCode MVSCamera::get_image(image_t& image, int timeout_ms) {
    ZoneScopedN("MVSCamera::get_image");
    if (!handle_ || !is_opened_.load(std::memory_order_acquire)
        || !is_grabbing_.load(std::memory_order_acquire)) {
        return CameraStatusCode::NOT_CONNECTED;
    }
    if (!image.data || image.w <= 0 || image.h <= 0 || (image.c != 1 && image.c != 3)) {
        return CameraStatusCode::INVALID_PARAMETER;
    }

    const int dest_w = image.w;
    const int dest_h = image.h;
    const int dest_c = image.c;
    size_t dest_bytes = 0;
    if (!checkedImageBytes(static_cast<unsigned int>(dest_w),
            static_cast<unsigned int>(dest_h), dest_c, dest_bytes)
        || dest_bytes > static_cast<size_t>(std::numeric_limits<unsigned int>::max())) {
        return CameraStatusCode::INVALID_PARAMETER;
    }
    if (image.capacity > 0 && dest_bytes > image.capacity) {
        Logger::instance().error("MVSCamera get_image failed: buffer too small ("
            + std::to_string(image.capacity) + " < " + std::to_string(dest_bytes) + ")");
        return CameraStatusCode::INVALID_PARAMETER;
    }

    const unsigned int wait_ms = timeout_ms > 0
        ? static_cast<unsigned int>(timeout_ms) : 0;
    MV_FRAME_OUT frame{};
    const int get_ret = MV_CC_GetImageBuffer(handle_, &frame, wait_ms);
    if (get_ret == static_cast<int>(MV_E_NODATA)
        || get_ret == static_cast<int>(MV_E_NOOUTBUF)) {
        return CameraStatusCode::NO_NEW_FRAME;
    }
    if (get_ret != MV_OK || !frame.pBufAddr) {
        Logger::instance().error("MVSCamera get image buffer failed, error code: " + std::to_string(get_ret));
        return CameraStatusCode::FAILED;
    }

    FrameBufferGuard frame_guard(handle_, frame);
    const auto& info = frame.stFrameInfo;
    const unsigned int src_w = info.nExtendWidth != 0 ? info.nExtendWidth : info.nWidth;
    const unsigned int src_h = info.nExtendHeight != 0 ? info.nExtendHeight : info.nHeight;
    if (src_w == 0 || src_h == 0
        || src_w > static_cast<unsigned int>(std::numeric_limits<int>::max())
        || src_h > static_cast<unsigned int>(std::numeric_limits<int>::max())) {
        return CameraStatusCode::INVALID_PARAMETER;
    }

    bool copied = false;
    const bool same_size = src_w == static_cast<unsigned int>(dest_w)
        && src_h == static_cast<unsigned int>(dest_h);
    if (same_size) {
        copied = convertFrameToBuffer(handle_, frame, src_w, src_h, dest_c,
            image.data, dest_bytes);
    } else {
        size_t src_bytes = 0;
        if (!checkedImageBytes(src_w, src_h, dest_c, src_bytes)
            || src_bytes > static_cast<size_t>(std::numeric_limits<unsigned int>::max())) {
            return CameraStatusCode::INVALID_PARAMETER;
        }
        cv::Mat converted(static_cast<int>(src_h), static_cast<int>(src_w),
            dest_c == 1 ? CV_8UC1 : CV_8UC3);
        if (!convertFrameToBuffer(handle_, frame, src_w, src_h, dest_c,
                converted.data, src_bytes)) {
            Logger::instance().error("MVSCamera pixel conversion failed, source type: "
                + std::to_string(static_cast<unsigned int>(info.enPixelType)));
            return CameraStatusCode::FAILED;
        }
        cv::Mat destination(dest_h, dest_w, dest_c == 1 ? CV_8UC1 : CV_8UC3, image.data);
        cv::resize(converted, destination, destination.size(), 0, 0, cv::INTER_AREA);
        copied = true;
    }

    if (!copied) {
        Logger::instance().error("MVSCamera pixel conversion failed, source type: "
            + std::to_string(static_cast<unsigned int>(info.enPixelType)));
        return CameraStatusCode::FAILED;
    }

    const int free_ret = frame_guard.release();
    if (free_ret != MV_OK) {
        Logger::instance().error("MVSCamera free image buffer failed, error code: " + std::to_string(free_ret));
        return CameraStatusCode::FAILED;
    }
    FrameMarkNamed("Camera");
    return CameraStatusCode::SUCCESS;
}

CameraStatusCode MVSCamera::set_camera_exposure(float exposure_value) {
    if (!handle_) return CameraStatusCode::FAILED;
    Logger::instance().info("Setting exposure to: " + std::to_string(exposure_value));
    int ret = MV_CC_SetFloatValue(handle_, "ExposureTime", exposure_value);
    return (ret == MV_OK) ? CameraStatusCode::SUCCESS : CameraStatusCode::FAILED;
}

CameraStatusCode MVSCamera::get_camera_exposure(float& exposure_value) {
    if (!handle_) return CameraStatusCode::FAILED;
    MVCC_FLOATVALUE val;
    int ret = MV_CC_GetFloatValue(handle_, "ExposureTime", &val);
    if (ret != MV_OK) return CameraStatusCode::FAILED;
    exposure_value = val.fCurValue;
    Logger::instance().info("Current exposure: " + std::to_string(exposure_value));
    return CameraStatusCode::SUCCESS;
}

CameraStatusCode MVSCamera::set_camera_trigger(const std::string& trigger_mode) {
    if (!handle_) return CameraStatusCode::FAILED;
    Logger::instance().info("Setting trigger mode: " + trigger_mode);
    int mode = (trigger_mode == "on") ? 1 : 0;
    int ret = MV_CC_SetEnumValue(handle_, "TriggerMode", mode);
    return (ret == MV_OK) ? CameraStatusCode::SUCCESS : CameraStatusCode::FAILED;
}

CameraStatusCode MVSCamera::get_camera_trigger(std::string& trigger_mode) {
    if (!handle_) return CameraStatusCode::FAILED;
    MVCC_ENUMVALUE val;
    int ret = MV_CC_GetEnumValue(handle_, "TriggerMode", &val);
    if (ret != MV_OK) return CameraStatusCode::FAILED;
    trigger_mode = (val.nCurValue == 1) ? "on" : "off";
    Logger::instance().info("Current trigger mode: " + trigger_mode);
    return CameraStatusCode::SUCCESS;
}

CameraStatusCode MVSCamera::set_camera_fps(int camera_fps) {
    if (!handle_) return CameraStatusCode::FAILED;
    Logger::instance().info("Setting FPS to: " + std::to_string(camera_fps));
    int ret = MV_CC_SetFloatValue(handle_, "AcquisitionFrameRate", static_cast<float>(camera_fps));
    return (ret == MV_OK) ? CameraStatusCode::SUCCESS : CameraStatusCode::FAILED;
}

CameraStatusCode MVSCamera::get_camera_fps(int& camera_fps) {
    if (!handle_) return CameraStatusCode::FAILED;
    MVCC_FLOATVALUE val;
    int ret = MV_CC_GetFloatValue(handle_, "AcquisitionFrameRate", &val);
    if (ret != MV_OK) return CameraStatusCode::FAILED;
    camera_fps = static_cast<int>(val.fCurValue);
    Logger::instance().info("Current FPS: " + std::to_string(camera_fps));
    return CameraStatusCode::SUCCESS;
}

CameraStatusCode MVSCamera::frame_size(int& width, int& height) const {
    if (!handle_ || !is_opened_.load(std::memory_order_acquire)) {
        return CameraStatusCode::NOT_CONNECTED;
    }
    MVCC_INTVALUE_EX width_value{};
    MVCC_INTVALUE_EX height_value{};
    const int width_ret = MV_CC_GetIntValueEx(handle_, "Width", &width_value);
    const int height_ret = MV_CC_GetIntValueEx(handle_, "Height", &height_value);
    if (width_ret != MV_OK || height_ret != MV_OK
        || width_value.nCurValue <= 0 || height_value.nCurValue <= 0
        || width_value.nCurValue > std::numeric_limits<int>::max()
        || height_value.nCurValue > std::numeric_limits<int>::max()) {
        Logger::instance().error("MVSCamera query frame size failed, W=" + std::to_string(width_ret)
            + " H=" + std::to_string(height_ret));
        return CameraStatusCode::FAILED;
    }
    width = static_cast<int>(width_value.nCurValue);
    height = static_cast<int>(height_value.nCurValue);
    return CameraStatusCode::SUCCESS;
}

