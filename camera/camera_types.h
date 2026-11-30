#pragma once

#include <cstddef>
#include <string>

struct image_t {
    int w{0};
    int h{0};
    int c{0};
    unsigned char* data{nullptr};
    size_t capacity{0};
};

enum class CameraStatusCode : int {
    SUCCESS = 0,
    FAILED,
    NOT_CONNECTED,
    TIMEOUT,
    INVALID_PARAMETER,
    NO_NEW_FRAME
};

class CameraBase {
public:
    explicit CameraBase() = default;
    virtual ~CameraBase() = default;

    CameraBase(const CameraBase&) = delete;
    CameraBase& operator=(const CameraBase&) = delete;

    virtual CameraStatusCode init(void* ptr, bool configuration_file_status = false,
        const std::string& configuration_file_path = "") = 0;

    virtual void set_capture_size(int width, int height, int channels) {
        (void)width;
        (void)height;
        (void)channels;
    }

    virtual CameraStatusCode open() = 0;
    virtual CameraStatusCode is_opened() const = 0;
    virtual CameraStatusCode close() = 0;

    virtual CameraStatusCode grab() = 0;
    virtual CameraStatusCode stop() = 0;

    virtual CameraStatusCode get_image(image_t& image) = 0;
    virtual CameraStatusCode get_image(image_t& image, int timeout_ms) {
        (void)timeout_ms;
        return get_image(image);
    }

    virtual CameraStatusCode set_camera_exposure(float exposure_value) = 0;
    virtual CameraStatusCode get_camera_exposure(float& exposure_value) = 0;

    virtual CameraStatusCode set_camera_trigger(const std::string& trigger_mode) = 0;
    virtual CameraStatusCode get_camera_trigger(std::string& trigger_mode) = 0;

    virtual CameraStatusCode set_camera_fps(int camera_fps) = 0;
    virtual CameraStatusCode get_camera_fps(int& camera_fps) = 0;
};
