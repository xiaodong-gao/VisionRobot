#ifndef MVSCAMERA_H
#define MVSCAMERA_H

#include "camera_types.h"
#include "MvCameraControl.h"

#include <atomic>
#include <string>

class MVSCamera : public CameraBase {
public:
    explicit MVSCamera();
    ~MVSCamera() override;

    MVSCamera(const MVSCamera&) = delete;
    MVSCamera& operator=(const MVSCamera&) = delete;

    CameraStatusCode init(void* ptr, bool configuration_file_status = false,
        const std::string& configuration_file_path = "") override;
    void set_capture_size(int width, int height, int channels) override;

    CameraStatusCode open() override;
    CameraStatusCode is_opened() const override;
    CameraStatusCode close() override;

    CameraStatusCode grab() override;
    CameraStatusCode stop() override;

    CameraStatusCode get_image(image_t& image) override;
    CameraStatusCode get_image(image_t& image, int timeout_ms) override;

    CameraStatusCode set_camera_exposure(float exposure_value) override;
    CameraStatusCode get_camera_exposure(float& exposure_value) override;

    CameraStatusCode set_camera_trigger(const std::string& trigger_mode) override;
    CameraStatusCode get_camera_trigger(std::string& trigger_mode) override;

    CameraStatusCode set_camera_fps(int camera_fps) override;
    CameraStatusCode get_camera_fps(int& camera_fps) override;

    CameraStatusCode frame_size(int& width, int& height) const;

private:
    void* handle_{ nullptr };
    MV_CC_DEVICE_INFO* pDeviceInfo_{ nullptr };

    std::atomic<bool> is_opened_{ false };
    std::atomic<bool> is_grabbing_{ false };
    bool configuration_file_status_{ false };
    std::string configuration_file_path_;
    int capture_width_{ 0 };
    int capture_height_{ 0 };
    int capture_channels_{ 3 };

};

#endif // MVSCAMERA_H

