#include "TaskManagement.h"

#include "ProcessorSchedule.h"
#include "../camera/MVSCamera.h"
#include "../logger/Logger.h"

#include <atomic>
#include <chrono>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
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

        // Header only. Pixel data stays in buffer_ until the next grab, so the
        // caller must finish reading this frame inside the current loop turn.
        bgr = cv::Mat(height_, width_, CV_8UC3, buffer_.data());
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
        ProcessorSchedule::configure_pool();
        ProcessorSchedule::bind_thread(L"Playback");

        std::atomic<TaskMode> requested{mode};
        std::atomic<bool> quit{false};
        std::atomic<uint64_t> gui_seen{0};
        std::exception_ptr worker_error;

        struct Publication {
            std::mutex mutex;
            std::condition_variable cv;
            cv::Mat image;
            TaskMode mode = TaskMode::Analysis;
            uint64_t generation = 0;
        } publication;

        std::thread worker([&] {
            ProcessorSchedule::bind_thread(L"Capture");
            uint64_t published = 0;
            auto wait_until_shown = [&](uint64_t generation) {
                while (gui_seen.load() < generation)
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
            };
            auto finish = [&] {
                wait_until_shown(published);
                shutdown();
                detect_.release();
            };
            try {
                OpenedCamera camera;
                camera.open("0");
                TaskMode running = requested.load();
                activate(running);

                while (!quit.load()) {
                    const TaskMode want = requested.load();
                    if (want != running) {
                        wait_until_shown(published);
                        if (quit.load())
                            break;
                        activate(want);
                        running = want;
                    }

                    // One displayed frame may still be on the GUI thread. The
                    // buffer behind that is the one this call will reuse only
                    // after the GUI has moved on.
                    while (!quit.load() && published > gui_seen.load() + 1)
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                    if (quit.load())
                        break;

                    cv::Mat frame;
                    if (!camera.grab(frame, 50))
                        continue;

                    const cv::Mat shown = running == TaskMode::Analysis
                        ? analysis_.process(frame)
                        : detect_.process(frame);
                    {
                        std::lock_guard lock(publication.mutex);
                        publication.image = shown;
                        publication.mode = running;
                        publication.generation = ++published;
                    }
                    publication.cv.notify_one();
                }
                finish();
                camera.close();
            } catch (...) {
                worker_error = std::current_exception();
                publication.cv.notify_all();
                try {
                    finish();
                } catch (...) {
                }
                quit.store(true);
                publication.cv.notify_all();
            }
        });

        struct JoinGuard {
            std::thread& worker;
            std::atomic<bool>& quit;
            std::atomic<uint64_t>& gui_seen;
            std::condition_variable& cv;
            ~JoinGuard() {
                quit.store(true);
                gui_seen.store(UINT64_MAX);
                cv.notify_all();
                if (worker.joinable())
                    worker.join();
            }
        } join_guard{worker, quit, gui_seen, publication.cv};

        bool window_open = false;
        TaskMode window_mode = mode;
        const auto show = [&](TaskMode shown, const cv::Mat& image) {
            const char* name = shown == TaskMode::Analysis ? "Flow" : "YOLO26";
            const char* other = shown == TaskMode::Analysis ? "YOLO26" : "Flow";
            if (!window_open || window_mode != shown) {
                if (window_open) {
                    try {
                        cv::destroyWindow(other);
                    } catch (const cv::Exception&) {
                    }
                }
                cv::namedWindow(name, cv::WINDOW_NORMAL);
                window_mode = shown;
                window_open = true;
            }
            if (!image.empty())
                cv::imshow(name, image);
        };

        while (!quit.load()) {
            cv::Mat image;
            TaskMode shown = window_mode;
            uint64_t generation = 0;
            {
                std::unique_lock lock(publication.mutex);
                publication.cv.wait_for(lock, std::chrono::milliseconds(30), [&] {
                    return publication.generation > gui_seen.load() || quit.load();
                });
                if (publication.generation > gui_seen.load()) {
                    image = publication.image;
                    shown = publication.mode;
                    generation = publication.generation;
                }
            }
            if (generation > 0)
                show(shown, image);
            if (generation > 0)
                gui_seen.store(generation);
            if (quit.load())
                break;

            const int key = cv::waitKey(1);
            if (quit_requested(key)) {
                quit.store(true);
                publication.cv.notify_all();
                break;
            }
            if (key == 'a' || key == 'A')
                requested.store(TaskMode::Analysis);
            else if (key == 'd' || key == 'D')
                requested.store(TaskMode::Detect);
        }

        quit.store(true);
        publication.cv.notify_all();
        if (window_open) {
            try {
                cv::destroyAllWindows();
            } catch (const cv::Exception&) {
            }
        }
        if (worker_error)
            std::rethrow_exception(worker_error);
        return 0;
    } catch (const std::exception& e) {
        shutdown();
        detect_.release();
        std::cerr << "[Error] " << e.what() << '\n';
        return 1;
    }
}
