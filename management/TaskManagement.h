#ifndef TASKMANAGEMENT_H
#define TASKMANAGEMENT_H

#include "AnalysisManagement.h"
#include "DetectManagement.h"

// Pipeline that receives the current camera frame.
enum class TaskMode {
    Analysis,
    Detect
};

// One input event. None leaves the current task running.
enum class TaskSignal {
    None,
    Analysis,
    Detect,
    Quit
};

// Owns the camera. One thread grabs, runs the task selected by TaskMode, and switches on TaskSignal.
class TaskManagement {
public:
    int run(TaskMode mode);

private:
    void print_usage() const;
    void activate(TaskMode mode);
    void shutdown();
    void show(const cv::Mat& image);
    static const char* mode_name(TaskMode mode);
    static TaskSignal signal_from_key(int key);

    TaskMode active_ = TaskMode::Analysis;
    bool analysis_open_ = false;
    bool detect_open_ = false;
    bool window_open_ = false;
    TaskMode shown_mode_ = TaskMode::Analysis;
    AnalysisManagement analysis_;
    DetectManagement detect_;
};

#endif // TASKMANAGEMENT_H
