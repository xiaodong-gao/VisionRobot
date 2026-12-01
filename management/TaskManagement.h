#ifndef TASKMANAGEMENT_H
#define TASKMANAGEMENT_H

#include "AnalysisManagement.h"
#include "DetectManagement.h"

// Selects which pipeline receives the current camera frame.
enum class TaskMode {
    Analysis,
    Detect
};

// Owns the camera. Grabs every frame, then dispatches it according to the mode flag.
class TaskManagement {
public:
    int run(TaskMode mode);

private:
    void print_usage() const;
    void activate(TaskMode mode);
    void shutdown();
    static const char* mode_name(TaskMode mode);

    TaskMode active_ = TaskMode::Analysis;
    bool analysis_open_ = false;
    bool detect_open_ = false;
    AnalysisManagement analysis_;
    DetectManagement detect_;
};

#endif // TASKMANAGEMENT_H
