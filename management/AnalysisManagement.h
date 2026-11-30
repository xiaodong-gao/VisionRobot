#ifndef ANALYSISMANAGEMENT_H
#define ANALYSISMANAGEMENT_H

#include <string>

// 打开相机并连续取流，对每一帧做光流分析。
class AnalysisManagement {
public:
    AnalysisManagement() = default;
    ~AnalysisManagement() = default;

    AnalysisManagement(const AnalysisManagement&) = delete;
    AnalysisManagement& operator=(const AnalysisManagement&) = delete;

    int run(const std::string& camera_selector);
};

#endif // ANALYSISMANAGEMENT_H
