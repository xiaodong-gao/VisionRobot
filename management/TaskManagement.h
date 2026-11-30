#ifndef TASKMANAGEMENT_H
#define TASKMANAGEMENT_H

#include <string>

// 任务入口：解析命令行，分发到光流分析或图像检测。
class TaskManagement {
public:
    int run(const std::string &mode);

private:
    void print_usage() const;
};

#endif // TASKMANAGEMENT_H
