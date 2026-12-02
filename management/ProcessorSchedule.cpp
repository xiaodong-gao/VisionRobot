#include "ProcessorSchedule.h"

#include <opencv2/core/utility.hpp>

#include <iostream>
#include <thread>
#include <vector>

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <avrt.h>

#pragma comment(lib, "avrt.lib")

namespace {

int count_physical_cores() {
    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &length);
    if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || length == 0)
        return 0;

    std::vector<unsigned char> buffer(length);
    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, info, &length))
        return 0;

    int cores = 0;
    DWORD offset = 0;
    while (offset < length) {
        auto* current = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data() + offset);
        if (current->Relationship == RelationProcessorCore)
            ++cores;
        if (current->Size == 0)
            break;
        offset += current->Size;
    }
    return cores;
}

}  // namespace

int ProcessorSchedule::logical_processors() {
    const unsigned int logical = std::thread::hardware_concurrency();
    return logical == 0 ? 1 : static_cast<int>(logical);
}

int ProcessorSchedule::physical_cores() {
    static const int cores = [] {
        const int detected = count_physical_cores();
        return detected > 0 ? detected : logical_processors();
    }();
    return cores;
}

void ProcessorSchedule::configure_pool() {
    const int logical = logical_processors();
    const int cores = physical_cores();
    cv::setUseOptimized(true);
    // One OpenCV worker per physical core. Extra hyperthreads fight DIS and
    // remap for the same caches and memory bandwidth.
    cv::setNumThreads(cores);
    std::cout << "scheduler physical_cores=" << cores
              << " logical=" << logical
              << " opencv_threads=" << cv::getNumThreads() << '\n';
}

void ProcessorSchedule::bind_thread(const wchar_t* mmcss_task) {
    struct Registration {
        HANDLE task = nullptr;
        ~Registration() {
            if (task)
                AvRevertMmThreadCharacteristics(task);
        }
    };
    thread_local Registration registration;
    if (!registration.task) {
        DWORD task_index = 0;
        registration.task = AvSetMmThreadCharacteristicsW(mmcss_task, &task_index);
    }
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
}
