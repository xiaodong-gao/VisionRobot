#ifndef PROCESSORSCHEDULE_H
#define PROCESSORSCHEDULE_H

// Pins this thread into the Windows multimedia scheduler and sizes the OpenCV
// worker pool to physical cores. Call configure_pool() once, then bind_thread()
// on each thread that should be scheduled ahead of background work.
class ProcessorSchedule {
public:
    static void configure_pool();
    static void bind_thread(const wchar_t* mmcss_task);

    static int physical_cores();
    static int logical_processors();
};

#endif // PROCESSORSCHEDULE_H
