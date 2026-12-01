#include "management/TaskManagement.h"

int main() {
    TaskManagement task;
    const TaskMode run_mode = TaskMode::Analysis;
    return task.run(run_mode);
}
