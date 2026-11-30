#include "management/TaskManagement.h"

#include <string>

int main() {
    TaskManagement task;
    std::string run_mode = "analysis";
    return task.run(run_mode);
}
