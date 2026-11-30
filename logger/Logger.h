#ifndef LOGGER_H
#define LOGGER_H

#include <spdlog/logger.h>

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>

class Logger {
public:
    static Logger& instance();

    void init(const std::string& log_file_path);
    void reset(const std::string& log_file_path);
    void setLogLevel(spdlog::level::level_enum level);

    void info(const std::string& message);
    void warn(const std::string& message);
    void error(const std::string& message);
    void debug(const std::string& message);
    void flush();

    // Control-path node: info log, also forwarded to the UI callback.
    void node(const std::string& task, const std::string& node, const std::string& detail = {});
    // Hot-path node: debug log only. No-op when the logger level is above debug.
    void hot(const std::string& task, const std::string& node, const std::string& detail = {});
    bool hotEnabled() const noexcept;

    // Replaces the old Qt logMessage signal. No extra output when unset.
    void setUiCallback(std::function<void(const std::string&)> callback);

private:
    Logger() = default;
    ~Logger() = default;

    Logger(const Logger&) = delete;
    Logger& operator=(const Logger&) = delete;

    void logToUI(const std::string& prefix, const std::string& message);
    void write(spdlog::level::level_enum level, const char* prefix,
        const std::string& message, bool publish_to_ui);

    std::shared_ptr<spdlog::logger> logger_;
    std::function<void(const std::string&)> ui_callback_;
    mutable std::mutex mutex_;
    std::atomic<bool> hot_enabled_{ false };
};

#endif // LOGGER_H
