#include "Logger.h"

#include <spdlog/sinks/rotating_file_sink.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include <chrono>
#include <cstdio>
#include <ctime>
#include <iostream>
#include <vector>

namespace {
constexpr size_t kMaxLogFileBytes = 10 * 1024 * 1024;
constexpr size_t kRotatedLogFiles = 3;

std::shared_ptr<spdlog::logger> createLogger(const std::string& path) {
    std::vector<spdlog::sink_ptr> sinks;
    sinks.emplace_back(std::make_shared<spdlog::sinks::rotating_file_sink_mt>(
        path, kMaxLogFileBytes, kRotatedLogFiles));
#ifndef NDEBUG
    sinks.emplace_back(std::make_shared<spdlog::sinks::stdout_color_sink_mt>());
#endif

    auto logger = std::make_shared<spdlog::logger>("vision_engine", sinks.begin(), sinks.end());
    logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] %v");
#ifndef NDEBUG
    logger->set_level(spdlog::level::debug);
#else
    logger->set_level(spdlog::level::info);
#endif
    logger->flush_on(spdlog::level::info);
    return logger;
}

void syncHotEnabled(const std::shared_ptr<spdlog::logger>& logger, std::atomic<bool>& hot_enabled) {
    hot_enabled.store(logger && logger->should_log(spdlog::level::debug),
        std::memory_order_relaxed);
}

std::string timestampNow() {
    using clock = std::chrono::system_clock;
    const auto now = clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        now.time_since_epoch()) % 1000;
    const std::time_t time = clock::to_time_t(now);
    std::tm local{};
    localtime_s(&local, &time);

    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%04d-%02d-%02d %02d:%02d:%02d.%03d",
        local.tm_year + 1900, local.tm_mon + 1, local.tm_mday,
        local.tm_hour, local.tm_min, local.tm_sec, static_cast<int>(ms.count()));
    return buffer;
}

std::string formatNode(const std::string& task, const std::string& node, const std::string& detail) {
    if (detail.empty()) return "[" + task + "] " + node;
    return "[" + task + "] " + node + " | " + detail;
}
}

Logger& Logger::instance() {
    static Logger logger;
    return logger;
}

void Logger::init(const std::string& log_file_path) {
    std::lock_guard lock(mutex_);
    if (logger_) return;
    try {
        logger_ = createLogger(log_file_path);
        syncHotEnabled(logger_, hot_enabled_);
    }
    catch (const spdlog::spdlog_ex& exception) {
        std::cerr << "Logger init failed: " << exception.what() << '\n';
    }
}

void Logger::reset(const std::string& log_file_path) {
    std::lock_guard lock(mutex_);
    try {
        if (logger_) logger_->flush();
        logger_ = createLogger(log_file_path);
        syncHotEnabled(logger_, hot_enabled_);
    }
    catch (const spdlog::spdlog_ex& exception) {
        std::cerr << "Logger reset failed: " << exception.what() << '\n';
    }
}

void Logger::setLogLevel(spdlog::level::level_enum level) {
    std::lock_guard lock(mutex_);
    if (logger_) logger_->set_level(level);
    syncHotEnabled(logger_, hot_enabled_);
}

void Logger::setUiCallback(std::function<void(const std::string&)> callback) {
    std::lock_guard lock(mutex_);
    ui_callback_ = std::move(callback);
}

bool Logger::hotEnabled() const noexcept {
    return hot_enabled_.load(std::memory_order_relaxed);
}

void Logger::info(const std::string& message) {
    write(spdlog::level::info, "[INFO]", message, true);
}

void Logger::warn(const std::string& message) {
    write(spdlog::level::warn, "[WARN]", message, true);
}

void Logger::error(const std::string& message) {
    write(spdlog::level::err, "[ERROR]", message, true);
}

void Logger::debug(const std::string& message) {
    write(spdlog::level::debug, "[DEBUG]", message, false);
}

void Logger::flush() {
    std::shared_ptr<spdlog::logger> logger;
    {
        std::lock_guard lock(mutex_);
        logger = logger_;
    }
    if (logger) {
        logger->flush();
    }
}

void Logger::node(const std::string& task, const std::string& node, const std::string& detail) {
    write(spdlog::level::info, "[NODE]", formatNode(task, node, detail), true);
}

void Logger::hot(const std::string& task, const std::string& node, const std::string& detail) {
    if (!hotEnabled()) {
        return;
    }
    write(spdlog::level::debug, "[NODE]", formatNode(task, node, detail), false);
}

void Logger::write(spdlog::level::level_enum level, const char* prefix,
    const std::string& message, bool publish_to_ui)
{
    std::shared_ptr<spdlog::logger> logger;
    {
        std::lock_guard lock(mutex_);
        logger = logger_;
    }
    if (logger && logger->should_log(level)) {
        logger->log(level, message);
    }
    if (publish_to_ui) logToUI(prefix, message);
}

void Logger::logToUI(const std::string& prefix, const std::string& message) {
    std::function<void(const std::string&)> callback;
    {
        std::lock_guard lock(mutex_);
        callback = ui_callback_;
    }
    if (!callback) return;
    callback("[" + timestampNow() + "] " + prefix + " " + message);
}
