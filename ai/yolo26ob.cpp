#include "yolo26ob.h"
#include "../profiler/Profiler.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

#include <cuda_runtime.h>
#include <opencv2/imgproc.hpp>

#include "infer.cuh"
#include "postprocess.cuh"
#include "preprocess.cuh"

namespace {

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

const char* const kCocoNames[] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird",
    "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
    "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
    "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
    "teddy bear", "hair drier", "toothbrush"
};
constexpr int kCocoClassCount = static_cast<int>(sizeof(kCocoNames) / sizeof(kCocoNames[0]));

struct ImageContext {
    AffineMatrix affine;
    unsigned char* host = nullptr;
    unsigned char* device = nullptr;
    size_t host_capacity = 0;
    size_t device_capacity = 0;

    ~ImageContext() {
        if (host) cudaFreeHost(host);
        if (device) cudaFree(device);
    }

    void reserve(int width, int height) {
        const size_t required = 32 + static_cast<size_t>(width) * height * 3;
        if (required > host_capacity) {
            if (host) check_cuda(cudaFreeHost(host), "cudaFreeHost(image)");
            host = nullptr;
            host_capacity = 0;
            check_cuda(cudaMallocHost(&host, required), "cudaMallocHost(image)");
            host_capacity = required;
        }
        if (required > device_capacity) {
            if (device) check_cuda(cudaFree(device), "cudaFree(image)");
            device = nullptr;
            device_capacity = 0;
            check_cuda(cudaMalloc(&device, required), "cudaMalloc(image)");
            device_capacity = required;
        }
    }

    float* host_d2i() { return reinterpret_cast<float*>(host); }
    float* device_d2i() { return reinterpret_cast<float*>(device); }
    unsigned char* host_image() { return host + 32; }
    unsigned char* device_image() { return device + 32; }
};

}  // namespace

class Yolo26OB::Impl {
public:
    ~Impl() { release(); }

    void initialize(const Yolo26OBConfig& cfg) {
        if (!(cfg.confidence_threshold >= 0.0f && cfg.confidence_threshold <= 1.0f))
            throw std::invalid_argument("confidence_threshold must be in [0, 1]");

        config = cfg;
        engine = trt::load_engine(config.engine_file);
        if (!engine) throw std::runtime_error("failed to load TensorRT engine: " + config.engine_file);
        if (engine->num_io() != 2)
            throw std::runtime_error("YOLO26 detect engine must contain exactly two IO tensors");

        input_index = engine->index(config.input_name);
        output_index = engine->index(config.output_name);
        if (input_index < 0 || output_index < 0 ||
            !engine->is_input(input_index) || engine->is_input(output_index))
            throw std::runtime_error("expected input '" + config.input_name +
                                     "' and output '" + config.output_name + "'");

        const auto input_dims = engine->static_dims(input_index);
        const auto output_dims = engine->static_dims(output_index);
        if (input_dims.size() != 4 || input_dims[1] != 3 ||
            input_dims[2] <= 0 || input_dims[3] <= 0)
            throw std::runtime_error("input must have shape [batch, 3, height, width]");
        if (output_dims.size() != 3 || output_dims[1] <= 0 || output_dims[2] != 6)
            throw std::runtime_error("output must have end-to-end shape [batch, max_det, 6]");

        dynamic_batch = input_dims[0] < 0;
        net_height = input_dims[2];
        net_width = input_dims[3];
        max_det = output_dims[1];
        max_batch = input_dims[0];
        if (dynamic_batch) {
            const auto max_dims = engine->max_dims(input_index);
            if (max_dims.size() != 4 || max_dims[0] <= 0)
                throw std::runtime_error("invalid TensorRT optimization profile");
            max_batch = max_dims[0];
        }
        if (max_batch <= 0) throw std::runtime_error("invalid engine batch size");

        int least_priority = 0;
        int greatest_priority = 0;
        check_cuda(cudaDeviceGetStreamPriorityRange(&least_priority, &greatest_priority),
            "cudaDeviceGetStreamPriorityRange");
        // Non-blocking keeps this stream off the legacy default stream.
        // greatest_priority is the smallest number and the highest CUDA priority.
        check_cuda(cudaStreamCreateWithPriority(&stream, cudaStreamNonBlocking, greatest_priority),
            "cudaStreamCreateWithPriority");
        check_cuda(cudaMalloc(&device_input,
            static_cast<size_t>(max_batch) * 3 * net_height * net_width * sizeof(float)),
            "cudaMalloc(input)");
        check_cuda(cudaMalloc(&device_output,
            static_cast<size_t>(max_batch) * max_det * 6 * sizeof(float)),
            "cudaMalloc(output)");
        check_cuda(cudaMalloc(&device_detections,
            static_cast<size_t>(max_batch) * max_det * sizeof(Detection)),
            "cudaMalloc(detections)");
        check_cuda(cudaMalloc(&device_counts,
            static_cast<size_t>(max_batch) * sizeof(int)), "cudaMalloc(counts)");
        check_cuda(cudaMallocHost(&host_detections,
            static_cast<size_t>(max_batch) * max_det * sizeof(Detection)),
            "cudaMallocHost(detections)");
        check_cuda(cudaMallocHost(&host_counts,
            static_cast<size_t>(max_batch) * sizeof(int)), "cudaMallocHost(counts)");

        contexts.reserve(max_batch);
        for (int i = 0; i < max_batch; ++i) contexts.emplace_back(std::make_unique<ImageContext>());
        bindings.assign(static_cast<size_t>(engine->num_io()), nullptr);
        for (cudaEvent_t* event : {&pre_start, &pre_end, &infer_start, &infer_end,
                                   &post_start, &post_end})
            check_cuda(cudaEventCreate(event), "cudaEventCreate");
    }

    std::vector<std::vector<Yolo26OBDetection>> run(const std::vector<cv::Mat>& images) {
        if (images.empty()) return {};
        for (const cv::Mat& image : images) {
            if (image.empty() || image.type() != CV_8UC3)
                throw std::invalid_argument("each input must be a non-empty CV_8UC3 BGR image");
        }

        std::vector<std::vector<Yolo26OBDetection>> all(images.size());
        timing = {};
        size_t processed = 0;
        while (processed < images.size()) {
            const int count = static_cast<int>(std::min(
                images.size() - processed, static_cast<size_t>(max_batch)));
            const int run_batch = dynamic_batch ? count : max_batch;
            if (dynamic_batch) {
                auto dims = engine->static_dims(input_index);
                dims[0] = run_batch;
                if (!engine->set_run_dims(input_index, dims))
                    throw std::runtime_error("failed to set TensorRT runtime batch size");
            }

            check_cuda(cudaEventRecord(pre_start, stream), "cudaEventRecord(pre_start)");
            {
                ZoneScopedN("Yolo.preprocess");
                for (int slot = 0; slot < run_batch; ++slot) {
                    const int real_slot = std::min(slot, count - 1);
                    preprocess(slot, images[processed + real_slot], *contexts[slot]);
                }
            }
            check_cuda(cudaEventRecord(pre_end, stream), "cudaEventRecord(pre_end)");

            check_cuda(cudaEventRecord(infer_start, stream), "cudaEventRecord(infer_start)");
            {
                ZoneScopedN("Yolo.enqueue");
                std::fill(bindings.begin(), bindings.end(), nullptr);
                bindings[input_index] = device_input;
                bindings[output_index] = device_output;
                if (!engine->forward(bindings, stream)) throw std::runtime_error("TensorRT enqueueV3 failed");
            }
            check_cuda(cudaEventRecord(infer_end, stream), "cudaEventRecord(infer_end)");

            check_cuda(cudaEventRecord(post_start, stream), "cudaEventRecord(post_start)");
            {
                ZoneScopedN("Yolo.postprocess");
                for (int slot = 0; slot < count; ++slot) {
                    const cv::Mat& image = images[processed + slot];
                    postprocess_gpu_ex(device_output, slot, max_det, net_width, net_height,
                        image.cols, image.rows, config.confidence_threshold,
                        contexts[slot]->device_d2i(),
                        device_detections + static_cast<size_t>(slot) * max_det,
                        device_counts + slot, stream);
                }
            }
            check_cuda(cudaMemcpyAsync(host_detections, device_detections,
                static_cast<size_t>(count) * max_det * sizeof(Detection),
                cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync(detections)");
            check_cuda(cudaMemcpyAsync(host_counts, device_counts,
                static_cast<size_t>(count) * sizeof(int), cudaMemcpyDeviceToHost, stream),
                "cudaMemcpyAsync(counts)");
            check_cuda(cudaEventRecord(post_end, stream), "cudaEventRecord(post_end)");
            {
                ZoneScopedN("Yolo.sync");
                check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
            }
            accumulate_timing();

            for (int slot = 0; slot < count; ++slot) {
                const int valid = std::clamp(host_counts[slot], 0, max_det);
                const auto decoded = parse_detections(
                    host_detections + static_cast<size_t>(slot) * max_det, valid);
                auto& destination = all[processed + slot];
                destination.reserve(decoded.size());
                for (const Detection& d : decoded)
                    destination.push_back({d.left, d.top, d.right, d.bottom,
                                           d.confidence, d.class_id});
            }
            processed += count;
        }
        return all;
    }

    void preprocess(int slot, const cv::Mat& image, ImageContext& context) {
        context.affine.compute(image.cols, image.rows, net_width, net_height);
        context.reserve(image.cols, image.rows);
        const size_t row_bytes = static_cast<size_t>(image.cols) * 3;
        if (image.isContinuous()) {
            std::memcpy(context.host_image(), image.ptr(), row_bytes * static_cast<size_t>(image.rows));
        } else {
            for (int y = 0; y < image.rows; ++y)
                std::memcpy(context.host_image() + static_cast<size_t>(y) * row_bytes,
                            image.ptr(y), row_bytes);
        }
        std::memcpy(context.host_d2i(), context.affine.d2i, sizeof(context.affine.d2i));

        check_cuda(cudaMemcpyAsync(context.device_image(), context.host_image(),
            row_bytes * image.rows, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync(image)");
        check_cuda(cudaMemcpyAsync(context.device_d2i(), context.host_d2i(),
            sizeof(context.affine.d2i), cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync(affine)");
        const size_t offset = static_cast<size_t>(slot) * 3 * net_width * net_height;
        preprocess_gpu(context.device_image(), image.cols, image.rows,
            device_input + offset, net_width, net_height, context.device_d2i(),
            context.affine.resize_w, context.affine.resize_h,
            context.affine.pad_left, context.affine.pad_top, stream);
    }

    void accumulate_timing() {
        float value = 0.0f;
        check_cuda(cudaEventElapsedTime(&value, pre_start, pre_end), "cudaEventElapsedTime(pre)");
        timing.preprocess_ms += value;
        check_cuda(cudaEventElapsedTime(&value, infer_start, infer_end), "cudaEventElapsedTime(infer)");
        timing.inference_ms += value;
        check_cuda(cudaEventElapsedTime(&value, post_start, post_end), "cudaEventElapsedTime(post)");
        timing.postprocess_ms += value;
    }

    void release() noexcept {
        contexts.clear();
        if (host_counts) cudaFreeHost(host_counts);
        if (host_detections) cudaFreeHost(host_detections);
        if (device_counts) cudaFree(device_counts);
        if (device_detections) cudaFree(device_detections);
        if (device_output) cudaFree(device_output);
        if (device_input) cudaFree(device_input);
        for (cudaEvent_t event : {pre_start, pre_end, infer_start, infer_end, post_start, post_end})
            if (event) cudaEventDestroy(event);
        if (stream) cudaStreamDestroy(stream);
    }

    Yolo26OBConfig config;
    std::shared_ptr<trt::Engine> engine;
    int input_index = -1, output_index = -1;
    int net_width = 0, net_height = 0, max_det = 0, max_batch = 0;
    bool dynamic_batch = false;
    cudaStream_t stream = nullptr;
    float* device_input = nullptr;
    float* device_output = nullptr;
    Detection* device_detections = nullptr;
    int* device_counts = nullptr;
    Detection* host_detections = nullptr;
    int* host_counts = nullptr;
    std::vector<std::unique_ptr<ImageContext>> contexts;
    std::vector<void*> bindings;
    cudaEvent_t pre_start = nullptr, pre_end = nullptr;
    cudaEvent_t infer_start = nullptr, infer_end = nullptr;
    cudaEvent_t post_start = nullptr, post_end = nullptr;
    Yolo26OBTiming timing;
};

Yolo26OB::Yolo26OB(const Yolo26OBConfig& config) : impl_(std::make_unique<Impl>()) {
    impl_->initialize(config);
}
Yolo26OB::~Yolo26OB() = default;
Yolo26OB::Yolo26OB(Yolo26OB&&) noexcept = default;
Yolo26OB& Yolo26OB::operator=(Yolo26OB&&) noexcept = default;

std::vector<Yolo26OBDetection> Yolo26OB::infer(const cv::Mat& image) {
    ZoneScopedN("Yolo26OB::infer");
    auto batch = impl_->run({image});
    return std::move(batch.front());
}
std::vector<std::vector<Yolo26OBDetection>> Yolo26OB::infer(const std::vector<cv::Mat>& images) {
    return impl_->run(images);
}
int Yolo26OB::input_width() const noexcept { return impl_->net_width; }
int Yolo26OB::input_height() const noexcept { return impl_->net_height; }
int Yolo26OB::max_batch_size() const noexcept { return impl_->max_batch; }
const Yolo26OBTiming& Yolo26OB::last_timing() const noexcept { return impl_->timing; }

const char* Yolo26OB::coco_class_name(int class_id) noexcept {
    return class_id >= 0 && class_id < kCocoClassCount ? kCocoNames[class_id] : "unknown";
}

void Yolo26OB::draw(cv::Mat& image, const std::vector<Yolo26OBDetection>& detections) {
    for (const auto& d : detections) {
        const int class_color = std::max(0, d.class_id);
        const cv::Scalar color((class_color * 41) % 200 + 55,
                               (class_color * 97) % 200 + 55,
                               (class_color * 163) % 200 + 55);
        const cv::Rect box(cv::Point(cvRound(d.left), cvRound(d.top)),
                           cv::Point(cvRound(d.right), cvRound(d.bottom)));
        cv::rectangle(image, box, color, 2);
        const std::string label = std::string(coco_class_name(d.class_id)) + " " +
                                  cv::format("%.2f", d.confidence);
        int baseline = 0;
        const cv::Size text = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.55, 1, &baseline);
        const int text_top = std::max(0, box.y - text.height - 6);
        cv::rectangle(image, cv::Rect(box.x, text_top, text.width + 4, text.height + 6),
                      color, cv::FILLED);
        cv::putText(image, label, cv::Point(box.x + 2, text_top + text.height + 1),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    }
}
