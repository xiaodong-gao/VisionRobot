#include "infer.cuh"
#include <NvInfer.h>
#include <cuda_runtime.h>
#include <fstream>
#include <unordered_map>
#include <cstdio>
#include <cstring>
#include <vector>
#include <limits>

// =============================================================================
// infer.cu  --  TensorRT 10 engine implementation
// =============================================================================

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "[CUDA] %s:%d  %s\n",                              \
                    __FILE__, __LINE__, cudaGetErrorString(_e));                 \
            abort();                                                            \
        }                                                                       \
    } while (0)

namespace trt {
using namespace nvinfer1;

// TRT logger: surface ERROR and INTERNAL_ERROR only
class TRTLogger : public ILogger {
public:
    void log(Severity sev, const char* msg) noexcept override {
        if (sev == Severity::kINTERNAL_ERROR) {
            fprintf(stderr, "[TRT INTERNAL_ERROR] %s\n", msg); abort();
        } else if (sev == Severity::kERROR) {
            fprintf(stderr, "[TRT ERROR] %s\n", msg);
        }
    }
};
static TRTLogger g_logger;

static std::string dims_str(const Dims& d) {
    std::string s;
    for (int i = 0; i < d.nbDims; ++i) {
        if (i) s += 'x';
        s += std::to_string(d.d[i]);
    }
    return s;
}

static Dims to_dims(const std::vector<int>& v) {
    Dims d{};
    d.nbDims = (int)v.size();
    for (int i = 0; i < d.nbDims; ++i) d.d[i] = v[i];
    return d;
}

static std::vector<int> from_dims(const Dims& d) {
    std::vector<int> result;
    result.reserve(d.nbDims);
    for (int i = 0; i < d.nbDims; ++i) {
        if (d.d[i] < std::numeric_limits<int>::min() ||
            d.d[i] > std::numeric_limits<int>::max()) {
            fprintf(stderr, "[TRT] Tensor dimension is outside int range.\n");
            return {};
        }
        result.push_back(static_cast<int>(d.d[i]));
    }
    return result;
}

class EngineImpl : public Engine {
public:
    std::unique_ptr<IRuntime>          runtime_;
    std::unique_ptr<ICudaEngine>       engine_;
    std::unique_ptr<IExecutionContext> context_;
    std::vector<std::string>            io_names_;
    std::unordered_map<std::string,int> name2idx_;

    virtual ~EngineImpl() = default;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) {
            fprintf(stderr, "[TRT] Cannot open engine: %s\n", path.c_str());
            return false;
        }
        f.seekg(0, std::ios::end);
        size_t sz = (size_t)f.tellg();
        f.seekg(0);
        std::vector<uint8_t> buf(sz);
        f.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)sz);

        runtime_.reset(createInferRuntime(g_logger));
        if (!runtime_) return false;

        // TRT10: 2-argument deserializeCudaEngine (no plugin factory)
        engine_.reset(runtime_->deserializeCudaEngine(buf.data(), sz));
        if (!engine_) {
            fprintf(stderr, "[TRT] Deserialize failed: %s\n", path.c_str());
            return false;
        }

        context_.reset(engine_->createExecutionContext());
        if (!context_) return false;

        // TRT10: enumerate IO tensors via getNbIOTensors / getIOTensorName
        int nb = engine_->getNbIOTensors();
        io_names_.resize(nb);
        for (int i = 0; i < nb; ++i) {
            io_names_[i]            = engine_->getIOTensorName(i);
            name2idx_[io_names_[i]] = i;
        }
        return true;
    }

    // TRT10 forward: setTensorAddress for every IO tensor, then enqueueV3
    bool forward(const std::vector<void*>& bindings, void* stream) override {
        int nb = (int)io_names_.size();
        if ((int)bindings.size() != nb) {
            fprintf(stderr, "[TRT] forward: expected %d bindings, got %d\n",
                    nb, (int)bindings.size());
            return false;
        }
        for (int i = 0; i < nb; ++i) {
            if (!context_->setTensorAddress(io_names_[i].c_str(), bindings[i])) {
                fprintf(stderr, "[TRT] setTensorAddress failed: %s\n",
                        io_names_[i].c_str());
                return false;
            }
        }
        return context_->enqueueV3(reinterpret_cast<cudaStream_t>(stream));
    }

    int index(const std::string& name) override {
        auto it = name2idx_.find(name);
        if (it == name2idx_.end()) {
            fprintf(stderr, "[TRT] Tensor not found: %s\n", name.c_str());
            return -1;
        }
        return it->second;
    }

    std::vector<int> static_dims(int i) override {
        auto d = engine_->getTensorShape(io_names_[i].c_str());
        return from_dims(d);
    }
    std::vector<int> static_dims(const std::string& name) override {
        auto d = engine_->getTensorShape(name.c_str());
        return from_dims(d);
    }

    std::vector<int> run_dims(int i) override {
        auto d = context_->getTensorShape(io_names_[i].c_str());
        return from_dims(d);
    }

    std::vector<int> max_dims(int i) override {
        const char* name = io_names_[i].c_str();
        auto d = engine_->getTensorShape(name);
        bool dynamic = false;
        for (int j = 0; j < d.nbDims; ++j) dynamic |= d.d[j] < 0;
        if (dynamic)
            d = engine_->getProfileShape(name, 0, OptProfileSelector::kMAX);
        return from_dims(d);
    }

    bool set_run_dims(int ibinding, const std::vector<int>& dims) override {
        const std::string& name = io_names_[ibinding];
        if (engine_->getTensorIOMode(name.c_str()) != TensorIOMode::kINPUT) {
            fprintf(stderr, "[TRT] set_run_dims: '%s' is not an input\n", name.c_str());
            return false;
        }
        return context_->setInputShape(name.c_str(), to_dims(dims));
    }

    int numel(int i) override {
        auto d = context_->getTensorShape(io_names_[i].c_str());
        int64_t n = 1;
        for (int j = 0; j < d.nbDims; ++j) {
            if (d.d[j] <= 0 || n > std::numeric_limits<int>::max() / d.d[j])
                return -1;
            n *= d.d[j];
        }
        return static_cast<int>(n);
    }

    int num_io() override { return (int)io_names_.size(); }

    bool is_input(int i) override {
        return engine_->getTensorIOMode(io_names_[i].c_str()) == TensorIOMode::kINPUT;
    }

    bool has_dynamic_dim() override {
        for (int i = 0; i < (int)io_names_.size(); ++i) {
            auto d = engine_->getTensorShape(io_names_[i].c_str());
            for (int j = 0; j < d.nbDims; ++j)
                if (d.d[j] < 0) return true;
        }
        return false;
    }

    void print() override {
        int nb = (int)io_names_.size();
        printf("[TRT] Engine %s  IO tensors: %d\n",
               has_dynamic_dim() ? "(dynamic)" : "(static)", nb);
        for (int i = 0; i < nb; ++i) {
            const char* name = io_names_[i].c_str();
            bool is_input = (engine_->getTensorIOMode(name) == TensorIOMode::kINPUT);
            auto sd = engine_->getTensorShape(name);
            auto rd = context_->getTensorShape(name);
            printf("  [%d] %-22s  %-6s  static=%-18s  run=%s\n",
                   i, name, is_input ? "Input" : "Output",
                   dims_str(sd).c_str(), dims_str(rd).c_str());
        }
    }
};

std::shared_ptr<Engine> load_engine(const std::string& engine_file) {
    auto impl = std::make_shared<EngineImpl>();
    if (!impl->load(engine_file)) return nullptr;
    return impl;
}

} // namespace trt
