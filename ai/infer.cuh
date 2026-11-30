#pragma once
#include <memory>
#include <string>
#include <vector>

// =============================================================================
// infer.cuh  --  TensorRT 10 engine wrapper
//
// TRT10 API used:
//   deserializeCudaEngine(data, size)            [2-arg, no plugin factory]
//   getNbIOTensors() / getIOTensorName(i)        [replaces getNbBindings/getBindingName]
//   getTensorIOMode(name)                        [replaces bindingIsInput]
//   getTensorShape(name)  on engine/context      [replaces getBindingDimensions]
//   setInputShape(name, dims)                    [replaces setBindingDimensions]
//   setTensorAddress(name, ptr) + enqueueV3()    [replaces enqueueV2]
//   No destroy() methods; managed by unique_ptr
// =============================================================================

namespace trt {

class Engine {
public:
    virtual ~Engine() = default;

    // Execute one inference pass.
    //   bindings: device pointers in getIOTensorName() order.
    //   For end2end model: {d_images, d_num_dets, d_det_boxes, d_det_scores, d_det_classes}
    //   For standard model: {d_images, d_output0}
    virtual bool forward(const std::vector<void*>& bindings,
                         void* stream = nullptr) = 0;

    // Tensor name -> IO index (0-based, matches getIOTensorName order).
    virtual int index(const std::string& name) = 0;

    // Static (build-time) shape; may contain -1 for dynamic dims.
    virtual std::vector<int> static_dims(int ibinding) = 0;
    virtual std::vector<int> static_dims(const std::string& name) = 0;

    // Current runtime shape from the execution context.
    virtual std::vector<int> run_dims(int ibinding) = 0;

    // Maximum shape from optimization profile 0 (static shape if not dynamic).
    virtual std::vector<int> max_dims(int ibinding) = 0;

    // Set runtime shape for a dynamic input tensor (call before first forward).
    virtual bool set_run_dims(int ibinding, const std::vector<int>& dims) = 0;

    // Total element count for the current runtime shape of tensor ibinding.
    virtual int numel(int ibinding) = 0;

    // Total number of IO tensors (inputs + outputs).
    virtual int num_io() = 0;

    virtual bool is_input(int ibinding) = 0;

    // Returns true if any IO tensor has a dynamic (-1) dimension.
    virtual bool has_dynamic_dim() = 0;

    // Print all IO tensor names, directions, and shapes.
    virtual void print() = 0;
};

// Load and deserialize a .engine file. Returns nullptr on failure.
std::shared_ptr<Engine> load_engine(const std::string& engine_file);

} // namespace trt
