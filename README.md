# YOLO26 CUDA C + TensorRT 推理

本工程实现 YOLO26 目标检测：LetterBox、BGR→RGB、归一化和结果坐标还原使用 CUDA C，模型推理使用 TensorRT 10。

推理代码已封装为 `Yolo26OB` 类：

- `yolo26ob.h`：公开配置、检测结果和推理接口
- `yolo26ob.cpp`：TensorRT/CUDA 资源管理、自动 batch 拆分和可视化
- `main.cpp`：读取图片、调用接口并保存结果的最小示例

## 模型格式

代码面向 YOLO26 默认的 end-to-end 检测头：

- 输入：`images`，`[N, 3, H, W]`，FP32
- 输出：`output0`，`[N, 300, 6]`，FP32
- 每条结果：`[x1, y1, x2, y2, confidence, class_id]`
- 模型已经抑制重复框，后处理只做置信度过滤和坐标还原，不再执行 NMS

可使用 Ultralytics 导出 ONNX，再使用 `trtexec` 创建当前机器使用的 engine：

```python
from ultralytics import YOLO

model = YOLO("models/yolo26n.pt")
model.export(format="onnx", dynamic=True, imgsz=640, simplify=True, end2end=True)
```

```powershell
trtexec --onnx=models/yolo26n.onnx `
  --minShapes=images:1x3x640x640 `
  --optShapes=images:4x3x640x640 `
  --maxShapes=images:8x3x640x640 `
  --saveEngine=models/yolo26n.engine
```

TensorRT engine 与 TensorRT 版本及 GPU 架构相关，更换运行环境后需要重新生成。

## C++ 接口

```cpp
#include "yolo26ob.h"

Yolo26OB detector({"models/yolo26n.engine", "images", "output0", 0.25f});
std::vector<cv::Mat> images = {image0, image1};
auto results = detector.infer(images);

Yolo26OB::draw(images[0], results[0]);
```

`infer()` 同时提供单图重载。输入必须是 OpenCV `CV_8UC3` BGR 图像；动态及固定 batch engine 均支持，超过 engine 最大 batch 时会自动拆批。

## 与官方 Python 对齐

对比时必须使用相同的模型、图片、输入尺寸、置信度和方形 LetterBox：

```python
from ultralytics import YOLO

model = YOLO("models/yolo26n.pt")
results = model.predict(
    ["images/bus.jpg", "images/zidane.jpg"],
    imgsz=640,
    conf=0.25,
    batch=2,
    rect=False,
    device=0,
)

for result in results:
    print(result.boxes.data.cpu().numpy())  # x1,y1,x2,y2,conf,class_id
```

`rect=False` 很重要：单图 Python 推理可能使用最小矩形 LetterBox，而当前 engine 输入是固定 `640×640`。TensorRT 与 PyTorch 后端会有正常的浮点误差；预期类别、数量和排序一致，坐标及置信度非常接近，但不保证逐 bit 相同。

## 构建和运行

使用 Visual Studio 构建 `Release|x64`，然后运行：

```powershell
.\x64\Release\test-yolo-ob.exe
.\x64\Release\test-yolo-ob.exe images\bus.jpg images\zidane.jpg
```

可视化结果写入 `output/result_N.jpg`。
