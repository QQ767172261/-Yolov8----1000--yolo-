脑瘤目标检测数据集yolo格式，医学图像数据集
1000张左右，分辨率512x512，位深度8
包含对应的txt标签，检测效果如图![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d42dac1f0b0c42bd865c6e363cc0e1bd.png)
脑瘤目标检测数据集yolo格式，医学图像数据集
1000张左右，分辨率512x512，位深度8
包含对应的txt标签，检测效果如图![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4185569d247e4ae38ef5e01de228ba23.png)


0和1是分别对应negative和 positive

数据集由来自MRI或CT扫描的医学图像组成，包含有关脑肿瘤存在，位置和特征的信息。该数据集对于训练计算机视觉算法以自动识别脑肿瘤，帮助早期诊断和治疗计划至关重要。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5e866404d8764b6da7628fab636bb7a9.png)
下面是详细的步骤和代码，用于使用YOLOv8训练脑瘤目标检测数据集。我们将涵盖数据集准备、模型训练、评估和推理的部分。

### 数据集准备

假设你的数据集已经按照YOLO格式进行了标注。每个图像文件对应一个文本文件，其中包含边界框信息。例如：

**image1.jpg**
```
0 0.5 0.5 0.2 0.2
```

这表示图像中有一个对象，类别是0（negative），边界框中心坐标为(0.5, 0.5)，宽度和高度分别为0.2和0.2。

### 训练脚本

首先，我们需要编写一个训练脚本来使用YOLOv8进行训练。

#### 1. 创建数据集配置文件 (`data.yaml`)

创建一个 `data.yaml` 文件来配置数据集路径和类别信息。



#### 2. 分割数据集

为了训练和验证，我们需要将数据集分割成训练集和验证集。这里假设你已经有1000张左右的图片，并且每张图片都有对应的标签文件。

```python
import os
import random
from pathlib import Path

def split_dataset(data_dir, train_ratio=0.8):
    images = list(Path(data_dir).glob('*.jpg'))
    random.shuffle(images)
    
    num_train = int(len(images) * train_ratio)
    train_images = images[:num_train]
    val_images = images[num_train:]
    
    train_dir = Path(data_dir).parent / 'train'
    val_dir = Path(data_dir).parent / 'val'
    
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    for img in train_images:
        label_path = img.with_suffix('.txt')
        shutil.copy(img, train_dir / img.name)
        shutil.copy(label_path, train_dir / label_path.name)
    
    for img in val_images:
        label_path = img.with_suffix('.txt')
        shutil.copy(img, val_dir / img.name)
        shutil.copy(label_path, val_dir / label_path.name)

# 使用示例
split_dataset('./datasets/brain_tumor/images')
```

#### 3. 训练脚本

接下来是使用YOLOv8进行训练的脚本。

```python
import torch
from ultralytics import YOLO

# 设置随机种子以保证可重复性
torch.manual_seed(42)

# 定义数据集路径
dataset_config = 'data.yaml'

# 加载预训练的YOLOv8n模型
model = YOLO('yolov8n.pt')

# 训练模型
results = model.train(
    data=dataset_config,
    epochs=100,
    imgsz=512,
    batch=16,
    name='brain_tumor_detection',
    project='runs/train'
)

# 评估模型
metrics = model.val()

# 保存最佳模型权重
best_model_weights = 'runs/train/brain_tumor_detection/weights/best.pt'
print(f"Best model weights saved to {best_model_weights}")
```

#### 4. 推理脚本

以下是一个简单的推理脚本，用于测试模型的性能。

```python
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image

# 加载模型
model = YOLO('runs/train/brain_tumor_detection/weights/best.pt')

# 图片检测函数
def detect_image(model, image_path, conf_threshold=0.5):
    results = model.predict(image_path, conf=conf_threshold)[0]
    annotated_frame = annotate_image(image_path, results, model)
    return annotated_frame

# 标注图像函数
def annotate_image(image_path, results, model):
    frame = cv2.imread(image_path)
    for result in results.boxes.cpu().numpy():
        r = result.xyxy[0].astype(int)
        cls = int(result.cls[0])
        conf = result.conf[0]
        
        label = f"{model.names[cls]} {conf:.2f}"
        color = (0, 255, 0) if cls == 1 else (0, 0, 255)
        cv2.rectangle(frame, (r[0], r[1]), (r[2], r[3]), color, 2)
        cv2.putText(frame, label, (r[0], r[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return frame

# 测试一张图片
test_image_path = './datasets/brain_tumor/images/test_image.jpg'
annotated_image = detect_image(model, test_image_path)
cv2.imwrite('annotated_test_image.jpg', annotated_image)
```

### 文件结构

```
brain_tumor_detection/
├── main.py
├── datasets/
│   └── brain_tumor/
│       ├── yolo/
│       │   ├── train/
│       │   │   ├── images/
│       │   │   │   ├── image1.jpg
│       │   │   │   ├── image2.jpg
│       │   │   │   └── ...
│       │   │   └── labels/
│       │   │       ├── image1.txt
│       │   │       ├── image2.txt
│       │   │       └── ...
│       │   └── val/
│       │       ├── images/
│       │       │   ├── image1.jpg
│       │       │   ├── image2.jpg
│       │       │   └── ...
│       │       └── labels/
│       │           ├── image1.txt
│       │           ├── image2.txt
│       │           └── ...
│       └── images/
│           ├── image1.jpg
│           ├── image2.jpg
│           └── ...
├── best_brain_tumor_yolov8.pt
└── requirements.txt
```

### 安装依赖项

首先，确保你已经安装了所有必要的依赖项。你可以通过以下命令安装：

```bash
pip install -r requirements.txt
```

`requirements.txt` 内容如下：
```
opencv-python
torch==2.0
ultralytics
```

### 运行步骤总结

1. **克隆项目仓库**（如果有的话）：
   ```bash
   git clone https://github.com/yourusername/brain_tumor_detection.git
   cd brain_tumor_detection
   ```

2. **安装依赖项**：
   ```bash
   pip install -r requirements.txt
   ```

3. **数据集准备**：
   - 如果数据集尚未分割，请运行数据集分割脚本。
     ```bash
     python split_dataset.py
     ```
   - 确保数据集目录结构正确。

4. **训练模型**：
   ```bash
   python train.py
   ```

5. **评估模型**：
   在训练脚本中，模型会在训练结束后自动进行评估。

6. **推理测试**：
   ```bash
   python inference.py
   ```

### 总结

以上是完整的基于YOLOv8的脑瘤目标检测系统的项目介绍和代码实现。该项目支持医学图像数据集的训练和推理，并且可以自动识别脑肿瘤的位置和特征。希望这些详细的信息和代码能够帮助你顺利实施和优化你的脑瘤目标检测系统。
