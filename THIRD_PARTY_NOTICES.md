# 数据与代码引用

## HaGRID

- 原作者：Alexander Kapitanov、Andrey Makhlyarchuk、Karina Kvanchiani 等。
- 官方仓库：https://github.com/hukenovs/hagrid
- 本项目所用缩小版：https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p
- 缩小版发布者：cj-mills；该数据卡声明 CC-BY-SA-4.0。
- 实际版本与下载包校验值记录在 `data/gesture_yolo/source.json`。
- 本项目修改：人物隔离划分、定额抽样、四种指令与其他手势的类别映射、YOLO 格式转换。

## Ultralytics

- 源代码：https://github.com/ultralytics/ultralytics
- YOLO11 文档：https://docs.ultralytics.com/models/yolo11/
- 固定使用版本：8.4.96。
- 上游提供 AGPL-3.0 和商业许可，详见上游仓库的许可文件。
- 使用范围：YOLO11n 网络、COCO 预训练权重、训练、验证和目标检测推理。
- `yolo26n.pt` 仅供上游框架执行 AMP 自检；本项目的手势检测模型为 YOLO11n。

## MediaPipe Hand Landmarker

- 上游代码与 Apache-2.0 许可：https://github.com/google-ai-edge/mediapipe 。所附许可副本见 `models/MEDIAPIPE_LICENSE.txt`。
- 官方说明：https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker 。
- 使用版本：Python SDK 0.10.35；预训练模型 `hand_landmarker/float16/1`，原始下载地址、字节数和 SHA-256 记录在 `models/hand_landmarker.source.json`。
- 使用范围：定位 21 个手部关键点。该模型是上游预训练模型，本项目未对其进行训练或微调；自行训练的模型仍为 YOLO11n。
- 本项目根据掌部点和手指关节角度实现移动、左右键、拖拽与滚动模式。原 HaGRID 检测指标不等于弯指点击识别准确率。

## 其他依赖

使用 PyTorch 进行张量运算，OpenCV 读取视频，PyAutoGUI 调用桌面输入，Hugging Face Hub 下载数据，Matplotlib 绘图，ReportLab 生成报告。各依赖使用其各自许可。

## 本项目实现

独立实现了数据转换与来源校验、按人物划分与抽样、跟踪与控制状态机、摄像头推理程序、桌面动作映射、录像和日志、实验调度、测速、结果汇总、报告与打包脚本。模型网络及通用训练器采用上游实现，未将其声明为自创网络。
