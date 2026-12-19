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

## IPN Hand

- 作者：Gibran Benitez-Garcia、Jesus Olivares-Mercado、Gabriel Sanchez-Perez、Keiji Yanai。
- 官方数据：https://gibranbenitez.github.io/IPN_Hand/ ；论文：https://arxiv.org/abs/2005.02134 。数据及标注许可 CC-BY-4.0。
- RGB 分支使用原始 320×240 帧、`Annot_List.txt`、`metadata.csv`；来源和校验值记录在 `artifacts/ipn/`。项目修改包括分组留出验证集、逐帧索引检查、片段抽样、RGB 增强和自训练网络。
- 没有在 RGB 分支使用 MediaPipe 预测或 IPN HandS 关键点。旧客户端基线仍单独使用 MediaPipe。
- 后续关节点实验使用固定的 MediaPipe Hand Landmarker 0.10.35 对原始 IPN train/val RGB 生成预测，作为自训练 MLP/TCN 的输入；这些关节点不是人工真值。没有改用 IPN HandS 标注或时间线，来源及校验值见 `artifacts/ipn/landmark_trial/`。
- 时序卷积参考 Bai 等的通用 TCN 方法：https://arxiv.org/abs/1803.01271 。`experiments/legacy_pipeline/rgb_model.py` 是本项目的小型实现，未复制上游网络代码，也不声明通用卷积方法为原创算法。

## Ultralytics Hand Keypoints

- 来源：https://docs.ultralytics.com/datasets/pose/hand-keypoints/ ，官方 ZIP 位于 Ultralytics assets v0.0.0。
- 官方标注许可 CC-BY-NC-SA-4.0；图像来自 11k Hands 及官方页面列出的 Kaggle 2000 Hand Gestures、Gesture Recognition 数据集。
- 21 点标注由 MediaPipe 自动生成，不是本项目人工标注的关节点真值。项目修改包括标注检查、完全重复图片分组清理，以及自行微调 YOLO11n-Pose。
- 数据 ZIP、COCO 初始化权重、训练代码和输入清单的校验值见 `artifacts/ipn/yolo_pose_trial/`。原始图片不提交 Git。
- 后续场景适配使用原始 IPN TRAIN 人物的冻结 MediaPipe XY 预测及固定公开训练回放；原动作验证人物不参与姿态拟合或姿态选型。数据划分、选中帧及校验值见 `artifacts/ipn/pose_domain_trial/`。部署只使用自行微调的 YOLO-Pose 和自训练 TCN，不调用 MediaPipe。

## MediaPipe Hand Landmarker

- 上游代码与 Apache-2.0 许可：https://github.com/google-ai-edge/mediapipe 。所附许可副本见 `models/MEDIAPIPE_LICENSE.txt`。
- 官方说明：https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker 。
- 使用版本：Python SDK 0.10.35；预训练模型 `hand_landmarker/float16/1`，原始下载地址、字节数和 SHA-256 记录在 `models/hand_landmarker.source.json`。
- 使用范围：在旧客户端中定位 21 个手部关键点。该模型是上游预训练模型，本项目未对其进行训练或微调；旧客户端自行训练的模型为 YOLO11n，RGB 分支另行训练 CNN/TCN，见上文。
- 本项目根据掌部点和手指关节角度实现移动、左右键、拖拽与滚动模式。原 HaGRID 检测指标不等于弯指点击识别准确率。

## 其他依赖

### FreiHAND 研究抽查

- 作者：Christian Zimmermann、Duygu Ceylan、Jimei Yang、Bryan Russell、Max Argus、Thomas Brox；论文：*FreiHAND: A Dataset for Markerless Capture of Hand Pose and Shape from Single RGB Images*，ICCV 2019。
- 官方数据与条款：https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html ；官方工具：https://github.com/lmb-freiburg/freihand 。数据限研究用途、禁止商业使用，使用时需引用原论文。
- 2026-12-01 先抽取少量官方样本检查，记录见 `artifacts/dataset_research_20261201/`；后续有界试验选 8,192 个官方训练原样本、每个一个背景版本用于骨架微调，另选 1,024 个官方 evaluation 样本用于姿态验证。原图片与坐标标注不随 Git 仓库分发；训练、来源和使用范围见 `artifacts/ipn/freihand_trial/` 与 `experiments/freihand/FREIHAND_README.md`。

使用 PyTorch 进行张量运算，OpenCV 读取视频，PyAutoGUI 调用桌面输入，Hugging Face Hub 下载数据，Matplotlib 绘图，ReportLab 生成报告。各依赖使用其各自许可。

## 本项目实现

独立实现了数据转换与来源校验、按人物划分与抽样、跟踪与控制状态机、摄像头推理程序、桌面动作映射、录像和日志、实验调度、测速、结果汇总、报告与打包脚本。YOLO 网络及其通用训练器采用上游实现；RGB 分支的小型 CNN、因果 TCN、检测框特征融合和训练循环由本项目实现，使用通用卷积方法，不声明其为原创网络算法。RGB 分类器随机初始化，裁剪定位器仍使用已训练的 YOLO 权重，整个系统不应表述为全部网络从零训练。
