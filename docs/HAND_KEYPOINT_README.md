# 从头训练的手部关节点模型

本实验从随机初始化训练了一个 21 点手部关节点模型，没有加载 MediaPipe 或其他预训练权重。模型只负责在单帧 RGB 图像上预测手腕和手指关节。下方记录为 `presence_wide` 224px 阶段；后续 288px `presence_xl` + 裁剪尺度抖动 + 目标域蒸馏的最终权重、手势识别与鼠标控制见 [自训练骨架手势鼠标说明](docs/SELF_KEYPOINT_MOUSE_README.md)（模型在 `models/hand_keypoint_gesture/`）。

## Windows 本地预览

在项目目录打开 PowerShell。若当前 Python 环境缺少依赖，先安装 PyTorch、NumPy 和 OpenCV：

```powershell
python -m pip install torch numpy opencv-contrib-python
```

打开前置摄像头并叠加模型预测的骨架：

```powershell
python preview_hand_keypoints.py --weights artifacts/ipn/hand_presence_wide_continue_23135_8ep_23164/best.pt --camera 0
```

按 `Q` 或 `Esc` 退出。若摄像头编号 0 不可用，试试 `--camera 1`。也可以先对图片测试：

```powershell
python preview_hand_keypoints.py --weights artifacts/ipn/hand_presence_wide_continue_23135_8ep_23164/best.pt --image path\to\hand.jpg --output runs\hand_keypoint_preview.jpg
```

测试时建议让掌心朝向摄像头，保持手指和腕部完整可见，再尝试不同距离、角度、光照和手势。该模型会始终输出 21 个关节点；presence 分数低于模型阈值时，预览中不画骨架。

## 训练与评测记录

- [续训结果和外部评测](artifacts/ipn/hand_presence_wide_continue_23135_8ep_23164/README.md)
- [续训权重](artifacts/ipn/hand_presence_wide_continue_23135_8ep_23164/best.pt)
- [每轮训练指标](artifacts/ipn/hand_presence_wide_continue_23135_8ep_23164/metrics.json)
- [FreiHAND 官方评测指标](artifacts/ipn/hand_presence_wide_continue_23135_8ep_23164/freihand_diagnostics.json)
- [预测失败样例可视化](artifacts/ipn/hand_presence_wide_continue_23135_8ep_23164/freihand_worst_cases.jpg)

模型在 IPN 留出人物验证集上的关节 PCK@0.2 为 83.82%，指尖 PCK@0.2 为 78.50%。在 FreiHAND 官方 3,960 张评测图上的关节 PCK@0.2 为 63.05%；计入 presence 拒识后为 59.79%。这是关节点定位实验结果，不代表弯指点击手势识别准确率。
