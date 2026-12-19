# 使用 MediaPipe 辅助构建实际鼠标动作数据

目标：保留“自行训练的骨架模型＋TCN、部署不需要 MediaPipe”的路线，用前置摄像头真实连续视频补充训练数据。采集方法见 [采集快速说明](experiments/mouse_data/MOUSE_CAPTURE_QUICKSTART.md)。工具不发送操作系统鼠标输入。

## 数据与动作协议

这是一项新的四类实际操作任务：`neutral`（移动／无点击）、`left_click`（食指完整弯伸）、`right_click`（食指和中指联合完整弯伸）、`other`（复核确认的其他非目标动作）。不直接改写 IPN 的 14 类含义，也不把 IPN 原有 click 标签假定为用户的弯指操作。

MediaPipe 0.10.35 在 VIDEO 模式下逐录像重置，输出 21 点。规则使用按宽高缩放的 xyz 计算食指、中指 PIP 角度：弯曲 ≤110°，伸展 ≥150°；先确认 120 ms 中立姿态，弯曲持续至少 60 ms，双指首次弯曲相差不超过 150 ms。回到伸展状态才生成一次候选点击，避免先左键后右键。默认超过 2 秒的保持动作不标为点击；拖拽按住阶段后续需单独扩展。

关节退化、两只手、关键关节出界、手腕突跳、时间间隔超过 250 ms 或录像结束时尚未完成的动作均中断本次确认。模糊过渡只标为 `unlabeled`，不能自动当作中立负样本。置信度门限是检测／存在／跟踪门限，不是每关节真实误差；handedness 分数不当作关节质量。

每段保留原始视频、真实时间戳、提示按键、模型／规则／标注文件 SHA、逐帧关节与阶段、待审候选和追加式人工复核记录。原始提示不是训练真值。复核接受的动作标签也不代表每个关节点已经人工校正。

## 准备学生模型的训练输入

采集／标注使用 `.capture-venv` 和 `requirements/requirements-mouse-data.txt`；训练／推理使用另一个装有 `requirements/requirements-yolo-pose.txt` 的环境，防止两个 OpenCV 发行包混装。后者不需要 MediaPipe。

所有训练和验证录像完成复核后，在完整仓库运行：

```powershell
python experiments/mouse_data/prepare_mouse_dataset.py --sessions data/mouse_sessions --output data/mouse_v1 --split-unit session --export-pose
python experiments/legacy_pipeline/train_mouse.py --data data/mouse_v1 --output runs/mouse_v1 --device cpu
python experiments/mouse_data/demo_mouse_model.py --weights runs/mouse_v1/best.pt --camera 0
```

这是个人适配示例。跨人实验去掉 `--split-unit session`，保证 person 不跨集合。训练、验证都必须有四类人工接受的样本；准备过程会拒绝同人物（person 划分时）、同录像以及采样中完全相同图片跨集合。TEST 录像不读取其视频或标注，留到最终冻结模型后另行评估。

动作输入由我们自己的 YOLO-Pose 重新预测，不使用 MediaPipe 坐标直接训练后再切换定位器。每个窗口按真实时间 100 ms 取一次过去最近的观测，16 帧，短开头左填充；不会把不同长度完整动作都归一化成 16 帧。预览采用同样的因果采样，且不输出鼠标事件。当前候选以完成一次动作后的窗口为主；在接 OS 输入前，还需要补充前缀／过渡窗口与连续视频事件检测实验。

`experiments/legacy_pipeline/train_mouse.py` 从随机权重训练四类 TCN，默认 50 轮，AdamW lr=0.0003、weight_decay=0.002、Dropout=0.3、类别加权交叉熵和镜像增强。按验证 macro-F1 选型，记录每类 precision/recall/F1 和混淆矩阵。四类指标不能直接与 IPN 14 类 macro-F1 比较。

## 使用新数据微调自己的骨架模型

`--export-pose` 只导出原 TRAIN 录像的伪标注，并从这些 TRAIN 组内部固定划出姿态验证组，至少需要两个训练组。原动作 VAL 不用于姿态拟合或姿态选型。所有图片、标签和分组清单记录 SHA；自动关节伪标注仍需注意教师偏差。

```powershell
python experiments/mouse_data/finetune_mouse_pose.py --data data/mouse_v1 --output runs/mouse_pose_v1 --device cpu
python experiments/mouse_data/prepare_mouse_dataset.py --sessions data/mouse_sessions --output data/mouse_v2 --split-unit session --pose-weights runs/mouse_pose_v1/weights/best.pt
python experiments/legacy_pipeline/train_mouse.py --data data/mouse_v2 --output runs/mouse_v2 --device cpu
python experiments/mouse_data/demo_mouse_model.py --weights runs/mouse_v2/best.pt --pose-weights runs/mouse_pose_v1/weights/best.pt --camera 0
```

建议将姿态微调交给训练服务器，使用 `--device 0`；TCN 在 CPU 上也能训练。复制数据目录到服务器后，姿态训练入口会从经过校验的样本清单重新生成绝对路径，避免原电脑的 YAML 路径失效。此流程继续从已有手部模型微调，不宣称骨架网络全部从随机权重训练。

## 当前验证范围

2026-12-01：已实现录制、离线辅助标注、人工复核、学生特征准备、TRAIN 内部姿态导出、骨架微调入口、四类 TCN 训练与无 MediaPipe 预览。规则与数据隔离、缓存校验、学生／教师输入区分和合成数据训练有软件测试；已有训练视频用于离线标注回放。

这台开发电脑未检测到摄像头，尚无目标电脑新录制并复核的数据，没有启动新一轮真实数据训练，也没有新的准确率提升结论。需要实测连续录像中的每分钟误触次数、点击召回和延迟；完成片段分类不等于实用鼠标。
