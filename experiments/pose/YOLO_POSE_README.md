# 自训练 YOLO 手部关节点＋动作 TCN

本轮目标是让部署程序使用自行微调的 YOLO-Pose 预测手部关节点，再用自行训练的 TCN 识别动作，推理不依赖 MediaPipe。训练用的公开手部关键点标注来自 MediaPipe，因此仍需如实记录伪标注来源。

## 第一阶段结果（2026-12-01 已完成）

作业 `225094` 已完成 50 轮公开手部数据微调，并提取了 64,547 张 IPN train/val 图片的关节点。MediaPipe 二维对照和 YOLO 二维 TCN 均完成 50 轮。以下均为同一个 725 片段动作验证集，未增加 IPN 测试集评估：

| 方案 | 动作 accuracy | 动作 macro-F1 | 单指点击 F1 | 双指点击 F1 |
| --- | ---: | ---: | ---: | ---: |
| MediaPipe XYZ＋TCN | 81.24% | 73.15% | 61.54% | 54.79% |
| MediaPipe XY＋TCN | 80.55% | 72.28% | 53.13% | 59.02% |
| YOLO-Pose XY＋TCN | 61.52% | 59.28% | 28.13% | 47.27% |

YOLO 手部定位模型在公开伪标注验证集上的 pose mAP50 为 89.32%、mAP50-95 为 72.11%，但这些不是上表的动作指标。二维 MediaPipe 接近三维参考，YOLO 二维方案仍落后 13.00 个 macro-F1 百分点，说明缺少深度不是主要差距的充分解释。固定骨架样例里，部分伸直手指的指尖被预测得过于靠近掌部，支持进一步检查目标视频上的关键点质量与数据域差异。

第一版模型已导出到 `models/yolo_pose_experimental/`，在未安装 MediaPipe 的基础 Python 环境中完成 16 帧 CPU 回放，运行时没有导入 MediaPipe，不发送鼠标输入。单／双指点击分别正确识别了 28 段中的 9 段、13 段，仍不能作为可靠鼠标控制器。原始结果见 `artifacts/ipn/yolo_pose_trial/completed_results.json`，骨架检查见 `audit/`，对照图见 `validation_comparison.png`。

## 第二阶段：训练场景适配（2026-12-01 已完成）

作业 `227186` 仅使用 IPN 原 TRAIN 人物的冻结 MediaPipe XY 伪标注进行小学习率适配：24 组人物用于姿态拟合，另 6 组原训练人物用于内部姿态选型。姿态训练含 3,556 张 IPN 图片及 2,048 张公开训练回放图片，内部姿态验证含 895 张；原来的 7 组动作验证人物不参与姿态训练或姿态模型选型。

从每个训练动作片段取首／中／末帧，按固定哈希和预定的每类上限抽样。不把 MediaPipe 漏检直接当作无人背景；没有有效伪标注的图片只在姿态拟合数据中跳过，动作评估仍保留全部 725 段。适配计划为 15 轮、学习率 0.0002，随后冻结新姿态模型重新提取数据并训练 50 轮动作 TCN。

15 轮场景适配、新模型的 64,547 帧特征提取和 50 轮动作 TCN 已全部完成。TCN 按验证 macro-F1 选中第 24 轮。原始结果见 `artifacts/ipn/pose_domain_trial/completed_results.json`，完整样本清单、代码快照、骨架对照图和四组验证对照图均已保存。

| 方案 | 动作 accuracy | 动作 macro-F1 | 单指点击 F1 | 双指点击 F1 |
| --- | ---: | ---: | ---: | ---: |
| MediaPipe XY＋TCN | 80.55% | 72.28% | 53.13% | 59.02% |
| YOLO-Pose 第一版 | 61.52% | 59.28% | 28.13% | 47.27% |
| YOLO-Pose 场景适配 | **75.03%** | **70.62%** | **42.86%** | **62.07%** |

场景适配使整体 macro-F1 提高 11.34 个百分点，与二维 MediaPipe 参考相差 1.66 个百分点。右键类在这轮验证中较好，单指点击仍有明显差距：正确识别 28 段中的 12 段，precision/recall 均为 42.86%；双指点击正确识别 18/28，precision 为 60.00%、recall 为 64.29%。这些不是实机点击成功率，也不足以证明统计显著性。

所选模型训练 accuracy 为 98.70%、macro-F1 为 98.30%，验证仍存在泛化差距。保留固定置信度门限和全部 725 个验证片段，没有用原动作验证人物拟合姿态网络。伪标签不是人工真值；当前结果只支持本轮同域适配有帮助。

新权重位于 `models/yolo_pose_domain/`，已在未安装 MediaPipe 的基础 Python 环境完成 CPU 回放，运行时没有导入 MediaPipe。全部 74 项检查通过，仍只预览、不发送鼠标输入。

## 第一阶段执行记录

2026-11-30 已提交服务器作业 `225094`，使用 RTX 5090。训练和后续任务由 `experiments/pose/train_yolo_pose.slurm` 顺序执行：

1. 从官方 COCO 人体关键点权重 `yolo11n-pose.pt` 迁移，微调 21 点手部模型，50 轮、640 输入、batch 32。
2. 用冻结的手部模型提取 IPN train/val 的 64,547 张抽样图片。
3. 用二维关节点重新训练 TCN，50 轮、batch 16；保留原来的 725 个验证片段，包括漏检样本。
4. 另训练 MediaPipe XY-only TCN，与之前的 MediaPipe XYZ 模型一起比较，区分定位器变化和深度信息变化的影响。

本机实时状态见 `artifacts/ipn/yolo_pose_trial/status.json`；Git 中的 `status_snapshot.json` 仅为保存时的快照。训练未完成时不能把脚本提交成功表述为识别效果达标。本轮不运行新的 IPN 测试集评估。

已确认迁移了 505/541 项预训练权重，关键点头从 17 点改为 21 点，训练进入正常的逐轮验证。当前 Ultralytics 会为相对 project 路径添加默认前缀，本轮通过目录关联接续后续脚本，详见 `run_path_mapping.json`；没有重启训练或改变训练设置。根目录训练脚本已改用绝对输出路径，已提交作业的原代码保持原样并单独归档。

## 数据审查与来源

公开 Hand Keypoints ZIP SHA-256 为 `8f383934dd6f63b04795f2b055151ba10552709c45adf043d47eea05d9cbf99f`。原始训练／验证图片数为 18,776／7,992。检查发现 616 项关节点坐标或可见性无效、83 项边框无效；另有 52 组完全相同的图片。按图片 SHA 分组，跨集合重复组归验证集，仅保留一份；不依据模型分数筛选数据。最终训练／验证图片数为 18,188／7,790。

这是官方图片划分的清理版本，没有人物标识，不能声称按人物隔离。验证 mAP 衡量与公开伪标注的一致性，不是人工关节点真值精度，更不是鼠标点击成功率。详情见 `artifacts/ipn/yolo_pose_trial/local_dataset_audit.json`。

官方模型初始化权重来自 Ultralytics assets v8.3.0，SHA-256 为 `869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0`。手部关键点头按数据配置从 17 点改为 21 点，保留可迁移权重；不宣称 YOLO 架构为本项目原创或全部从零训练。

数据：[官方 Hand Keypoints 说明](https://docs.ultralytics.com/datasets/pose/hand-keypoints/)，标注来源为 MediaPipe，许可 CC-BY-NC-SA-4.0。图像来源包括 11k Hands 和官方页面列出的两个 Kaggle 数据集。动作数据继续使用原始 IPN 时间线及原人物划分，见 `experiments/rgb_model/RGB_README.md`。

## 输入与模型

YOLO-Pose 输出每只手的 21 组 `(x,y,confidence)`。第三项不是深度，程序明确将 z 置零，再构建与现有动作网络相同的 72 维布局：

```text
21×3 相对坐标（所有 z=0）＋5 个二维关节角余弦
＋掌中心 x/y、对数尺度、观测标志
```

框置信度阈值 0.25，腕部与三个掌部参考点的置信度下限为 0.25。最多保留两只有效手，漏检置零，不删动作片段。两只手经过共享 MLP 和不依赖排列顺序的汇聚，再输入三层因果 TCN。动作分类器重新初始化训练，不能直接套用原来的 XYZ 分类器权重。

## 复现与预览

依赖文件 `requirements/requirements-yolo-pose.txt` 不含 MediaPipe。数据准备和模型训练入口：

```bash
python experiments/pose/prepare_hand_pose.py --archive hand-keypoints.zip --output data/hand_pose
python experiments/pose/finetune_yolo_pose.py --data data/hand_pose/hand_pose.yaml --weights yolo11n-pose.pt
```

完整训练／比较使用 `experiments/pose/train_yolo_pose.slurm`，权重及数据指纹随计划和结果保存。微调模型按 Ultralytics 验证 fitness（box＋pose）保存最佳权重，动作模型按 IPN 验证 macro-F1 保存最佳权重。

`experiments/pose/finish_yolo_pose.py` 是本轮的一次性本机后处理：等待完成、核对结果包、导出权重，并在已有回放视频上检查预览入口。它不自动提交或推送 Git，也不发送鼠标输入。

两版权重均已随项目提供。安装不含 MediaPipe 的依赖后，推荐先预览场景适配版本：

```powershell
python -m pip install -r requirements/requirements-yolo-pose.txt
python experiments/legacy_pipeline/demo_yolo_pose.py --model-dir models/yolo_pose_domain --camera 0
```

默认使用内置摄像头 0，Esc/Q 退出。这个入口只预览，暂不发送鼠标输入。需要先检查手部定位、单击／双击混淆、动作起止、连续视频误触和目标电脑延迟，才能接入实际鼠标控制。

### 摄像头延迟与骨架定位诊断

预览使用独立读帧线程，只保留最新摄像头画面；显示的骨架每帧重新推理，TCN 仍按 `--sample-ms` 的时间间隔取样，避免将上一帧骨架叠在新画面上。界面显示 `pose` 推理耗时及 `age`（读帧完成到结果生成的时间，不含相机内部曝光/缓冲），不承诺达到某个摄像头帧率。

`--point-conf 0.35` 只影响绘制：低置信度或超出画面的关节点不显示，连接线需要两个端点均有效；不会修改冻结的 TCN 特征或把隐藏的点当作定位改善。`--events` 按帧保存原始预测坐标、关节点置信度、帧序号、推理耗时和结果年龄，便于核对延迟及模型偏差。

在窗口按 **S**，可将当前未叠加骨架的原始 PNG 和同一帧预测 JSON 保存到 `--snapshot-dir`。快照包含摄像头原始画面，按指定路径保存到本机。示例：

```powershell
python experiments/legacy_pipeline/demo_yolo_pose.py --model-dir models/yolo_pose_domain --camera 0 --camera-backend dshow --events runs/pose_diagnosis/events.jsonl --snapshot-dir runs/pose_diagnosis/snapshots
```

尚未配套训练 TCN 的新骨架权重可显式使用 `--pose-only --pose-weights 新权重路径` 检查定位。该模式不加载动作分类器，不将旧分类器套在新骨架上；正式动作预览仍校验训练时的模型及特征指纹。

2026-12-05 的个人摄像头小样本实验已完成 20 轮（最佳第 14 轮，RTX 5090）。16 张照片按完整姿态组分成 11 张训练、5 张验证，并混入 512 张原训练图片。参考标注为离线 MediaPipe 预测；这是同一人、同一场景的小样本验证，不是人工真值或独立测试。CPU 同条件复核的平均偏差从 9.86 降至 9.36 像素，但食指从 23.46 升至 25.63、中指从 5.13 升至 6.63，故未采用新权重，继续保留原配套模型。训练后服务器评估进程阻塞，保存权重后停止作业，在本机完成验证。结果、原始日志及五张对照图保存在 `runs/pose_tracking_20261205-165541/audit/training/`。后续实验采用“总体偏差至少降低 10%，且食指和中指均不退步”的检查条件；当前样本量不足以证明泛化能力。

`experiments/pose/launch_webcam_pose.py --audit <诊断目录>` 准备并提交该固定 16 张照片的实验，`--prepare-only` 只准备本机包。上传需先取得照片及标注到指定服务器的明确授权。`experiments/pose/compare_webcam_pose.py --audit <诊断目录>` 核对权重和原图哈希、复核本机推理并绘制留出照片前后对照。

不传 `--model-dir` 时仍加载第一阶段的 `models/yolo_pose_experimental/`，用于复现对照。回放速度含初始化等开销，不作为正式端到端摄像头性能指标。
