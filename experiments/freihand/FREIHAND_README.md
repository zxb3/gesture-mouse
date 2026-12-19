# FreiHAND 独立关节监督试验

目标：检查增加独立于 MediaPipe 的关节标注，能否改善现有 YOLO-Pose＋TCN 的单指点击识别。现有模型 `models/yolo_pose_domain/` 保留不覆盖。试验使用原来的 IPN 14 类动作，不是尚未采集的个人四类鼠标任务。

## 已完成结果（2026-12-01）

两个骨架阶段各完成 15 轮，两组动作 TCN 各完成 50 轮。以下均为相同 725 段动作验证，未增加新的 IPN 测试集评估：

| 方案 | accuracy | macro-F1 | 单指点击 F1 | 双指点击 F1 |
| --- | ---: | ---: | ---: | ---: |
| 旧版 YOLO＋IPN 适配 | 75.03% | **70.62%** | 42.86% | **62.07%** |
| FreiHAND 后直接训练 TCN | 59.03% | 54.73% | 28.57% | 40.00% |
| FreiHAND＋同配置 IPN 适配 | 72.55% | 69.87% | **48.15%** | 60.87% |

单指 F1 增加 5.29 个百分点，但正确分类只从 12/28 增加到 13/28；precision 从 42.86% 增到 50.00%，recall 从 42.86% 增到 46.43%。双指正确分类从 18/28 增到 21/28，recall 从 64.29% 增到 75.00%，但 precision 从 60.00% 降到 51.22%，假阳性从 12 段增到 20 段，因此 F1 略降。整体 macro-F1 下降 0.74 个百分点，旧版继续作为推荐基线，新版只保留为实验预览。结果不等于实时鼠标点击成功率。

独立 FreiHAND 姿态验证的 mAP50：公开数据初始化模型 2.64%、旧版 IPN 适配模型 3.19%、FreiHAND 阶段选中模型 23.42%、再经 IPN 适配后的模型 8.34%。同一模型后续适配降低了在 FreiHAND 上的表现，提示需研究如何保留独立监督，而不是仅增加静态图片。姿态基准改善也没有自动转化成整体动作改善。

这是一轮有界、单 seed 试验，并额外增加了 15 轮监督训练；不能将变化单独归因为数据来源。单指验证仅 28 段，改善幅度还需复验。下一组可分别比较适配时混入 FreiHAND 回放、关节运动／角度变化特征，避免同时改多个因素。

完整结果、校验记录和对照图见 `artifacts/ipn/freihand_trial/`。新权重在 `models/yolo_pose_freihand/`，已完成无 MediaPipe 的 CPU 视频回放，仍不发送系统鼠标输入：

```powershell
python experiments/legacy_pipeline/demo_yolo_pose.py --model-dir models/yolo_pose_freihand --camera 0
```

## 数据与划分

从 FreiHAND 官方 v2 训练 ZIP 中，按固定哈希选 8,192 个原始样本，每个只使用一个固定背景版本；四种版本不会跨训练／验证混放。按官方相机参数将 21 个三维关节投影到图像，转换为 YOLO 21 点二维标签。

姿态验证使用官方 evaluation 包中的 1,024 个固定样本，用于模型选型，不称为未见过的最终测试成绩，也不宣称 FreiHAND 按人物完全隔离。官方训练／评估包约 3.88 GB／0.76 GB；下载 SHA、成员 CRC、投影标注和图片清单随试验保存。

为减轻裁剪手图对整图检测器的影响，加入与上一轮完全相同的 2,048 张公开 TRAIN 图片回放。FreiHAND 的关节监督来自原作者多视角、人工参与和模型拟合流程；回放图及 IPN 场景适配仍包含 MediaPipe 伪标注。

来源：[FreiHAND 数据与条款](https://lmb.informatik.uni-freiburg.de/resources/datasets/FreihandDataset.en.html)、[官方工具](https://github.com/lmb-freiburg/freihand)。研究用途、非商业，引用 Zimmermann 等，ICCV 2019。原图不随仓库分发。

## 训练协议

1. 初始化保持为上一轮公开手部数据微调后的 YOLO11n-Pose，SHA `090a45aa7401cf62957b218926afb0c06329d86f950504d22106703acd90a8e6`。
2. FreiHAND 阶段：15 轮，640 输入、batch 32、AdamW lr=0.0002、weight_decay=0.0005、余弦退火、AMP 关闭、seed 42。先测旧模型在同一 FreiHAND 姿态验证子集上的指标，再训练并选型。
3. IPN 适配阶段：15 轮，与上一轮完全相同的 3,556 张 IPN 姿态拟合图、895 张内部验证图、2,048 张公开回放及超参数。固定的 24/6 原 TRAIN 人物划分保持不变。
4. 分别冻结“FreiHAND 后”和“FreiHAND＋IPN 适配后”的骨架模型，重提相同的 64,547 张 IPN train/val 帧。
5. 两个动作 TCN 均从随机权重训练，保持 176,910 参数、16 帧、50 轮和 seed 42；比较相同 725 段动作验证上的 macro-F1、G01/G02 precision/recall/F1。

这轮不使用新扩充的 23,040 张 IPN 姿态图，避免与独立关节监督同时改变适配数据量。原动作验证人物不参与骨架拟合或骨架选型，也不增加新的 IPN 测试集评估。FreiHAND mAP、动作片段 F1 和真实摄像头误点击率是不同指标。

## 执行与观察

服务器目录：`~/dl/final_lab/gesture_mouse_freihand_20261201/`。`experiments/freihand/train_freihand.slurm` 串行完成两个姿态阶段、两套特征和两个动作分类器。只在 Slurm 分配的 GPU 上训练；下载和转换单独执行。

```powershell
python experiments/freihand/manage_freihand_trial.py status
python experiments/freihand/manage_freihand_trial.py collect
```

完整计划、源文件指纹和提交记录在 `artifacts/ipn/freihand_trial/`。主作业 `231004`、补充诊断验证作业 `231107` 均已结束并取回结果。`completed_results.json` 表示完整流程结束且结果包通过校验；`status.json` 只是查询时的状态，不是自动通知。原初始化作业因缺少绘图字体在首轮前重启，处理记录见 `startup_fix.json`，训练协议和样本没有改变。
