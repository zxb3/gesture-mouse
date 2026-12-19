# 预训练关节点定位＋自训练动作识别

本实验使用固定的 MediaPipe Hand Landmarker 提供关节点，动作分类器从随机初始化训练。关节点定位器不是本项目训练的模型。目标是检验显式的手部结构能否改善单指／双指点击识别，实验状态与最终结果保存在 `artifacts/ipn/landmark_trial/`。

## 同参数量对照（2026-12-05）

复用已校验的 MediaPipe 关节缓存，使用固定的 3,314 段训练和 725 段验证视频。三种输入均使用 176,910 参数的因果 TCN。每种输入从随机权重训练三次，种子为 42、43、44，各 50 轮。表内是验证 F1 的均值 ± 样本标准差，单位为百分点。

| 输入 | 14 类宏平均 F1 | 单指点击 F1 | 双指点击 F1 |
| --- | ---: | ---: | ---: |
| 完整关节特征，按原顺序 | 72.28 ± 0.84 | 56.05 ± 4.60 | 56.50 ± 2.33 |
| 5 个指节角度置零，按原顺序 | 74.07 ± 1.00 | 50.48 ± 11.73 | 67.63 ± 5.28 |
| 完整关节特征，打乱中间 14 帧 | 65.82 ± 1.21 | 39.05 ± 7.12 | 52.73 ± 3.49 |

首尾帧、帧内容和模型容量相同时，原顺序组的宏平均 F1 比乱序组高 **6.47 个百分点**，单指 F1 高 **17.00 个百分点**。乱序组的训练和验证均使用无标签参与的固定逐片段排列。这是同一验证集上的三个训练种子，结果描述这一划分中的波动。

显式角度在这次实验中有取舍。保留角度有较高的平均单指 F1，去掉角度有较高的宏平均与双指 F1。两组都保留原关节坐标，因此对照衡量的是额外提供这五个角度的作用。原有的「时间平均与 TCN」比较同时改变了参数量，可与本次结果一起参考。

复训权重登记在 `models/landmark_mediapipe/`，导出使用实验前固定的完整输入 seed 42，验证宏平均 F1 为 72.84%。在项目根目录用现有 [MediaPipe 推理依赖](requirements/requirements-landmarks.txt) 运行：

```powershell
python experiments/landmarks/demo_landmarks.py --weights models/landmark_mediapipe/classifier.pt --camera 0
```

此入口显示动作分类，实机点击成功率仍需测量。两种消融输入只用于分析。服务器作业 `246110`，复现入口为 `experiments/landmarks/train_mediapipe_ablation.slurm`。详见[三种子结果](artifacts/ipn/mediapipe_ablation/runs/comparison.json)及[对照图](artifacts/ipn/mediapipe_ablation/validation_ablation.png)。

## 本轮结果（2026-11-30）

服务器作业 `222344` 已完成 mean、temporal 各 50 轮训练。两者只按验证 macro-F1 选模型，没有运行测试集评估；下表全部是同一个 725 片段验证集。

| 方案 | 验证 accuracy | 验证 macro-F1 | 单指点击 F1 | 双指点击 F1 |
| --- | ---: | ---: | ---: | ---: |
| RGB＋检测框信息 | 51.59% | 44.02% | 22.22% | 17.39% |
| 关节点＋时间平均 | 74.90% | 64.18% | 48.00% | 42.86% |
| 关节点＋因果 TCN | **81.24%** | **73.15%** | **61.54%** | **54.79%** |

TCN 选中第 20 轮，参数量 176,910；mean 选中第 38 轮，参数量 28,302。TCN 相比 RGB 方案整体 macro-F1 提高 29.13 个百分点，相比关节点时间平均提高 8.97 个百分点。输入表示、预训练先验和编码器均有变化，不能将相对 RGB 的全部增益归因于 TCN；mean/TCN 对照更直接支持时间建模有帮助。

这些仍是单个 seed 的离线动作片段结果，验证集已用于多轮开发。点击 F1 尚有明显改进空间，不能将 81.24% 整体 accuracy 当作真实鼠标点击成功率。新入口仍只做识别预览。

两类点击均正确识别了 28 段中的 20 段，但单指点击 precision 为 54.05%、双指点击为 44.44%，仍有误报。主要混淆包括：11 段单指双击被判成单指单击，16 段双指双击被判成双指单击。所选 TCN 训练 accuracy 为 99.03%、macro-F1 为 98.72%，验证仍有差距。各项 F1 按未加置信度门限的分类结果计算，不代表预览门限下的事件精度。

全部 66 项检查通过；最终模型完成 CPU 视频回放，并逐帧核对了 16 张原始训练图片的在线特征与冻结缓存，特征及最终概率误差均为零。这属于软件一致性检查，不是摄像头准确率测量。原始结果见 `artifacts/ipn/landmark_trial/completed_results.json`，对照图见 [验证对照图](artifacts/ipn/landmark_trial/validation_comparison.png)，模型与限制说明见 `models/landmark_experimental/model_card.json`。

## 输入与结构

使用与 RGB 实验完全相同的 IPN 原始 RGB 时间线、14 类标签和人物分组：训练 3,314 个片段、验证 725 个片段。每段仍均匀取 16 帧。仅对 train/val 的 64,547 张唯一图片提取关节点，本实验不提取或评估测试集。已存在的原始整图测试记录保留。

MediaPipe 固定为 0.10.35，模型为 `models/hand_landmarker.task`，SHA-256：`fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`。IMAGE 模式独立处理每帧，避免视频跟踪状态随训练样本顺序变化。最多保留两只手，不使用动作类别选择手，不把估计的深度当作深度相机真值。

每只手每帧有 72 维输入：

| 特征 | 维度 | 处理 |
| --- | ---: | --- |
| 21 个关节点 xyz | 63 | 按图像宽高修正尺度，以手腕为原点，按掌部尺寸归一化 |
| 拇指和四指的主关节角余弦 | 5 | 描述弯曲程度 |
| 掌中心 x/y、掌部对数尺度 | 3 | 保留整体位置及尺度变化 |
| 有效观测标志 | 1 | 漏检整只手置零，保留对应片段 |

关节点坐标为网络估计值，遮挡及运动模糊时可能错误；检测覆盖率不能作为定位准确率。

本轮缓存中，14,034 帧未得到有效手、49,582 帧有一只手、931 帧有两只手。缺失帧没有删掉，含无手势类别的背景帧本来就可能没有手。完整覆盖记录与固定骨架叠加样例见 `artifacts/ipn/landmark_trial/audit/`。

动作网络：

```text
输入 B×16×2×72
→ 每只手共享 MLP：71→128→128（LayerNorm、SiLU）
→ 按有效标志屏蔽缺失手，求和／2
→ 加入手数及双手中心间距的 4→128 投影
→ mean：直接对时间取平均
  或 temporal：三层因果 TCN（k=3，d=1/2/4，残差，Dropout 0.1）
→ 128→14 分类
```

手部汇聚不依赖两只手的排列顺序，避免检测输出顺序交换造成伪运动。TCN 沿用 RGB 实验的结构，时间感受野为 15 帧。两组均从随机初始化开始，设置为 seed 42、50 epochs、batch 16、AdamW、学习率 0.001、weight decay 0.0005、余弦调度及类别加权交叉熵。镜像在整个片段保持一致，交换 G05/G06 的左右挥动标签，单／双指点击身份不变。

比较主指标预先设为验证 macro-F1，另报 G01/G02 F1；不因为关节点漏检删掉难样本。与 RGB 方案比较时，输入表示与动作编码器同时改变，因此不能将全部差值解释为一个独立变量的因果效果。mean 与 TCN 的对照用于进一步检查时间顺序的作用。

## 复现

在独立环境中安装依赖；旧客户端与 RGB 分支仍可单独使用各自的环境。

```powershell
python -m venv .landmark-venv
.landmark-venv\Scripts\python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
.landmark-venv\Scripts\python -m pip install -r requirements/requirements-landmarks.txt
.landmark-venv\Scripts\python experiments/legacy_pipeline/extract_landmarks.py --manifest data/ipn_rgb_ready/clips.jsonl --frames data/ipn_frames --weights models/hand_landmarker.task --output data/ipn_landmarks --workers 4
.landmark-venv\Scripts\python experiments/landmarks/train_landmarks.py --manifest data/ipn_rgb_ready/clips.jsonl --cache data/ipn_landmarks --output runs/landmarks_temporal --variant temporal --device cpu
```

服务器训练使用已有 CUDA PyTorch 环境与上传的特征缓存，入口为 `experiments/landmarks/train_landmarks.slurm`。缓存包含原始预测点、特征和逐图片索引，记录模型、代码、数据和流程指纹；校验失败或小样本审查缓存不能用于正式训练。

## 摄像头预览

仓库已附带验证集选出的实验模型，可使用以下入口；它只预览，不发送鼠标输入。默认使用内置摄像头 0，Esc/Q 退出。无需连接训练服务器或安装 YOLO。

```powershell
.landmark-venv\Scripts\python experiments/landmarks/demo_landmarks.py --camera 0
```

模型输出是动作片段类别，不是逐帧按下／释放状态。每 100 ms 采样形成的在线窗口与离线均匀抽样仍不同，真实误触率、延迟、左右手效果和连续操作必须另行测试。旧下载 ZIP 的中指右键规则没有在本实验中沿用。

IPN 中的单／双指点击是其示范动作；与个人习惯的弯指操作是否一致，需要在目标摄像头上核对，必要时补录动作视频进行适配。

## 来源

- [MediaPipe Hand Landmarker 官方说明](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)。预训练模型与许可记录见 `models/hand_landmarker.source.json`、`docs/THIRD_PARTY_NOTICES.md`。
- [IPN Hand 官方数据](https://gibranbenitez.github.io/IPN_Hand/)，CC-BY-4.0。数据时间线、划分及原始整图实验见 `experiments/rgb_model/RGB_README.md`。
- TCN 使用项目已有的通用因果卷积模块；不声明通用结构为原创算法。
