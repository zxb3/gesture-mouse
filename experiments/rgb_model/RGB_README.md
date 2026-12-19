# 单指／双指点击：自训练 RGB 识别分支

本分支正在开发。目标是不使用 MediaPipe 或现成关节识别模型，直接从 RGB 图像序列学习单指点击、双指点击等动作。现有下载客户端与 PDF 仍属于上一阶段基线，尚未替换为本分支模型。

后续另行建立了使用预训练关节点的对照实验，见 [关节点分支说明](experiments/landmarks/LANDMARK_README.md)。该实验与本页的 RGB 实验分开记录，保持预训练来源和结果口径明确。

已完成官方样本检查、数据下载及索引核验、分组清单、网络及训练评估入口、小规模真实数据流程检查，以及三组 GPU 实验各 50 轮训练和测试评估。在线鼠标效果尚未验证。

早期 CPU 单帧基线使用片段最后一帧，在验证集上选择第 44 轮：accuracy 12.69%、macro-F1 6.75%。该记录保存在 `artifacts/ipn/frame_baseline/`，与后续 GPU 对照分开存档。这个实验针对完整动作类别，不能作为所有逐帧手指状态分类方法的结论。

2026-11-29 在服务器独立目录 `~/dl/final_lab/gesture_mouse_rgb_20261129` 从随机初始化重新运行三组 GPU 对照，每组 50 轮。先按验证 macro-F1 冻结选择 temporal，再评估原官方测试集：

| 方案 | 验证 macro-F1 | 测试 accuracy | 测试 macro-F1 |
| --- | ---: | ---: | ---: |
| frame | 7.03% | 14.41% | 6.84% |
| mean | 9.80% | 23.23% | 8.19% |
| temporal | 17.78% | 31.61% | 20.12% |

时序模型的单指点击测试 F1 为 3.54%，双指点击为 8.59%；分别只正确识别 52 个样本中的 2 个、7 个。整体 accuracy 恰好等于总猜测试集中最多类别的基线（509/1610 = 31.61%），macro-F1 则不同。结果表明当前方案尚不适合鼠标控制，不能以训练正常完成来代替识别效果达标。训练损失下降但验证表现弱，需进一步核查训练拟合、手部图像分辨率及跨人物泛化；这些目前只是排查方向，不作为已证实原因。结果原件见 `artifacts/ipn/gpu_20261129/`。

## 数据选择与已核查的问题

### 手部裁剪对照（2026-11-29，已完成）

针对全画面缩放可能损失手指细节的问题，新增 `experiments/legacy_pipeline/crop_rgb.py`：使用已有自训练 YOLO 定位手部，合并当前帧所有手框，扩大为 1.5 倍正方形区域，边缘填灰，原生尺寸保存后由训练入口缩放到 160。正式 v2 设置 `hold_frames=0`，漏检立即回退整图；不使用未来帧或动作类别选择裁剪框。

初版在 60 帧中有 56 帧检测裁剪、2 帧短时旧框、2 帧整图回退。扩大到每类固定样例后，发现旧框在快速运动时可能裁掉手，因此停止作业 217205，将 v1 标为预处理质量未通过，原记录保留。v2 同一小样本为 56 帧检测裁剪、4 帧整图回退，不沿用旧框。设置及源文件校验值见 `artifacts/ipn/crop_trial/plan_v2.json`。以上计数是覆盖情况，不是检测准确率。

正式 GPU 作业 `217288` 位于 `~/dl/final_lab/gesture_mouse_rgb_crop_v2_20261129`，先诊断原时序模型的 train/val 拟合，再仅生成 train/val 裁剪缓存，训练 frame、temporal 各 50 轮。网络、分组、标签、seed、输入尺寸、batch、优化器和调度保持一致，主指标仍为验证 macro-F1，同时报告 G01/G02 F1。本次不自动评估测试集。`experiments/rgb_model/crop_rgb.slurm` 为复现入口，`experiments/rgb_model/summarize_crop_trial.py` 比较结果。

裁剪缓存保存检测权重、原始清单、源代码和参数的校验值；模型记录裁剪流程指纹，评估和恢复时拒绝不同流程或未完成缓存。该分支仍不使用 MediaPipe；YOLO 只负责定位，动作网络随机初始化。

v2 两组均完成 50 轮。以下全部是同一验证集的结果，不能与上表测试 accuracy 混比：

| 输入及模型 | 验证 accuracy | 验证 macro-F1 | 单指点击 F1 | 双指点击 F1 |
| --- | ---: | ---: | ---: | ---: |
| 整图 frame | 12.14% | 7.03% | 11.76% | 3.92% |
| 裁剪 frame | 17.52% | 12.15% | 14.74% | 0.00% |
| 整图 temporal | 22.90% | 17.78% | 8.16% | 12.70% |
| 裁剪 temporal | 47.31% | 39.25% | 12.24% | 22.64% |

裁剪让 temporal 的验证 macro-F1 提高 21.47 个百分点，但单指／双指点击分别仅正确识别 28 段中的 3 段、6 段。所选第 37 轮模型在训练集（关闭增强）accuracy 为 98.79%、macro-F1 为 99.43%，验证表现明显较低，仍存在严重泛化差距。裁剪缓存共 64,547 帧，45,445 帧有检测，19,102 帧整图回退；这些是检测覆盖计数，不是带人工真值的检测准确率。完整记录、源代码快照、模型校验值及固定样例见 `artifacts/ipn/crop_trial/v2/`。

### 检测框运动信息对照（2026-11-30，已完成）

裁剪会消除部分手的位置和尺度变化；这是待验证的解释。新增一组同设置对照：当前帧检测框的中心 x/y、对数尺度、有效检测标志组成 4 维输入，经过无偏置线性层投影为 128 维，加入 CNN 特征后再进入原因果 TCN。缺失检测时四维均为零，不沿用过去框。水平翻转同时改变中心 x 的符号及左右挥动标签。

该分支只增加 512 个参数（总数 317,854），投影初值为零，保留 RGB 模型相同的初始权重和随机数序列。复用 v2 裁剪缓存及同一人物划分，完成 50 轮训练，按验证 macro-F1 选中第 35 轮。本次没有评估测试集。服务器作业 `220943`，复现入口 `experiments/rgb_model/geometry_rgb.slurm`，设置与代码校验值见 `artifacts/ipn/geometry_trial/plan.json`。

| 时序模型输入 | 验证 accuracy | 验证 macro-F1 | 单指点击 F1 | 双指点击 F1 |
| --- | ---: | ---: | ---: | ---: |
| 整图 | 22.90% | 17.78% | 8.16% | 12.70% |
| 手部裁剪 | 47.31% | 39.25% | 12.24% | 22.64% |
| 手部裁剪＋检测框信息 | 51.59% | 44.02% | 22.22% | 17.39% |

检测框分支使整体 macro-F1 再提高 4.77 个百分点，单指点击提高 9.98 个百分点，双指点击下降 5.25 个百分点。单／双指点击分别正确识别 28 段中的 7 段、4 段，尚不足以接管鼠标。所选模型训练 accuracy 为 92.43%、macro-F1 为 96.67%，验证仍明显偏低；不能把整体指标改善表述为两类点击都改善。这些是单个 seed、反复使用开发验证集的结果，尚不足以证明统计显著性。最终连续摄像头、左右手与动作起止效果仍需独立测量。

完整结果见 `artifacts/ipn/geometry_trial/completed_results.json`，原始逐轮记录、训练源代码快照和 checkpoint 校验值也已归档。对照图由 `experiments/rgb_model/plot_rgb_ablation.py` 直接读取验证原件生成：[验证对照图](artifacts/ipn/figures/rgb_validation_ablation.png)。按照预定的整体验证 macro-F1 导出实验模型到 `models/rgb_experimental/`，模型说明记录了选择依据及局限；该模型不使用关节点，预览入口不发送鼠标输入。

使用 [IPN Hand](https://gibranbenitez.github.io/IPN_Hand/) 官方原始 RGB 帧、`Annot_List.txt` 与 `metadata.csv`，不是 GitHub 中经过处理的 `ipnall.json`。原始列表共 5,649 个片段；固定仓库版本 `2b6972fd08592f949eb561f5c79ee0be708e4bc2` 的 JSON 只有 5,519 个片段，二者不能混用。

- 官方分发的 320×240 RGB 帧共 800,491 张，按其原始时间线使用 1-based、两端包含的片段索引。
- `metadata.csv` 的数量合计 800,505，14 个尾索引在目录中没有对应 JPEG；实际目录含 `desktop.ini`。只统计 JPEG 后，全部标注区间均可匹配，不需要修改动作标签。核查细节见 `artifacts/ipn/summary.json`。
- 官方示例与真实训练图均显示：`G01` 是单指点击，`G02` 是双指点击；同一点击片段包含伸直、弯曲和释放。因此它们是动作片段标签，不能直接作为逐帧的按下状态。
- 新版 IPN HandS 的重采样 640×480 时间线与原始 RGB 帧不同。此次下载的 HandS 标注 ZIP 校验值与固定版本说明不符，已排除出本分支输入；没有使用其关键点或 MediaPipe 预测。

保留全部 14 类（13 种动作＋无手势），避免把双击等含有点击的动作当成负样本。其中 `G01/G02` 计划映射为左／右键；`G08/G09` 为单指／双指双击。其他类别暂保留原始语义，不能将已有客户端的拇指滚动或拖拽能力当作本模型已经学会的动作。

## 划分与输入

保留官方 52 段测试视频；在其余 148 段视频中按命名中的采集者分组留出验证集，seed=42。

| 集合 | 采集者分组 | 视频 | 动作片段 |
| --- | ---: | ---: | ---: |
| 训练 | 30 | 120 | 3,314 |
| 验证 | 7 | 28 | 725 |
| 测试 | 13 | 52 | 1,610 |

分组键由视频名的场景前缀与局部人物编号共同构成；本版本形成 50 组，每组 4 个视频，集合间不交叉。不能只使用局部数字作为全局人物 ID。

每个片段均匀抽取 16 帧，得到 90,211 张唯一抽样图片；短片段允许重复取样。原始全量帧归档保留 SHA-256，但训练只需这些抽样图。时间均匀化针对已标注的整段动作：这是离线动作识别基线，尚不能据此声称在线滑动窗口的延迟、点击成功率或拖拽效果。

## 从零训练的网络与对比

网络实现见 `experiments/legacy_pipeline/rgb_model.py`，所有权重随机初始化，不下载预训练权重。空间部分是四级卷积、GroupNorm、SiLU、深度卷积及全局池化，得到 128 维特征。

| 方案 | 时间信息 | 参数量 |
| --- | --- | ---: |
| `frame` | 仅片段最后一帧 | 168,734 |
| `mean` | 对 16 帧特征取平均 | 168,734 |
| `temporal` | 三层因果时序卷积，膨胀率 1/2/4 | 317,342 |

时序层仅使用当前及过去特征；逐时间点 LayerNorm 避免归一化泄漏未来信息。CNN 特征可以逐帧缓存，后续在线验证无需每次重复计算整个窗口。

这些是通用神经网络结构，不宣称为原创网络算法。对比目的在于检验静态外观、跨帧汇聚与动作顺序分别提供多少帮助。三组使用同一清单、输入尺寸和训练设置：160×160、50 epochs、AdamW、初始学习率 0.001、余弦调度、weight decay 0.0005。类别加权交叉熵应对片段数量不均衡。增强在整个片段内保持一致；水平翻转交换 `G05/G06` 左右挥动标签，单／双指点击类别保持不变。

验证 macro-F1 用于选型，并记录参数量和各类别结果。选型冻结后才运行测试评估，重点另看 `G01/G02` 的混淆。高离线准确率不能代替连续动作测试；后续还需测试无指令误触、动作起止、在线延迟和真实操作，并按需要补按下／释放阶段标注。

## 复现数据准备

需要现有 PyTorch、NumPy、OpenCV 环境；本分支不导入 MediaPipe。下载及清单工具只使用 Python 标准库。

新电脑可在独立 Python 环境中先安装 CPU 版 PyTorch，再安装 `requirements/requirements-rgb.txt`；该依赖文件不含 MediaPipe。仅整图分类训练不调用 YOLO，裁剪缓存及裁剪预览使用 YOLO 定位。服务器 CUDA 环境需使用与 GPU 驱动匹配的 PyTorch 构建。例子：

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/requirements-rgb.txt
```

本轮服务器实际环境为 Python 3.10.20、PyTorch 2.11.0、NumPy 2.2.6、OpenCV 5.0.0.93，记录见 `artifacts/ipn/geometry_trial/runtime.json`；Windows 预览已在 PyTorch 2.11.0（CPU 推理）、OpenCV 4.13.0.92 上通过回放检查。跨平台支持范围与固定实验环境分开记录，不承诺不同环境的逐位一致结果。

```powershell
python experiments/legacy_pipeline/fetch_ipn.py
python experiments/legacy_pipeline/ipn_data.py --output data/ipn_rgb
python experiments/legacy_pipeline/fetch_ipn.py --frames-part 1 2 3 4 5 --extract-to data/ipn_frames
python experiments/legacy_pipeline/ipn_data.py --inventory data/ipn_archives --frames data/ipn_frames --output data/ipn_rgb_ready
python -m unittest discover -s tests -v
```

数据准备和实验目录不会覆盖已有输出。已有文件通过校验后复用；`--offline` 禁止联网。首次下载原始帧归档总计约 9.0 GB（8.37 GiB），另需抽样图片空间。失败下载保留 `.partial`，不会当作完整数据使用。

原始元数据中 187 段视频使用右手、13 段使用左手，分布不均衡。镜像增强提供外观变化，但不等于真实左手效果已验证。新模型的左右手能力需单独测量。

## GPU 正式实验

```bash
python experiments/legacy_pipeline/train_rgb.py train --manifest data/ipn_rgb_ready/clips.jsonl --frames data/ipn_frames \
  --variant temporal --imgsz 160 --epochs 50 --batch 16 --workers 4 --device cuda:0 \
  --output runs/rgb/temporal_seed42
```

在原训练服务器可使用顺序占用一张 GPU 的作业数组，避免同时占用多张卡：

```bash
mkdir -p logs
job=$(sbatch --parsable experiments/rgb_model/train_rgb.slurm)
sbatch --dependency=afterok:$job experiments/rgb_model/evaluate_rgb.slurm
```

如服务器无法直接下载 Google Drive，可在本机运行 `python experiments/pose/package_ipn.py`，将生成的数据包与代码转移到服务器，在项目根目录解压。数据包仅包含抽样 RGB、清单与来源元数据，不放入 Git 仓库。

`experiments/rgb_model/evaluate_rgb.slurm` 先通过 `experiments/rgb_model/select_rgb_model.py` 冻结验证集选型，再分别报告三组的测试结果。单独评估示例：

```bash
python experiments/legacy_pipeline/train_rgb.py evaluate --manifest data/ipn_rgb_ready/clips.jsonl --frames data/ipn_frames \
  --checkpoint runs/rgb/temporal_seed42/best.pt --split test --batch 16 --device cuda:0 \
  --output runs/rgb/temporal_test
```

CPU 可用于流程检查，但完整训练优先使用服务器 GPU。`runs/rgb_pipeline_smoke` 只是在 14 个训练片段和 14 个验证片段上跑一轮、确认保存及加载流程，不是可用模型，不纳入准确率对比，也不参与正式选型。

训练服务器离线时，也可以顺序运行完整实验：

```powershell
python experiments/rgb_model/run_rgb_experiments.py --device cpu --workers 2 --threads 4 --batch 16
```

此入口会跳过参数匹配且已完成的实验，恢复有 `last.pt` 的中断实验；全部训练成功后再冻结验证集选型，随后评估测试集。状态写入 `runs/rgb/experiment_status.json`，各阶段有独立日志。锁文件防止重复启动正在运行的任务，训练源文件发生变化时停止后续阶段，避免混合不同实现的结果。

每轮原子保存模型、优化器、学习率调度器、随机数状态、历史与已选最佳模型。单独恢复可运行原训练命令并加 `--resume`；训练总轮数、batch、清单等关键设置必须一致。中断恢复已经通过“两轮连续训练”与“训练一轮后恢复”的参数一致性检查。跨设备恢复仍需记录设备变化，不能承诺 CPU/GPU 的逐位一致。

## 仅预览的在线入口

`experiments/rgb_model/demo_rgb.py` 可在不导入 MediaPipe、不发送鼠标输入的情况下检查模型输出。它缓存过去的 CNN 特征；时序窗口未填满或置信度不足时显示等待／不确定。

```powershell
python experiments/rgb_model/demo_rgb.py --weights runs/rgb/temporal_seed42/best.pt --camera 0 --events runs/rgb_preview.jsonl
python experiments/rgb_model/demo_rgb.py --weights runs/rgb/temporal_seed42/best.pt --video sample.avi --headless --metrics runs/rgb_video.json
```

裁剪模型必须显式传入匹配的检测权重和裁剪元数据；入口会核对权重、裁剪代码及流程指纹，单帧检测、合并框、填灰、JPEG-95 和缩放与缓存保持一致。含检测框分支的模型会自动缓存同步的几何特征。例子：

```powershell
python experiments/rgb_model/demo_rgb.py --weights models/rgb_experimental/classifier.pt --crop-metadata models/rgb_experimental/crop_manifest.json --detector-weights models/best_416.pt --camera 0
```

仓库附带 `models/rgb_experimental/classifier.pt` 和匹配的裁剪元数据，其他训练 checkpoint、原始图片与训练目录不提交。运行上面的入口可以在新电脑内置摄像头上预览这个实验模型；旧版下载 ZIP 仍属于 MediaPipe 基线。

2026-11-30 已用一个训练片段的 16 张抽样图生成视频，裁剪模型和最终检测框融合模型都实际经过 YOLO、裁剪、CNN/TCN 完成 CPU 回放；这只验证入口能运行，既不是连续摄像头测试，也不是点击准确率评估。55 项检查全部通过，覆盖漏检回退、权重不匹配拒绝、CNN 缓存预测与整段预测一致，以及清空窗口时几何特征同步重置。复核记录见 `artifacts/ipn/geometry_trial/local_validation.json`。

预览默认每 100 ms 采一帧，真实窗口时间与离线均匀抽样仍有差异，因此这里只是联调入口。正式接入左右键之前，需要连续视频误触与动作起止验证；不能将片段分类分数直接当作可用鼠标能力。

## 来源

- Benitez-Garcia 等，IPN Hand，ICPR 2020：[论文](https://arxiv.org/abs/2005.02134)；[官方数据](https://gibranbenitez.github.io/IPN_Hand/)。数据许可 CC-BY-4.0。
- [固定版本 IPN HandS 时间线说明](https://github.com/GibranBenitez/IPN-hand/blob/2b6972fd08592f949eb561f5c79ee0be708e4bc2/README_HandS.md)，用于核查版本，不作为本分支训练标注。
- Bai 等，TCN：[原始论文](https://arxiv.org/abs/1803.01271)。本项目自行实现小型因果卷积模块。
