# 手部骨架与点击数据集核对 · 2026-12-01

本轮使用 Exa 检索 43 条结果，按官方 MediaPipe 原训练集、独立关节标注、动态点击动作三个方向核对原作者资料。候选清单与限制见 `catalog.json`。没有启动训练；上一轮扩充的 23,040 张 IPN 图片尚未用于新模型训练。

## MediaPipe 原始训练数据

Google 官方文档描述约 30K 真实图片和合成手部数据，但没有找到对应完整训练数据的官方公开下载。维护者在 [issue 284](https://github.com/google-ai-edge/mediapipe/issues/284) 说明真实标注数据因隐私不能发布，在 [issue 851](https://github.com/google-ai-edge/mediapipe/issues/851) 说明当时合成数据受所用 3D 模型授权限制不能发布。这些限制答复来自历史版本，不能推断任何后续版本的精确训练构成。

[当前官方说明](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)和[原始论文](https://arxiv.org/abs/2006.10214)。Ultralytics Hand Keypoints 则是 MediaPipe 自动伪标注的数据，不是 Google 的原训练集，也不是独立人工关节真值。

## 优先级

1. **FreiHAND**：优先补充独立关节监督。官方 v2 有 32,560 个原始训练样本，每个四种图像版本，合计 130,240 张训练图；不是 13 万个独立手势。标注通过多视角、人工参与和模型拟合流程生成，不是逐点全人工标注，也不是 MediaPipe 预测。官方训练 ZIP 已验证可访问，3,881,833,583 字节。适合先训练关节定位，再混合 IPN 做场景适配；没有鼠标动作标签。
2. **COCO-WholeBody Hand**：复杂背景和不同手部尺寸，包含经人工修正的 21 点手标注；有助于检查整图手部定位的泛化。图像和标注分别获取，需遵循原作者条款。
3. **RHD**：41,258 个训练样本、2,728 个测试样本，合成 RGB、21 点二维／三维坐标。适合补姿态变化，不能假定只用合成数据就能适应摄像头。
4. **InterHand2.6M**：大量单手／双手和三维标注，可优先筛单手及 H 标注子集；5 fps 全量图片约 80 GB，不建议第一步全量下载。
5. **OneHand10K**：约万张真实图像，人工标注掩码和关节；作者页面要求邮件申请并抄送导师，尚未申请或发送邮件。
6. **NVGesture**：原论文明确有单指点击，25 类、1,532 段动态动作，包含正面 RGB。适合核对动作时序；没有证据表明它直接提供用户定义的“双指共同弯曲右键”标签。

这些适合程度是依据标注来源、数据模态、可获取性与当前场景的工程判断，不是本项目实测的准确率排名。集成前须统一关节顺序、相机投影和有效点定义；FreiHAND 的四版本须按原样本成组，遵循官方划分，不能将版本随机分到训练／验证后声称独立泛化。

## 已实际抽查 FreiHAND

`inspect_freihand.py` 从官方 ZIP 使用 HTTP Range 获取目录、官方相机参数／三维关节与 12 张训练图。总读取 36,019,744 字节，没有下载完整训练 ZIP。ZIP 成员 CRC 由 `zipfile` 检查，未计算整份压缩包校验值。

原图与官方投影标注在本机：

```text
D:\Code\dl\final_lab\gesture_mouse\data\dataset_candidates\freihand_preview_20261201\
  official_samples.jpg
  sample_annotations.json
  rgb/
  download_audit.json
```

预览含抓握、手指弯曲、旋转和物体遮挡；有独立关节监督，但不能当作“点击动作”序列。样本图和标注保留本地，不随仓库分发。引用：Christian Zimmermann 等，*FreiHAND: A Dataset for Markerless Capture of Hand Pose and Shape from Single RGB Images*，ICCV 2019；遵循原作者研究用途、非商业条款。

当前单指动作指标仍为旧 YOLO＋TCN 的 F1 42.86%（28 段验证片段识别正确 12 段），MediaPipe XYZ＋同类 TCN 为 61.54%。因此定位监督和动作时序都值得改善，新数据不构成已经提升的证据。
