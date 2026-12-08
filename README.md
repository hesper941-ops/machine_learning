# 多模态意图与场景识别

以 PyTorch Perceiver 为主干，融合手势、语音、文本、IMU 和场景视觉特征，输出意图、场景及联合类别。模型包含门控融合与可学习的缺失模态标记，实验脚本支持模态缺失、特征噪声和消融对比。

## 数据与模型

```text
视频 / 音频 / 文本 / IMU → 时序对齐与特征缓存 → Perceiver 编码与门控融合
                                           → 意图分类、场景分类、联合分类
```

仓库提供训练和评估入口。评估脚本可生成分类报告、混淆矩阵或逐样本预测，具体输出随评估入口而定。完整评估依赖外部原始数据、特征缓存和相应模型权重。

## 训练与评估

在 Python 环境中准备 PyTorch、NumPy、pandas 和 scikit-learn。需要重新抽取特征时，按 [特征提取模块](code/e2e_feature_pipeline.py) 和 [数据配置](code/e2e_config.py) 安装各模态依赖并准备数据目录。以下命令从仓库根目录运行，将路径替换为本机的数据、缓存及输出目录。

```bash
python code/train_missing.py --data-root /path/to/data --cache-dir /path/to/cache \
  --output-dir runs --audio-in-anchor --audio-refine
python code/test_missing.py --data-root /path/to/data --cache-dir /path/to/cache \
  --checkpoint /path/to/best_model.pt
```

评估时使用训练生成的 `best_model.pt`，并保持特征缓存与所选实验条件一致。标准训练入口为 [train.py](code/train.py)，优化模型和缺失模态评估分别见 [e2e_models_missing.py](code/e2e_models_missing.py) 和 [test_missing.py](code/test_missing.py)。

## 代码结构

本项目按开发阶段分为三类代码：

- **端到端重构前**：早期的特征提取脚本与初版训练测试/融合代码。
- **端到端重构后**：完成端到端（e2e）重构后的主干代码。
- **优化端到端模型**：在端到端主干上做鲁棒性优化（模态缺失、噪声）的代码与实验脚本。



---

## code/ 目录

### 端到端重构前

| 文件 | 说明 |
| --- | --- |
| `feature_extraction/ASR.py` | 用 Whisper 做语音转录，结合拼音处理与 SentenceTransformer 生成文本嵌入特征。 |
| `feature_extraction/get_timestamp.py` | 用 WebRTC VAD 与 RMS 能量滤波检测语音/动作片段，生成时间戳用于多模态对齐。 |
| `feature_extraction/imu.py` | 从 IMU CSV 计算姿态（欧拉角）与动力学（速度、加速度），并与手势时间戳对齐采样。 |
| `feature_extraction/mfcc.py` | 提取 39 维 MFCC 音频特征（梅尔系数 + 一/二阶差分），与手势时间戳同步采样。 |
| `feature_extraction/strong_gesture2.0.py` | 从鱼眼视频按时间戳检测手部，裁剪 224×224 ROI 并用 CLIP 编码生成手势特征。 |
| `baseline_real_scene.py` | 初版 Perceiver-IO 基线模型，含真实场景模态的多模态意图/场景识别。 |
| `train_and_test.py` | 初版特征融合与训练测试逻辑（gesture+text+scene 锚点，audio/imu 残差辅助）。 |

### 端到端重构后

| 文件 | 说明 |
| --- | --- |
| `e2e_config.py` | 端到端流程的配置类与超参（模型尺寸、数据路径、训练参数），支持环境变量覆盖。 |
| `e2e_dataset.py` | 构建按视频切分样本的多模态数据集，负责元数据构建与特征提取调度。 |
| `e2e_feature_pipeline.py` | 特征提取管道，按需从原始数据（视频、音频、IMU、文本）抽取并缓存多模态特征。 |
| `e2e_models.py` | 端到端多模态 Perceiver 模型（门控融合 + 多任务头），联合做意图与场景识别。 |
| `e2e_utils.py` | 通用工具：随机种子、目录管理、JSON/pickle 序列化、指标计算等。 |
| `train.py` | 端到端训练主流程：数据加载、特征缩放、多任务损失、早停、结果保存。 |
| `test.py` | 加载模型在测试集评估，输出分类报告、混淆矩阵与逐样本预测 CSV。 |
| `real_scene_utils.py` | 从鱼眼视频按时间戳提取场景帧，用 ViT 编码生成场景特征并缓存（重构时修改）。 |

### 优化端到端模型

| 文件 | 说明 |
| --- | --- |
| `e2e_missing_common.py` | 优化模型的公共工具：识别每个样本缺了哪些模态，为缺失模态的处理提供支持。 |
| `e2e_models_missing.py` | 优化后的模型结构：在端到端模型上加入三项改进——用可学习的"缺失标记"显式表示缺失模态、让 audio 与 text 平权参与融合、给 audio 增加专属强化通路。 |
| `train_missing.py` | 优化模型的训练脚本：在带模态缺失的数据上训练，支持通过 `--audio-in-anchor`/`--audio-refine`/`--no-missing-token` 等开关切换各项优化。 |
| `test_missing.py` | 优化模型的测试脚本：在带模态缺失的数据上评估模型，并按不同缺失组合分别统计精度。 |

---

## scripts/ 目录

### 数据构造与实验驱动

| 文件 | 说明 |
| --- | --- |
| `make_random_missing_cache.py` | 将缓存样本随机标记为缺失 1 个或 2 个模态（按用户均衡），生成缺失 manifest。 |
| `make_noise_cache.py` | 对指定模态特征加入高斯噪声。 |
| `run_random_missing_all.sh` | baseline 模型在随机缺失模态数据下的实验脚本（缺 1/缺 2 逐条件训练测试）。 |
| `run_missing_token_all.sh` | **优化端到端模型（V2-full）的主运行脚本**：对随机缺 1/缺 2 模态条件，逐条执行 复制缓存 → 扰动(`make_random_missing_cache.py`) → 训练(`train_missing.py`) → 测试(`test_missing.py`) → 汇总(`summarize_missing_token_results.py`)；通过 `AUDIO_IN_ANCHOR`/`AUDIO_REFINE`/`USE_MISSING_TOKEN` 等环境变量开启各项优化。运行命令：`SCALER=all AUDIO_IN_ANCHOR=1 AUDIO_REFINE=1 USE_MISSING_TOKEN=1 bash scripts/run_missing_token_all.sh`。 |
| `run_noise_all.sh` | baseline 模型在加噪数据下的鲁棒性实验。 |
| `run_noise_v2_all.sh` | 优化模型在加噪数据下的鲁棒性实验。 |
| `run_v2full_clean.sh` | 优化模型在干净数据下的标准训练测试。 |

### 运行时测量

| 文件 | 说明 |
| --- | --- |
| `measure_e2e_runtime.py` | 测量从原始数据到分类标签的端到端 wall-clock 耗时（强制绕过缓存），由 `run_e2e_runtime.sh` 驱动。 |
| `run_e2e_runtime.sh` | 驱动 `measure_e2e_runtime.py` 的 shell 脚本（管理空目录、强制缓存 miss）。 |


### 结果诊断与汇总

| 文件 | 说明 |
| --- | --- |
| `summarize_missing_token_results.py` | 将缺失实验预测结果按缺失模态组合分组，统计各组 Joint/Intent/Scene 精度。 |
| `summarize_noise_full_metrics.py` | 从多个加噪实验 test.log 汇总 Joint/Intent/Scene 的 accuracy 与 F1 到 CSV。 |
| `summarize_noise_worst_classes.py` | 从加噪实验 test.log 提取每条件下 Joint 任务表现最差的类别及指标。 |
