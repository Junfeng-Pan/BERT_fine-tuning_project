# 基于 BERT 的 IMDB 情感分类微调实践

## 🎯 任务目标与成果

本项目旨在通过实践掌握 Hugging Face 生态系统中的深度学习模型微调技术，并成功构建一个情感分类模型，在 IMDB 电影评论情感分类任务上达到较高的准确率（目标：**准确率 > 90%**）。

**实际成果：**
*   在测试集上获得了 **94% 的准确率**，成功达成并超越了项目目标。
*   模型在正负样本分类上表现均衡，Precision 和 Recall 均在 0.93 - 0.95 之间。

## 🛠️ 使用的技术栈

*   **模型**: `bert-base-uncased` (Hugging Face Transformers)
*   **数据集**: `imdb` 电影评论情感分类数据集
*   **库/框架**:
    *   `transformers`: 提供模型、分词器和 `Trainer` API
    *   `datasets`: 加载和处理大规模数据集
    *   `torch`: 深度学习框架
    *   `scikit-learn`: 用于计算分类报告和混淆矩阵
    *   `matplotlib`, `seaborn`: 用于可视化混淆矩阵
*   **开发环境**: Python 3.x, GPU (推荐)

## 📁 项目结构

```
.
├── docs/                        # 学习任务文档
├── raw_model/                   # 下载的原始 BERT 模型权重文件
│   └── bert-base-uncased/
├── datasets/                    # 下载的 IMDB 数据集文件
│   └── imdb/
├── results/                     # 训练结果、日志和最终模型保存目录
│   ├── logs/                    # TensorBoard 日志
│   ├── final_model/             # 最终微调好的模型
│   └── confusion_matrix.png     # 评估生成的混淆矩阵图
├── src/                         # 源代码目录
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── config.py            # 配置管理 (路径、超参数)
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py           # 数据加载与预处理
│   ├── model/
│   │   ├── __init__.py
│   │   └── bert_classifier.py   # 模型加载
│   ├── utils/
│   │   ├── __init__.py
│   │   └── metrics.py           # 评估指标计算
│   ├── analysis.py              # 模型评估与可视化分析脚本
│   └── main.py                  # 训练主脚本
├── requirements.txt             # 项目依赖文件
└── README.md                    # 本文档
```

## 🚀 使用指南

### 1. 环境准备

1.  **克隆项目** (如果这是你的本地仓库):
    ```bash
    git clone https://github.com/Junfeng-Pan/BERT_fine-tuning_project.git
    cd BERT_fine-tuning_project
    ```
2.  **创建并激活虚拟环境** (推荐):
    ```bash
    python -m venv venv
    source venv/bin/activate  # Linux/macOS
    # .\venv\Scripts\activate  # Windows
    ```
3.  **安装依赖**:
    ```bash
    pip install -r requirements.txt
    ```

### 2. 数据与模型下载

由于服务器环境可能无法直接访问 Hugging Face 官网，本项目采用了镜像站 `https://hf-mirror.com` 并使用 `huggingface-cli` 工具进行下载。

1.  **创建存储目录**:
    ```bash
    mkdir -p raw_model datasets
    ```
2.  **下载 `bert-base-uncased` 模型**:
    ```bash
    HF_ENDPOINT=https://hf-mirror.com huggingface-cli download --resume-download bert-base-uncased --local-dir raw_model/bert-base-uncased
    ```
3.  **下载 `imdb` 数据集**:
    ```bash
    HF_ENDPOINT=https://hf-mirror.com huggingface-cli download --resume-download --repo-type dataset imdb --local-dir datasets/imdb
    ```

### 3. 模型训练

运行主训练脚本。训练过程中的日志将输出到 `results/logs` 目录，供 TensorBoard 查看。

```bash
python -m src.main
```

### 4. 评估与分析

运行分析脚本，生成详细的分类报告、混淆矩阵图像，并随机抽样展示模型预测结果。

```bash
python -m src.analysis
```

*   **混淆矩阵图片**: `results/confusion_matrix.png`
*   **详细报告和抽样结果**: 将直接打印在终端。

### 5. TensorBoard 监控 (可选)

在模型训练过程中，可以通过 TensorBoard 实时监控训练进度和指标变化。

1.  **启动 TensorBoard**:
    ```bash
    tensorboard --logdir /autodl-fs/data/finetune_learning/results/logs --port 6006
    ```
    *请注意：`--logdir` 参数后应替换为你的项目绝对路径下的 `results/logs` 目录。*

2.  **访问**: 在浏览器中打开 `http://localhost:6006` (或你服务器对应的 IP 地址和端口)。

## ✨ 核心亮点

*   **模块化代码**: `src` 目录下的代码按功能划分，易于理解、维护和扩展。
*   **离线友好**: 支持通过镜像站下载模型和数据集，且评估指标采用本地实现，避免网络依赖。
*   **全面评估**: 不仅提供量化指标，还包含混淆矩阵可视化和随机样本预测对比，提供多维度模型洞察。
*   **最佳实践**: 遵循 Hugging Face `Trainer` API 的最佳实践进行微调。
