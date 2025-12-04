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
│   ├── main.py                  # 训练主脚本
│   └── serve.py                 # FastAPI 模型推理服务脚本
├── requirements.txt             # 项目依赖文件 (用于本地开发)
├── deploy_requirements.txt      # Docker 部署专用依赖文件 (不含 PyTorch)
├── Dockerfile                   # Docker 镜像构建文件
├── .dockerignore                # Docker 忽略文件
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
3.  **安装本地开发依赖**:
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

### 4. 模型评估与分析

运行分析脚本，生成详细的分类报告、混淆矩阵图像，并随机抽样展示模型预测结果。

```bash
python -m src.analysis
```

*   **混淆矩阵图片**: `results/confusion_matrix.png`
*   **详细报告和抽样结果**: 将直接打印在终端。

### 5. 本地 FastAPI 服务 (可选)

如果你想在本地启动推理服务并进行测试，请参考详细指南：[FastAPI 服务使用与测试指南](docs/FastAPI_Guide.md)。

### 6. Docker 部署 (推荐)

如果你想将模型服务打包为 Docker 镜像并部署，请参考详细指南：[Docker 部署指南](docs/Docker_Deployment.md)。

## ✨ 核心亮点

*   **模块化代码**: `src` 目录下的代码按功能划分，易于理解、维护和扩展。
*   **离线友好**: 支持通过镜像站下载模型和数据集，且评估指标采用本地实现，避免网络依赖。
*   **全面评估**: 提供量化指标、混淆矩阵可视化和随机样本预测对比，提供多维度模型洞察。
*   **最佳实践**: 遵循 Hugging Face `Trainer` API 的最佳实践进行微调。
*   **可部署性**: 提供基于 FastAPI 的模型服务接口和 Dockerfile，方便容器化部署。
