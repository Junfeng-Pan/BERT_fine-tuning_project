# 使用官方 PyTorch GPU 运行时镜像
# 包含: Python, PyTorch, CUDA, cuDNN
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

# 设置工作目录
WORKDIR /app

# 防止 Python 生成 .pyc 文件，并设置缓冲区输出
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 1. 先复制依赖文件并安装 (利用 Docker 缓存层)
COPY deploy_requirements.txt .
# 升级 pip 并安装依赖
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r deploy_requirements.txt

# 2. 复制源代码
COPY src/ ./src/

# 设置环境变量 (模型默认挂载路径)
ENV MODEL_DIR="/app/model/final_model"

# 暴露端口
EXPOSE 8000

# 启动服务
# 使用 uvicorn 启动，监听所有 IP
CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]
