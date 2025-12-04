# 🐳 Docker 部署指南

本文档指导你如何将情感分类服务打包为 Docker 镜像，并在支持 GPU 的环境中运行。

## 1. 准备工作

确保你的部署机器上已安装：
*   [Docker Engine](https://docs.docker.com/engine/install/)
*   [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) (如果需要 GPU 加速)

确保你的项目目录结构包含：
*   `Dockerfile`
*   `deploy_requirements.txt`
*   `src/` 代码
*   `results/final_model/` (训练好的模型文件)

## 2. 构建镜像 (Build)

在项目根目录下运行以下命令。我们将镜像命名为 `bert-sentiment-service`。

```bash
docker build -t bert-sentiment-service:v1 .
```

*构建过程可能需要几分钟，因为需要下载 PyTorch 基础镜像。*

## 3. 运行容器 (Run)

### 方式 A: 使用 CPU 运行 (简单测试)
即使镜像是基于 CUDA 的，也可以在没有 GPU 的机器上运行（只是不能加速）。

```bash
# -p 8000:8000 : 映射端口
# -v $(pwd)/results/final_model:/app/model/final_model : 挂载本地模型到容器内部
docker run -d \
  --name sentiment-api \
  -p 8000:8000 \
  -v $(pwd)/results/final_model:/app/model/final_model \
  bert-sentiment-service:v1
```

### 方式 B: 使用 GPU 运行 (生产环境推荐) 🚀
需要添加 `--gpus all` 参数。

```bash
docker run -d \
  --name sentiment-api-gpu \
  --gpus all \
  -p 8000:8000 \
  -v $(pwd)/results/final_model:/app/model/final_model \
  bert-sentiment-service:v1
```

## 4. 验证服务

容器启动后，可以通过以下方式验证：

**查看日志:**
```bash
docker logs -f sentiment-api
```
*你应该看到 "Uvicorn running on..." 和 "Model moved to GPU" (如果是 GPU 模式)。*

**发送测试请求:**
```bash
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "Docker makes deployment so easy!"}'
```

## 5. 推送到 Docker Hub

如果你想分享你的镜像：

**登录1. Docker Hub**:

```bash
docker login
```

**2.标记镜像**:

假设你的 Docker Hub 用户名是 `junfengpan`。
    
```bash
docker tag bert-sentiment-service:v1 junfengpan/bert-sentiment-service:v1
```

**3.推送镜像**:

```bash
docker push junfengpan/bert-sentiment-service:v1
```

现在，任何人在任何机器上都可以通过 `docker run junfengpan/bert-sentiment-service:v1` 来拉取并运行你的服务了！
