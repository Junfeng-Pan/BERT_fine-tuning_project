# 🚀 FastAPI 服务使用与测试指南

本文档旨在帮助初学者理解如何启动、访问和测试我们构建的情感分类推理服务。

## 1. 服务简介

我们使用 **FastAPI** 构建了一个轻量级的 Web 服务。它的核心功能是加载我们微调好的 BERT 模型，接收用户发送的文本，并返回情感分类结果（Positive/Negative）及其置信度。

代码位置: `src/serve.py`

---

## 2. 启动服务

在启动服务之前，我们需要告诉程序**模型文件在哪里**。这是通过环境变量 `MODEL_DIR` 来配置的。

### 步骤一：确认模型路径
确保你已经完成了模型训练，并且模型文件保存在 `results/final_model` 目录下。

### 步骤二：启动服务命令
在项目根目录下，打开终端，运行以下命令：

```bash
# 1. 设置环境变量 (指向你的模型绝对路径或相对路径)
export MODEL_DIR=$(pwd)/results/final_model

# 2. 启动 FastAPI 服务
# --reload 参数意味着如果你修改了代码，服务会自动重启 (开发模式)
uvicorn src.serve:app --host 0.0.0.0 --port 8000 --reload
```

**成功启动的标志**：
你会看到类似以下的输出：
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
...
Loading model and tokenizer from .../results/final_model...
Model moved to GPU. (或者 Running model on CPU)
```

---

## 3. 访问与测试服务

服务启动后，有三种方式可以与它交互。

### 方式一：使用 Swagger UI (最推荐 🌟)
FastAPI 自带了一个非常强大的可视化文档界面。

1.  打开浏览器，访问: **[http://localhost:8000/docs](http://localhost:8000/docs)** (如果是服务器，请替换 `localhost` 为服务器 IP)。
2.  你会看到 `POST /predict` 和 `GET /health` 接口。
3.  点击 `POST /predict` -> `Try it out`。
4.  在 Request body 中输入 JSON：
    ```json
    {
      "text": "This movie is amazing!"
    }
    ```
5.  点击蓝色的 **Execute** 按钮。
6.  查看下方的 **Response body**，你将看到预测结果。

### 方式二：使用 curl 命令
在另一个终端窗口中，你可以发送 HTTP 请求：

**测试正向评论:**
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "I really loved this movie!"}'
```

**测试负向评论:**
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "Total waste of time."}'
```

### 方式三：使用 Python 脚本
你可以编写一个简单的 Python 脚本来调用服务：

```python
import requests

url = "http://127.0.0.1:8000/predict"
data = {"text": "The acting was superb!"}

response = requests.post(url, json=data)
print(response.json())
```

---

## 4. 自动化测试详解

我们在 `tests/test_serve.py` 中编写了自动化测试脚本。这确保了每次修改代码后，核心功能依然正常。

### 运行测试
```bash
pytest tests/test_serve.py
```

### 测试原理解析
我们的测试脚本使用了 `TestClient`，它可以在不启动真实服务器的情况下模拟 HTTP 请求。

1.  **环境模拟**: 测试脚本首先设置 `os.environ["MODEL_DIR"]` 指向本地模型，模拟真实运行环境。
2.  **上下文管理**: 使用 `with TestClient(app) as client:` 激活应用生命周期（触发 startup 事件来加载模型）。
3.  **断言 (Assert)**:
    *   `assert response.status_code == 200`: 检查服务是否成功响应。
    *   `assert data["label"] == "Positive"`: 检查模型预测是否符合预期。

**测试结果示例**:
```
tests/test_serve.py .... [100%]
4 passed in 10.94s
```
这表示所有 4 个测试用例（健康检查、正向预测、负向预测、错误处理）全部通过。

---

## 5. 常见问题 (FAQ)

**Q: 启动时报错 `RuntimeError: Model directory not found`？**
A: 这说明 `MODEL_DIR` 环境变量没有设置正确，或者该路径下没有模型文件。请检查 `export MODEL_DIR=...` 命令中的路径是否真实存在。

**Q: 可以在没有 GPU 的机器上运行吗？**
A: 可以。代码会自动检测 (`torch.cuda.is_available()`)。如果没有 GPU，它会自动切换到 CPU 模式运行，只是推理速度会稍慢一些。

**Q: 如何停止服务？**
A: 在启动服务的终端窗口，按 `Ctrl + C` 即可停止。
