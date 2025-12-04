import os
import sys
import pytest
from fastapi.testclient import TestClient

# 确保 src 目录在 sys.path 中，这样才能导入 src.serve
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))

# 在导入 app 之前设置环境变量
# 指向本地训练好的模型路径
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
model_path = os.path.join(project_root, "results/final_model")

if not os.path.exists(model_path):
    pytest.skip(f"Model not found at {model_path}. Skipping tests.", allow_module_level=True)

os.environ["MODEL_DIR"] = model_path

from src.serve import app

def test_health_check():
    """测试健康检查接口"""
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "model_loaded": True}

def test_predict_positive():
    """测试正向情感预测"""
    with TestClient(app) as client:
        payload = {"text": "This movie is absolutely amazing and fantastic!"}
        response = client.post("/predict", json=payload)
        
        assert response.status_code == 200
        data = response.json()
        
        assert "label" in data
        assert "score" in data
        assert "probabilities" in data
        
        # 我们预期这个评论是 Positive
        assert data["label"] == "Positive"
        assert data["probabilities"]["Positive"] > 0.5

def test_predict_negative():
    """测试负向情感预测"""
    with TestClient(app) as client:
        payload = {"text": "This is the worst film I have ever seen. Terrible acting."}
        response = client.post("/predict", json=payload)
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["label"] == "Negative"
        assert data["probabilities"]["Negative"] > 0.5

def test_empty_request():
    """测试格式错误的请求"""
    with TestClient(app) as client:
        response = client.post("/predict", json={}) # 缺少 text 字段
        assert response.status_code == 422 # Unprocessable Entity
