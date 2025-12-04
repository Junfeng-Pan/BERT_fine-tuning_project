import os
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict

# 模型和分词器加载路径（在容器内挂载的路径）
# 这是模型和分词器文件所在的目录，例如 /app/model/final_model
MODEL_DIR = os.getenv("MODEL_DIR", "/app/model/final_model") 

app = FastAPI()

# 全局变量，在应用启动时加载模型和分词器
model = None
tokenizer = None
label_map = {0: "Negative", 1: "Positive"} # 假设0是负面，1是正面

class PredictionRequest(BaseModel):
    text: str

class PredictionResponse(BaseModel):
    label: str
    score: float
    probabilities: Dict[str, float]

@app.on_event("startup")
async def load_model():
    """
    在 FastAPI 应用启动时加载模型和分词器。
    """
    global model, tokenizer
    if not os.path.exists(MODEL_DIR):
        raise RuntimeError(f"Model directory not found at {MODEL_DIR}. "
                           "Please ensure the model is mounted correctly.")
    
    print(f"Loading model and tokenizer from {MODEL_DIR}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    
    # 将模型移动到 GPU (如果可用)
    if torch.cuda.is_available():
        model.to("cuda")
        print("Model moved to GPU.")
    else:
        print("Running model on CPU.")
    
    model.eval() # 设置为评估模式

@app.post("/predict", response_model=PredictionResponse)
async def predict_sentiment(request: PredictionRequest):
    """
    接收文本输入，返回情感预测结果。
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model or tokenizer not loaded yet.")

    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        padding=True, # 对于单条推理，padding=True 确保输入格式正确
        max_length=512
    )
    
    # 将输入数据移动到模型所在的设备
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    probabilities = torch.softmax(logits, dim=-1)[0]
    
    # 获取预测标签和分数
    predicted_class_id = torch.argmax(probabilities).item()
    predicted_label = label_map[predicted_class_id]
    predicted_score = probabilities[predicted_class_id].item()

    # 构建所有类别的概率字典
    all_probabilities = {label_map[i]: prob.item() for i, prob in enumerate(probabilities)}

    return PredictionResponse(
        label=predicted_label,
        score=predicted_score,
        probabilities=all_probabilities
    )

@app.get("/health")
async def health_check():
    """
    健康检查端点。
    """
    return {"status": "ok", "model_loaded": model is not None}

if __name__ == "__main__":
    import uvicorn
    # 为了在本地测试方便，可以设置一个默认的 MODEL_DIR
    # 如果 MODEL_DIR 环境变量没有设置，它会使用 /app/model/final_model
    # 但在本地测试时，你可能需要指向实际的模型路径
    
    # 示例: 如果在本地运行，且模型在 project_root/results/final_model
    # 可以通过设置环境变量来测试: export MODEL_DIR=./results/final_model
    # 或直接修改这里的默认值进行本地调试
    
    print(f"Starting API with MODEL_DIR: {MODEL_DIR}")
    uvicorn.run(app, host="0.0.0.0", port=8000)
