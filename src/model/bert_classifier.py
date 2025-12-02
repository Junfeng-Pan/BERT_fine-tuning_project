from transformers import AutoModelForSequenceClassification
from src.config.config import config

def get_model():
    """加载模型"""
    model = AutoModelForSequenceClassification.from_pretrained(
        config.raw_model_path,
        num_labels=config.num_labels
    )
    return model
