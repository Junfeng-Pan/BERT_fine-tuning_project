import os
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments, DataCollatorWithPadding
from src.config.config import config
from src.data.dataset import DataProcessor

def plot_confusion_matrix(y_true, y_pred, save_path):
    """绘制并保存混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'], 
                yticklabels=['Negative', 'Positive'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.savefig(save_path)
    print(f"混淆矩阵已保存至: {save_path}")

def show_random_samples(test_dataset, tokenizer, preds, labels, num_samples=5):
    """随机展示样本预测结果"""
    print("\n" + "="*50)
    print(f"🔍 随机抽样分析 ({num_samples} 个样本)")
    print("="*50)
    
    indices = random.sample(range(len(test_dataset)), num_samples)
    label_map = {0: "Negative", 1: "Positive"}
    
    for idx in indices:
        item = test_dataset[idx]
        input_ids = item['input_ids']
        
        # 解码文本 (跳过特殊 token [CLS], [SEP], [PAD])
        text = tokenizer.decode(input_ids, skip_special_tokens=True)
        
        true_label = label_map[labels[idx]]
        pred_label = label_map[preds[idx]]
        
        status = "✅ 正确" if true_label == pred_label else "❌ 错误"
        
        print(f"\n[样本 ID: {idx}] {status}")
        print(f"📝 文本 (前200字符): {text[:200]}...")
        print(f"🏷️ 真实标签: {true_label}")
        print(f"🤖 预测标签: {pred_label}")

def run_analysis():
    # 1. 路径准备
    model_path = os.path.join(config.output_dir, "final_model")
    if not os.path.exists(model_path):
        print(f"错误: 找不到模型文件 {model_path}，请先运行训练脚本。")
        return

    # 2. 加载数据和分词器
    print("正在加载测试数据...")
    processor = DataProcessor()
    tokenized_datasets, tokenizer = processor.process()
    test_dataset = tokenized_datasets["test"]

    # 3. 加载训练好的模型
    print(f"正在从 {model_path} 加载模型...")
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    
    # 4. 使用 Trainer 进行批量推理 (使用 GPU 加速)
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        per_device_eval_batch_size=config.batch_size * 2, # 推理时 batch size 可以大一点
        report_to="none" # 不产生日志
    )
    
    # 准备 data_collator
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = Trainer(model=model, args=training_args, data_collator=data_collator)
    
    print("正在进行推理...")
    predictions = trainer.predict(test_dataset)
    
    # 获取预测结果 (logits -> argmax)
    preds = np.argmax(predictions.predictions, axis=1)
    labels = predictions.label_ids

    # 5. 生成分类报告
    print("\n📊 分类评估报告:")
    print(classification_report(labels, preds, target_names=['Negative', 'Positive']))

    # 6. 绘制混淆矩阵
    cm_path = os.path.join(config.output_dir, "confusion_matrix.png")
    plot_confusion_matrix(labels, preds, cm_path)

    # 7. 随机抽样展示
    show_random_samples(test_dataset, tokenizer, preds, labels)

if __name__ == "__main__":
    run_analysis()
