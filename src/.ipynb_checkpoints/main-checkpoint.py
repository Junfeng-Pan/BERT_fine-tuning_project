import os
from transformers import Trainer, TrainingArguments, DataCollatorWithPadding
from src.config.config import config
from src.data.dataset import DataProcessor
from src.model.bert_classifier import get_model
from src.utils.metrics import compute_metrics

def train():
    # 1. 准备数据
    print("正在处理数据...")
    processor = DataProcessor()
    tokenized_datasets, tokenizer = processor.process()
    
    # 2. 准备数据整理器 (动态填充)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # 3. 准备模型
    print("正在加载模型...")
    model = get_model()
    
    # 4. 配置训练参数
    training_args = TrainingArguments(
        output_dir=config.output_dir,
        evaluation_strategy=config.evaluation_strategy,
        save_strategy=config.save_strategy,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size,
        num_train_epochs=config.num_train_epochs,
        weight_decay=0.01,
        load_best_model_at_end=config.load_best_model_at_end,
        metric_for_best_model=config.metric_for_best_model,
        logging_dir=os.path.join(config.output_dir, "logs"),
        logging_steps=50,
        seed=config.seed,
    )
    
    # 5. 初始化 Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets["train"],
        eval_dataset=tokenized_datasets["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    # 6. 开始训练
    print("开始训练...")
    trainer.train()
    
    # 7. 最终评估
    print("在测试集上评估...")
    test_results = trainer.evaluate(tokenized_datasets["test"])
    print(f"Test Results: {test_results}")
    
    # 8. 保存最终模型
    final_save_path = os.path.join(config.output_dir, "final_model")
    trainer.save_model(final_save_path)
    print(f"模型已保存至: {final_save_path}")

if __name__ == "__main__":
    train()
