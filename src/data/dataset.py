from datasets import load_dataset, DatasetDict
from transformers import AutoTokenizer
from src.config.config import config
import os

class DataProcessor:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(config.raw_model_path)

    def load_data(self) -> DatasetDict:
        """加载本地 IMDB 数据集"""
        # 指向包含 parquet 文件的目录
        data_path = config.dataset_path
        if not os.path.exists(data_path):
             raise FileNotFoundError(f"Dataset not found at {data_path}")

        # 使用 'parquet' 方式加载，因为我们看到目录下是 parquet 文件
        # 指定 data_files 映射
        data_files = {
            "train": os.path.join(data_path, "plain_text/train-00000-of-00001.parquet"),
            "test": os.path.join(data_path, "plain_text/test-00000-of-00001.parquet"),
            # 暂时忽略 unsupervised
        }
        
        dataset = load_dataset("parquet", data_files=data_files)
        
        # IMDB 数据集通常需要从 train 中划分出 validation 集
        # 这里简单起见，如果需要验证集，可以 split train
        # 为了严格遵循任务文档，我们主要关注 train 和 test
        # 如果需要验证集监控 best model，我们通常将 train 拆分
        split_dataset = dataset["train"].train_test_split(test_size=0.1, seed=config.seed)
        dataset["train"] = split_dataset["train"]
        dataset["validation"] = split_dataset["test"] # 使用 10% 训练集作为验证集
        
        return dataset

    def preprocess_function(self, examples):
        """分词处理函数"""
        return self.tokenizer(
            examples["text"],
            truncation=True,
            max_length=config.max_length,
            padding=False # 使用动态填充 (DataCollator)，这里先不填充
        )

    def process(self):
        """执行完整的数据处理流程"""
        dataset = self.load_data()
        
        tokenized_datasets = dataset.map(
            self.preprocess_function,
            batched=True,
            remove_columns=["text"] # 移除原始文本列
        )
        
        # 确保标签列名为 labels (HF Trainer 默认要求)
        if "label" in tokenized_datasets["train"].column_names:
             tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
             
        tokenized_datasets.set_format("torch")
        return tokenized_datasets, self.tokenizer

if __name__ == "__main__":
    # 简单的测试代码
    processor = DataProcessor()
    data, tokenizer = processor.process()
    print(data)
    print(f"Train set size: {len(data['train'])}")
    print(f"Validation set size: {len(data['validation'])}")
    print(f"Test set size: {len(data['test'])}")
