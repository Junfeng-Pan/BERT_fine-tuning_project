import os
from dataclasses import dataclass

@dataclass
class Config:
    # 路径配置
    project_root: str = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../"))
    raw_model_path: str = os.path.join(project_root, "raw_model/bert-base-uncased")
    dataset_path: str = os.path.join(project_root, "datasets/imdb")
    output_dir: str = os.path.join(project_root, "results")
    
    # 数据处理配置
    max_length: int = 512
    
    # 训练配置
    num_labels: int = 2
    num_train_epochs: int = 3
    batch_size: int = 32  # 根据显存调整
    learning_rate: float = 2e-5
    seed: int = 42
    
    # 评估配置
    eval_strategy: str = "epoch"
    save_strategy: str = "epoch"
    load_best_model_at_end: bool = True
    metric_for_best_model: str = "accuracy"
    
config = Config()
