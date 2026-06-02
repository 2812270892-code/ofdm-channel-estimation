"""OFDM 系统参数管理 — 单一职责：加载、存储、派生系统参数"""

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import yaml


@dataclass
class OFDMParams:
    """OFDM 系统参数，支持从 YAML 加载或手动指定"""

    n_subcarriers: int = 64
    n_pilots: int = 16
    cp_len: int = 16
    modulation: str = "QPSK"

    # 信道参数
    channel_model: str = "rayleigh"
    n_paths: int = 5
    power_decay: float = 0.5

    # 训练参数
    snr_min: float = 0.0
    snr_max: float = 30.0
    n_train_samples: int = 100_000
    n_val_samples: int = 10_000
    batch_size: int = 256
    epochs: int = 100
    learning_rate: float = 0.001
    model_type: str = "mlp"
    model_save_path: str = "checkpoints/best_model.pt"

    # —— 派生属性 ——
    @property
    def pilot_spacing(self) -> int:
        return self.n_subcarriers // self.n_pilots

    @property
    def pilot_positions(self) -> np.ndarray:
        """导频子载波索引 (0-indexed)，均匀分布"""
        return np.arange(0, self.n_subcarriers, self.pilot_spacing)

    @property
    def data_positions(self) -> np.ndarray:
        """数据子载波索引"""
        all_pos = np.arange(self.n_subcarriers)
        return np.setdiff1d(all_pos, self.pilot_positions)

    @property
    def bits_per_symbol(self) -> int:
        return {"QPSK": 2, "16QAM": 4, "64QAM": 6}[self.modulation]

    @classmethod
    def from_yaml(cls, path: str = "config.yaml") -> "OFDMParams":
        """从 YAML 配置文件加载参数"""
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        o = cfg["ofdm"]
        c = cfg["channel"]
        t = cfg["training"]

        return cls(
            n_subcarriers=o["n_subcarriers"],
            n_pilots=o["n_pilots"],
            cp_len=o["cp_len"],
            modulation=o["modulation"],
            channel_model=c["model"],
            n_paths=c["n_paths"],
            power_decay=c["power_decay"],
            snr_min=t["snr_min"],
            snr_max=t["snr_max"],
            n_train_samples=t["n_train_samples"],
            n_val_samples=t["n_val_samples"],
            batch_size=t["batch_size"],
            epochs=t["epochs"],
            learning_rate=t["learning_rate"],
            model_type=t["model_type"],
            model_save_path=t["model_save_path"],
        )
