"""深度学习信道估计器 — 训练 + 推理的统一入口"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from ofdm.params import OFDMParams
from models.mlp_estimator import MLPChannelEstimator, complex_to_real
from models.cnn_estimator import CNNChannelEstimator, channel_to_cnn_input
from data.dataset import generate_dataset, ChannelEstimationDataset


def create_model(params: OFDMParams) -> nn.Module:
    """工厂函数：根据配置创建模型"""
    if params.model_type == "mlp":
        return MLPChannelEstimator(params.n_subcarriers)
    elif params.model_type == "cnn":
        return CNNChannelEstimator(params.n_subcarriers)
    else:
        raise ValueError(f"未知模型类型: {params.model_type}")


def train_model(params: OFDMParams, device: torch.device = None):
    """训练深度学习信道估计模型"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[设备] {device}")
    print(f"[模型] {params.model_type.upper()}")

    # ─── 数据准备 ─────────────────────────────────────────
    print("[数据] 生成训练集...")
    train_x, train_y = generate_dataset(
        params, params.n_train_samples, params.snr_min, params.snr_max
    )
    print("[数据] 生成验证集...")
    val_x, val_y = generate_dataset(
        params, params.n_val_samples, params.snr_min, params.snr_max
    )

    train_dataset = ChannelEstimationDataset(train_x, train_y)
    val_dataset = ChannelEstimationDataset(val_x, val_y)
    train_loader = DataLoader(train_dataset, batch_size=params.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=params.batch_size, shuffle=False)

    # ─── 模型构建 ─────────────────────────────────────────
    model = create_model(params).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=params.learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10
    )

    # ─── 训练循环 ─────────────────────────────────────────
    best_val_loss = float("inf")
    Path(params.model_save_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(params.epochs):
        # 训练
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_x.size(0)

        train_loss /= len(train_dataset)

        # 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                pred = model(batch_x)
                val_loss += criterion(pred, batch_y).item() * batch_x.size(0)
        val_loss /= len(val_dataset)

        scheduler.step(val_loss)

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), params.model_save_path)

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch+1:3d}/{params.epochs} | "
                f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}"
            )

    # ─── 加载最佳模型 ─────────────────────────────────────
    model.load_state_dict(torch.load(params.model_save_path, weights_only=True))
    print(f"[完成] 最佳模型已保存到 {params.model_save_path} (Val Loss: {best_val_loss:.6f})")
    return model


def estimate_channel(
    H_ls: np.ndarray,
    model: nn.Module,
    params: OFDMParams,
    device: torch.device = None,
) -> np.ndarray:
    """
    使用训练好的深度学习模型进行信道估计

    Args:
        H_ls: LS 插值后的信道估计，shape (n_subcarriers,) 复数
        model: 训练好的 PyTorch 模型
        params: 系统参数
        device: 计算设备

    Returns:
        H_dl: 深度学习精炼后的信道估计，shape (n_subcarriers,) 复数
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    with torch.no_grad():
        x = np.concatenate([H_ls.real, H_ls.imag])  # (2*N_sc,)
        x_tensor = torch.from_numpy(x).float().unsqueeze(0).to(device)  # (1, 2*N_sc)
        pred = model(x_tensor).squeeze(0).cpu().numpy()  # (2*N_sc,)
        mid = len(pred) // 2
        return pred[:mid] + 1j * pred[mid:]


def estimate_mse(
    H_estimated: np.ndarray, H_true: np.ndarray
) -> float:
    """
    计算信道估计的归一化均方误差 (NMSE)

    NMSE = E[|H_est - H_true|²] / E[|H_true|²]
    """
    error = np.mean(np.abs(H_estimated - H_true) ** 2)
    power = np.mean(np.abs(H_true) ** 2)
    return error / power if power > 1e-12 else float("inf")
