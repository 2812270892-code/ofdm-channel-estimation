"""最小二乘 (LS) 信道估计 + 线性插值"""

import numpy as np
from scipy import interpolate


def ls_estimate(rx_pilots: np.ndarray, tx_pilots: np.ndarray) -> np.ndarray:
    """
    LS 信道估计（仅导频位置）

    H_LS(p) = Y(p) / X(p)

    Args:
        rx_pilots: 接收导频值，shape (n_pilots,)
        tx_pilots: 发送导频值，shape (n_pilots,)

    Returns:
        H_LS_pilots: 导频位置的 LS 估计，shape (n_pilots,)
    """
    return rx_pilots / tx_pilots


def ls_estimate_full(
    rx_pilots: np.ndarray,
    tx_pilots: np.ndarray,
    pilot_positions: np.ndarray,
    n_subcarriers: int,
    interp_kind: str = "linear",
) -> np.ndarray:
    """
    LS 估计 + 插值得到全子载波信道估计

    Args:
        rx_pilots: 接收导频值
        tx_pilots: 发送导频值
        pilot_positions: 导频子载波索引
        n_subcarriers: 子载波总数
        interp_kind: 插值方式 "linear" | "cubic" | "spline"

    Returns:
        H_LS_full: 全子载波信道估计，shape (n_subcarriers,)
    """
    H_pilots = ls_estimate(rx_pilots, tx_pilots)

    # 周期延拓处理边界（OFDM 频谱两端导频外推）
    positions_extended = np.concatenate([
        [pilot_positions[0] - (pilot_positions[1] - pilot_positions[0])],
        pilot_positions,
        [pilot_positions[-1] + (pilot_positions[1] - pilot_positions[0])],
    ])
    H_extended = np.concatenate([[H_pilots[0]], H_pilots, [H_pilots[-1]]])

    # 插值到全部子载波
    all_positions = np.arange(n_subcarriers)
    if interp_kind == "spline":
        tck = interpolate.splrep(positions_extended, np.abs(H_extended), s=0)
        H_abs = interpolate.splev(all_positions, tck)
        tck_p = interpolate.splrep(positions_extended, np.unwrap(np.angle(H_extended)), s=0)
        H_phase = interpolate.splev(all_positions, tck_p)
        H_full = H_abs * np.exp(1j * H_phase)
    else:
        interp_real = interpolate.interp1d(
            positions_extended, H_extended.real,
            kind=interp_kind, fill_value="extrapolate",
        )
        interp_imag = interpolate.interp1d(
            positions_extended, H_extended.imag,
            kind=interp_kind, fill_value="extrapolate",
        )
        H_full = interp_real(all_positions) + 1j * interp_imag(all_positions)

    return H_full
