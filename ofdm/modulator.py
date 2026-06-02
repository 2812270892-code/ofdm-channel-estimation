"""QAM 调制解调 — 单一职责：比特 ↔ 复数符号的映射，含 Gray 编码"""

import numpy as np


# ─── 星座图定义（Gray 编码，平均功率归一化） ─────────────────────────────

def _qpsk_constellation() -> np.ndarray:
    """QPSK: 2 bits/symbol, Gray 编码顺序: 00,01,11,10"""
    symbols = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j], dtype=complex)
    return symbols / np.sqrt(2)  # 归一化到单位平均功率


def _16qam_constellation() -> np.ndarray:
    """16QAM: 4 bits/symbol, Gray 编码"""
    # 4-PAM Gray 映射: 00→-3, 01→-1, 11→+1, 10→+3
    pam_levels = np.array([-3, -1, 1, 3])
    symbols = np.array([(a + 1j * b) for a in pam_levels for b in pam_levels])
    # 归一化: E[|s|²] = 10 for 16QAM → 除以 √10
    return symbols / np.sqrt(10)


def _64qam_constellation() -> np.ndarray:
    """64QAM: 6 bits/symbol"""
    pam_levels = np.array([-7, -5, -1, -3, 3, 1, 5, 7])  # Gray 编码 PAM
    symbols = np.array([(a + 1j * b) for a in pam_levels for b in pam_levels])
    return symbols / np.sqrt(42)  # E[|s|²] = 42 for 64QAM


_CONSTELLATIONS = {
    "QPSK": _qpsk_constellation(),
    "16QAM": _16qam_constellation(),
    "64QAM": _64qam_constellation(),
}

_BITS_PER_SYMBOL = {"QPSK": 2, "16QAM": 4, "64QAM": 6}

# ─── 比特 ↔ 整数（小端序） ─────────────────────────────────────────────


def _bits_to_int(bits: np.ndarray) -> np.ndarray:
    """将 (N, k) 比特矩阵按小端序转为 (N,) 整数索引"""
    powers = 2 ** np.arange(bits.shape[-1])  # [1, 2, 4, ...]
    return (bits * powers).sum(axis=-1).astype(int)


def _int_to_bits(indices: np.ndarray, k: int) -> np.ndarray:
    """将 (N,) 整数索引转为 (N, k) 比特矩阵（小端序）"""
    bits = np.zeros((len(indices), k), dtype=np.uint8)
    for i in range(k):
        bits[:, i] = (indices >> i) & 1
    return bits


# ─── 公开接口 ───────────────────────────────────────────────────────────


def modulate(bits: np.ndarray, modulation: str = "QPSK") -> np.ndarray:
    """
    QAM 调制：比特流 → 复数符号

    Args:
        bits: 比特数组，shape (n_symbols, bits_per_symbol) 或 (n_bits,)
        modulation: "QPSK" | "16QAM" | "64QAM"

    Returns:
        复数符号数组，shape (n_symbols,)
    """
    k = _BITS_PER_SYMBOL[modulation]
    if bits.ndim == 1:
        bits = bits.reshape(-1, k)
    constellation = _CONSTELLATIONS[modulation]
    indices = _bits_to_int(bits)
    return constellation[indices]


def demodulate(symbols: np.ndarray, modulation: str = "QPSK") -> np.ndarray:
    """
    QAM 硬判决解调：复数符号 → 比特流

    Args:
        symbols: 复数符号数组，shape (n_symbols,)
        modulation: "QPSK" | "16QAM" | "64QAM"

    Returns:
        比特数组，shape (n_symbols * bits_per_symbol,)
    """
    k = _BITS_PER_SYMBOL[modulation]
    constellation = _CONSTELLATIONS[modulation]
    # 最小欧氏距离判决
    symbols_expanded = symbols.reshape(-1, 1)
    distances = np.abs(symbols_expanded - constellation.reshape(1, -1))
    indices = np.argmin(distances, axis=1)
    bits = _int_to_bits(indices, k)
    return bits.flatten()


def get_constellation(modulation: str) -> np.ndarray:
    """返回指定调制方式的星座图（用于可视化）"""
    return _CONSTELLATIONS[modulation]


def get_bits_per_symbol(modulation: str) -> int:
    return _BITS_PER_SYMBOL[modulation]
