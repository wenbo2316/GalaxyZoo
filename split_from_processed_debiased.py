# -*- coding: utf-8 -*-
"""
从 ProcessedData/gz2_over100_with_images.csv 中筛选 *_debiased 列并切分 train/valid/test

用法：
  python split_from_processed_debiased.py
  # 或指定输入与比例：
  python split_from_processed_debiased.py --input ProcessedData/gz2_over100_with_images.csv \
      --seed 42 --train 0.8 --valid 0.1 --test 0.1
"""

import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd


def find_col(df: pd.DataFrame, patterns):
    """在 df 列名中按正则模式依次查找，返回首个匹配到的列名；找不到返回 None"""
    cols = list(df.columns)
    for pat in patterns:
        regex = re.compile(pat, flags=re.IGNORECASE)
        for c in cols:
            if regex.search(c):
                return c
    return None


def collect_id_cols(df: pd.DataFrame):
    """收集常用标识列，如果存在则保留（不强制要求）"""
    id_cols = []
    # dr7objid / 变体
    col_dr7 = find_col(df, [r'^dr7objid$', r'.*dr7.*objid.*', r'^objid$'])
    if col_dr7 and col_dr7 not in id_cols:
        id_cols.append(col_dr7)
    # asset_id（前置脚本可能重命名为 asset_id__map）
    for pat in [r'^asset_id$', r'^asset_id__map$']:
        c = find_col(df, [pat])
        if c and c not in id_cols:
            id_cols.append(c)
    # 图片路径列（若存在）
    for name in ["image_relpath", "image_path"]:
        if name in df.columns and name not in id_cols:
            id_cols.append(name)
    return id_cols


def get_debiased_cols(df: pd.DataFrame):
    """返回所有以 _debiased 结尾（忽略大小写）的列，按原始顺序"""
    return [c for c in df.columns if c.lower().endswith("_debiased")]


def approx_stratified_split(df: pd.DataFrame, key: str, train_p: float, valid_p: float,
                            seed: int = 42):
    """按 key 近似分层切分；极小类可能有轻微偏差"""
    rng = np.random.default_rng(seed)
    train_idx, valid_idx, test_idx = [], [], []
    for _, sub in df.groupby(key, dropna=False):
        idx = sub.index.to_numpy()
        rng.shuffle(idx)
        n = len(idx)
        n_train = int(np.floor(train_p * n))
        n_valid = int(np.floor(valid_p * n))
        n_test  = n - n_train - n_valid
        train_idx.extend(idx[:n_train])
        valid_idx.extend(idx[n_train:n_train+n_valid])
        test_idx.extend(idx[n_train+n_valid:])
    return df.loc[train_idx], df.loc[valid_idx], df.loc[test_idx]


def random_split(df: pd.DataFrame, train_p: float, valid_p: float, seed: int = 42):
    """全局随机切分"""
    rng = np.random.default_rng(seed)
    idx = df.index.to_numpy()
    rng.shuffle(idx)
    n = len(idx)
    n_train = int(np.floor(train_p * n))
    n_valid = int(np.floor(valid_p * n))
    train_idx = idx[:n_train]
    valid_idx = idx[n_train:n_train+n_valid]
    test_idx  = idx[n_train+n_valid:]
    return df.loc[train_idx], df.loc[valid_idx], df.loc[test_idx]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="ProcessedData/gz2_over100_with_images.csv",
                        help="输入 CSV（默认 ProcessedData/gz2_over100_with_images.csv）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    parser.add_argument("--train", type=float, default=0.8, help="训练集比例（默认 0.8）")
    parser.add_argument("--valid", type=float, default=0.1, help="验证集比例（默认 0.1）")
    parser.add_argument("--test",  type=float, default=None, help="测试集比例（默认 1-train-valid）")
    args = parser.parse_args()

    in_csv = Path(args.input)
    if not in_csv.exists():
        raise FileNotFoundError(f"未找到输入文件：{in_csv.resolve()}")

    train_p = float(args.train)
    valid_p = float(args.valid)
    test_p  = 1.0 - train_p - valid_p if args.test is None else float(args.test)
    if not (0 < train_p < 1 and 0 < valid_p < 1 and 0 < test_p < 1):
        raise ValueError(f"非法比例：train={train_p}, valid={valid_p}, test={test_p}")
    if abs(train_p + valid_p + test_p - 1.0) > 1e-6:
        raise ValueError("train+valid+test 必须等于 1")

    print(f"输入文件: {in_csv.resolve()}")
    print(f"split 比例: train={train_p:.3f}, valid={valid_p:.3f}, test={test_p:.3f}, seed={args.seed}")

    # 读入 CSV（用字符串避免科学计数误伤 ID）
    df = pd.read_csv(in_csv, dtype=str, low_memory=False)
    n_all = len(df)

    # 收集列
    id_cols = collect_id_cols(df)
    debiased_cols = get_debiased_cols(df)
    if not debiased_cols:
        raise KeyError("未在输入表中发现任何 *_debiased 列，请检查源数据。")

    # 仅保留：ID/路径列 + debiased 列
    keep_cols = id_cols + debiased_cols
    df_keep = df[keep_cols].copy()

    # 清洗 debiased 数值；丢弃这些列全为 NaN 的样本
    for c in debiased_cols:
        df_keep[c] = pd.to_numeric(df_keep[c], errors="coerce")
    n_before_drop = len(df_keep)
    mask_nonempty = df_keep[debiased_cols].notna().any(axis=1)
    df_keep = df_keep[mask_nonempty].reset_index(drop=True)
    n_after_drop = len(df_keep)

    # 若存在 gz2_class 做近似分层，否则随机切分
    col_gz2_class = find_col(df, [r'^gz2_class$'])
    if col_gz2_class and (df[col_gz2_class].nunique(dropna=False) <= 50):
        print(f"检测到 {col_gz2_class}，采用近似分层切分。")
        df_keep[col_gz2_class] = df[col_gz2_class]
        tr, va, te = approx_stratified_split(df_keep, key=col_gz2_class,
                                             train_p=train_p, valid_p=valid_p,
                                             seed=args.seed)
        tr = tr.drop(columns=[col_gz2_class])
        va = va.drop(columns=[col_gz2_class])
        te = te.drop(columns=[col_gz2_class])
    else:
        print("未使用分层，采用全局随机切分。")
        tr, va, te = random_split(df_keep, train_p=train_p, valid_p=valid_p, seed=args.seed)

    # 输出到与输入同级的 splits 目录
    out_dir = in_csv.parent / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    f_train = out_dir / "gz2_debiased_train.csv"
    f_valid = out_dir / "gz2_debiased_valid.csv"
    f_test  = out_dir / "gz2_debiased_test.csv"

    tr.to_csv(f_train, index=False, encoding="utf-8-sig")
    va.to_csv(f_valid, index=False, encoding="utf-8-sig")
    te.to_csv(f_test,  index=False, encoding="utf-8-sig")

    print("=== DONE ===")
    print(f"原始样本数: {n_all}")
    print(f"去除全空 debiased 后: {n_after_drop}（移除 {n_before_drop - n_after_drop} 条）")
    print(f"train/valid/test: {len(tr)}/{len(va)}/{len(te)}")
    print(f"输出目录: {out_dir.resolve()}")
    print(f"- {f_train.name}")
    print(f"- {f_valid.name}")
    print(f"- {f_test.name}")


if __name__ == "__main__":
    main()
