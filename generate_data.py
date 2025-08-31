import sys
import os
import re
from pathlib import Path

import pandas as pd


def find_col(df, patterns):
    cols = list(df.columns)
    for pat in patterns:
        regex = re.compile(pat, flags=re.IGNORECASE)
        for c in cols:
            if regex.search(c):
                return c
    return None


def normalize_objid_series(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.strip()
    s = s.str.replace(r'\.0$', '', regex=True)
    return s


def pick_existing_image(img_dir: Path, asset_id: str):
    candidates = [f"{asset_id}.jpg", f"{asset_id}.JPG", f"{asset_id}.jpeg"]
    for name in candidates:
        p = img_dir / name
        if p.exists():
            return name
    return None


def main():
    # --------- 1) 路径准备 ---------
    base_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("original_data")
    csv_main = base_dir / "gz2_hart16.csv"
    csv_map  = base_dir / "gz2_filename_mapping.csv"
    img_dir  = base_dir / "images"

    if not csv_main.exists():
        raise FileNotFoundError(f"找不到文件: {csv_main}")
    if not csv_map.exists():
        raise FileNotFoundError(f"找不到文件: {csv_map}")
    if not img_dir.exists():
        raise FileNotFoundError(f"找不到图片目录: {img_dir}")

    # --------- 2) 读取数据（全列按字符串读，避免 objid 被科学计数或小数化）---------
    df = pd.read_csv(csv_main, dtype=str, low_memory=False)
    n_all = len(df)

    # 核心列名查找
    col_votes = find_col(df, [r'^total_votes$'])
    if not col_votes:
        raise KeyError("在 gz2_hart16.csv 中未找到列 total_votes")

    col_dr7 = find_col(df, [r'^dr7objid$'])
    if not col_dr7:
        # 兜底：有些表把 dr7objid 命名略有差异
        col_dr7 = find_col(df, [r'^.*dr7.*objid.*$', r'^objid$'])
    if not col_dr7:
        raise KeyError("在 gz2_hart16.csv 中未找到 dr7objid（或类似命名）列")

    # votes 转为数值并过滤
    votes = pd.to_numeric(df[col_votes], errors='coerce')
    df = df.loc[votes > 100].copy()
    n_after_votes = len(df)

    # 规范化 dr7objid
    df[col_dr7] = normalize_objid_series(df[col_dr7])

    # --------- 3) 读取映射表，并定位 objid 和 asset_id 列 ---------
    map_df = pd.read_csv(csv_map, dtype=str, low_memory=False)

    col_map_objid = find_col(map_df, [r'^objidl$', r'^objid$', r'^.*dr7.*objid.*$'])
    if not col_map_objid:
        # 有些表会用 'objid1' / 'objid_l' 等，尽量宽松匹配以提高鲁棒性
        col_map_objid = find_col(map_df, [r'^objid.*$'])
    if not col_map_objid:
        raise KeyError("在 gz2_filename_mapping.csv 中未找到 objid（或 objidl/objid*）列")

    col_asset = find_col(map_df, [r'^asset_id$'])
    if not col_asset:
        raise KeyError("在 gz2_filename_mapping.csv 中未找到 asset_id 列")

    # 规范化映射表 objid
    map_df[col_map_objid] = normalize_objid_series(map_df[col_map_objid])

    # 去重（同一 objid 多行时保留首个）
    map_df = map_df.drop_duplicates(subset=[col_map_objid], keep='first')

    # --------- 4) 关联合并（左连接后丢弃无匹配）---------
    merged = df.merge(
        map_df[[col_map_objid, col_asset]],
        how="left",
        left_on=col_dr7,
        right_on=col_map_objid,
        validate="m:1"
    )
    n_after_join = merged[col_asset].notna().sum()
    merged = merged[merged[col_asset].notna()].copy()

    # --------- 5) 图片存在性检查（.jpg / .JPG / .jpeg）---------
    image_relpaths = []
    for asset in merged[col_asset].astype(str):
        name = pick_existing_image(img_dir, asset.strip())
        image_relpaths.append(name)

    merged["image_relpath"] = image_relpaths
    merged = merged[merged["image_relpath"].notna()].copy()
    merged["image_path"] = merged["image_relpath"].apply(lambda x: str((img_dir / x).resolve()))

    n_after_img = len(merged)

    # --------- 6) 输出结果 ---------
    # 补充保留 asset_id（原列名），并删除右侧连接临时键
    out_cols_append = [col_asset, "image_relpath", "image_path"]
    # 避免重复列名：如果 df 已有同名列，稍作改名
    for c in list(out_cols_append):
        if c in merged.columns[:len(df.columns)]:  # 与原表列重名
            new_c = f"{c}__map"
            merged.rename(columns={c: new_c}, inplace=True)
            out_cols_append[out_cols_append.index(c)] = new_c

    # 输出列顺序：原表全部列 + 追加列
    ordered_cols = list(df.columns) + [c for c in out_cols_append if c in merged.columns]
    merged = merged[ordered_cols]

    out_csv = "ProcessedData\gz2_over100_with_images.csv"
    merged.to_csv(out_csv, index=False, encoding="utf-8-sig")

    # --------- 7) 统计打印 ---------
    print("=== DONE ===")
    print(f"输入总行数: {n_all}")
    print(f"total_votes > 100 后: {n_after_votes}")
    print(f"与映射表匹配到 asset_id 的行: {n_after_join}")
    print(f"图片实际存在的行: {n_after_img}")
    print(f"输出文件: {out_csv.resolve()}")


if __name__ == "__main__":
    main()
