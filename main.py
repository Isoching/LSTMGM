#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prep_wind_price_opsd.py
自动下载 OPSD（Open Power System Data）时间序列，提取风电出力与日前电价，
统一到 15 分钟粒度，并缩放到目标装机容量（MW），输出清洗后的 CSV。
用法示例：
    python prep_wind_price_opsd.py --country GB --start 2023-01-01 --end 2023-12-31 --capacity 100 --out wind_price_GB_2023.csv
依赖：pandas, numpy, requests, python-dateutil, tqdm
    pip install pandas numpy requests python-dateutil tqdm
"""

import io
import re
import sys
import csv
import json
import math
import argparse
from datetime import datetime, timezone
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests
from dateutil import tz
from tqdm import tqdm


OPSD_BASE = "https://data.open-power-system-data.org/time_series/"
# 这两个文件名在不同版本中保持稳定；有时只有60min文件可用
CANDIDATE_FILENAMES = [
    "time_series_15min_singleindex.csv",
    "time_series_60min_singleindex.csv",
]

def find_latest_release(base_url: str) -> str:
    """
    抓目录页，找到最新的版本子目录（形如 2024-10-01/）。
    """
    r = requests.get(base_url, timeout=30)
    r.raise_for_status()
    # 简单解析：匹配 href="YYYY-MM-DD/"
    matches = re.findall(r'href="(\d{4}-\d{2}-\d{2}/)"', r.text)
    if not matches:
        raise RuntimeError("未能在 OPSD 目录中找到版本号子目录。")
    # 排序取最新
    releases = sorted(set(matches))
    latest = releases[-1]
    return urljoin(base_url, latest)

def stream_download(url: str) -> bytes:
    """
    流式下载大CSV文件，返回字节。
    """
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        buf = io.BytesIO()
        chunk = 1024 * 1024
        with tqdm(total=total if total else None, unit='B', unit_scale=True, desc=f"Downloading {url.split('/')[-1]}") as pbar:
            for data in r.iter_content(chunk_size=chunk):
                buf.write(data)
                pbar.update(len(data))
        return buf.getvalue()

def pick_time_column(cols):
    """
    OPSD 不同版本中时间列可能叫 'utc_time', 'utc_timestamp' 或 'time'。
    """
    for c in ["utc_time", "utc_timestamp", "time"]:
        if c in cols:
            return c
    raise KeyError("未找到时间列（utc_time / utc_timestamp / time）。")

def pick_columns(cols, country):
    """
    从列名中选出本国的风电与日前电价列。
    常见命名示例：
      - 'GB_wind_generation_actual'
      - 'GB_day_ahead_price'
    也兼容部分历史命名差异。
    """
    cc = country.upper()
    # 风电列候选
    wind_candidates = [c for c in cols if re.fullmatch(fr"{cc}.*wind.*generation.*actual", c)]
    # 价格列候选
    price_candidates = [c for c in cols if re.fullmatch(fr"{cc}.*day.*ahead.*price.*", c)]

    # 宽松匹配（兜底）
    if not wind_candidates:
        wind_candidates = [c for c in cols if c.startswith(cc) and "wind" in c and "generation" in c]
    if not price_candidates:
        price_candidates = [c for c in cols if c.startswith(cc) and "price" in c and "day" in c and "ahead" in c]

    wind_col = wind_candidates[0] if wind_candidates else None
    price_col = price_candidates[0] if price_candidates else None
    return wind_col, price_col

def resample_to_15min(df, time_col, wind_col, price_col):
    """
    将数据统一到 15 分钟粒度：
      - 若原数据已是15分钟，直接对齐；
      - 若是60分钟，采用时间索引重采样到15分钟，并对数值做线性插值。
    """
    df = df.copy()
    # 解析为UTC时间索引
    df[time_col] = pd.to_datetime(df[time_col], utc=True)
    df = df.set_index(time_col).sort_index()

    # 只保留需要的列
    keep_cols = []
    if wind_col:
        keep_cols.append(wind_col)
    if price_col:
        keep_cols.append(price_col)
    df = df[keep_cols].copy()

    # 判断分辨率（最常见为 15min 或 60min）
    if len(df.index) < 2:
        raise RuntimeError("数据太短，无法判断时间分辨率。")
    step = (df.index[1] - df.index[0]).total_seconds() / 60.0

    target_rule = "15min"
    if abs(step - 15) < 1e-6:
        # 已经是15分钟
        df15 = df
    else:
        # 重采样并线性插值
        df15 = df.resample(target_rule).interpolate(method="time").ffill().bfill()

    # 列重命名为标准输出名
    out = pd.DataFrame(index=df15.index)
    if wind_col:
        out["wind_MW_raw"] = df15[wind_col]
    if price_col:
        out["price_EUR_MWh"] = df15[price_col]
    return out

def clip_and_scale_wind(out_df, capacity_mw):
    """
    将原始风电功率序列（可能是国家/区域聚合）归一化后缩放到目标装机容量（MW）。
    做法：
      先按最大值做 per-unit，再乘以 capacity_mw。
      你也可以改成按P95或装机额定值归一化（更保守）。
    """
    df = out_df.copy()
    if "wind_MW_raw" not in df.columns:
        raise KeyError("缺少风电列 wind_MW_raw。")

    # 用P99做归一化，减少极端值影响（常用于调度仿真）
    base = np.nanpercentile(df["wind_MW_raw"].values, 99)
    if not np.isfinite(base) or base <= 0:
        base = df["wind_MW_raw"].max()
    df["wind_pu"] = df["wind_MW_raw"] / base if base and base > 0 else 0.0
    df["wind_pu"] = df["wind_pu"].clip(lower=0.0, upper=1.2)  # 允许少量超额，后续再裁剪
    df["wind_MW"] = (df["wind_pu"] * capacity_mw).clip(lower=0.0)

    return df.drop(columns=["wind_MW_raw"])

def filter_timerange(df, start, end):
    """
    裁剪到给定时间窗（UTC），字符串格式 YYYY-MM-DD 或 YYYY-MM-DDTHH:MM
    """
    if start:
        start_ts = pd.to_datetime(start, utc=True)
        df = df[df.index >= start_ts]
    if end:
        end_ts = pd.to_datetime(end, utc=True)
        df = df[df.index <= end_ts]
    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--country", type=str, required=True, help="两位国家码，如 GB、DE、DK、ES 等")
    ap.add_argument("--start", type=str, default=None, help="开始时间（UTC），如 2023-01-01 或 2023-01-01T00:00")
    ap.add_argument("--end", type=str, default=None, help="结束时间（UTC），如 2023-12-31 或 2023-12-31T23:59")
    ap.add_argument("--capacity", type=float, default=100.0, help="目标装机容量（MW），默认 100")
    ap.add_argument("--out", type=str, required=True, help="输出 CSV 文件名")
    args = ap.parse_args()

    latest_url = find_latest_release(OPSD_BASE)

    # 选择可用的文件名（优先 15min，没有则 60min）
    file_url = None
    for fn in CANDIDATE_FILENAMES:
        trial = urljoin(latest_url, fn)
        head = requests.head(trial, timeout=20)
        if head.status_code == 200:
            file_url = trial
            break
    if not file_url:
        raise RuntimeError("未找到可用的 OPSD time_series 文件。")

    # 下载
    raw_bytes = stream_download(file_url)

    # 先读表头，找到时间列与目标列名
    head_df = pd.read_csv(io.BytesIO(raw_bytes), nrows=1)
    time_col = pick_time_column(head_df.columns)
    wind_col, price_col = pick_columns(head_df.columns, args.country)

    if wind_col is None:
        raise KeyError(f"未在列名中找到 {args.country} 的风电列（*wind*generation*actual）。")
    if price_col is None:
        print(f"⚠️ 未找到 {args.country} 的日前电价列（*day*ahead*price*）。将仅输出风电。", file=sys.stderr)

    # 只读取必要列，节省内存
    usecols = [time_col, wind_col] + ([price_col] if price_col else [])
    df = pd.read_csv(io.BytesIO(raw_bytes), usecols=usecols, parse_dates=False)

    # 统一到 15 分钟
    out = resample_to_15min(df, time_col, wind_col, price_col)

    # 时间窗裁剪
    out = filter_timerange(out, args.start, args.end)

    # 缩放风电到目标装机
    out = clip_and_scale_wind(out, args.capacity)

    # 整理输出列顺序
    cols = ["wind_MW", "wind_pu"]
    if "price_EUR_MWh" in out.columns:
        cols.append("price_EUR_MWh")
    out = out[cols]

    out.index.name = "timestamp_utc"
    out.to_csv(args.out)
    print(f"✅ Done. Saved to: {args.out}")
    print("Columns:", ", ".join(out.columns))

if __name__ == "__main__":
    main()
