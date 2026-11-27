"""common/io.py —— 结果落盘。

文件职责
--------
把「环境指纹 + 数据行」写成一份可被 pandas 直接读、也能被人眼直接看的 CSV：
前若干行是 `# key=value` 注释头，之后是标准 CSV 正文。
pandas 用 `comment="#"` 即可跳过头部。

约定
----
- 文件名带时间戳，禁止覆盖历史（收益曲线需要多版本并存）
- 无法测量的指标写 "__FILL__"，不写 0、不写估算值、不写 NaN——
  让 `grep __FILL__ results/` 能直接列出所有待回填项
- 所有行共享同一 fieldnames（取首行键并集，缺失键补 __FILL__）

TODO
----
[ ] 增加 --append 模式，把多次运行合并成一张长表（配合 README 的收益曲线）
[ ] 增加 parquet 输出选项（CSV 在 10 万行以上时读得慢）

验收标准
--------
- write_csv 生成的文件 `pd.read_csv(path, comment="#")` 一次成功
- 前 3 行内必能找到包含 "gpu=" 与 "seed=" 的注释行
- 空 rows 调用不报错，生成只含头部的文件
"""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

FILL = "__FILL__"


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def result_path(kind: str, outdir: str | Path = "results",
                ext: str = "csv") -> Path:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    return out / f"{kind}_{stamp()}.{ext}"


def write_csv(
    path: str | Path,
    rows: Iterable[Dict[str, Any]],
    env_info: Optional[Dict[str, Any]] = None,
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Path:
    """写带环境头的 CSV，返回实际路径。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)

    fieldnames: List[str] = []
    for r in rows:
        for k in r:
            if k not in fieldnames:
                fieldnames.append(k)

    with path.open("w", newline="", encoding="utf-8") as f:
        if env_info:
            f.write("# " + "; ".join(f"{k}={v}" for k, v in env_info.items()) + "\n")
        if extra_meta:
            f.write("# meta " + "; ".join(f"{k}={v}" for k, v in extra_meta.items()) + "\n")
        writer = csv.DictWriter(f, fieldnames=fieldnames, restval=FILL)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, FILL) for k in fieldnames})
    return path


def read_csv(path: str | Path) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    """读回 write_csv 的产物，返回 (头部 meta, 数据行)。"""
    path = Path(path)
    meta: Dict[str, Any] = {}
    data: List[Dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        lines = f.read().splitlines()
    body_start = 0
    for i, line in enumerate(lines):
        if line.startswith("#"):
            payload = line.lstrip("# ").strip()
            if payload.lower().startswith("meta "):
                payload = payload[5:]
            for chunk in payload.split(";"):
                if "=" in chunk:
                    k, v = chunk.split("=", 1)
                    meta[k.strip()] = v.strip()
            body_start = i + 1
        else:
            break
    if body_start < len(lines):
        reader = csv.DictReader(lines[body_start:])
        data = list(reader)
    return meta, data


def write_json(path: str | Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    return path


def write_markdown(
    path: str | Path,
    title: str,
    rows: List[Dict[str, Any]],
    env_info: Optional[Dict[str, Any]] = None,
    note: str = "",
) -> Path:
    """把行数据渲染成 Markdown 表（归因报告与 README 回填都用它）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: List[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    lines = [f"# {title}", ""]
    if env_info:
        lines.append("> " + "; ".join(f"{k}={v}" for k, v in env_info.items()))
        lines.append("")
    if note:
        lines += [note, ""]
    if cols:
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "|".join(["---"] * len(cols)) + "|")
        for r in rows:
            lines.append("| " + " | ".join(str(r.get(c, FILL)) for c in cols) + " |")
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return path
