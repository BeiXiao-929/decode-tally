"""行尾门禁：全仓文本必须 LF。Windows 上的 write_text 会偷偷写 CRLF。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# 只检查这些扩展名：二进制（png/pdf/npy）本来就可能含 \r\n，扫了只会误报
TEXT_EXT = {".md", ".py", ".cu", ".h", ".cuh", ".sh", ".txt", ".ini",
            ".yaml", ".yml", ".cfg", ".toml", ".json", ".gitignore",
            ".gitattributes", ".dockerfile"}
TEXT_NAMES = {"Makefile", "LICENSE", "Dockerfile", "pytest.ini"}
# 第三方依赖与构建产物不进 git，也不该为它们的行尾负责
SKIP_DIRS = {".git", ".venv", "venv", "env", "__pycache__", "build",
             "dist", ".pytest_cache", ".mypy_cache", "node_modules",
             "results", "profiling/raw"}


def iter_text_files(root: Path):
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        # 目录名或相对路径命中跳过表就整支剪掉
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if any(str(rel).startswith(s + "/") for s in SKIP_DIRS if "/" in s):
            continue
        if p.suffix.lower() in TEXT_EXT or p.name in TEXT_NAMES:
            yield p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="检查仓库文本文件是否全为 LF")
    ap.add_argument("--root", default=str(REPO), help="仓库根目录（默认本文件上两级）")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    bad = []
    for p in iter_text_files(root):
        try:
            if b"\r\n" in p.read_bytes():
                bad.append(p.relative_to(root))
        except OSError:
            continue

    if bad:
        print("发现 CRLF（bash / make 会因此报错，Windows 编辑器默认就这么存）：")
        for b in bad:
            print(f"  {b}")
        print(f"\n共 {len(bad)} 个文件。修法：")
        print("  python -c \"import pathlib,sys;[p.write_bytes(p.read_bytes().replace(b'\\r\\n',b'\\n'))"
              " for p in map(pathlib.Path,sys.argv[1:])]\" <上面列出的文件>")
        return 1
    print("EOL: OK (all LF)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
