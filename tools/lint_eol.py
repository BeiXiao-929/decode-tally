"""tools/lint_eol.py —— 行尾门禁：仓库内文本文件必须是 LF。

为什么需要它
------------
仓库里有 `Makefile` 和 `.sh`。Windows 上的编辑器（含 Python 的 `Path.write_text()`）
会默认把 `\\n` 写成 `\\r\\n`，而 **bash 与 make 都不接受 CRLF**：

    $ bash script.sh
    script.sh: line 4: set: pipefail: invalid option name
    $ make
    Makefile:77: *** missing separator.  Stop.

这两条报错都离真正原因（行尾）很远，靠猜要花很久。所以加一道一秒能跑完的门禁，
直接把"哪个文件带了 CRLF"点名出来。

用法
----
    python -m tools.lint_eol          # 有 CRLF 则退出码 1
    python -m tools.lint_eol --all    # 连二进制也扫（默认按扩展名白名单）

验收标准
--------
- 全 LF 时打印 `EOL: OK (all LF)` 并返回 0
- 有 CRLF 时逐个打印文件路径并返回 1
- 不扫 `.venv/`、`.git/`、`__pycache__/`、`build/` 等第三方或产物目录
"""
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
