#!/usr/bin/env python3
"""Reject converted queries produced before the standalone semantic fixes."""

import json
from pathlib import Path
import struct
import sys


def check(directory):
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        return  # Hand-authored harness inputs have no converter manifest.
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("查询转换清单必须是 JSON 对象")
    if manifest.get("query_semantics_version") != "standalone-vector-v2":
        raise ValueError(
            "旧查询缓存尚未通过新语义校验，请从项目根目录用 cards/tools/convert_querydata.py 重新转换原始 QueryData "
            "到同一 --out-dir（无需重建索引）；完整交付目录也可运行 ./scripts/refresh_queries.sh"
        )
    vectors = directory / "queries.fvecs"
    with vectors.open("rb") as source:
        header = source.read(8)
    if len(header) != 8:
        raise ValueError("查询向量头被截断")
    count, dimension = struct.unpack("<ii", header)
    if (count <= 0 or dimension <= 0 or count != manifest.get("query_count")
            or dimension != manifest.get("vector_dim") or vectors.stat().st_size != 8 + count * dimension * 4):
        raise ValueError("查询向量文件与转换清单不一致")
    for name in ("filters.txt", "topk.txt"):
        if len((directory / name).read_text(encoding="utf-8").splitlines()) != count:
            raise ValueError(f"{name} 与查询数不一致")


def main():
    try:
        check(sys.argv[1])
        return 0
    except (OSError, ValueError, IndexError, TypeError) as exc:
        print(f"[QueryCache] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
