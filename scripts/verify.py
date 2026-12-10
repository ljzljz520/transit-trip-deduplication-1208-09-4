#!/usr/bin/env python3
"""路网训练台一键判准验收（零第三方依赖）。

用法:
    python3 scripts/verify.py                # 跑全部判准 + 50 万性能基准
    python3 scripts/verify.py --no-perf      # 跳过性能基准
    python3 scripts/verify.py --with-tests   # 额外运行 tests/ 下的 unittest 套件
    python3 -I scripts/verify.py            # 隔离模式同样可用（自行注入 /workspace 路径）

退出码 0 表示全部判准通过。
"""

from __future__ import annotations

import argparse
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from roadnet.cli import print_acceptance_report  # noqa: E402
from roadnet.scenario import run_acceptance  # noqa: E402


def run_test_suite() -> bool:
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"), pattern="test_*.py", top_level_dir=str(ROOT))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


def main() -> int:
    parser = argparse.ArgumentParser(description="路网训练台判准验收")
    parser.add_argument("--no-perf", action="store_true", help="跳过 50 万事件性能基准")
    parser.add_argument("--events", type=int, default=500_000)
    parser.add_argument("--with-tests", action="store_true", help="运行 unittest 测试套件")
    args = parser.parse_args()

    report = run_acceptance(include_perf=not args.no_perf, perf_events=args.events)
    print_acceptance_report(report)

    tests_ok = True
    if args.with_tests:
        print("\n" + "=" * 78)
        print(" 内置 unittest 测试套件")
        print("=" * 78)
        tests_ok = run_test_suite()
        print(f"\n测试套件：{'全部通过 ✅' if tests_ok else '存在失败 ❌'}")

    return 0 if report["ok"] and tests_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
