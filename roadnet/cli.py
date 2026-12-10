"""roadnet 命令行：verify / demo / bench / query / serve。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from .model import format_table
from .scenario import (
    build_checkpoint_scenario,
    build_equivalence_tape,
    run_acceptance,
    run_checkpoint_correction_check,
    run_equivalence_check,
    run_identity_fidelity_check,
    run_order_swap_check,
)
from .ledger import EventLedger
from .query import trip_training_detail


def _print_check(c: dict[str, Any], index: int) -> None:
    mark = "PASS" if c["passed"] else "FAIL"
    print(f"\n[{index}] [{mark}] {c['name']}")
    print(f"      {c['detail']}")


def print_acceptance_report(report: dict[str, Any], *, show_tables: bool = True) -> None:
    print("=" * 78)
    print(" 路网训练台 · 判准验收报告（Python 标准库，零第三方依赖）")
    print("=" * 78)
    for i, c in enumerate(report["checks"], start=1):
        _print_check(c, i)
        if show_tables and c.get("station_diffs"):
            rows = [
                [s, f"{report_t_pred(c, 'preds_base', s):.6f}",
                 f"{report_t_pred(c, 'preds_part', s):.6f}", f"{d:.3e}"]
                for s, d in sorted(c["station_diffs"].items())
            ]
            print("      集中基准预测 / 双分区预测 / 绝对偏差（按实体站）：")
            for line in format_table(["实体站", "基准预测", "分区预测", "偏差"], rows).splitlines():
                print("      " + line)
        if show_tables and c.get("version_table"):
            rows = [
                [v["station_id"], f"v{v['version']}", v["eval_id"], f"{v['prediction']:.6f}",
                 v["weights_hash"], v["revision"]]
                for v in c["version_table"]
            ]
            print("      站点评估发布版本：")
            for line in format_table(["实体站", "版本", "eval_id", "预测值", "权重哈希", "修订"], rows).splitlines():
                print("      " + line)
        if show_tables and c.get("weight_delta"):
            rows = [[e, f"{d:+.3e}"] for e, d in sorted(c["weight_delta"].items()) if abs(d) > 0]
            if rows:
                print("      更正前后权重变化（仅触碰边应非零）：")
                for line in format_table(["边", "Δw"], rows).splitlines():
                    print("      " + line)
    perf = report.get("performance")
    if perf:
        print("\n" + "-" * 78)
        print(" 性能基准")
        for k, v in perf.items():
            print(f"   {k}: {v}")
    print("\n" + "=" * 78)
    print(" 总判定：" + ("全部判准通过 ✅" if report["ok"] else "存在未通过项 ❌"))
    print("=" * 78)


def report_t_pred(check: dict[str, Any], key: str, station: str) -> float:
    return float(check.get(key, {}).get(station, 0.0))


def cmd_verify(args: argparse.Namespace) -> int:
    report = run_acceptance(include_perf=not args.no_perf, perf_events=args.events)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        print_acceptance_report(report)
    return 0 if report["ok"] else 1


def cmd_demo(args: argparse.Namespace) -> int:
    print("### 场景一：同批事件的集中基准 vs 双分区 + 跨区重送")
    eq = run_equivalence_check()
    _print_check(eq, 1)
    rows = [
        [s, f"{eq['preds_base'][s]:.6f}", f"{eq['preds_part'][s]:.6f}", f"{d:.3e}"]
        for s, d in sorted(eq["station_diffs"].items())
    ]
    for line in format_table(["实体站", "集中基准 3 步", "双分区 3 步", "|Δ|"], rows).splitlines():
        print("  " + line)

    print("\n### 场景二：并排真车 / 加班车保真与逐边反查")
    fid = run_identity_fidelity_check()
    _print_check(fid, 2)
    for key, title in [("detail_g101", "G101@08:00"), ("detail_g103", "G103@08:14"),
                       ("detail_g9991", "G9991@09:30 加班")]:
        detail = fid[key]
        for trip in detail["trips"]:
            print(f"\n  车次 {trip['train_no']} {trip['depart_time']} [{trip['status']}] "
                  f"运力 {trip['capacity']}  停靠 {' → '.join(trip['stops'])}")
            edge_rows = [
                [e["edge_id"], e["label"], e["contributor_count"], e["passenger_sum"],
                 e["contributors"][0]["copy_count"] if e["contributors"] else 0]
                for e in trip["edges"]
            ]
            for line in format_table(["边ID", "区间", "样本数", "客流合计", "单样本最多副本"], edge_rows).splitlines():
                print("    " + line)

    print("\n### 场景三：回传顺序调换试训")
    order = run_order_swap_check()
    _print_check(order, 3)
    for name, d in order["per_order_max_diff"].items():
        print(f"    {name}: 最大逐站偏差 {d:.3e}")

    print("\n### 场景四：检查点还原 + 归属更正 + 站点评估版本")
    ck = run_checkpoint_correction_check(Path(".roadnet") / "demo-checkpoint")
    _print_check(ck, 4)
    print("  逐步权重重放最大偏差：",
          [f"{d:.2e}" for d in ck["ck_verify"]["step_weight_max_diffs"]])
    print("  历史检查点预测 vs 当前去重+更正重训：")
    for s, d in sorted(ck["hist_vs_current_diffs"].items()):
        print(f"    {s}: Δ={d:.6f}")
    for line in format_table(
        ["实体站", "版本", "eval_id", "预测值", "修订"],
        [[v["station_id"], f"v{v['version']}", v["eval_id"], f"{v['prediction']:.6f}", v["revision"]]
         for v in ck["version_table"]],
    ).splitlines():
        print("  " + line)
    corr = ck.get("correction")
    if corr:
        print(f"  更正单 {corr['correction_id']}：{corr['reason']}")
        for it in corr["items"]:
            print(f"    - {it['sample_id']}: {it['old_trip_key'][1]}@{it['old_trip_key'][2]} "
                  f"边 {it['old_edge_id']} → {it['new_trip_key'][1]}@{it['new_trip_key'][2]} "
                  f"边 {it['new_edge_id']}")
    ok = all([eq["passed"], fid["passed"], order["passed"], ck["passed"]])
    print("\n演示场景总判定：" + ("全部通过 ✅" if ok else "存在失败 ❌"))
    return 0 if ok else 1


def cmd_bench(args: argparse.Namespace) -> int:
    from .bench import run_performance_check

    result = run_performance_check(
        n_events=args.events,
        resend_ratio=args.ratio,
        min_tps=args.min_tps,
        run_parallel=not args.no_parallel,
        parallel_workers=args.workers,
    )
    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(format_table(
            ["指标", "数值"],
            [
                ["事件总数", result.n_events],
                ["重送比例", f"{result.resend_ratio:.0%}"],
                ["原始记录", result.raw_count],
                ["去重后规范样本", result.unique_count],
                ["折叠重送", result.duplicate_count],
                ["核心管线耗时(s)", f"{result.elapsed_sec:.3f}"],
                ["核心吞吐(events/s)", f"{result.throughput_tps:,.0f}"],
                ["底线(events/s)", result.threshold_tps],
                ["核心判定", "PASS" if result.passed else "FAIL"],
                ["双核吞吐(events/s)",
                 "未执行" if result.parallel_throughput_tps is None else f"{result.parallel_throughput_tps:,.0f}"],
            ],
        ))
        for note in result.notes:
            print("  · " + note)
    return 0 if result.passed else 1


def cmd_query(args: argparse.Namespace) -> int:
    if args.tape == "ck":
        scn = build_checkpoint_scenario(Path(".roadnet") / "query-checkpoint")
        detail = trip_training_detail(scn.ws.network, scn.ws.ledger.samples(),
                                      args.train, args.time)
    else:
        tape = build_equivalence_tape()
        net = tape.make_network()
        ledger = EventLedger(net)
        ledger.ingest(tape.mixed_records)
        detail = trip_training_detail(net, ledger.samples(), args.train, args.time)
    print(json.dumps(detail, ensure_ascii=False, indent=2) if args.json else _render_detail(detail))
    return 0 if detail["match_count"] > 0 else 2


def _render_detail(detail: dict[str, Any]) -> str:
    out = [f"查询: 车次号={detail['query']['train_no']} 时刻={detail['query']['depart_time']} "
           f"匹配班次={detail['match_count']}"]
    for trip in detail["trips"]:
        out.append("")
        out.append(f"■ {trip['train_no']} {trip['depart_time']} [{trip['status']}] "
                   f"{trip['line_id']} 运力={trip['capacity']}")
        out.append(f"  行程: {' → '.join(trip['stops'])}")
        out.append(f"  规范样本 {trip['canonical_sample_count']}，重送副本 {trip['push_copy_count']}，"
                   f"涉及分区 {','.join(trip['regions']) or '-'}")
        for e in trip["edges"]:
            out.append(f"  边 {e['edge_id']}  {e['label']}  "
                        f"贡献样本 {e['contributor_count']}  客流合计 {e['passenger_sum']}")
            for c in e["contributors"]:
                regions = ",".join(sorted({cp["region"] for cp in c["copies"]}))
                out.append(
                    f"      - {c['sample_id']} uid={c['event_uid'] or '-'} "
                    f"{c['station_id']} {c['kind']}×{c['passengers']} "
                    f"归属v{c['attribution_version']}"
                    + (f" 更正单={c['correction_id']}" if c["correction_id"] else "")
                    + f" 副本×{c['copy_count']} 分区[{regions}]"
                )
    return "\n".join(out)


def cmd_serve(args: argparse.Namespace) -> int:
    from .web import serve

    return serve(host=args.host, port=args.port)


def _print_ad_check(c: dict[str, Any], index: int) -> None:
    mark = "PASS" if c["passed"] else "FAIL"
    print(f"\n[{index}] [{mark}] {c['name']}")
    print(f"      {c['detail']}")
    metrics = c.get("metrics")
    if metrics:
        for k, v in metrics.items():
            print(f"        · {k}: {v}")


def print_ad_report(report: dict[str, Any]) -> None:
    print("=" * 78)
    print(" 车载广告实播验收与结算 · 判准报告（Python 标准库，零第三方依赖）")
    print("=" * 78)
    for i, c in enumerate(report["checks"], start=1):
        _print_ad_check(c, i)
    perf = report.get("performance")
    if perf:
        print("\n" + "-" * 78)
        print(" 吞吐/幂等基准")
        for k, v in perf.items():
            print(f"   {k}: {v}")
    print("\n" + "=" * 78)
    print(" 总判定：" + ("广告判准全部通过 ✅" if report["ok"] else "存在未通过项 ❌"))
    print("=" * 78)


def cmd_ad(args: argparse.Namespace) -> int:
    from .ad import (
        run_ad_acceptance,
        run_ad_performance_check,
        run_blind_audit_check,
        run_idempotency_check,
        run_recognizer_equivalence_check,
    )

    if args.scope == "perf":
        result = run_ad_performance_check(args.vouchers)
        if args.json:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        else:
            for note in result.notes:
                print("  · " + note)
            print(f"核对耗时 {result.elapsed_sec:.3f}s / 时限 {result.deadline_sec}s，"
                  f"判定 {'PASS' if result.passed else 'FAIL'}")
        return 0 if result.passed else 1

    if args.scope == "equiv":
        report = {"ok": False, "checks": [run_recognizer_equivalence_check()]}
    elif args.scope == "blind":
        report = {"ok": False, "checks": [run_blind_audit_check()]}
    elif args.scope == "idempotent":
        report = {"ok": False, "checks": [run_idempotency_check()]}
    else:
        report = run_ad_acceptance(
            include_perf=not args.no_perf, perf_vouchers=args.vouchers
        )
    report["ok"] = all(c["passed"] for c in report["checks"])
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        print_ad_report(report)
    return 0 if report["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="roadnet",
        description="路网训练台：车次重送去重、等价分区训练、检查点更正追溯与性能基准",
    )
    sub = p.add_subparsers(dest="command", required=True)

    pv = sub.add_parser("verify", help="运行全部判准验收（等价性/保真/顺序/检查点/性能）")
    pv.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    pv.add_argument("--no-perf", action="store_true", help="跳过 50 万性能基准")
    pv.add_argument("--events", type=int, default=500_000, help="性能基准事件数")
    pv.set_defaults(func=cmd_verify)

    pd = sub.add_parser("demo", help="运行带中文明细的完整演示场景")
    pd.set_defaults(func=cmd_demo)

    pb = sub.add_parser("bench", help="50 万事件 / 8%% 重送吞吐基准".replace("%%", "%"))
    pb.add_argument("--events", type=int, default=500_000)
    pb.add_argument("--ratio", type=float, default=0.08)
    pb.add_argument("--min-tps", type=int, default=20_000)
    pb.add_argument("--workers", type=int, default=2)
    pb.add_argument("--no-parallel", action="store_true")
    pb.add_argument("--json", action="store_true")
    pb.set_defaults(func=cmd_bench)

    pq = sub.add_parser("query", help="按车次号和时刻反查进入训练的边")
    pq.add_argument("--train", required=True, help="车次号，如 G101")
    pq.add_argument("--time", default=None, help="时刻 HH:MM，如 08:00（省略则列出同号全部班次）")
    pq.add_argument("--tape", choices=["eq", "ck"], default="eq", help="使用哪条试带")
    pq.add_argument("--json", action="store_true")
    pq.set_defaults(func=cmd_query)

    ps = sub.add_parser("serve", help="启动 Web 训练台（可点开车次详情）")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8765)
    ps.set_defaults(func=cmd_serve)

    pa = sub.add_parser("ad", help="车载广告实播验收与结算（等价/盲测/幂等/吞吐）")
    pa.add_argument(
        "--scope",
        choices=["all", "equiv", "blind", "idempotent", "perf"],
        default="all",
        help="all=四项总验收（默认），其余为单项场景",
    )
    pa.add_argument("--vouchers", type=int, default=300_000, help="吞吐基准凭证规模")
    pa.add_argument("--no-perf", action="store_true", help="总验收时跳过吞吐基准")
    pa.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    pa.set_defaults(func=cmd_ad)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
