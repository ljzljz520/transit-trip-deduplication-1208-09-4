"""路网训练台 (Road Network Training Bench).

零第三方依赖的标准库实现，覆盖：

* 上下车事件导入与跨区重送去重（事件指纹 + 车次业务身份）；
* 按车次号 + 时刻反查车次行程与进入训练的边；
* 同盘行程带在不同回传顺序下的反复试训与顺序无关性；
* 单进程真实车次集中更新（3 步基准）与双分区 + 跨区重送的等价训练；
* 检查点快照、逐步还原核对、车次归属更正的可追溯撤销与站点评估版本发布；
* 50 万事件 / 8% 重送的双核吞吐基准。

典型入口::

    python -m roadnet verify     # 跑全部判准并输出中文报告
    python -m roadnet bench      # 性能底线
    python -m roadnet demo       # 交互式场景演示
    python -m roadnet serve     # 启动路网训练台 Web 控制台
"""

from .model import (
    EQUIV_TOL,
    PERF_MIN_TPS,
    RawEvent,
    PushCopy,
    CanonicalSample,
    TrainRow,
    CheckResult,
    business_key_of,
    fingerprint_of,
    trip_key_of,
    max_abs_diff,
)
from .network import Station, Edge, Trip, RoadNetwork
from .identity import DedupIndex, canonical_business_key
from .training import (
    TrainConfig,
    EdgeModel,
    CentralizedTrainer,
    PartitionShard,
    PartitionedTrainer,
    accumulate_gradient,
    run_centralized,
    build_partitioned_run,
)
from .evaluation import HeldOutCase, HeldOutSet, StationEval, EvalRegistry
from .checkpoint import Checkpoint, save_checkpoint, load_checkpoint, replay_checkpoint, verify_checkpoint
from .ledger import EventLedger, Correction, CorrectionItem
from .workspace import BenchWorkspace
from .scenario import (
    build_equivalence_tape,
    build_checkpoint_scenario,
    apply_correction_scenario,
    run_equivalence_check,
    run_identity_fidelity_check,
    run_order_swap_check,
    run_checkpoint_correction_check,
    run_acceptance,
)
from .bench import PerformanceResult, run_performance_check, generate_benchmark_records

__version__ = "1.0.0"

__all__ = [
    "EQUIV_TOL",
    "PERF_MIN_TPS",
    "RawEvent",
    "PushCopy",
    "CanonicalSample",
    "TrainRow",
    "CheckResult",
    "business_key_of",
    "fingerprint_of",
    "trip_key_of",
    "max_abs_diff",
    "Station",
    "Edge",
    "Trip",
    "RoadNetwork",
    "DedupIndex",
    "canonical_business_key",
    "TrainConfig",
    "EdgeModel",
    "CentralizedTrainer",
    "PartitionShard",
    "PartitionedTrainer",
    "accumulate_gradient",
    "run_centralized",
    "build_partitioned_run",
    "HeldOutCase",
    "HeldOutSet",
    "StationEval",
    "EvalRegistry",
    "Checkpoint",
    "save_checkpoint",
    "load_checkpoint",
    "replay_checkpoint",
    "verify_checkpoint",
    "EventLedger",
    "Correction",
    "CorrectionItem",
    "BenchWorkspace",
    "build_equivalence_tape",
    "build_checkpoint_scenario",
    "apply_correction_scenario",
    "run_equivalence_check",
    "run_checkpoint_correction_check",
    "run_order_swap_check",
    "run_acceptance",
    "PerformanceResult",
    "run_performance_check",
    "generate_benchmark_records",
    "__version__",
]
