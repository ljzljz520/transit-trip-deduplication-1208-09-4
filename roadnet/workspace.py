"""训练台工作区：把网络、账本、评估台账与检查点目录组合成一个有状态会话。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

from .checkpoint import Checkpoint, build_checkpoint, load_checkpoint, save_checkpoint
from .evaluation import EvalRegistry, HeldOutSet, weights_hash
from .ledger import EventLedger
from .network import RoadNetwork
from .training import CentralizedTrainer, TrainConfig, TrainResult


class BenchWorkspace:
    def __init__(self, data_dir: str | Path | None = None, config: TrainConfig | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else Path.cwd() / ".roadnet"
        self.checkpoint_dir = self.data_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.config = config or TrainConfig(steps=3, lr=0.1)
        self.network = RoadNetwork()
        self.ledger = EventLedger(self.network)
        self.registry = EvalRegistry()
        self.heldout: HeldOutSet | None = None
        self.base_weights: list[float] = []
        self.last_result: TrainResult | None = None
        self.checkpoints: dict[str, Checkpoint] = {}

    def init_zero_weights(self) -> list[float]:
        self.base_weights = [0.0] * len(self.network.edge_ids())
        return list(self.base_weights)

    def train_current(self) -> TrainResult:
        if not self.base_weights:
            self.init_zero_weights()
        trainer = CentralizedTrainer(self.network.edge_ids(), self.base_weights, self.config)
        self.last_result = trainer.fit(self.ledger.rows())
        return self.last_result

    def current_predictions(self, result: TrainResult | None = None) -> dict[str, float]:
        if self.heldout is None:
            raise RuntimeError("尚未设置留出集")
        result = result or self.last_result
        if result is None:
            raise RuntimeError("尚未训练")
        from .training import EdgeModel

        model = EdgeModel(self.network.edge_ids(), result.final_weights)
        return self.heldout.predict(model)

    def publish_current(self, stations: set[str] | None = None, *, checkpoint_id: str | None = None,
                        at: str | None = None, basis: str = "published") -> dict[str, Any]:
        preds = self.current_predictions()
        assert self.last_result is not None
        wh = weights_hash(self.last_result.final_weights)
        published = self.registry.publish_predictions(
            preds,
            revision=self.ledger.revision,
            weights_hash_value=wh,
            stations=stations,
            checkpoint_id=checkpoint_id,
            at=at,
            basis=basis,
        )
        return {"predictions": preds, "published": published, "weights_hash": wh}

    def snapshot_checkpoint(
        self,
        checkpoint_id: str,
        *,
        note: str = "",
        at: str | None = None,
        save: bool = True,
    ) -> Checkpoint:
        if self.heldout is None or self.last_result is None:
            raise RuntimeError("需要先设置留出集并完成训练")
        from .ledger import now_iso

        preds = self.current_predictions()
        eval_ids = {sid: ev.eval_id for sid, ev in self.registry.latest.items()}
        ck = build_checkpoint(
            checkpoint_id=checkpoint_id,
            created_at=at or now_iso(),
            revision=self.ledger.revision,
            edge_ids=self.network.edge_ids(),
            base_weights=self.base_weights,
            history=self.last_result.weights_history,
            samples_snapshot=self.ledger.sample_snapshot_rows(),
            predictions=preds,
            station_edges={s: self.heldout.dep_edges(s) for s in self.heldout.stations},
            eval_ids=eval_ids,
            steps=self.config.steps,
            lr=self.config.lr,
            note=note,
        )
        self.checkpoints[checkpoint_id] = ck
        if save:
            path = self.checkpoint_dir / f"{checkpoint_id}.json"
            save_checkpoint(ck, path)
            ck_dict_path = path
            self.checkpoints[checkpoint_id] = load_checkpoint(ck_dict_path)
        return self.checkpoints[checkpoint_id]

    def checkpoint_path(self, checkpoint_id: str) -> Path:
        return self.checkpoint_dir / f"{checkpoint_id}.json"

    def restore_checkpoint(self, checkpoint_id: str) -> Checkpoint:
        ck = load_checkpoint(self.checkpoint_path(checkpoint_id))
        self.checkpoints[checkpoint_id] = ck
        return ck
