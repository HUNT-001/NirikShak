"""Inspector: detect -> classify -> grade -> gate -> log -> (async) advise.

Detection mode per product:
  reference : golden image + trained defect model (reference.py), e.g. bare PCBs
  auto      : training-free lattice (periodic parts) or texture residual (localize.py)
"""
from __future__ import annotations

import time

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .agent.assistant import Advisor, AssistantConfig, QCAssistant
from .agent.runner import LlamaRunner, RunnerConfig
from .classify import DefectClassifier
from .cores import pin
from .gate import ESCALATE, PASS, REJECT, Calibration, SeverityConfig, grade
from .localize import LocalizeConfig, Region, localize
from .reference import RefConfig, RefModel, inspect_pair
from .store import Store
from .validity import ValidityConfig

COLORS = {PASS: (60, 180, 60), REJECT: (40, 40, 220), ESCALATE: (0, 170, 255)}


@dataclass
class ProductConfig:
    name: str = "default"
    template: str = ""            # golden image -> reference mode
    ref_model: str = ""           # e.g. models/deeppcb_ref
    reject_conf: float = 0.5      # reference mode: P(defect) to reject
    sure_conf: float = 0.8        # live camera: a reject below this must be seen in a second photo too, or a person decides
    escalate_conf: float = 0.3    # reference mode: P(defect) to ask a human
    customer_class: str = "not set"
    station: str = "AOI-1"


@dataclass
class RuntimeConfig:
    """How vision shares the CPU with Llama. `nirikshak tune-station` finds these for a phone."""
    vision_threads: int = 0       # 0: OpenCV decides
    vision_cores: str = "any"     # any | big | little
    pause_llm: bool = False       # freeze Llama while a board is inspected


@dataclass
class Config:
    localize: LocalizeConfig = field(default_factory=LocalizeConfig)
    reference: RefConfig = field(default_factory=RefConfig)
    severity: SeverityConfig = field(default_factory=SeverityConfig)
    validity: ValidityConfig = field(default_factory=ValidityConfig)
    runner: RunnerConfig = field(default_factory=RunnerConfig)
    product: ProductConfig = field(default_factory=ProductConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    advisor_variant: str = "llm_explain"
    max_tool_rounds: int = 1
    calibration: str = "calibration.json"
    classifier_onnx: str = ""
    classifier_labels: str = ""
    db: str = "inspections.db"
    trend_window: int = 50
    lattice_refresh: int = 30     # re-detect the lattice every N frames (same product, fixed camera)

    @classmethod
    def load(cls, path: str | None) -> Config:
        c = cls()
        if not path:
            return c
        d = tomllib.loads(Path(path).read_text())
        for sect in ("localize", "reference", "severity", "validity", "runner", "product", "runtime"):
            obj = getattr(c, sect)
            for k, v in d.pop(sect, {}).items():
                if not hasattr(obj, k):
                    raise KeyError(f"unknown key [{sect}].{k} in {path}")
                v = str(Path(v).expanduser()) if isinstance(v, str) and v.startswith("~/") else v
                setattr(obj, k, tuple(v) if isinstance(v, list) else v)
        for k, v in d.items():
            if not hasattr(c, k):
                raise KeyError(f"unknown key {k} in {path}")
            setattr(c, k, v)
        return c


@dataclass
class Result:
    frame: str
    decision: str
    score: float
    p_defect: float
    mode: str
    regions: list[Region]
    timings_ms: dict
    row_id: int = 0
    reason: str = ""               # why the image was not judged (mode "invalid")


class Inspector:
    def __init__(self, cfg: Config, store: Store | None = None, advise: bool = True):
        self.cfg = cfg
        pin(cfg.runtime.vision_cores)              # before OpenCV starts its threads, which inherit it; "any" undoes an earlier pin
        if cfg.runtime.vision_threads:
            cv2.setNumThreads(1)                   # drops the old thread pool
            cv2.setNumThreads(cfg.runtime.vision_threads)
        self.llm = None                            # what to pause
        self.last_row = 0
        self.second: np.ndarray | None = None      # another photo of the same board, for borderline rejects
        self.same_as = 0                           # log row of an earlier photo of the board now under the camera
        self.calib = Calibration.load(cfg.calibration)
        self.clf = DefectClassifier(cfg.classifier_onnx or None, cfg.classifier_labels or None)
        self.store = store or Store(cfg.db)
        p = cfg.product
        self.template = cv2.imread(p.template, cv2.IMREAD_GRAYSCALE) if p.template else None
        if p.template and self.template is None:
            raise FileNotFoundError(p.template)
        self.ref_model = RefModel.load(p.ref_model) if p.ref_model else None
        self._lat, self._n = None, 0
        self.advisor = None
        if advise:
            asst = QCAssistant(self.store, LlamaRunner(cfg.runner),
                               cfg=AssistantConfig(variant=cfg.advisor_variant, max_tool_rounds=cfg.max_tool_rounds),
                               product={"product": p.name, "customer_class": p.customer_class, "station": p.station})
            self.advisor = Advisor(asst)
            self.llm = asst.runner
            self.advisor.start(self.store.set_advice)

    def _reference(self, img: np.ndarray) -> tuple[str, float, float, list[Region], dict]:
        p = self.cfg.product
        cands, info = inspect_pair(img, self.template, self.ref_model, self.cfg.reference, min_conf=p.escalate_conf,
                                   validity=self.cfg.validity)
        if info["invalid"]:
            return ESCALATE, 0.0, 0.0, [], info
        H, W = img.shape[:2]
        for c in info.get("novel", ()):
            c.label, c.conf = "unclassified", p.escalate_conf      # enough to ask a person, never enough to reject
        cands = [*cands, *info.get("novel", ())]
        regions = []
        for c in sorted(cands, key=lambda c: -c.conf):
            x1, y1, x2, y2 = c.box
            r = Region((x1, y1, x2 - x1, y2 - y1), (x2 - x1) * (y2 - y1) / float(H * W), 0.0, 0.0,
                       max(x2 - x1, y2 - y1) / max(1, min(x2 - x1, y2 - y1)), c.label, c.conf,
                       width_loss=float(np.clip(1.0 - c.feat[25], 0.0, 1.0)) if c.feat[21] > 0 else None)
            regions.append(r)
        top = regions[0].label_prob if regions else 0.0
        decision = REJECT if top >= p.reject_conf else ESCALATE if top >= p.escalate_conf else PASS
        return decision, top, top, regions, info

    def inspect(self, img: np.ndarray | None, frame: str = "", problem: str = "", pre_ms: dict | None = None) -> Result:
        if not (self.llm and self.cfg.runtime.pause_llm):
            return self._inspect(img, frame, problem, pre_ms)
        self.llm.pause(True)
        try:
            return self._inspect(img, frame, problem, pre_ms)
        finally:
            self.llm.pause(False)

    def _inspect(self, img: np.ndarray | None, frame: str, problem: str, pre_ms: dict | None) -> Result:
        """`problem`: the camera step already found the photo unusable. `pre_ms`: time spent there, added to the total."""
        t0 = time.perf_counter() - sum((pre_ms or {}).values()) / 1e3
        stages, why = {}, problem
        if why:
            pass
        elif img is None or not img.size:
            why = "image could not be read"
        elif self.template is None and self.ref_model is not None:
            why = "no golden image for this board"
        if why:
            decision, score, p, regions, mode = ESCALATE, 0.0, 0.0, [], "invalid"
        elif self.template is not None:
            decision, score, p, regions, info = self._reference(img)
            why, stages = info["invalid"] or "", info.get("ms", {})
            if decision == REJECT and score < self.cfg.product.sure_conf and self.second is not None:
                t1 = time.perf_counter()
                if self._reference(self.second)[0] != REJECT:      # one photo says defect, one does not: never a PASS
                    decision = ESCALATE
                stages = {**stages, "second": (time.perf_counter() - t1) * 1e3}
            mode = "invalid" if why else "reference"
        else:
            reuse = self._lat if (self._n % max(1, self.cfg.lattice_refresh)) else None
            loc = localize(img, self.cfg.localize, reuse)
            self._lat, self._n = loc.lattice, self._n + 1
            t1 = time.perf_counter()
            decision, score, p, mode = self.calib.decide(loc.score), loc.score, self.calib.p_defect(loc.score), loc.mode
            regions = loc.regions if decision != PASS else []
            self.clf(img, regions)
            stages = {"detect": (t1 - t0) * 1e3, "classify": (time.perf_counter() - t1) * 1e3}
        for r in regions:
            r.severity = grade(r, self.cfg.severity)
        # The worst defect decides the advice, the log label and what is kept, not the one the model is surest about.
        # The sort is stable, so equal severities stay ordered by confidence.
        regions.sort(key=lambda r: ("critical", "major", "minor").index(r.severity))
        timings = {**{k: round(v, 1) for k, v in {**(pre_ms or {}), **stages}.items()}, "total": round((time.perf_counter() - t0) * 1e3, 1)}
        res = Result(frame, decision, score, p, mode, regions, timings, reason=why)
        res.row_id = self.store.add(frame=frame, decision=decision, score=round(score, 3), p_defect=round(p, 4),
                                    mode=mode, regions=[r.as_dict() for r in regions[:20]], latency_ms=timings["total"])
        self.last_row = res.row_id
        if self.same_as:      # before any advice: two photos of one bad board are not a repeating defect
            self.same_as = self.store.same_board(self.same_as, res.row_id)
        if why:  # nothing was inspected: a fixed instruction, no language model
            self.store.set_advice(res.row_id, {"action": "RECHECK", "urgency": "medium", "source": "policy",
                                               "root_cause": f"Not inspected: {why}.",
                                               "operator_check": "Check the board, its position, focus and light, then retake."})
        elif self.advisor and decision != PASS:
            top = regions[0] if regions else Region((0, 0, 0, 0), 0.0, score, score, 1.0)
            self.advisor.submit(res.row_id, {"decision": decision, "label": top.label, "severity": top.severity,
                                             "p_defect": round(p, 3), "area_frac": round(top.area_frac, 5),
                                             "n_regions": len(regions), "mode": mode})
        return res

    def close(self) -> None:
        if self.advisor:
            self.advisor.drain()
            self.advisor.a.runner.close()


def annotate(img: np.ndarray | None, res: Result) -> np.ndarray:
    if img is None:
        img = np.zeros((480, 640, 3), np.uint8)
    out = img.copy() if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    col = COLORS[res.decision]
    for r in res.regions[:20]:
        x, y, w, h = r.bbox
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 2)
        cv2.putText(out, f"{r.label} {r.severity}", (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (20, 20, 20), -1)
    cv2.putText(out, f"{res.decision}  {res.reason}" if res.reason else
                f"{res.decision}  p={res.p_defect:.2f}  {res.mode}  {res.timings_ms['total']:.0f}ms",
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1)
    return out
