"""Small, JSON-safe latency traces for the simulation-only high-frequency path."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math

STAGES = ("pg_fetch", "quote_fetch", "feature_build", "model_infer",
          "decision_persist", "python_replay", "rust_replay", "metrics_write")
_ORDER = {name: index for index, name in enumerate(STAGES)}


def _utc(value):
    if not isinstance(value, str):
        raise ValueError("wall_utc must be an ISO-8601 UTC string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("wall_utc must be an ISO-8601 UTC string") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError("wall_utc must be UTC")
    return value


@dataclass(frozen=True)
class StageEvent:
    name: str
    mono_ns: int
    wall_utc: str

    def __post_init__(self):
        if self.name not in _ORDER:
            raise ValueError(f"unknown latency stage: {self.name}")
        if isinstance(self.mono_ns, bool) or not isinstance(self.mono_ns, int) or self.mono_ns < 0:
            raise ValueError("mono_ns must be a non-negative integer")
        _utc(self.wall_utc)

    def as_dict(self):
        return {"name": self.name, "mono_ns": self.mono_ns, "wall_utc": self.wall_utc}


@dataclass
class LatencyTrace:
    stages: dict[str, StageEvent] = field(default_factory=dict)

    def mark(self, name, mono_ns, wall_utc=None):
        if wall_utc is None:
            wall_utc = datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
        event = StageEvent(name, mono_ns, wall_utc)
        if name in self.stages:
            raise ValueError(f"duplicate latency stage: {name}")
        for other_name, other in self.stages.items():
            out_of_order = (_ORDER[other_name] < _ORDER[name] and other.mono_ns > mono_ns or
                            _ORDER[other_name] > _ORDER[name] and other.mono_ns < mono_ns)
            if out_of_order:
                raise ValueError("latency timestamps must be monotonic")
        self.stages[name] = event
        return event

    def duration_ns(self, start, end):
        first, last = self.stages.get(start), self.stages.get(end)
        if first is None or last is None:
            return None
        duration = last.mono_ns - first.mono_ns
        if duration < 0:
            raise ValueError("latency duration cannot be negative")
        return duration

    def durations(self):
        present = sorted(self.stages, key=_ORDER.get)
        return {f"{a}_to_{b}": self.duration_ns(a, b)
                for a, b in zip(present, present[1:])}

    def to_dict(self):
        return {"stages": [self.stages[name].as_dict() for name in STAGES
                            if name in self.stages]}

    def to_json(self):
        return json.dumps(self.to_dict(), allow_nan=False, separators=(",", ":"))

    @classmethod
    def from_dict(cls, payload):
        if not isinstance(payload, dict) or not isinstance(payload.get("stages"), list):
            raise ValueError("trace payload must contain a stages list")
        trace = cls()
        for item in payload["stages"]:
            if not isinstance(item, dict):
                raise ValueError("stage event must be an object")
            trace.mark(item.get("name"), item.get("mono_ns"), item.get("wall_utc"))
        return trace

    @classmethod
    def from_json(cls, payload):
        try:
            return cls.from_dict(json.loads(payload))
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid latency trace JSON") from exc


def _percentile(values, q):
    position = (len(values) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return float(values[lower])
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def aggregate(samples):
    values = []
    for sample in samples:
        if (isinstance(sample, bool) or not isinstance(sample, (int, float)) or
                not math.isfinite(sample) or sample < 0):
            raise ValueError("latency samples must be finite and non-negative")
        values.append(float(sample))
    if not values:
        return {"count": 0, "p50": None, "p95": None}
    values.sort()
    return {"count": len(values), "p50": round(_percentile(values, .50), 12),
            "p95": round(_percentile(values, .95), 12)}
