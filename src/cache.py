"""Content-hash keyed JSONL cache and a spend tracker with a hard budget cap (HLD 16, F8).

Cache key = sha256 of (router, model version, prompt template version, input text). Every
paid response is appended to a JSONL file the moment it arrives, so a crashed run resumes
without paying twice.

Spend is tracked from the cost the provider *reports* on each response (OpenRouter's usage.cost).
An estimate from configured token prices is used only when no cost was reported, and every row of
the spend log says which one it was.
"""
from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import threading
import time
from pathlib import Path


def cache_key(router: str, model_version: str, prompt_version: str, text: str) -> str:
    payload = json.dumps([router, model_version, prompt_version, text], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class JsonlCache:
    """Append-only key -> dict store. A torn final line (crash mid-write) is ignored on load."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._data: dict[str, dict] = {}
        self._lock = threading.Lock()
        if self.path.exists():
            with self.path.open(encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        self._data[rec["key"]] = rec["value"]
                    except (json.JSONDecodeError, KeyError):
                        continue
        self._fh = self.path.open("a", encoding="utf-8")
        if self.path.stat().st_size and not self._ends_with_newline():
            self._fh.write("\n")      # terminate a torn final line so the next record is not glued onto it
            self._fh.flush()

    def _ends_with_newline(self) -> bool:
        with self.path.open("rb") as f:
            f.seek(-1, 2)
            return f.read(1) == b"\n"

    def get(self, key: str) -> dict | None:
        return self._data.get(key)

    def put(self, key: str, value: dict) -> None:
        with self._lock:
            self._data[key] = value
            self._fh.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")
            self._fh.flush()

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def __len__(self) -> int:
        return len(self._data)

    def close(self) -> None:
        self._fh.close()


class BudgetExceeded(RuntimeError):
    pass


class SpendTracker:
    """Logs tokens and dollars per paid call to a CSV and halts when the cap is passed.

    prices: optional {router: (usd_per_1m_input, usd_per_1m_output)}, used only as a fallback estimate
    when a response carries no cost. Cumulative spend is restored from the CSV on start, so the cap
    applies across sessions.
    """
    FIELDS = ["time", "router", "label", "input_tokens", "output_tokens", "usd", "source", "cumulative_usd"]

    def __init__(self, cap_usd: float, prices: dict[str, tuple[float, float]] | None = None,
                 csv_path: str | Path | None = None):
        self.cap, self.prices = float(cap_usd), prices or {}
        self.csv_path = Path(csv_path) if csv_path else None
        self._lock = threading.Lock()
        self.total = 0.0
        self.by_router: dict[str, float] = {}
        self.n_estimated = 0
        if self.csv_path and self.csv_path.exists():
            with self.csv_path.open(newline="") as f:
                rows = list(csv.DictReader(f))
            for r in rows:
                self.by_router[r["router"]] = self.by_router.get(r["router"], 0.0) + float(r["usd"])
                self.n_estimated += r.get("source") == "estimated"
            self.total = float(rows[-1]["cumulative_usd"]) if rows else 0.0
        elif self.csv_path:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
            with self.csv_path.open("w", newline="") as f:
                csv.DictWriter(f, self.FIELDS).writeheader()

    @staticmethod
    def _last_cumulative(f) -> float:
        """cumulative_usd from the last data row, reading only the file's tail."""
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 1024))
        lines = [l for l in f.read().splitlines() if l.strip()]
        if not lines or lines[-1].startswith("time,"):
            return 0.0
        return float(lines[-1].split(",")[-1])

    def resolve(self, router: str, input_tokens: int, output_tokens: int, usd: float | None,
                estimate_usd: float | None = None) -> tuple[float, str]:
        """(usd, source). Order: provider-reported cost; a caller-supplied estimate (e.g. one that applies a
        cached-input discount); an estimate from the configured token prices; otherwise refuse, so no paid
        call can go untracked."""
        if usd is not None:
            return float(usd), "reported"
        if estimate_usd is not None:
            return float(estimate_usd), "estimated"
        if router not in self.prices:
            raise ValueError(f"response for {router!r} reported no cost and no price is configured; refusing to leave it untracked")
        pin, pout = self.prices[router]
        return input_tokens * pin / 1e6 + output_tokens * pout / 1e6, "estimated"

    def check_projected(self, extra_usd: float) -> None:
        if self.total + extra_usd > self.cap:
            raise BudgetExceeded(f"projected spend ${self.total + extra_usd:.2f} exceeds cap ${self.cap:.2f}")

    def add(self, router: str, input_tokens: int, output_tokens: int, label: str = "",
            usd: float | None = None, estimate_usd: float | None = None) -> float:
        """Book one paid call. Call this AFTER the response is cached: it may raise BudgetExceeded."""
        amount, source = self.resolve(router, input_tokens, output_tokens, usd, estimate_usd)
        with self._lock:
            self.by_router[router] = self.by_router.get(router, 0.0) + amount
            self.n_estimated += source == "estimated"
            if self.csv_path:
                # Several processes may share this log (e.g. a pilot and an embedding job). Lock the file and take the
                # true running total from its last row, so the cumulative column and the cap are global, not per-process.
                with self.csv_path.open("a+", newline="") as f:
                    fcntl.flock(f, fcntl.LOCK_EX)
                    self.total = self._last_cumulative(f) + amount
                    csv.DictWriter(f, self.FIELDS).writerow({
                        "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "router": router, "label": label,
                        "input_tokens": input_tokens, "output_tokens": output_tokens,
                        "usd": f"{amount:.8f}", "source": source, "cumulative_usd": f"{self.total:.8f}"})
                    f.flush()
                    fcntl.flock(f, fcntl.LOCK_UN)
            else:
                self.total += amount
            if self.total > self.cap:
                raise BudgetExceeded(f"spend ${self.total:.2f} passed cap ${self.cap:.2f}; halting")
        return amount

    def summary(self) -> str:
        parts = ", ".join(f"{r} ${v:.4f}" for r, v in sorted(self.by_router.items()))
        return f"total ${self.total:.4f} of ${self.cap:.2f} cap ({parts or 'nothing yet'}); {self.n_estimated} estimated rows"


def prices_from_config(cfg: dict) -> dict[str, tuple[float, float]]:
    """SpendTracker price table from configs/default.yaml. Entries still set to TBD are omitted, so a call that
    needs one (no reported cost, no price) is refused instead of being booked as $0."""
    num = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool)
    r, out = cfg["routers"], {}
    if num(r["jev"].get("price_per_1m_input_usd")):
        out["jev"] = (float(r["jev"]["price_per_1m_input_usd"]), 0.0)
    o = r["openai"]
    if num(o.get("price_per_1m_input_usd")) and num(o.get("price_per_1m_output_usd")):
        out["luna_stated"] = (float(o["price_per_1m_input_usd"]), float(o["price_per_1m_output_usd"]))
    d = r.get("openai_decisions", {})
    if num(d.get("price_per_1m_input_usd")):
        out["openai_decisions"] = (float(d["price_per_1m_input_usd"]), float(d.get("price_per_1m_output_usd", 0.0) or 0.0))
    if num(o.get("embedding_price_per_1m_usd")):
        out["openai_embedding"] = (float(o["embedding_price_per_1m_usd"]), 0.0)
    return out
