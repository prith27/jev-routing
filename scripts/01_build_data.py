"""Build data, sample, splits, ladders. Orchestration only (no API calls)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.data.build import build_all


def main() -> None:
    pd.set_option("display.width", 200)
    r = build_all()
    print("\n== drops per dataset\n", r["drop_log"].to_string(index=False))
    print("\n== queries with text variants across models:", r["n_text_variants"])
    t = r["tags"]
    print("\n== pool by group\n", t.groupby(["dataset", "group"]).size().unstack(fill_value=0))
    q = r["queries"]
    print("\n== sample by dataset x group\n", q.groupby(["dataset", "group"]).size().unstack(fill_value=0))
    print("\n== split sizes\n", q.groupby(["split", "group"]).size().unstack(fill_value=0))
    print("\nL3:", r["l3"], r["info"])
    print("L13:", r["l13"])


if __name__ == "__main__":
    main()
