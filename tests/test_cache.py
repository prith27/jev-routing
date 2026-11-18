import csv

import pytest

from src.cache import BudgetExceeded, JsonlCache, SpendTracker, cache_key


def test_cache_key_depends_on_every_part():
    base = cache_key("jev", "jev-1.13.0", "qo-v1", "hello")
    assert base == cache_key("jev", "jev-1.13.0", "qo-v1", "hello")
    assert len({base, cache_key("x", "jev-1.13.0", "qo-v1", "hello"), cache_key("jev", "jev-1.14.0", "qo-v1", "hello"),
                cache_key("jev", "jev-1.13.0", "qo-v2", "hello"), cache_key("jev", "jev-1.13.0", "qo-v1", "hello!")}) == 5


def test_cache_roundtrip_resume_and_torn_line(tmp_path):
    p = tmp_path / "c" / "r.jsonl"
    c = JsonlCache(p)
    c.put("a", {"x": 1}); c.put("b", {"x": 2})
    c.close()
    with p.open("a") as f:
        f.write('{"key": "c", "val')          # crash mid-write
    c2 = JsonlCache(p)
    assert len(c2) == 2 and c2.get("a") == {"x": 1} and "c" not in c2
    c2.put("c", {"x": 3}); c2.close()
    assert len(JsonlCache(p)) == 3


def test_spend_prefers_reported_cost_and_logs_source(tmp_path):
    csvp = tmp_path / "spend.csv"
    s = SpendTracker(cap_usd=1.0, prices={"est": (1.0, 2.0)}, csv_path=csvp)
    assert s.add("jev", 500, 0, "qo", usd=0.0003) == pytest.approx(0.0003)           # reported, no price needed
    assert s.add("est", 500_000, 100_000, "b") == pytest.approx(0.7)                 # estimated from prices
    rows = list(csv.DictReader(csvp.open()))
    assert [r["source"] for r in rows] == ["reported", "estimated"]
    assert float(rows[-1]["cumulative_usd"]) == pytest.approx(0.7003)
    assert s.by_router == {"jev": pytest.approx(0.0003), "est": pytest.approx(0.7)} and s.n_estimated == 1
    assert "estimated" in s.summary()


def test_spend_refuses_untracked_call(tmp_path):
    s = SpendTracker(cap_usd=1.0, prices={})
    with pytest.raises(ValueError, match="untracked"):
        s.add("jev", 10, 0, "qo")                  # no reported cost and no price: must not pass silently


def test_spend_halts_at_cap_and_survives_restart(tmp_path):
    csvp = tmp_path / "spend.csv"
    s = SpendTracker(cap_usd=1.0, csv_path=csvp)
    s.add("r", 1, 0, "b1", usd=0.7)
    with pytest.raises(BudgetExceeded):
        s.add("r", 1, 0, "b2", usd=0.4)
    s2 = SpendTracker(cap_usd=1.0, csv_path=csvp)                                    # cap holds across sessions
    assert s2.total == pytest.approx(1.1) and s2.by_router["r"] == pytest.approx(1.1)
    with pytest.raises(BudgetExceeded):
        s2.check_projected(0.01)


def test_check_projected_before_spending():
    s = SpendTracker(cap_usd=5.0)
    s.check_projected(4.99)
    with pytest.raises(BudgetExceeded):
        s.check_projected(5.01)


def test_spend_accepts_caller_estimate_between_reported_and_price(tmp_path):
    s = SpendTracker(cap_usd=1.0, prices={"r": (1.0, 1.0)}, csv_path=tmp_path / "s.csv")
    assert s.resolve("r", 10, 10, usd=None, estimate_usd=0.5) == (0.5, "estimated")      # beats the price table
    assert s.resolve("r", 10, 10, usd=0.2, estimate_usd=0.5) == (0.2, "reported")        # reported still wins
    assert s.add("r", 10, 10, "x", estimate_usd=0.25) == 0.25 and s.n_estimated == 1
    assert SpendTracker(1.0).resolve("nope", 1, 1, None, 0.0) == (0.0, "estimated")       # an explicit 0 estimate is an estimate, not "untracked"


def test_two_trackers_sharing_a_csv_keep_a_global_running_total(tmp_path):
    import threading
    p = tmp_path / "shared.csv"
    a, b = SpendTracker(cap_usd=100.0, csv_path=p), SpendTracker(cap_usd=100.0, csv_path=p)
    def work(t, name):
        for _ in range(50):
            t.add(name, 1, 0, "x", usd=0.01)
    th = [threading.Thread(target=work, args=(a, "ra")), threading.Thread(target=work, args=(b, "rb"))]
    [x.start() for x in th]; [x.join() for x in th]
    rows = list(csv.DictReader(p.open()))
    assert len(rows) == 100 and float(rows[-1]["cumulative_usd"]) == pytest.approx(1.0)
    cum = [float(r["cumulative_usd"]) for r in rows]
    assert cum == sorted(cum)                                      # strictly a running total across both writers
    assert SpendTracker(cap_usd=100.0, csv_path=p).total == pytest.approx(1.0)
    with pytest.raises(BudgetExceeded):                            # the cap sees the other process's spend too
        SpendTracker(cap_usd=1.0, csv_path=p).add("rc", 1, 0, "x", usd=0.01)
