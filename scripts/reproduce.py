"""One-command reproduction of the headline numbers (v3 workstream M).

    make reproduce         # quick tier
    make reproduce-full    # full tier
    .venv/bin/python scripts/reproduce.py [--tier quick|full]

The benchmark suite is run in a throwaway copy of the project (a
"clean checkout" state) so the recorded raw files under eval/ are
never overwritten. Headline numbers are diffed against
eval/reproduce_expected.json and reported PASS/FAIL per headline;
the exit code is 0 only if every headline passes.

Tiers:
  quick -- NL eval (200 cases, grammar), model audit, PPO fixed-arm
           check, and the benchmark suite in its own --quick mode.
           Runtime: roughly 10-20 min on the reference VM.
  full  -- the full benchmark suite + the full v3 runner
           (eval/run_v3.py). Runtime: roughly 1.5-2.5 h on the
           reference VM (1.5 effective vCPUs); plan accordingly.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / ".venv" / "bin" / "python"
EXPECTED = json.loads((ROOT / "eval" / "reproduce_expected.json")
                      .read_text(encoding="utf-8"))

RESULTS = []


def check(name, ok, detail):
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return ok


def run_nl():
    sys.path.insert(0, str(ROOT))
    from eval.nl_eval import run_eval_v3
    out = run_eval_v3(ollama_bin=None)
    exp = EXPECTED["nl_grammar"]
    check("NL eval cases", out["n_cases"] == exp["n_cases"],
          f"{out['n_cases']} cases (expected {exp['n_cases']})")
    check("NL grammar accuracy (200 cases)",
          len(out["failures_grammar"]) == exp["failures"],
          f"{out['n_cases'] - len(out['failures_grammar'])}/"
          f"{out['n_cases']} correct, "
          f"{len(out['failures_grammar'])} failures "
          f"(expected {exp['failures']})")


def run_audit_check():
    sys.path.insert(0, str(ROOT))
    from eval.model_audit import run_audit
    rep = run_audit()
    exp = EXPECTED["model_audit"]
    check("Model audit", rep["all_pass"] == exp["all_pass"]
          and len(rep["checks"]) == exp["n_checks"],
          f"{sum(c['pass'] for c in rep['checks'])}/"
          f"{len(rep['checks'])} checks pass")


def run_ppo_check():
    sys.path.insert(0, str(ROOT))
    from src import checker, ppo
    from src.generator import gen_hospital
    train = [gen_hospital(seed=s, n_doctors=11, days=14)
             for s in range(100, 104)]
    test = [gen_hospital(seed=s, n_doctors=11, days=14)
            for s in range(200, 203)]
    pol, _hist = ppo.train(train, episodes=200, seed=0, verbose=False)
    rows = []
    for t in test:
        roster, _wall = ppo.run_policy(pol, t, greedy=True)
        rep = checker.check(t, roster)
        rows.append({"critical_fill": rep["critical_fill_rate"],
                     "violations": rep["n_violations"],
                     "proxy": rep["proxy_cost"]})
    exp = EXPECTED["ppo_numpy_fixed"]
    worst = max(r["proxy"] for r in rows)
    check("PPO (fixed) critical fill",
          all(r["critical_fill"] == 1.0 for r in rows),
          f"critical fill {[r['critical_fill'] for r in rows]}")
    check("PPO (fixed) violations",
          all(r["violations"] == 0 for r in rows),
          f"violations {[r['violations'] for r in rows]}")
    check("PPO (fixed) no proxy blow-up",
          worst < exp["max_proxy"],
          f"proxies {[r['proxy'] for r in rows]} "
          f"(threshold {exp['max_proxy']}; v2 blow-up was 2,002,350)")


def _copy_checkout(dst: Path):
    for name in ("src", "eval", "params", "tests"):
        shutil.copytree(ROOT / name, dst / name,
                        ignore=shutil.ignore_patterns("__pycache__"))


def run_suite(tier):
    tmp = Path(tempfile.mkdtemp(prefix="physician-repro-"))
    try:
        _copy_checkout(tmp)
        t0 = time.time()
        cmd = [str(PY), "-m", "eval.run_benchmark"]
        if tier == "quick":
            cmd.append("--quick")
        r = subprocess.run(cmd, cwd=tmp, capture_output=True,
                           text=True, timeout=6 * 3600)
        if r.returncode != 0:
            check("Benchmark suite runs", False,
                  f"exit {r.returncode}: {r.stderr[-400:]}")
            return
        raw = json.loads((tmp / "eval" / "benchmark_raw.json")
                         .read_text(encoding="utf-8"))
        wall = time.time() - t0
        bad = []
        for scale in ("small", "medium", "large"):
            for row in raw["suite"][scale]["rows"]:
                if not (row["critical_fill"] == 1.0
                        and row["violations"] == 0):
                    bad.append((scale, row["seed"]))
        check("Suite doctrine (fill 1.0 / violations 0)",
              not bad, f"violating rows: {bad or 'none'} "
              f"(suite wall {wall:.0f}s, tier {tier})")
        stress_ok = all(row["doctrine_ok"] for row in raw["stress"])
        check("Suite stress doctrine (solve-clean or "
              "infeasible + diagnosis + verified relaxation)",
              stress_ok,
              f"{sum(row['doctrine_ok'] for row in raw['stress'])}"
              f"/{len(raw['stress'])} doctrine-ok")
        if tier == "full":
            t0 = time.time()
            r = subprocess.run([str(PY), "-m", "eval.run_v3"], cwd=tmp,
                               capture_output=True, text=True,
                               timeout=6 * 3600)
            if r.returncode != 0:
                check("v3 runner runs", False,
                      f"exit {r.returncode}: {r.stderr[-400:]}")
                return
            v3 = json.loads((tmp / "eval" / "v3_raw.json")
                            .read_text(encoding="utf-8"))
            med = v3["medium"]["120s"]["rows"]
            proven = sum(1 for row in med
                         if row["status"] == "OPTIMAL")
            check("v3 medium 120s tier completes",
              len(med) == EXPECTED["v3"]["medium_120s_seeds"],
              f"{len(med)} seeds, {proven} proven OPTIMAL "
              f"(v3 runner wall {time.time() - t0:.0f}s; the recorded "
              "run's OPTIMAL count is reported in results.md, "
              "incumbents vary with machine load)")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", choices=("quick", "full"),
                    default="quick")
    args = ap.parse_args()
    print(f"=== reproduction tier: {args.tier} ===", flush=True)
    run_nl()
    run_audit_check()
    run_ppo_check()
    run_suite(args.tier)
    n_pass = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"=== {n_pass}/{len(RESULTS)} headlines PASS ===")
    sys.exit(0 if n_pass == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
