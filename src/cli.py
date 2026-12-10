"""End-to-end terminal demo.

Flow: 種類を選択 -> 合成インスタンス生成 -> 日本語の自然文で医師の状態を
入力（決定的パーサ）-> 構造化結果を表で確認 -> CP-SAT で求解 ->
独立チェッカーで監査 -> 緊急の欠勤を注入して最小変更で再求解 ->
小規模インスタンスで PPO と CP-SAT を比較。

Usage:
  python -m src.cli [--scenario dispatch|hospital|dept] [--seed N]
                    [--ppo-episodes N] [--yes]
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from pathlib import Path

from . import checker, config as cfgmod, diagnosis, explain, nl_parser, ppo, solver, swap
from .generator import GENERATORS, gen_hospital
from .model import Slot

DEFAULT_SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "dispatch.toml"

# Demo NL input: uses the first three generated doctor names, so it is
# built dynamically in main(). One deliberately unparseable sentence is
# included to show the 未解析 reporting.
DEMO_TEMPLATES = [
    "{n0}先生は火曜と金曜は派遣不可",
    "{n1}の当直は月曜と木曜のみ可",
    "{n2}先生は第2土曜は希望休",
    "{n0}の当直は月4回まで",
    "{n1}先生は当直の翌日は日直不可",
    "{n2}は来月から頑張ります",  # 未解析になる例
]


def _report(tag, inst, roster, extra=""):
    rep = checker.check(inst, roster)
    print(f"[{tag}] 充足 {rep['filled']}/{rep['n_slots']} "
          f"({rep['fill_rate']:.1%}) / ハード違反 {rep['n_violations']} 件 / "
          f"公平スプレッド {rep['fairness_spread']} / "
          f"希望休充足率 {rep['pref_rate']:.1%} {extra}")
    for v in rep["violations"][:10]:
        print(f"    違反 {v['rule']}: {v['doctor']} day={v['day']} {v['detail']}")
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None,
                    help="TOML設定ファイル（省略時は同梱サンプルでゼロコンフィグ実行）")
    ap.add_argument("--scenario", default=None,
                    choices=list(GENERATORS.keys()))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ppo-episodes", type=int, default=150)
    ap.add_argument("--quick", action="store_true",
                    help="求解と監査までで終了（再排班・PPO比較を省略）")
    ap.add_argument("--skip-ppo", action="store_true", help="PPO比較を省略")
    ap.add_argument("--yes", action="store_true", help="確認を自動承認（デモ用）")
    args = ap.parse_args()

    print("=" * 68)
    if args.scenario is not None and args.config is None:
        print(f"シナリオ種類: {args.scenario}")
        inst = GENERATORS[args.scenario](seed=args.seed)
    else:
        cfg_path = args.config or str(DEFAULT_SAMPLE)
        print(f"設定ファイル: {cfg_path}（施設固有の設定はこの1ファイルのみ）")
        cfg = cfgmod.load_config(cfg_path)
        inst = cfgmod.build_instance(cfg)
        v = cfgmod.validate(inst)
        for w in v["warnings"]:
            print(f"検証 警告: {w}")
        if v["errors"]:
            for e in v["errors"]:
                print(f"検証 エラー: {e}")
            print("設定に矛盾があるため求解を中止しました。")
            return
        print("設定検証: OK（矛盾なし）")
    print(f"インスタンス: 医師 {len(inst.doctors)} 名 / 枠 {len(inst.slots)} 件 "
          f"/ {inst.year}年{inst.month}月（{inst.days}日間・全て合成データ）")

    # --- natural language input -------------------------------------------
    names = [d.name for d in inst.doctors[:3]]
    text = "。".join(t.format(n0=names[0], n1=names[1], n2=names[2])
                     for t in DEMO_TEMPLATES) + "。"
    print("\n--- 自然文入力（日本語） ---")
    print(text)
    parsed = nl_parser.parse(text, inst.doctors)
    print("\n--- 構造化結果（確認用） ---")
    print(nl_parser.format_updates(inst, parsed["updates"]))
    if parsed["unparsed"]:
        print("未解析（無視せず報告）:", " / ".join(parsed["unparsed"]))
    if not args.yes:
        ans = input("この内容で確定しますか？ [y/N] ")
        if ans.strip().lower() != "y":
            print("中止しました。")
            return
    else:
        print("（--yes のため自動確定）")
    inst = nl_parser.apply_updates(inst, parsed["updates"])

    # --- solve -------------------------------------------------------------
    print("\n--- CP-SAT 求解 ---")
    t0 = time.time()
    res = solver.solve(inst)
    print(f"status={res['status']} objective={res['objective']} "
          f"bound={res['bound']} gap={res['gap'] if res['gap'] is None else round(res['gap'], 4)} "
          f"wall={res['wall_s']:.2f}s")
    if res["status"] == "INFEASIBLE":
        # Doctrine: never a silent hole -- diagnosis + relaxation
        # proposals for the coordinator to decide on.
        print("\n--- 不可行診断（必須枠を満たせない理由と緩和提案） ---")
        diag = diagnosis.diagnose(inst)
        print(diag["report"])
        if diag["proposals"]:
            print(diagnosis.format_proposals(diag["proposals"]))
        return
    _report("初期解", inst, res["roster"])
    roster = res["roster"]

    # --- per-assignment explanation + swap demo -------------------------
    demo_slot = next((s for s in inst.slots
                      if roster.get(s.id) is not None and s.critical), None)
    if demo_slot is not None:
        print("\n--- 配置理由（単一配置の説明） ---")
        print(explain.explain_assignment(inst, roster, demo_slot.id))
        print("\n--- 反実仮想（なぜ別の医師ではないのか） ---")
        alt = next((d for d in inst.doctors
                    if d.id != roster[demo_slot.id] and not d.on_posting),
                   None)
        if alt is not None:
            print(explain.explain_not_assigned(inst, roster,
                                               demo_slot.id, alt.id))
        print("\n--- シフト交代探索（上記医師がその枠を外したい場合） ---")
        sw = swap.find_swaps(inst, roster, roster[demo_slot.id],
                             demo_slot.id, max_results=3)
        print(swap.format_result(sw))
    if args.quick:
        return

    # --- emergency re-scheduling -------------------------------------------
    print("\n--- 緊急再排班（欠勤＋緊急枠） ---")
    target = None
    for s in sorted(inst.slots, key=lambda s: s.day):
        if s.kind == "night" and 10 <= s.day <= 20 and roster.get(s.id) is not None:
            target = (roster[s.id], s)
            break
    if target is None:
        print("対象の当直が無いため再排班デモを省略")
    else:
        did, slot0 = target
        doc = inst.doctor(did)
        print(f"事象: {doc.name} が {slot0.day}日（{slot0.site} 当直）を欠勤")
        blocked = {(did, s.id) for s in inst.slots if s.day == slot0.day}
        inst2 = inst.clone()
        new_id = max(s.id for s in inst2.slots) + 1
        wd = inst2.weekday_of(min(slot0.day + 1, inst2.days))
        inst2.slots.append(Slot(id=new_id, site=slot0.site,
                                day=min(slot0.day + 1, inst2.days), weekday=wd,
                                kind="day", skill=slot0.skill))
        print(f"追加: {slot0.day + 1}日に緊急の日直枠（{slot0.site}）")
        res2 = solver.solve(inst2, base_roster=roster, blocked=blocked)
        print(f"再求解 status={res2['status']} 変更 {res2['changes']} 件 "
              f"wall={res2['wall_s']:.2f}s")
        _report("再排班後", inst2, res2["roster"])

    # --- PPO comparison on small instances ---------------------------------
    if args.skip_ppo:
        return
    print("\n--- PPO vs CP-SAT（小規模: 病院当直表型 14日・11名） ---")
    train_insts = [gen_hospital(seed=100 + i, n_doctors=11, days=14)
                   for i in range(4)]
    test_insts = [gen_hospital(seed=200 + i, n_doctors=11, days=14)
                  for i in range(3)]
    t0 = time.time()
    policy, hist = ppo.train(train_insts, episodes=args.ppo_episodes, seed=0)
    print(f"PPO 学習: {args.ppo_episodes} episodes, {time.time() - t0:.1f}s, "
          f"最終50ep平均報酬 {np.mean(hist[-50:]):.2f}")
    rows = []
    for ti, tinst in enumerate(test_insts):
        r_ppo, t_ppo = ppo.run_policy(policy, tinst, greedy=True)
        rep_ppo = checker.check(tinst, r_ppo)
        t1 = time.time()
        r_sat = solver.solve(tinst, time_limit_s=10.0)
        t_sat = time.time() - t1
        rep_sat = checker.check(tinst, r_sat["roster"])
        rows.append((ti, rep_ppo, t_ppo, rep_sat, t_sat))
        print(f"instance {ti}: PPO 充足率 {rep_ppo['fill_rate']:.1%} "
              f"違反 {rep_ppo['n_violations']} proxy {rep_ppo['proxy_cost']:.0f} "
              f"{t_ppo * 1000:.0f}ms | CP-SAT 充足率 {rep_sat['fill_rate']:.1%} "
              f"違反 {rep_sat['n_violations']} proxy {rep_sat['proxy_cost']:.0f} "
              f"{t_sat:.2f}s")
    print("（proxy はチェッカー定義のコスト: 未充足×10000 + 公平×50 + 希望外し×10。"
          "詳細は eval/results.md）")


if __name__ == "__main__":
    main()
