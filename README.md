# physician-scheduling-jp

# AIエージェントによる医師スケジュール最適化

**English summary:** An AI-agent rostering system for Japanese physician
dispatch under the 2024 work-style reform （医師の働き方改革）. The agent
receives natural-language input (Japanese descriptions of doctors'
availability and fixed weekly duties), orchestrates a CP-SAT solver and
an independent checker as its tools, explains infeasibility in plain
Japanese when a roster cannot be completed, and proposes verified
minimal relaxations for a human coordinator to decide on. The agent
never decides scheduling numbers itself: language is parsed into
structured, user-confirmed state; the solver decides; the checker
audits. All data is synthetic; all numbers in eval/results.md are
measured on the hardware stated there.

---

## これは何か

医局派遣を中心とする医師の月次勤務表を、公開された法制度の数値を根拠に
組み立てる個人プロジェクト。利用者は **勤務調整担当の医師**（当時、調整は
メール連絡で回り、専任の担当医が全体を束ねていた。その担当医が
このツールのユーザーである）。

形態は3テンプレート:

- **医局派遣型**: 大学の医局から地域病院 30–40 施設へ派遣する月次勤務表
  （規模はパラメータ。既定の大規模ティアは 60 名 × 35 施設・地方型
  プロファイル）。派遣先の勤務時間が本人の上限に **通算** される点が
  中核の難しさ。
- **病院当直表型**: 単一病院の当直＋日直＋待機。
- **診療科シフト型**: 単一診療科の日勤シフト。

## エージェントの構成

| 層 | 役割 | 実装 |
|---|---|---|
| 入力 | 日本語の自然文を受け、構造化して確認表を返す。解釈できない文は「未解析」と報告し、黙って捨てない | src/nl_parser.py（決定的パーサ＋任意の Ollama 経路） |
| 決定 | 法定上限をハード制約として内蔵したモデルを解く。解には目的関数値・下界・gap が付く | src/solver.py（OR-Tools CP-SAT） |
| 監査 | ソルバーと制約実装を共有しない独立チェッカーが、全ての表をルールID単位で監査する | src/checker.py |
| 説明・修復 | 充足不可能なら理由を平易な言葉で説明し、検証済みの最小緩和提案をコスト順に提示する（決めるのは人間） | src/diagnosis.py / src/explain.py |

自然文入力と不可行時の説明・修復提案という **着想自体は先行例がある**
（看護師病棟向けの実装など）。本プロジェクトの位置づけは、その着想を
「医局派遣＋医師の働き方改革の法規制」という文脈で実装し、再現可能な
ベンチマークと独立監査を付けた点にある。「世界初」「業界初」の類の
優先権の主張はしない。

## 充足の原則

必須枠（当直＋必須の日直）はハード制約である。求解は必ず
(a) 必須枠 100% 充足（チェッカーで違反 0）、または
(b) INFEASIBLE の証明＋診断＋検証済み緩和提案、のどちらかで終わる。
「黙って穴が空いた表」は出力しない。これが運用の底線であり、
担当医という役割が存在する理由そのものである。

## ルールの根拠

医師の働き方改革（2024年4月施行）の公開数値を厚生労働省資料で確認し、
出典付きで docs/rules.md に整理。領域構造（職位 8 層・枠分類 14 種・
距離 4 層・単価アンカー）は docs/domain-structure.md に出典付きで整理し、
単価は 作成者本人の証言（派遣当直 約10万円/回）で較正した
（市場中央値 6 万円を下限参照として併記）。

要点:

- 時間外上限: A水準 年960時間 / B・連携B 年1,860時間、個人は月100時間未満
  （面接指導の例外もモデル化している：受講済みの医師に限り月155時間を上限とする。年上限は不変）
- 副業・兼業の労働時間は **通算** する
- 連続勤務 28 時間 / 勤務間インターバル 9 時間を **時間単位** で判定
  （v1 の日粒度近似は廃止）
- 宿日直許可の算入スイッチ: 許可施設の寝当直は算入 5h、無許可では
  全時間が労働時間として算入される
- 本業固定パターン（曜日×AM/PM の外来・手術・講義等）が最も厳しい制約
  クラスであり、自然文入力が要る理由である

## 公平の定義

公平とは **同一職位内での派遣収入の均等化**（作成者本人の定義）。負担公平は
副次目標、職位間の収入差は報告のみで罰しない。premium 枠
（近距離×高単価×低負担）の配分政策は seniority_priority（既定）/
burden_equalized / hybrid を切替可能にし、職位別の premium 獲得率と
負担/収入比を全政策で報告してトレードオフを隠さない。

## 自己調整の仕組み

- **仮定レジストリ**（src/registry.py、params/assumptions.json）:
  単価・負担・欠勤率・需要分布など全パラメータに出典と確度を付け、
  月中実績で較正する（old → new と証拠が履歴に残る）。
- **モデル監査**（eval/model_audit.py）: 生成された表の創発統計を
  調査事実と照合し、FAIL はテスト失敗と同格に結果へ記録する。
- **重み自動調整**（src/tuning.py）: 政策目標に対して重みを探索し、
  到達不能なら Pareto 現実を報告する。

## すぐに使い始められる構成

施設固有の設定は TOML 1 ファイル（src/config.py）＋ルールライブラリ
（src/rules_lib.py）に集約される。規模（医師数・施設数）と地域
プロファイル（地方型/都市型）もパラメータである。

```bash
python -m src.cli --config samples/dispatch.toml --yes   # 医局派遣型
python -m src.cli --config samples/hospital.toml --yes   # 病院当直表型
python -m src.cli --config samples/dept.toml --yes       # 診療科シフト型
python -m src.cli --scenario dispatch --seed 42 --yes    # シナリオ直接指定
```

CLI は求解・監査に加えて、単一配置の理由説明と反実仮想の説明
（なぜ別の医師ではないのか、検証済みの拘束理由で答える）と
シフト交代探索のデモも表示する。緊急時（欠勤＋緊急枠）は
待機昇格→辞書式の最小変更再求解（段階 1 で変更最小化、段階 2 で
変更上限つき品質最適化）で修復し、Monte Carlo 評価で吸収率と
変更件数の分布を測っている（eval/results.md）。

## 学習モデルとの比較

masked PPO を対照アームとして収録: numpy 手書き版（src/ppo.py）と
PyTorch 版（src/ppo_torch.py）。PyTorch 版の本格学習は自己完結型の
Colab ノートブック（colab/ppo_torch_colab.ipynb、全コード内蔵・
末尾に JSON サマリ1行）で行い、数値は測定ハードウェアを必ず併記する。
v3 では CP-SAT の解から行動クローニングし PPO で微調整する蒸留
アーム（src/distill.py、ノートブック内にも同節を収録）を第 3 の
対照として追加した。PPO は主解法ではなく、実測で位置づけを
確かめるための対照である。

## 実測サマリ

ベンチマークスイート（10 シード × 3 規模＋ストレス変種）の結果は
eval/results.md に集約する。単一シードの数字を見出しには使わない。

## 使い方

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.cli            # 対話デモ（サンプル設定が既定）
.venv/bin/python -m eval.run_benchmark # ベンチマーク再現
make reproduce                         # 見出し数値の再現照合（quick）
.venv/bin/python -m pytest tests/      # テスト
```

## 構成

- `src/model.py` — データモデル（医師・枠・パラメータ）
- `src/generator.py` — plant-feasible な合成インスタンス生成（3テンプレート＋ストレス変種）
- `src/registry.py` — 仮定レジストリ（出典・確度つきパラメータと較正履歴）
- `src/rules_lib.py` / `src/config.py` — ルールライブラリと TOML 設定
- `src/solver.py` — CP-SAT モデル（求解＋変更最小化つき再求解＋診断用ガードモデル）
- `src/checker.py` — 独立チェッカー（ソルバーと実装を共有しない）
- `src/diagnosis.py` — 不可行診断と最小緩和提案
- `src/rolling.py` — ローリング 3 か月・月中実績取り込み・月末予測
- `src/robustness.py` — Monte Carlo 欠勤シミュレーション
- `src/swap.py` / `src/explain.py` — シフト交代探索・配置理由の説明
- `src/tuning.py` — 重み自動調整
- `src/greedy.py` — 人間の担当医を模した貪欲ベースライン
- `src/nl_parser.py` — 日本語自然文 → 構造化
- `src/ppo.py` / `src/ppo_torch.py` — masked PPO（numpy / PyTorch）
- `src/bounds.py` / `src/lns.py` — 分解下界（導出は docs/model.md）・大規模近傍探索
- `src/distill.py` — CP-SAT からの行動クローニング＋PPO 微調整（蒸留アーム）
- `src/validation.py` — 入力検証層（矛盾は診断へ、形式不正は名前付きエラーで拒否）
- `src/cli.py` — 端末デモ
- `docs/` — rules.md（法根拠）/ model.md（定式化）/ domain-structure.md（領域構造）
- `eval/` — ベンチマーク・結果・外部ベンチマーク用アダプタ（INRC / MiniZinc）
- `colab/` — 自己完結型 PPO ノートブック

## データと範囲について

- データは全て合成（seed 固定の生成器）。実在の病院・医師・企業の
  データ、過去の業務で得た情報は一切使っていない。ルールは公開資料と
  プロジェクトオーナー本人の証言のみに拠る。
- 本プロジェクトは研究・展示用であり、実務の労務管理の代替ではない。
- 既知の限界は eval/results.md に明記している。
