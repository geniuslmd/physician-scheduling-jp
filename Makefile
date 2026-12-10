# One-command reproduction of the headline numbers (v3 workstream M).
# quick: NL eval + model audit + PPO check + benchmark suite --quick
#        (roughly 10-20 min on the reference VM)
# full:  full benchmark suite + full v3 runner
#        (roughly 1.5-2.5 h on the reference VM)
.PHONY: reproduce reproduce-full test
reproduce:
	.venv/bin/python scripts/reproduce.py --tier quick

reproduce-full:
	.venv/bin/python scripts/reproduce.py --tier full

test:
	.venv/bin/python -m pytest tests/ -q
