# ⚖️ AgentStacks Cross-Source Conflict Ledger (`CONFLICTS.md`)

> **Anthropic Knowledge Wiki Principle**: When two primary sources or masters contradict each other,
> preserve BOTH claims with exact provenance and define explicit scope boundaries instead of silently overwriting either side.
> Summary: **0** total conflict(s) (`open=0`, `scoped=0`, `resolved=0`).

No recorded cross-source conflicts yet.

Record a new contradiction via:
```bash
python3 .agents/skills/study/scripts/wiki_conflicts.py record \
  --id <conflict-slug> --topic "<topic>" --domains "<d1,d2>" \
  --pos-a "<cardA>|<sourceA>|<claimA>|<scopeA>" \
  --pos-b "<cardB>|<sourceB>|<claimB>|<scopeB>" \
  --boundary "<when to apply A vs B>" --status scoped
```
