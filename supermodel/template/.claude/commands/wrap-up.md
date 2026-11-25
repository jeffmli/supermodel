---
description: End the session — log, decisions, state.md, commit
---
1. Append to memory/sessions/<today>.md (create if needed): what was tried, results with experiment IDs, what was learned. Write it to a temp file and pass it with --log.
2. Append any durable choice to memory/decisions.md, including EDA findings that changed what gets modeled.
3. Run `supermodel wrap-up --log <file> --next "<step>" [--next ...] [--hypothesis "..."] [--question "..."]`. It rewrites memory/state.md's facts (best, champion, baseline, eval version) from the ledger and champion.json, keeps it under 40 lines, and commits memory/ and experiments/ as `session: YYYY-MM-DD`.
4. Read state.md back to the modeler in 3 lines.
