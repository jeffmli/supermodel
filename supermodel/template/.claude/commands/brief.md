---
description: Update the project brief (memory/brief.md) when the problem definition changes
argument-hint: [what changed]
---
The modeler says the project definition changed: $ARGUMENTS

1. Read memory/brief.md and supermodel.yaml.
2. Update the brief from the new context. Change only what the context touches. Anything unclear goes in the brief as an open question; do not ask and do not guess.
3. Update memory/brief.md (keep it under 60 lines), append a dated entry to memory/decisions.md explaining the change, then reply with one short summary of what changed and the open questions.
4. Flag anything that now conflicts with the frozen eval (prediction moment, target definition, time gap, leakage rules in eval/spec.md). Do not edit eval/, and do not change pinned supermodel.yaml sections unless the modeler explicitly asks for that override (see CLAUDE.md); if the eval must change, it has to be unfrozen: with `trust: standard` offer to run `supermodel unfreeze --reason "..."` (they approve it); with `trust: strict` tell them the exact command, `sudo supermodel unfreeze --reason "..."`.
