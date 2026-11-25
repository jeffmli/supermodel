---
description: Update the project brief (memory/brief.md) when the problem definition changes
argument-hint: [what changed]
---
The modeler says the project definition changed: $ARGUMENTS

1. Read memory/brief.md and supermodel.yaml.
2. Re-ask only the intake questions this change touches, one at a time, with an example answer each. "Not sure" is recorded as an open question, never guessed.
3. Read the revised brief back as a summary and ask the modeler to confirm before writing.
4. Update memory/brief.md (keep it under 60 lines) and append a dated entry to memory/decisions.md explaining the change.
5. Flag anything that now conflicts with the frozen eval (prediction moment, target definition, time gap, leakage rules in eval/spec.md). Do not edit eval/ or the split/holdout/metric sections; if the eval must change, tell the modeler the exact command: `sudo supermodel unfreeze --reason "..."`.
