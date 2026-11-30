# Raw vs Supermodel CLI: 20261129-165535

Example `churn`, 3 repeat(s) per agent and arm, steps: eda_overview, eda_region, target_encoding, fe_missing_count, fe_user_aggregates, recall, reproduce, write_report. 2.1.332 (Claude Code), codex-cli 0.172.0, supermodel @ 0fba120 **+ 25 uncommitted file(s)**.

Goal: the CLI arm is significantly faster and cheaper. Target saving 25%; a saving counts only if its 95% CI is above zero.

**Sample mode (apples to apples):** setup (setup, freeze, baseline, lightgbm) ran once per arm; each sampled task then ran 3× from a fresh copy of that arm's post-setup snapshot. The verdict covers the sampled tasks only, summed per repeat. Setup is reported separately below.

## Verdict (all sampled tasks, setup excluded)

| agent | metric | raw (mean) | cli (mean) | saved | 95% CI | verdict |
|---|---|---|---|---|---|---|
| claude:sonnet | time to completion | 17.1 min | 13.7 min | +20% | +15% to +26% | smaller, below 25% target |
| claude:sonnet | tokens, total (incl. cache reads) | 883,178 | 2,981,680 | -238% | -268% to -202% | **WORSE** |
| claude:sonnet | tokens, uncached (input + cache writes + output) | 167,163 | 364,392 | -118% | -125% to -110% | **WORSE** |
| claude:sonnet | cost | $0.90 | $2.03 | -125% | -134% to -116% | **WORSE** |

## Verdict per task

| agent | task | raw tokens | cli tokens | tokens saved (95% CI) | raw time | cli time | time saved (95% CI) |
|---|---|---|---|---|---|---|---|
| claude:sonnet | eda_overview | 68,957 | 212,099 | -208% (-245% to -159%) ✘ | 76s | 99s | -31% (-76% to +4%) |
| claude:sonnet | eda_region | 104,346 | 364,981 | -250% (-299% to -191%) ✘ | 65s | 120s | -83% (-115% to -57%) ✘ |
| claude:sonnet | target_encoding | 135,991 | 378,299 | -178% (-227% to -137%) ✘ | 2.4 min | 92s | +37% (+35% to +39%) ✔ |
| claude:sonnet | fe_missing_count | 118,395 | 342,873 | -190% (-204% to -170%) ✘ | 117s | 105s | +10% (-8% to +27%) |
| claude:sonnet | fe_user_aggregates | 95,770 | 684,438 | -615% (-751% to -503%) ✘ | 2.4 min | 2.1 min | +12% (-4% to +23%) |
| claude:sonnet | recall | 112,939 | 68,938 | +39% (+22% to +51%) ✔ | 100s | 79s | +21% (+15% to +27%) |
| claude:sonnet | reproduce | 124,610 | 639,302 | -413% (-586% to -232%) ✘ | 4.4 min | 2.1 min | +52% (+47% to +57%) ✔ |
| claude:sonnet | write_report | 122,171 | 290,749 | -138% (-235% to -50%) ✘ | 115s | 75s | +35% (+18% to +49%) ✔ |

✔ significant saving (≥ target, CI above 0); ✘ significantly worse; otherwise inconclusive.

## Setup (one-time, not in the verdict)

| agent | arm | tokens | cost | time | checks |
|---|---|---|---|---|---|
| claude:sonnet | raw | 452,479 | $0.46 | 3.9 min | 4/4 |
| claude:sonnet | cli | 871,142 | $0.64 | 3.2 min | 6/6 |

claude:sonnet, cost: the cli setup costs $0.18 more and the sampled tasks don't save any, so it isn't recovered.

claude:sonnet, time: the cli setup was no more expensive (-43s difference).

claude:sonnet, tokens: the cli setup costs 418,663 more and the sampled tasks don't save any, so it isn't recovered.

## Did each arm finish the work?

| agent | raw checks passed | cli checks passed | raw errors/timeouts | cli errors/timeouts | raw top-level .py files | cli top-level .py files | cli approvals per run |
|---|---|---|---|---|---|---|---|
| claude:sonnet | 24/24 | 40/48 | 0 | 0 | 3 | 0 | 1 |

## Flags

- **claude:sonnet**: the cli arm passed fewer task checks (83% vs 100% raw). Some of its savings may come from not finishing. Read the transcripts.

## Per step (medians across repeats)

Where the savings come from. Small per-step gaps are noise; the verdict above is what counts.

### claude:sonnet

| step | raw tokens | cli tokens | saved | raw time | cli time | saved | checks raw / cli |
|---|---|---|---|---|---|---|---|
| eda_overview | 68,802 | 219,506 | -219% | 85s | 109s | -28% | 3/3 / 6/6 |
| eda_region | 104,063 | 375,896 | -261% | 62s | 113s | -83% | 3/3 / 6/6 |
| target_encoding | 126,884 | 359,085 | -183% | 2.5 min | 92s | +37% | 3/3 / 6/6 |
| fe_missing_count | 118,889 | 349,830 | -194% | 115s | 104s | +10% | 3/3 / 9/9 |
| fe_user_aggregates | 94,400 | 668,164 | -608% | 2.5 min | 118s | +21% | 3/3 / 3/6 |
| recall | 109,310 | 68,986 | +37% | 98s | 78s | +21% | 3/3 / 3/3 |
| reproduce | 124,389 | 649,118 | -422% | 4.2 min | 2.1 min | +51% | 3/3 / 3/6 |
| write_report | 123,073 | 279,071 | -127% | 116s | 78s | +33% | 3/3 / 4/6 |

