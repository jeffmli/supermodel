"""Does the CLI make the same work significantly cheaper and faster? One verdict per agent.

    .venv/bin/python cli_tests/report.py cli_tests/results/<run_id> [--target 0.25]

Unit of measurement: one full scenario run (all steps, one fresh workspace) per agent, arm and
repeat. For each metric:
  saved   = 1 - mean(cli) / mean(raw)        positive: the CLI used less
  95% CI  = bootstrap over repeats (each arm resampled independently, 10,000 draws, fixed seed)
  verdict = SIGNIFICANT  CI above 0 and saved >= --target
            smaller, below target   CI above 0 but saved < target
            inconclusive            CI includes 0 (or fewer than 3 repeats per arm)
            WORSE                   CI below 0
Time to completion counts the cli arm's scripted modeler step (freeze), since a real modeler
does it too. A saving only counts if the cli arm finished at least as many tasks: if it passed
fewer checks, the verdict is flagged.

Writes report.md next to results.jsonl and prints it.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

METRICS = [  # key, label, format
    ("time", "time to completion", "s"),
    ("tok", "tokens, total (incl. cache reads)", "tok"),
    ("fresh", "tokens, uncached (input + cache writes + output)", "tok"),
    ("usd", "cost", "usd"),
]


def fmt(x, kind):
    if x is None:
        return "n/a"
    return {"tok": f"{x:,.0f}", "s": f"{x / 60:.1f} min" if x >= 120 else f"{x:.0f}s",
            "usd": f"${x:.2f}", "pct": f"{x:+.0%}", "n": f"{x:g}"}[kind]


def bootstrap_saved(raw, cli, n=10_000, seed=0):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        r = st.mean(rng.choices(raw, k=len(raw)))
        c = st.mean(rng.choices(cli, k=len(cli)))
        if r:
            out.append(1 - c / r)
    out.sort()
    return out[int(0.025 * len(out))], out[int(0.975 * len(out)) - 1]


def verdict(raw, cli, target):
    if not raw or not cli or not st.mean(raw):
        return None, (None, None), "n/a"
    saved = 1 - st.mean(cli) / st.mean(raw)
    if min(len(raw), len(cli)) < 3:
        return saved, (None, None), "inconclusive (fewer than 3 repeats)"
    lo, hi = bootstrap_saved(raw, cli)
    if lo > 0:
        v = "**SIGNIFICANT**" if saved >= target else f"smaller, below {target:.0%} target"
    elif hi < 0:
        v = "**WORSE**"
    else:
        v = "inconclusive"
    return saved, (lo, hi), v


def scenario_totals(rows):
    """(agent, arm, repeat) -> totals over the steps of that scenario run."""
    tot = defaultdict(lambda: defaultdict(float))
    for r in rows:
        t = tot[(r.get("agent", "claude:default"), r["arm"], r["repeat"])]
        k = r["tokens"]
        t["tok"] += k["total"]
        t["fresh"] += k["input"] + k["cache_write"] + k["output"]
        t["time"] += r["wall_s"] + (r.get("modeler") or {}).get("seconds", 0)
        t["agent_time"] += r["wall_s"]
        if r.get("cost_usd") is None:
            t["no_cost"] = 1
        t["usd"] += r.get("cost_usd") or 0
        t["checks"] += sum(r["checks"].values())
        t["checks_n"] += len(r["checks"])
        t["errors"] += 0 if r["ok"] else 1
        t["py_top"] = max(t["py_top"], r["py_files_top"])
        t["approvals"] += r.get("approvals", 0)
    return tot


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--target", type=float, default=0.25, help="saving that counts as significant (default 0.25)")
    a = ap.parse_args(argv)
    d = Path(a.run_dir)
    rows = [json.loads(l) for l in (d / "results.jsonl").read_text().splitlines() if l.strip()]
    meta = json.loads((d / "meta.json").read_text())
    latest = {}  # a resumed session replaces its earlier row
    for r in rows:
        latest[(r.get("agent"), r["arm"], r["step"], r["repeat"], r.get("phase"))] = r
    rows = [r for r in latest.values()
            if not (r.get("rate_limited") or "you've hit your" in (r.get("reply_head") or "").lower())]
    prefix_rows = [r for r in rows if r.get("phase") == "prefix"]
    rows = [r for r in rows if r.get("phase") != "prefix"]
    agents = list(dict.fromkeys(r.get("agent", "claude:default") for r in rows))
    tot = scenario_totals(rows)

    def series(agent, arm, key):
        vals = [v for (g, a_, _), v in sorted(tot.items()) if g == agent and a_ == arm]
        if key == "usd" and any(v.get("no_cost") for v in vals):
            return []
        return [v[key] for v in vals]

    L = [f"# Raw vs Supermodel CLI: {meta['run_id']}", "",
         f"Example `{meta['example']}`, {meta['repeats']} repeat(s) per agent and arm, steps: "
         f"{', '.join(meta['steps'])}. {meta.get('claude_version') or ''}"
         + (f", {meta['codex_version']}" if meta.get("codex_version") else "")
         + f", supermodel @ {meta['supermodel_commit']}"
         + (f" **+ {len(meta['supermodel_dirty'])} uncommitted file(s)**" if meta.get("supermodel_dirty") else "")
         + ".", "",
         f"Goal: the CLI arm is significantly faster and cheaper. Target saving {a.target:.0%}; "
         "a saving counts only if its 95% CI is above zero.", "",
         *([f"**Sample mode (apples to apples):** setup ({', '.join(meta.get('prefix', []))}) ran once per arm; "
            f"each sampled task then ran {meta['repeats']}× from a fresh copy of that arm's post-setup snapshot. "
            "The verdict covers the sampled tasks only, summed per repeat. Setup is reported separately below.", ""]
           if meta.get("mode") == "sample" else []),
         "## Verdict" + (" (all sampled tasks, setup excluded)" if meta.get("mode") == "sample" else ""), "",
         "| agent | metric | raw (mean) | cli (mean) | saved | 95% CI | verdict |", "|---|---|---|---|---|---|---|"]
    flags = []
    for g in agents:
        for key, label, kind in METRICS:
            raw, cli = series(g, "raw", key), series(g, "cli", key)
            if not raw and not cli:
                continue
            saved, (lo, hi), v = verdict(raw, cli, a.target)
            ci = f"{lo:+.0%} to {hi:+.0%}" if lo is not None else "–"
            L.append(f"| {g} | {label} | {fmt(st.mean(raw) if raw else None, kind)} | "
                     f"{fmt(st.mean(cli) if cli else None, kind)} | {fmt(saved, 'pct')} | {ci} | {v} |")
        rc = [sum(series(g, arm, "checks")) / max(1, sum(series(g, arm, "checks_n"))) for arm in ("raw", "cli")]
        if rc[1] < rc[0]:
            flags.append(f"- **{g}**: the cli arm passed fewer task checks ({rc[1]:.0%} vs {rc[0]:.0%} raw). "
                         "Some of its savings may come from not finishing. Read the transcripts.")

    if meta.get("mode") == "sample":
        L += ["", "## Verdict per task", "",
              "| agent | task | raw tokens | cli tokens | tokens saved (95% CI) | raw time | cli time | time saved (95% CI) |",
              "|---|---|---|---|---|---|---|---|"]
        for g in agents:
            for s_ in meta["tasks"]:
                def col(arm, f):
                    return [f(r) for r in rows if r.get("agent") == g and r["arm"] == arm and r["step"] == s_]
                cells = []
                for f, kind in ((lambda r: r["tokens"]["total"], "tok"), (lambda r: r["wall_s"], "s")):
                    raw, cli = col("raw", f), col("cli", f)
                    sv, (lo, hi), v = verdict(raw, cli, a.target)
                    ci = f" ({lo:+.0%} to {hi:+.0%})" if lo is not None else ""
                    mark = " ✔" if "SIGNIFICANT" in v else (" ✘" if "WORSE" in v else "")
                    cells.append([fmt(st.mean(raw) if raw else None, kind), fmt(st.mean(cli) if cli else None, kind),
                                  f"{fmt(sv, 'pct')}{ci}{mark}"])
                L.append(f"| {g} | {s_} | " + " | ".join(" | ".join(c) for c in cells) + " |")
        L += ["", "✔ significant saving (≥ target, CI above 0); ✘ significantly worse; otherwise inconclusive."]

        L += ["", "## Setup (one-time, not in the verdict)", "",
              "| agent | arm | tokens | cost | time | checks |", "|---|---|---|---|---|---|"]
        setup = {}
        for g in agents:
            for arm in ("raw", "cli"):
                P = [r for r in prefix_rows if r.get("agent") == g and r["arm"] == arm]
                if not P:
                    continue
                tok = sum(r["tokens"]["total"] for r in P)
                usd = sum(r.get("cost_usd") or 0 for r in P)
                tm = sum(r["wall_s"] + (r.get("modeler") or {}).get("seconds", 0) for r in P)
                ck = f"{sum(sum(r['checks'].values()) for r in P)}/{sum(len(r['checks']) for r in P)}"
                setup[(g, arm)] = {"tok": tok, "usd": usd, "time": tm}
                L.append(f"| {g} | {arm} | {fmt(tok, 'tok')} | {fmt(usd, 'usd')} | {fmt(tm, 's')} | {ck} |")
            n_tasks = max(1, len(meta["tasks"]))
            for key, label, kind in (("usd", "cost", "usd"), ("time", "time", "s"), ("tok", "tokens", "tok")):
                if (g, "raw") not in setup or (g, "cli") not in setup:
                    break
                extra = setup[(g, "cli")][key] - setup[(g, "raw")][key]
                raw, cli = series(g, "raw", key), series(g, "cli", key)
                if not raw or not cli:
                    continue
                per_task = (st.mean(raw) - st.mean(cli)) / n_tasks
                if extra <= 0:
                    L.append(f"\n{g}, {label}: the cli setup was no more expensive ({fmt(extra, kind)} difference).")
                elif per_task > 0:
                    L.append(f"\n{g}, {label}: the cli setup costs {fmt(extra, kind)} more, recovered after "
                             f"~{extra / per_task:.1f} tasks at the sampled average saving of {fmt(per_task, kind)}/task.")
                else:
                    L.append(f"\n{g}, {label}: the cli setup costs {fmt(extra, kind)} more and the sampled tasks "
                             "don't save any, so it isn't recovered.")

    L += ["", "## Did each arm finish the work?", "",
          "| agent | raw checks passed | cli checks passed | raw errors/timeouts | cli errors/timeouts | "
          "raw top-level .py files | cli top-level .py files | cli approvals per run |", "|---|---|---|---|---|---|---|---|"]
    for g in agents:
        def pc(arm):
            p, n = sum(series(g, arm, "checks")), sum(series(g, arm, "checks_n"))
            return f"{p:.0f}/{n:.0f}" if n else "–"
        L.append(f"| {g} | {pc('raw')} | {pc('cli')} | {sum(series(g, 'raw', 'errors')):.0f} | "
                 f"{sum(series(g, 'cli', 'errors')):.0f} | {fmt(st.median(series(g, 'raw', 'py_top') or [0]), 'n')} | "
                 f"{fmt(st.median(series(g, 'cli', 'py_top') or [0]), 'n')} | "
                 f"{fmt(st.median(series(g, 'cli', 'approvals') or [0]), 'n')} |")
    fb = [r for r in rows if (r.get("modeler") or {}).get("fallback")]
    flags += [f"- {r.get('agent')} cli r{r['repeat']}: the agent didn't freeze; the harness did"
              + (" with the catalog design (the agent's setup couldn't be frozen)" if r["modeler"].get("catalog_design")
                 else "") + ". Count it as a failed step." for r in fb]
    errs = [r for r in rows if not r["ok"]]
    flags += [f"- {r.get('agent')} {r['arm']} r{r['repeat']} {r['step']}: "
              f"{'timed out' if r['timed_out'] else 'agent error'}" for r in errs]
    if flags:
        L += ["", "## Flags", "", *flags]

    L += ["", "## Per step (medians across repeats)", "",
          "Where the savings come from. Small per-step gaps are noise; the verdict above is what counts.", ""]
    for g in agents:
        L += [f"### {g}", "", "| step | raw tokens | cli tokens | saved | raw time | cli time | saved | checks raw / cli |",
              "|---|---|---|---|---|---|---|---|"]
        for s in meta["steps"]:
            R = [r for r in rows if r.get("agent", "claude:default") == g and r["arm"] == "raw" and r["step"] == s]
            C = [r for r in rows if r.get("agent", "claude:default") == g and r["arm"] == "cli" and r["step"] == s]
            if not R and not C:
                continue
            m = lambda xs: st.median(xs) if xs else None  # noqa: E731
            rt, ct = m([r["tokens"]["total"] for r in R]), m([r["tokens"]["total"] for r in C])
            rs = m([r["wall_s"] for r in R])
            cs = m([r["wall_s"] + (r.get("modeler") or {}).get("seconds", 0) for r in C])
            sv = lambda x, y: fmt(1 - y / x, "pct") if x and y is not None else "n/a"  # noqa: E731
            ck = lambda xs: (f"{sum(sum(r['checks'].values()) for r in xs)}/"  # noqa: E731
                             f"{sum(len(r['checks']) for r in xs)}") if xs else "–"
            L.append(f"| {s} | {fmt(rt, 'tok')} | {fmt(ct, 'tok')} | {sv(rt, ct)} | {fmt(rs, 's')} | "
                     f"{fmt(cs, 's')} | {sv(rs, cs)} | {ck(R)} / {ck(C)} |")
        L.append("")
    text = "\n".join(L) + "\n"
    (d / "report.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
