Workspace helpers: throwaway scripts and custom functions for working on this project (data prep, downloads,
format conversions, quick checks, plotting helpers for eda/ notebooks). Use it freely; no tests or registration needed.
eda/ notebooks and modeling/ may import from it. The runner commits utils/ with every run, so a scored run stays
reproducible even when it uses a helper. When a helper becomes a real model component, move it into modeling/ with a test.
Never put private holdout rows or answers here.
