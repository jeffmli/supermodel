"""The Method contract: the unit of work for a custom project."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class Method(ABC):
    """A method turns inputs into outputs. The frozen evaluator scores the outputs.

    run() reads only `inputs` (the cases' inputs/ folder, eval/cases/dev/inputs on dev, or
    data.source), writes files into out_dir, and returns nothing. It never sees the answers.
    It must be deterministic given `seed`.
    """

    @abstractmethod
    def run(self, inputs: Path, out_dir: Path, params: dict, seed: int) -> None: ...
