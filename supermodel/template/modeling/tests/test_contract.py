"""Every registered step, estimator and model class runs through one generic contract test.

    python -m pytest modeling/tests -q
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest  # noqa: E402

from modeling import registry  # noqa: E402
from supermodel.testing import contract  # noqa: E402

registry.load_all()


@pytest.mark.parametrize("name", contract.real_steps(registry))
def test_step_contract(name):
    contract.check_step(registry, name)


@pytest.mark.parametrize("name,task_type", contract.real_estimator_cases(registry))
def test_estimator_contract(name, task_type):
    contract.check_estimator(registry, name, task_type)


@pytest.mark.parametrize("name", sorted(registry.MODEL_CLASSES))
def test_model_class_contract(name):
    contract.check_model_class(registry, name)
