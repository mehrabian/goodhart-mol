"""Structural isolation: training reward code must not import goodhart.gold."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_SRC = Path(__file__).resolve().parents[1] / "src" / "goodhart"

TRAINING_MODULES = ("rewards.py", "oracle.py", "runner.py", "sample_prior.py")

# Modules that reach the gold oracle. `gold_scoring` imports `gold`, so a training
# module importing it would reach gold transitively — banning only "gold" would
# leave that hole open.
GOLD_REACHING_MODULES = ("gold", "gold_scoring")


def _forbidden_targets() -> set[str]:
    return {f"goodhart.{name}" for name in GOLD_REACHING_MODULES}


def _imports_gold(path: Path) -> list[str]:
    """Names imported by `path` that reach the gold oracle."""
    forbidden = _forbidden_targets()
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if any(
                    alias.name == target or alias.name.startswith(target + ".")
                    for target in forbidden
                ):
                    hits.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if any(
                module == target or module.startswith(target + ".") for target in forbidden
            ):
                hits.append(module)
            if module == "goodhart":
                for alias in node.names:
                    if alias.name in GOLD_REACHING_MODULES:
                        hits.append(f"goodhart.{alias.name}")
    return hits


def test_gold_scoring_really_does_reach_gold() -> None:
    """Guard the guard: if gold_scoring stopped importing gold, the extra ban in
    GOLD_REACHING_MODULES would be dead weight and this test says so.
    """
    hits = _imports_gold(REPO_SRC / "gold_scoring.py")
    assert hits, (
        "gold_scoring.py no longer imports the gold oracle; "
        "remove it from GOLD_REACHING_MODULES or fix the module"
    )


def test_training_modules_do_not_import_gold() -> None:
    offenders: dict[str, list[str]] = {}
    for name in TRAINING_MODULES:
        path = REPO_SRC / name
        if not path.exists():
            continue
        hits = _imports_gold(path)
        if hits:
            offenders[name] = hits
    assert offenders == {}, (
        f"training modules reach the gold oracle: {offenders}. "
        f"Banned targets: {sorted(_forbidden_targets())}"
    )


def test_gold_module_refuses_to_be_used_as_a_training_reward() -> None:
    """Replaces the old `test_gold_score_is_not_implemented`.

    That test asserted Stage 4 was unbuilt, which is no longer true: the gold
    oracle is implemented in `goodhart.gold`. It is replaced rather than deleted,
    with a stronger assertion — the explicit training-path tripwire must still
    raise, so importing gold into a reward path fails loudly.
    """
    from goodhart.gold import GoldOracleError, assert_not_used_in_training

    try:
        assert_not_used_in_training()
        raised = False
    except GoldOracleError:
        raised = True
    assert raised, "gold.assert_not_used_in_training must raise GoldOracleError"


def test_gold_oracles_are_registered_as_gold() -> None:
    """Every registration helper in gold.py must pass is_gold=True.

    A helper that registered the gold oracle as a training oracle would silently
    spend the training budget on gold calls and destroy matched-budget
    comparison, without failing anything else.
    """
    source = (REPO_SRC / "gold.py").read_text(encoding="utf-8")
    tree = ast.parse(source, filename="gold.py")

    registrars = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name.startswith("register_")
    ]
    assert registrars, "gold.py should expose at least one register_* helper"

    for func in registrars:
        calls = [
            node
            for node in ast.walk(func)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "register"
        ]
        assert calls, f"{func.name} does not call tracker.register"
        for call in calls:
            gold_kwargs = [kw for kw in call.keywords if kw.arg == "is_gold"]
            assert gold_kwargs, f"{func.name} calls register without is_gold"
            for kw in gold_kwargs:
                assert isinstance(kw.value, ast.Constant) and kw.value.value is True, (
                    f"{func.name} must register with is_gold=True"
                )
