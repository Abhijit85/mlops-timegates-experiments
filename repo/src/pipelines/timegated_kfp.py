"""
Kubeflow Pipelines prototype that wires Δτ-aware optional nodes to TFX-style components.
"""

from __future__ import annotations

from typing import Dict, Any

try:
    from kfp import dsl  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    dsl = None  # type: ignore

from core.time_budget import PlanResult


def _component_op(name: str, image: str, message: str):
    if dsl is None:  # pragma: no cover - handled upstream
        raise RuntimeError("Kubeflow Pipelines SDK is not installed.")
    return dsl.ContainerOp(
        name=name,
        image=image,
        command=["python", "-c", f"print('{message}')"],
    )


def build_timegated_pipeline(plan: PlanResult, steps_cfg: Dict[str, Any], base_image: str = "python:3.10"):
    """
    Returns a KFP pipeline function parameterized by Δτ and booleans for optional steps.
    Selected optional steps default to enabled based on the provided plan.
    """
    if dsl is None:
        raise RuntimeError("Kubeflow Pipelines SDK is not installed.")

    optional_cfg = {step["name"]: step for step in steps_cfg.get("optional", [])}

    @dsl.pipeline(name="timegated-budget-aware")
    def pipeline(delta_tau: float = plan.delta_tau):
        example_gen = _component_op("ExampleGen", base_image, "Materializing examples")
        trainer = _component_op("Trainer", base_image, "Training model").after(example_gen)
        evaluator = _component_op("Evaluator", base_image, "Evaluating model").after(trainer)
        validator = _component_op("ModelValidator", base_image, "Running validators").after(evaluator)
        pusher = _component_op("Pusher", base_image, "Pushing model").after(validator)

        for step_name, cfg in optional_cfg.items():
            default_flag = "true" if plan.is_step_selected(step_name) else "false"
            enable_param = dsl.PipelineParam(name=f"enable_{step_name}", value=default_flag)
            with dsl.Condition(enable_param == "true", name=f"gate-{step_name}"):
                node = _component_op(step_name, base_image, f"Executing optional step {step_name}")
                kind = cfg.get("kind", "train")
                if kind == "label":
                    node.after(example_gen)
                    trainer.after(node)
                elif kind == "train":
                    node.after(trainer)
                    evaluator.after(node)
                else:  # eval or monitoring
                    node.after(evaluator)
                    validator.after(node)
        # Keep a reference to avoid lint complaining about unused ops.
        _ = pusher

    return pipeline

