"""Hugging Face Space entrypoint exposing Genovaire FastAPI logic via Gradio API on ZeroGPU."""
from __future__ import annotations

from typing import Any, Dict

import gradio as gr

try:
    import spaces
except ImportError:
    class _SpacesFallback:
        @staticmethod
        def GPU(fn=None, **_kwargs):
            return fn if fn is not None else (lambda f: f)
    spaces = _SpacesFallback()

from backend.app.api.routes import (
    evolve_tumor,
    explain_origin,
    get_benchmark_summary,
    get_demo_cases,
    health_check,
    predict_origin,
)
from backend.app.schemas.contracts import EvolveRequest, MutationSampleInput
from backend.app.services.inference import engine


try:
    engine.load()
except FileNotFoundError:
    pass


@spaces.GPU
def gpu_ping() -> str:
    return "Genovaire API ready"


def api_health() -> Dict[str, Any]:
    return health_check()


def api_cohorts_demo() -> Dict[str, Any]:
    return get_demo_cases()


def api_benchmark_summary() -> Dict[str, Any]:
    return get_benchmark_summary()


def api_predict(payload: Dict[str, Any]) -> Dict[str, Any]:
    return predict_origin(MutationSampleInput(**payload))


def api_explain(payload: Dict[str, Any]) -> Dict[str, Any]:
    return explain_origin(MutationSampleInput(**payload))


def api_evolve(payload: Dict[str, Any]) -> Dict[str, Any]:
    return evolve_tumor(EvolveRequest(**payload))


with gr.Blocks(title="Genovaire API") as demo:
    gr.Markdown(
        "# Genovaire API\n"
        "MAP-Net + Split Conformal Prediction + Pathway XAI + Clonal Evolution backend.\n\n"
        "Endpoints exposed under `/gradio_api/call/{health,cohorts_demo,benchmark_summary,predict,explain,evolve}`."
    )
    ping_btn = gr.Button("Check Backend Status")
    ping_out = gr.Textbox(label="Status", interactive=False)
    ping_btn.click(fn=gpu_ping, outputs=ping_out)

    gr.api(api_health, api_name="health")
    gr.api(api_cohorts_demo, api_name="cohorts_demo")
    gr.api(api_benchmark_summary, api_name="benchmark_summary")
    gr.api(api_predict, api_name="predict")
    gr.api(api_explain, api_name="explain")
    gr.api(api_evolve, api_name="evolve")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0")
