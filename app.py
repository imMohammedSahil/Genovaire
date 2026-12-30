"""Hugging Face Space entrypoint mounting Gradio status UI onto Genovaire FastAPI."""
from __future__ import annotations

import gradio as gr
import uvicorn

from backend.app.main import app as fastapi_app

with gr.Blocks(title="Genovaire API") as demo:
    gr.Markdown(
        "# Genovaire API\n"
        "FastAPI + MAP-Net + Split Conformal Prediction + Clonal Evolution backend.\n\n"
        "- Health check: `/api/v1/health`\n"
        "- Interactive docs: `/docs`"
    )

app = gr.mount_gradio_app(fastapi_app, demo, path="/")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)
