import os
from functools import lru_cache

import gradio as gr
import torch

from mavis_core import MavisPipeline


@lru_cache(maxsize=1)
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MavisPipeline().to(device).eval()
    return model, device


def run(image, question, beams, caption_tokens):
    if image is None:
        raise gr.Error("Upload an image first.")
    if not question or not question.strip():
        raise gr.Error("Enter a question about the image.")
    try:
        model, device = load_model()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        result = model.generate(image, question, int(beams), int(caption_tokens))
        return result["caption"], result["answer"]
    except Exception as error:
        raise gr.Error(str(error)) from error


CSS = ".gradio-container{max-width:1080px!important;margin:auto!important}"

with gr.Blocks(title="MAVIS", theme=gr.themes.Soft(), css=CSS) as demo:
    gr.Markdown("# MAVIS\n### Multimodal Visual Understanding")
    with gr.Row():
        with gr.Column():
            image_input = gr.Image(type="filepath", label="Image", height=390)
            question_input = gr.Textbox(label="Question", placeholder="What is happening in the image?", lines=2)
            with gr.Accordion("Generation settings", open=False):
                beams = gr.Slider(1, 8, value=5, step=1, label="Beam width")
                caption_tokens = gr.Slider(20, 150, value=100, step=10, label="Maximum caption tokens")
            submit = gr.Button("Generate", variant="primary")
            clear = gr.ClearButton([image_input, question_input], value="Clear")
        with gr.Column():
            caption_output = gr.Textbox(label="Caption", lines=4, interactive=False)
            answer_output = gr.Textbox(label="Final answer", lines=2, interactive=False)
        submit.click(run, [image_input, question_input, beams, caption_tokens], [caption_output, answer_output])
    clear.click(lambda: (None, None), outputs=[caption_output, answer_output])

if __name__ == "__main__":
    demo.queue().launch(server_name="127.0.0.1", server_port=int(os.getenv("MAVIS_PORT", "8000")), inbrowser=True)
