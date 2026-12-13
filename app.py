"""Gradio demo: python app.py"""
import gradio as gr

from paperrag.ask import run


def respond(question: str, k: int):
    if not question.strip():
        return "", ""
    text, hits = run(question, k=int(k))
    sources = "\n\n".join(
        f"**[{i}] {h['source']} (p.{h['page']})**, score {h['score']}\n\n> {h['text'][:400]}..."
        for i, h in enumerate(hits, start=1)
    )
    return text or "_Set ANTHROPIC_API_KEY to get a written answer. Retrieved passages are below._", sources


demo = gr.Interface(
    fn=respond,
    inputs=[gr.Textbox(label="Question"), gr.Slider(1, 10, value=5, step=1, label="Passages (k)")],
    outputs=[gr.Markdown(label="Answer"), gr.Markdown(label="Sources")],
    title="Paper Q&A with citations",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
