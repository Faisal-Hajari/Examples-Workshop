import torch
import librosa
import gradio as gr
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

MODEL_ID = "google/gemma-4-E4B-it"

dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
device_map = "auto" if torch.cuda.is_available() else "cpu"

print(f"Loading {MODEL_ID} (dtype={dtype}, device_map={device_map}) …")
processor = AutoProcessor.from_pretrained(MODEL_ID, padding_side="left")
model = Gemma4ForConditionalGeneration.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    device_map=device_map,
    low_cpu_mem_usage=True,
)
model.eval()
print("Model ready.")

PROMPT = (
    "Listen to this audio clip and do two things:\n"
    "1. Transcribe exactly what is spoken (keep the original language).\n"
    "2. Translate the transcription into English.\n\n"
    "Reply using exactly this format — nothing else:\n"
    "TRANSCRIPTION: <verbatim speech>\n"
    "TRANSLATION: <English translation>"
)


def process(audio_path: str | None) -> tuple[str, str]:
    """Returns (transcript, english_translation)."""
    if audio_path is None:
        return "", ""

    # Load audio as float32 numpy array at 16 kHz mono (Gemma4 requirement)
    audio_array, _ = librosa.load(audio_path, sr=16000, mono=True)

    messages = [{
        "role": "user",
        "content": [
            # {"type": "audio", "audio": audio_array},
            {"type": "audio", "audio": "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-ASR-Repo/asr_en.wav"},

            {"type": "text",  "text": PROMPT},
        ],
    }]

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    response = processor.decode(new_tokens, skip_special_tokens=True).strip()

    # Parse structured response
    transcript = translation = ""
    for line in response.splitlines():
        if line.upper().startswith("TRANSCRIPTION:"):
            transcript = line.split(":", 1)[1].strip()
        elif line.upper().startswith("TRANSLATION:"):
            translation = line.split(":", 1)[1].strip()

    # Fallback: model didn't follow the format
    if not transcript:
        transcript = response

    return transcript, translation


# ── Gradio UI ─────────────────────────────────────────────────────────────────
with gr.Blocks(title="ASR + Translation") as demo:
    gr.Markdown(
        "# ASR + Translation\n"
        "Record speech in any language — "
        "[Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) "
        "transcribes and translates to English in one pass."
    )

    audio = gr.Audio(
        sources=["microphone"],
        type="filepath",
        label="Click the microphone to start · click again to stop",
    )

    with gr.Row():
        asr_box = gr.Textbox(
            label="Transcription (original language)",
            lines=5,
            interactive=False,
        )
        trans_box = gr.Textbox(
            label="English Translation",
            lines=5,
            interactive=False,
        )

    audio.stop_recording(
        fn=process,
        inputs=audio,
        outputs=[asr_box, trans_box],
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(), share=True)
