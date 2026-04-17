# utils/audio_context.py

import os

_model = None

def get_whisper_model():
    global _model
    if _model is None:
        try:
            import whisper
        except ModuleNotFoundError:
            return None
        _model = whisper.load_model("base")
    return _model


def extract_audio(video_path, out_path="temp_audio.wav"):
    try:
        os.system(f'ffmpeg -i "{video_path}" -ar 16000 -ac 1 "{out_path}" -y -loglevel quiet')
        return out_path if os.path.exists(out_path) else None
    except:
        return None


def get_audio_text(video_path):
    try:
        audio_path = extract_audio(video_path)
        if audio_path is None:
            return ""

        model = get_whisper_model()
        if model is None:
            return ""
        result = model.transcribe(audio_path)

        return result.get("text", "").strip()

    except:
        return ""
