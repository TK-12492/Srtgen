"""
Hinglish / Hindi Lyrics -> CapCut Subtitles (.srt + .lrc)

Runs fully on your own computer. Your pasted lyrics are force-aligned to the
audio with stable-ts, so the spelling in the output is exactly what you typed.

Run:  python app.py
"""

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import functools
import importlib.util
import re
import shutil
import subprocess
import tempfile
import traceback
from dataclasses import dataclass
from pathlib import Path

import gradio as gr
import numpy as np
import stable_whisper
import torch

WHISPER_SR = 16_000
LANGUAGE = "hi"
MODEL_CHOICES = ["base", "small", "medium"]
SUPPORTED_EXT = {".mp3", ".wav", ".m4a", ".mp4"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MIN_LINE_MS = 400   # shortest time a subtitle stays on screen
GAP_MS = 20         # blank space between two subtitle blocks (prevents overlap)


@dataclass
class Line:
    text: str
    start: float = 0.0       # seconds
    end: float = 0.0         # seconds
    estimated: bool = False  # True if the aligner could not place this line


# --------------------------------------------------------------------------
# Audio
# --------------------------------------------------------------------------
def check_ffmpeg() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "FFmpeg was not found. Install it with:  winget install Gyan.FFmpeg  "
            "then close this terminal, open a new one, and start the app again."
        )


def decode_audio(path: str, sample_rate: int, channels: int) -> np.ndarray:
    """Decode any supported file to float32 PCM, shape (channels, samples)."""
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-i", path,
        "-vn", "-f", "f32le", "-acodec", "pcm_f32le",
        "-ac", str(channels), "-ar", str(sample_rate), "-",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", errors="replace").strip()[-400:]
        raise RuntimeError(f"FFmpeg could not read this file (is it corrupt?).\n{detail}")
    audio = np.frombuffer(proc.stdout, dtype=np.float32)
    if audio.size == 0:
        raise RuntimeError("No audio track was found in this file.")
    return audio.reshape(-1, channels).T.copy()


# --------------------------------------------------------------------------
# Vocal isolation (optional)
# --------------------------------------------------------------------------
def demucs_available() -> bool:
    return importlib.util.find_spec("demucs") is not None


@functools.lru_cache(maxsize=1)
def load_demucs():
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    model.eval()
    return model


def isolate_vocals(path: str) -> np.ndarray:
    """Return the vocal stem as 16 kHz mono float32."""
    import julius
    from demucs.apply import apply_model

    model = load_demucs()
    mix = torch.from_numpy(decode_audio(path, model.samplerate, model.audio_channels))

    ref = mix.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    with torch.no_grad():
        sources = apply_model(
            model, ((mix - mean) / std)[None],
            device=DEVICE, split=True, overlap=0.25, progress=True,
        )[0]

    vocals = sources[model.sources.index("vocals")].cpu() * std + mean
    vocals = julius.resample_frac(vocals.mean(0), model.samplerate, WHISPER_SR)
    return vocals.clamp(-1, 1).numpy().astype(np.float32)


# --------------------------------------------------------------------------
# Forced alignment
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)  # keep only one model in memory
def load_whisper(name: str):
    return stable_whisper.load_model(name, device=DEVICE)


def clean_lyrics(raw: str) -> list[str]:
    """One subtitle per non-empty line. Lines such as [Chorus] are ignored."""
    lines = []
    for line in (raw or "").replace("﻿", "").splitlines():
        line = re.sub(r"\s+", " ", line).strip()
        if line and not re.fullmatch(r"\[[^\]]*\]", line):
            lines.append(line)
    return lines


def _letters(text: str) -> int:
    return len(re.sub(r"\s", "", text))


def group_words_by_line(result, texts: list[str]) -> list[list]:
    """
    Assign aligned words back to the pasted lines by character position.
    This stays correct even if the aligner merges or re-splits segments.
    """
    words = result.all_words()
    if sum(_letters(w.word) for w in words) != sum(_letters(t) for t in texts):
        if len(result.segments) == len(texts):
            return [list(seg.words) for seg in result.segments]
        raise RuntimeError(
            "The aligner could not match every lyric line. Remove emojis or unusual "
            "symbols, and check that the lyrics belong to this audio."
        )

    boundaries = np.cumsum([_letters(t) for t in texts])
    groups = [[] for _ in texts]
    position = 0
    for word in words:
        size = _letters(word.word)
        index = int(np.searchsorted(boundaries, position + size / 2, side="right"))
        groups[min(index, len(texts) - 1)].append(word)
        position += size
    return groups


def lines_from_groups(texts: list[str], groups: list[list]) -> list[Line]:
    lines = []
    for text, words in zip(texts, groups):
        timed = [w for w in words if w.end - w.start > 0.01]
        # Failed alignments show up as words squeezed into (almost) no time.
        reliable = (
            bool(timed)
            and len(timed) * 2 >= len(words)
            and sum(w.end - w.start for w in timed) >= 0.25
        )
        if reliable:
            lines.append(Line(text, timed[0].start, timed[-1].end))
        else:
            lines.append(Line(text, estimated=True))
    return lines


def fill_estimated(lines: list[Line], duration: float) -> None:
    """Spread unplaced lines across the gap between their good neighbours."""
    i = 0
    while i < len(lines):
        if not lines[i].estimated:
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j].estimated:
            j += 1
        left = lines[i - 1].end if i > 0 else 0.0
        right = lines[j].start if j < len(lines) else duration
        right = max(right, left)
        total = sum(_letters(x.text) for x in lines[i:j]) or 1
        cursor = left
        for line in lines[i:j]:
            share = (right - left) * _letters(line.text) / total
            line.start, line.end = cursor, cursor + share
            cursor += share
        i = j


def trim_timings(lines: list[Line], duration: float) -> list[tuple[int, int]]:
    """Return (start_ms, end_ms) pairs that are ordered and never overlap."""
    total_ms = int(duration * 1000)
    count = len(lines)
    if count * (MIN_LINE_MS + GAP_MS) > total_ms:
        raise RuntimeError("There are too many lyric lines for an audio file this short.")

    starts = [max(0, int(round(x.start * 1000))) for x in lines]
    step = MIN_LINE_MS + GAP_MS
    # Forward pass keeps order; backward pass keeps everything inside the song.
    for i in range(1, count):
        starts[i] = max(starts[i], starts[i - 1] + step)
    limit = total_ms - step
    for i in range(count - 1, -1, -1):
        starts[i] = min(starts[i], limit)
        limit = starts[i] - step

    timings = []
    for i, line in enumerate(lines):
        end = max(int(round(line.end * 1000)), starts[i] + MIN_LINE_MS)
        ceiling = starts[i + 1] - GAP_MS if i + 1 < count else total_ms
        timings.append((starts[i], min(end, ceiling)))
    return timings


def align_lyrics(audio: np.ndarray, texts: list[str], model_name: str):
    model = load_whisper(model_name)
    result = model.align(audio, "\n".join(texts), language=LANGUAGE, original_split=True)
    if result is None or not result.segments:
        raise RuntimeError("Alignment failed. Check that the lyrics match this audio.")

    duration = len(audio) / WHISPER_SR
    lines = lines_from_groups(texts, group_words_by_line(result, texts))
    fill_estimated(lines, duration)
    return lines, trim_timings(lines, duration)


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------
def srt_time(ms: int) -> str:
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    seconds, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{ms:03d}"


def lrc_time(ms: int) -> str:
    minutes, centis = divmod(ms // 10, 6000)
    seconds, centis = divmod(centis, 100)
    return f"{minutes:02d}:{seconds:02d}.{centis:02d}"


def build_srt(lines, timings) -> str:
    blocks = [
        f"{i}\n{srt_time(start)} --> {srt_time(end)}\n{line.text}\n"
        for i, (line, (start, end)) in enumerate(zip(lines, timings), 1)
    ]
    return "\n".join(blocks)


def build_lrc(lines, timings) -> str:
    return "".join(f"[{lrc_time(s)}]{line.text}\n" for line, (s, _) in zip(lines, timings))


def save_files(source: str, srt: str, lrc: str) -> tuple[str, str]:
    stem = re.sub(r"[^\w\- ]+", "", Path(source).stem).strip() or "lyrics"
    folder = Path(tempfile.mkdtemp(prefix="subs_"))
    paths = folder / f"{stem}.srt", folder / f"{stem}.lrc"
    for path, content in zip(paths, (srt, lrc)):
        # "utf-8" (not "utf-8-sig") = no BOM
        path.write_text(content, encoding="utf-8", newline="\r\n")
    return str(paths[0]), str(paths[1])


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------
def generate(audio_path, lyrics, model_name, separate, progress=gr.Progress()):
    try:
        check_ffmpeg()
        if not audio_path:
            raise RuntimeError("Please upload an audio file.")
        if Path(audio_path).suffix.lower() not in SUPPORTED_EXT:
            raise RuntimeError("Unsupported file type. Use MP3, WAV, M4A or MP4.")
        texts = clean_lyrics(lyrics)
        if not texts:
            raise RuntimeError("Please paste your lyrics, one subtitle per line.")

        notes = []
        audio = None
        if separate:
            if not demucs_available():
                notes.append("Demucs is not installed, so the original mix was used.")
            else:
                progress(0.1, desc="Separating vocals (this is the slow step)...")
                try:
                    audio = isolate_vocals(audio_path)
                except Exception as exc:  # fall back to the full mix
                    traceback.print_exc()
                    notes.append(f"Vocal separation failed, so the original mix was used ({exc}).")

        if audio is None:
            progress(0.3, desc="Reading audio...")
            audio = decode_audio(audio_path, WHISPER_SR, 1)[0]

        progress(0.5, desc=f"Aligning lyrics with '{model_name}' (first run downloads the model)...")
        lines, timings = align_lyrics(audio, texts, model_name)

        srt_path, lrc_path = save_files(audio_path, build_srt(lines, timings), build_lrc(lines, timings))

        preview = "\n".join(
            f"{'⚠ ' if line.estimated else ''}[{lrc_time(s)} → {lrc_time(e)}]  {line.text}"
            for line, (s, e) in zip(lines, timings)
        )
        estimated = sum(line.estimated for line in lines)
        if estimated:
            notes.append(
                f"{estimated} line(s) marked ⚠ could not be placed and were estimated. "
                "Check them, or retry with a bigger model and vocal separation."
            )
        status = f"✅ {len(lines)} subtitle lines created on {DEVICE.upper()}."
        if notes:
            status += "\n" + "\n".join(notes)

        return (
            preview,
            status,
            gr.update(value=srt_path, interactive=True),
            gr.update(value=lrc_path, interactive=True),
        )

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        raise gr.Error("The GPU ran out of memory. Pick a smaller model.", duration=None)
    except Exception as exc:
        traceback.print_exc()
        raise gr.Error(str(exc), duration=None, print_exception=False)


def reset_outputs():
    """Clear old results so a previous song's files cannot be downloaded by mistake."""
    off = gr.update(value=None, interactive=False)
    return "", "", off, off


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Hinglish Lyrics Sync") as demo:
        gr.Markdown(
            "# 🎵 Hinglish / Hindi Lyrics Sync\n"
            "Upload a song, paste the lyrics, and download CapCut-ready subtitles. "
            "Your spelling is never changed."
        )
        if shutil.which("ffmpeg") is None:
            gr.Markdown("⚠️ **FFmpeg is not installed.** Run `winget install Gyan.FFmpeg`, then restart.")

        with gr.Row():
            with gr.Column():
                audio = gr.File(
                    label="Audio file (MP3, WAV, M4A, MP4)",
                    file_types=sorted(SUPPORTED_EXT),
                    type="filepath",
                )
                lyrics = gr.Textbox(
                    label="Lyrics (one line = one subtitle)",
                    placeholder="Tum hi ho\nAb tum hi ho\n...",
                    lines=14,
                    max_lines=30,
                )
                model = gr.Dropdown(
                    MODEL_CHOICES, value="base", label="Whisper model",
                    info="small / medium are slower but usually more accurate for Hindi vocals",
                )
                separate = gr.Checkbox(
                    label="Separate Vocals First for Better Accuracy",
                    info=None if demucs_available() else "Demucs not installed: the original mix will be used",
                )
                button = gr.Button("Generate Synced Subtitles", variant="primary")

            with gr.Column():
                status = gr.Textbox(label="Status", lines=3, interactive=False)
                preview = gr.Textbox(label="Preview", lines=18, max_lines=30, interactive=False)
                with gr.Row():
                    srt_button = gr.DownloadButton("Download .srt", interactive=False)
                    lrc_button = gr.DownloadButton("Download .lrc", interactive=False)

        outputs = [preview, status, srt_button, lrc_button]
        button.click(reset_outputs, outputs=outputs).then(
            generate,
            inputs=[audio, lyrics, model, separate],
            outputs=outputs,
            concurrency_limit=1,
        )
    return demo


if __name__ == "__main__":
    try:
        check_ffmpeg()
    except RuntimeError as error:
        print(f"\nWARNING: {error}\n")
    build_ui().queue().launch(server_name="127.0.0.1", inbrowser=True)
