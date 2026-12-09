"""Local push-to-talk transcription using Phonon's Parakeet and sherpa-onnx install."""
from __future__ import annotations

import asyncio
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import wave


class ParakeetError(RuntimeError):
    pass


def _command() -> list[str]:
    local_app_data = os.environ.get("LOCALAPPDATA")
    phonon = os.environ.get("PHONON_WIN_HOME")
    if not phonon and local_app_data:
        phonon = str(Path(local_app_data) / "Phonon")
    if not phonon:
        raise ParakeetError("Parakeet requires Phonon's Windows runtime and model.")
    root = Path(phonon).resolve()
    model = root / "models" / "parakeet-tdt-0.6b-v2-int8"
    runtime = sorted((root / "runtime").glob("sherpa-onnx-*/bin/sherpa-onnx-offline.exe"), reverse=True)
    files = {part: model / f"{part}.int8.onnx" for part in ("encoder", "decoder", "joiner")}
    files["tokens"] = model / "tokens.txt"
    if not runtime or not all(p.is_file() for p in files.values()):
        raise ParakeetError("Parakeet is unavailable. Install Phonon's Parakeet model and runtime first.")
    return [str(runtime[0]), "--model-type=nemo_transducer", "--provider=cpu", "--num-threads=2",
            *(f"--{part}={path}" for part, path in files.items())]


async def _run(command: list[str], *, timeout: float, audio: bytes | None = None) -> bytes:
    try:
        proc = await asyncio.create_subprocess_exec(
            *command, stdin=asyncio.subprocess.PIPE if audio is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except OSError as exc:
        raise ParakeetError("Could not launch the local speech processor.") from exc
    try:
        result, _ = await asyncio.wait_for(proc.communicate(audio), timeout)
    except (asyncio.CancelledError, TimeoutError) as exc:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
        if isinstance(exc, TimeoutError):
            raise ParakeetError("Local transcription timed out.") from exc
        raise
    if proc.returncode:
        raise ParakeetError("The local speech processor could not read this recording.")
    return result


def _compatible_wav(raw: bytes) -> bool:
    try:
        with wave.open(io.BytesIO(raw)) as wav:
            return (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 16000)
    except (wave.Error, EOFError):
        return False


async def transcribe_audio(raw: bytes, tmp_dir: Path) -> str:
    """Decode one recording on CPU. Share only the installed model files with Phonon."""
    if not raw:
        return ""
    command = await asyncio.to_thread(_command)
    await asyncio.to_thread(tmp_dir.mkdir, parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="parakeet-", dir=tmp_dir) as work:
        wav_path = Path(work) / "mic.wav"
        if _compatible_wav(raw):
            await asyncio.to_thread(wav_path.write_bytes, raw)
        else:
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg is None:
                raise ParakeetError("This microphone format needs FFmpeg for local transcription.")
            await _run([ffmpeg, "-v", "error", "-nostdin", "-protocol_whitelist", "pipe", "-i", "pipe:0",
                        "-t", "120", "-map", "0:a:0", "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)],
                       audio=raw, timeout=12)
        result = await _run([*command, str(wav_path)], timeout=35)
    for line in reversed(result.decode("utf-8", errors="replace").splitlines()):
        if line.startswith("{"):
            try:
                transcript = json.loads(line).get("text")
            except (ValueError, AttributeError):
                continue
            if isinstance(transcript, str):
                return transcript.strip()
    raise ParakeetError("Parakeet did not return a transcript.")
