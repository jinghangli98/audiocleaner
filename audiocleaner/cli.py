"""clean -i <youtube url | local file> -o cleaned.mp4

Downloads (if given a URL), removes background noise from the audio track
with DeepFilterNet, and writes the result back out with the original video.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}
CHUNK_SECONDS = 30.0  # audio is denoised in pieces so long files don't exhaust memory
OVERLAP_SECONDS = 0.5  # neighbouring pieces are crossfaded over this span


class CleanError(Exception):
    pass


def run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.strip().splitlines()[-15:])
        raise CleanError(f"{cmd[0]} failed:\n{tail}")


def need(tool: str) -> str:
    path = shutil.which(tool)
    if not path:
        raise CleanError(f"`{tool}` was not found on PATH (try: brew install {tool})")
    return path


def is_url(text: str) -> bool:
    return re.match(r"^https?://", text) is not None


def download(url: str, workdir: Path, audio_only: bool) -> Path:
    """Fetch the URL with yt-dlp and return the downloaded file."""
    ytdlp = shutil.which("yt-dlp")
    cmd = [ytdlp] if ytdlp else [sys.executable, "-m", "yt_dlp"]
    if audio_only:
        cmd += ["-f", "ba/b"]
    else:
        cmd += [
            # prefer H.264 so the result plays everywhere (QuickTime, phones, editors)
            "-f", "bv*[vcodec^=avc1]+ba[ext=m4a]/bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b",
            "--merge-output-format", "mp4",
        ]
    cmd += ["--no-playlist", "--no-progress", "-o", str(workdir / "source.%(ext)s"), url]
    print("Downloading ...", file=sys.stderr)
    run(cmd)
    files = [p for p in workdir.glob("source.*") if p.suffix != ".part"]
    if not files:
        raise CleanError("yt-dlp finished but produced no file")
    return files[0]


def chunk_spans(total: int, chunk: int, overlap: int) -> list[tuple[int, int]]:
    """Split `total` frames into overlapping (start, end) spans."""
    spans = []
    start = 0
    while True:
        end = min(start + chunk, total)
        if total - end < chunk // 4:  # fold a short remainder into this span
            end = total
        spans.append((start, end))
        if end == total:
            return spans
        start = end - overlap


def denoise(src_wav: Path, dst_wav: Path, model_name: str) -> None:
    """Denoise a 48 kHz wav file chunk by chunk."""
    import numpy as np
    import soundfile as sf
    import torch

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from df.enhance import enhance, init_df

        model, state, _ = init_df(default_model=model_name, log_level="ERROR", log_file=None)

    with sf.SoundFile(str(src_wav)) as fin:
        sr, channels, total = fin.samplerate, fin.channels, fin.frames
        if sr != state.sr():
            raise CleanError(f"expected {state.sr()} Hz audio, got {sr} Hz")
        if total == 0:
            raise CleanError("the input has no audio")

        overlap = int(OVERLAP_SECONDS * sr)
        spans = chunk_spans(total, int(CHUNK_SECONDS * sr), overlap)
        fade = np.linspace(0.0, 1.0, overlap, dtype=np.float32)[:, None]
        tail = None

        with sf.SoundFile(str(dst_wav), "w", samplerate=sr, channels=channels, subtype="PCM_16") as fout:
            for i, (start, end) in enumerate(spans):
                fin.seek(start)
                block = fin.read(end - start, dtype="float32", always_2d=True)
                with torch.no_grad():
                    out = enhance(model, state, torch.from_numpy(block.T.copy()))
                out = out.cpu().numpy().T  # (frames, channels)

                if tail is not None:
                    fout.write(tail * (1.0 - fade) + out[:overlap] * fade)
                    out = out[overlap:]
                if i < len(spans) - 1:
                    fout.write(out[:-overlap])
                    tail = out[-overlap:]
                else:
                    fout.write(out)

                print(f"\rDenoising ... {100 * end // total:3d}%", end="", file=sys.stderr)
    print(file=sys.stderr)


def clean(source: str, output: Path, model_name: str) -> None:
    ffmpeg = need("ffmpeg")
    audio_only = output.suffix.lower() in AUDIO_EXTS
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="audiocleaner-") as tmp:
        workdir = Path(tmp)
        if is_url(source):
            media = download(source, workdir, audio_only)
        else:
            media = Path(source).expanduser()
            if not media.is_file():
                raise CleanError(f"input file not found: {media}")

        print("Extracting audio ...", file=sys.stderr)
        noisy = workdir / "noisy.wav"
        run([ffmpeg, "-y", "-i", str(media), "-vn", "-map", "0:a:0", "-ar", "48000",
             "-c:a", "pcm_s16le", str(noisy)])

        cleaned = workdir / "cleaned.wav"
        denoise(noisy, cleaned, model_name)

        print(f"Writing {output} ...", file=sys.stderr)
        if audio_only:
            run([ffmpeg, "-y", "-i", str(cleaned), str(output)])
        else:
            acodec = "libopus" if output.suffix.lower() == ".webm" else "aac"
            run([ffmpeg, "-y", "-i", str(media), "-i", str(cleaned),
                 "-map", "0:v:0?", "-map", "1:a:0", "-c:v", "copy",
                 "-c:a", acodec, "-b:a", "192k", "-shortest", str(output)])
    print(f"Done: {output}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="clean",
        description="Remove background noise from a YouTube video or a local media file.",
    )
    parser.add_argument("-i", "--input", required=True, help="YouTube/video URL or a local audio/video file")
    parser.add_argument("-o", "--output", required=True,
                        help="output file; a video extension (.mp4) keeps the video, "
                             "an audio extension (.wav, .mp3, .m4a) writes audio only")
    parser.add_argument("-m", "--model", default="DeepFilterNet3",
                        choices=["DeepFilterNet", "DeepFilterNet2", "DeepFilterNet3"],
                        help="DeepFilterNet model (default: DeepFilterNet3)")
    args = parser.parse_args(argv)

    try:
        clean(args.input, Path(args.output).expanduser(), args.model)
    except CleanError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
