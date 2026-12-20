"""clean -i <youtube url | local file> -o cleaned.mp4

Downloads (if given a URL), removes background noise from the audio track
with DeepFilterNet, and writes the result back out with the original video.
"""

from __future__ import annotations

import argparse
import collections
import re
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

from tqdm import tqdm

AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}
CHUNK_SECONDS = 30.0  # audio is denoised in pieces so long files don't exhaust memory
OVERLAP_SECONDS = 0.5  # neighbouring pieces are crossfaded over this span
BAR_FORMAT = "{l_bar}{bar}| {elapsed}<{remaining}"  # for bars that count media time, not bytes


class CleanError(Exception):
    pass


def progress_bar(desc: str, total: float | None, **kwargs) -> tqdm:
    """A progress bar on stderr. When stderr is not a terminal (a pipe, a log
    file) the bar is disabled and the stage is announced with a plain line."""
    if not sys.stderr.isatty():
        print(f"{desc} ...", file=sys.stderr)
    return tqdm(total=total, desc=desc, file=sys.stderr, disable=None, dynamic_ncols=True, **kwargs)


_CLOCK = r"(\d+):(\d\d):(\d\d(?:\.\d+)?)"
_PROGRESS_LINE = re.compile(
    r"(frame|fps|stream_\d+_\d+_q|bitrate|total_size|out_time(_us|_ms)?|dup_frames|drop_frames|speed|progress)="
)


def _clock_seconds(match: re.Match | None) -> float | None:
    if match is None:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def ffmpeg_duration(line: str) -> float | None:
    """Seconds from an ffmpeg input header line such as `  Duration: 00:01:15.02, start: ...`."""
    return _clock_seconds(re.match(r"\s*Duration: " + _CLOCK, line))


def ffmpeg_out_time(line: str) -> float | None:
    """Seconds from an ffmpeg `-progress` line such as `out_time=00:00:02.995021`."""
    return _clock_seconds(re.match(r"out_time=" + _CLOCK, line))


def run_ffmpeg(cmd: list[str], desc: str, make_bar=progress_bar) -> None:
    """Run an ffmpeg command, showing how far through the (first) input it has got."""
    cmd = [cmd[0], "-nostdin", "-nostats", "-progress", "pipe:1", *cmd[1:]]
    log: collections.deque[str] = collections.deque(maxlen=15)
    total = None
    bar = None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace") as proc:
        try:
            for line in proc.stdout:
                if total is None:
                    total = ffmpeg_duration(line)
                if not _PROGRESS_LINE.match(line):
                    log.append(line.rstrip())
                    continue
                seconds = ffmpeg_out_time(line)
                if seconds is None:
                    continue
                if bar is None:
                    bar = make_bar(desc, total, bar_format=BAR_FORMAT)
                bar.n = min(seconds, total) if total else seconds
                bar.refresh()
            if proc.wait() != 0:
                raise CleanError(f"{cmd[0]} failed:\n" + "\n".join(log))
            if bar is None:  # finished before ffmpeg reported any progress
                bar = make_bar(desc, total, bar_format=BAR_FORMAT)
            if total:
                bar.n = total
                bar.refresh()
        except BaseException:
            proc.kill()
            raise
        finally:
            if bar is not None:
                bar.close()


def need(tool: str) -> str:
    path = shutil.which(tool)
    if not path:
        raise CleanError(f"`{tool}` was not found on PATH (try: brew install {tool})")
    return path


def is_url(text: str) -> bool:
    return re.match(r"^https?://", text) is not None


def _stream_label(info: dict) -> str:
    has_video = info.get("vcodec") not in (None, "none")
    has_audio = info.get("acodec") not in (None, "none")
    if has_video and not has_audio:
        return "Downloading video"
    if has_audio and not has_video:
        return "Downloading audio"
    return "Downloading"


class DownloadProgress:
    """yt-dlp progress hook. YouTube serves video and audio as separate files,
    each with its own size, so every downloaded file gets its own bar."""

    def __init__(self, make_bar=progress_bar):
        self._make_bar = make_bar
        self._bar = None
        self._file = None

    def __call__(self, event: dict) -> None:
        status = event.get("status")
        if status not in ("downloading", "finished"):
            return
        done = event.get("downloaded_bytes") or 0
        total = event.get("total_bytes") or event.get("total_bytes_estimate")
        if status == "finished":
            total = done = total or done

        if event.get("filename") != self._file:
            self.close()
            self._file = event.get("filename")
            self._bar = self._make_bar(_stream_label(event.get("info_dict") or {}), total,
                                       unit="B", unit_scale=True, unit_divisor=1024)
        if self._bar is None:  # a late event for a file that already finished
            return
        self._bar.total = total
        self._bar.n = done
        self._bar.refresh()
        if status == "finished":
            self.close()

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None


class _SilentLogger:
    """Keeps yt-dlp's own output off the terminal; failures still raise."""

    def debug(self, msg: str) -> None: ...
    def warning(self, msg: str) -> None: ...
    def error(self, msg: str) -> None: ...


def ytdlp_error_text(text: str) -> str:
    """A yt-dlp error message without its terminal colours or `ERROR:` prefix."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text).removeprefix("ERROR: ")


def download(url: str, workdir: Path, audio_only: bool) -> Path:
    """Fetch the URL with yt-dlp and return the downloaded file."""
    import yt_dlp

    progress = DownloadProgress()
    opts = {
        "noplaylist": True,
        "outtmpl": str(workdir / "source.%(ext)s"),
        "noprogress": True,
        "logger": _SilentLogger(),
        "progress_hooks": [progress],
    }
    if audio_only:
        opts["format"] = "ba/b"
    else:
        # prefer H.264 so the result plays everywhere (QuickTime, phones, editors)
        opts["format"] = "bv*[vcodec^=avc1]+ba[ext=m4a]/bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/bv*+ba/b"
        opts["merge_output_format"] = "mp4"
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
    except yt_dlp.utils.DownloadError as err:
        raise CleanError(f"download failed: {ytdlp_error_text(str(err))}") from None
    finally:
        progress.close()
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

        with sf.SoundFile(str(dst_wav), "w", samplerate=sr, channels=channels, subtype="PCM_16") as fout, \
                progress_bar("Denoising", total / sr, bar_format=BAR_FORMAT) as bar:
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

                bar.n = end / sr
                bar.refresh()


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

        noisy = workdir / "noisy.wav"
        run_ffmpeg([ffmpeg, "-y", "-i", str(media), "-vn", "-map", "0:a:0", "-ar", "48000",
                    "-c:a", "pcm_s16le", str(noisy)], "Extracting audio")

        cleaned = workdir / "cleaned.wav"
        denoise(noisy, cleaned, model_name)

        writing = f"Writing {output.name}"
        if audio_only:
            run_ffmpeg([ffmpeg, "-y", "-i", str(cleaned), str(output)], writing)
        else:
            acodec = "libopus" if output.suffix.lower() == ".webm" else "aac"
            run_ffmpeg([ffmpeg, "-y", "-i", str(media), "-i", str(cleaned),
                        "-map", "0:v:0?", "-map", "1:a:0", "-c:v", "copy",
                        "-c:a", acodec, "-b:a", "192k", "-shortest", str(output)], writing)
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
