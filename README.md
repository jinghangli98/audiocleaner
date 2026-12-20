# audiocleaner

Remove background noise from a YouTube video (or any local audio/video file) with
[DeepFilterNet](https://github.com/Rikorose/DeepFilterNet).

## Install

Requires `ffmpeg` on your PATH (`brew install ffmpeg` / `sudo apt install ffmpeg`).

DeepFilterNet only publishes prebuilt wheels for Python 3.8–3.11, so install into
a Python 3.11 environment (on 3.12+ pip tries to compile it from source and fails
asking for Rust):

```bash
conda create -n audiocleaner python=3.11 -y
conda activate audiocleaner
pip install -e .
```

## Usage

```bash
# YouTube link in, video with cleaned audio out
clean -i "https://www.youtube.com/watch?v=..." -o cleaned.mp4

# local file in
clean -i lecture.mov -o cleaned.mp4

# audio-only output: just use an audio extension
clean -i "https://www.youtube.com/watch?v=..." -o cleaned.wav
```

Options:

| Flag | Meaning |
| --- | --- |
| `-i`, `--input` | URL or local audio/video file |
| `-o`, `--output` | Output file. `.mp4`/`.mkv`/`.mov` keep the video; `.wav`/`.mp3`/`.m4a`/`.flac` write audio only |
| `-m`, `--model` | `DeepFilterNet`, `DeepFilterNet2` or `DeepFilterNet3` (default) |

The video stream is copied untouched; only the audio is re-encoded. Audio is
denoised in 30-second pieces, so long recordings do not run out of memory.
