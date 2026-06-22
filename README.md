# Speaker Diarization Pipeline

Takes a video file and produces a transcript that identifies **who said what and when**.

## Output

A JSON file with speaker label, start time, end time, and spoken text for every segment. A full preview is also printed to the console after every run.

```json
{
  "speaker": "S1",
  "start": 12.4,
  "end": 15.1,
  "text": "Hello, how are you?"
}
```

## Requirements

- Python 3.9+
- [ffmpeg](https://ffmpeg.org/download.html) installed and on your PATH
- A [Speechmatics](https://www.speechmatics.com) account (free trial available)

## Setup

**1. Install Python dependencies**
```
pip install -r requirements.txt
```

**2. Add your API key**

Copy `env.env.example` to `env.env` and paste your Speechmatics API key in:
```
SPEECHMATICS_API_KEY=your_key_here
```
Get your key from [portal.speechmatics.com](https://portal.speechmatics.com).

## Usage

```
python diarize.py "your_video.mp4"
```

**Options**

| Flag | Default | Description |
|------|---------|-------------|
| `--sensitivity` | `0.5` | Speaker separation aggressiveness (0–1). `0.7` recommended for conversations |
| `--language` | `en` | Language code (e.g. `fr`, `de`, `es`) |
| `--output` | `<video>.timeline.json` | Custom output file path |
| `--keep-audio` | off | Keep the extracted WAV file after the job |
| `--no-prefer-current-speaker` | off | Turn off speaker-continuity bias |

**Examples**

```
python diarize.py "interview.mp4" --sensitivity 0.7
python diarize.py "interview.mp4" --language fr --output result.json
```

## Known Limitations

- The very first sentence can occasionally be misattributed (no voice history at cold start)
- Very short utterances under ~1 second may be dropped
- Non-English speech is skipped when `--language en` is set
- Sensitivity above `0.7` can create duplicate speaker labels on similar-sounding voices
