"""
Video -> Speaker Timeline pipeline using Speechmatics Batch API.

Usage:
    python diarize.py "path/to/video.mp4"
    python diarize.py "path/to/video.mp4" --output results.json --language en
    python diarize.py "path/to/video.mp4" --sensitivity 0.6 --keep-audio

What this does:
    1. Validates the input video and checks ffmpeg/ffprobe are available.
    2. Probes the input's audio stream (channels, sample rate) for diagnostics.
    3. Extracts a clean 16-bit / 16kHz / mono WAV from the video (the format
       Speechmatics' docs recommend for fastest, most reliable processing).
    4. Submits the WAV to Speechmatics' Batch API with speaker diarization
       enabled (acoustic, voice-based speaker separation - not channel-based).
    5. Waits for the job, then merges the word-level results into clean
       speaker segments: {speaker, start, end, text}.
    6. Writes everything to a JSON file: source info + the full speaker
       timeline, and prints a readable preview to the console.
    7. Verifies coverage: confirms how much of the video was actually
       transcribed and warns if anything looks truncated.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

try:
    from speechmatics.batch import (
        AsyncClient,
        AuthenticationError,
        BatchError,
        ConnectionError as SMConnectionError,
        JobError,
        TimeoutError as SMTimeoutError,
        TranscriptionConfig,
        TransportError,
    )
except ImportError:
    print(
        "Missing dependency. Install requirements first:\n"
        "    pip install -r requirements.txt",
        file=sys.stderr,
    )
    sys.exit(1)


# --------------------------------------------------------------------------
# Helpers for safely reading fields off Speechmatics result objects, which
# may come back as typed SDK objects or plain dicts depending on SDK version.
# --------------------------------------------------------------------------

def _get(obj, key, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _type_str(item) -> str:
    t = _get(item, "type", "")
    return getattr(t, "value", str(t)).lower()


def format_timestamp(seconds: float) -> str:
    if seconds is None:
        return "??:??:??"
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}"


# --------------------------------------------------------------------------
# Step 1: ffmpeg / ffprobe checks
# --------------------------------------------------------------------------

def check_ffmpeg_available() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise RuntimeError(
            f"Missing required tool(s): {', '.join(missing)}. "
            "Install ffmpeg (which includes ffprobe) and make sure it's on your PATH. "
            "On Windows: download from https://ffmpeg.org/download.html or "
            "`winget install ffmpeg` / `choco install ffmpeg`."
        )


def probe_audio_stream(video_path: Path) -> dict:
    """Logs channel/sample-rate info from the source video for diagnostics."""
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "a:0",
        "-show_entries", "stream=channels,channel_layout,sample_rate,codec_name",
        "-of", "json",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not result.stdout.strip():
        print(f"  Warning: could not probe audio stream ({result.stderr.strip()})")
        return {}
    try:
        data = json.loads(result.stdout)
        stream = data.get("streams", [{}])[0]
    except (json.JSONDecodeError, IndexError):
        return {}

    print(
        f"  Source audio: codec={stream.get('codec_name', '?')} "
        f"channels={stream.get('channels', '?')} "
        f"layout={stream.get('channel_layout', '?')} "
        f"sample_rate={stream.get('sample_rate', '?')}"
    )
    return stream


def get_video_duration(video_path: Path) -> float | None:
    """
    Returns the total duration of the video in seconds using ffprobe.

    Strategy: read both the container-level duration (from the mp4 header)
    and the audio stream's duration (computed from actual audio samples).
    The audio stream value is more accurate — some encoders/editors write a
    slightly wrong container header. We take whichever reading is larger,
    since the transcript can never validly extend past the real end of audio.
    Falls back gracefully if either read fails.
    """

    def _probe(extra_args: list[str]) -> float | None:
        cmd = ["ffprobe", "-v", "error"] + extra_args + ["-of", "json", str(video_path)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not r.stdout.strip():
            return None
        try:
            return json.loads(r.stdout)
        except json.JSONDecodeError:
            return None

    # 1. Container-level duration (mp4 header — fast, sometimes slightly wrong)
    container_duration: float | None = None
    data = _probe(["-show_entries", "format=duration"])
    if data:
        try:
            container_duration = float(data.get("format", {}).get("duration") or 0) or None
        except (ValueError, TypeError):
            pass

    # 2. Audio stream duration (derived from actual sample count — more accurate)
    stream_duration: float | None = None
    data = _probe(["-select_streams", "a:0", "-show_entries", "stream=duration"])
    if data:
        try:
            streams = data.get("streams", [{}])
            raw = streams[0].get("duration") if streams else None
            stream_duration = float(raw) if raw else None
        except (ValueError, TypeError, IndexError):
            pass

    candidates = [d for d in (container_duration, stream_duration) if d]
    if not candidates:
        return None

    best = max(candidates)

    # Log if there's a meaningful discrepancy so the user is aware
    if container_duration and stream_duration:
        diff = abs(container_duration - stream_duration)
        if diff > 1.0:
            print(
                f"  Note: container says {format_timestamp(container_duration)}, "
                f"audio stream says {format_timestamp(stream_duration)} "
                f"(diff={diff:.1f}s) — using the larger value ({format_timestamp(best)})."
            )

    return best


# --------------------------------------------------------------------------
# Step 2: audio extraction
# --------------------------------------------------------------------------

def extract_audio(video_path: Path, output_wav: Path) -> None:
    """
    Extracts mono 16kHz 16-bit PCM WAV from the video.
    Speaker diarization in Speechmatics works on a single mixed-down stream
    based on voice characteristics, so downmixing to mono here does not hurt
    accuracy (this differs from channel diarization, which needs channels
    kept separate - not what we're using).
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-vn",                      # no video
        "-acodec", "pcm_s16le",     # 16-bit PCM
        "-ar", "16000",             # 16kHz sample rate
        "-ac", "1",                 # mono
        str(output_wav),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed:\n{result.stderr}")

    if not output_wav.exists() or output_wav.stat().st_size == 0:
        raise RuntimeError("ffmpeg ran but produced no audio output. Check the source file.")

    size_mb = output_wav.stat().st_size / (1024 * 1024)
    print(f"  Extracted audio: {output_wav.name} ({size_mb:.1f} MB)")


# --------------------------------------------------------------------------
# Step 3: Speechmatics transcription + diarization
# --------------------------------------------------------------------------

async def transcribe_with_diarization(
    wav_path: Path,
    api_key: str,
    language: str,
    speaker_sensitivity: float,
    prefer_current_speaker: bool,
):
    config = TranscriptionConfig(
        language=language,
        diarization="speaker",
        speaker_diarization_config={
            "prefer_current_speaker": prefer_current_speaker,
            "speaker_sensitivity": speaker_sensitivity,
        },
        # Punctuation helps Speechmatics correct stray misattributed words
        # at sentence boundaries - keep it enabled (default is "all").
    )

    client = AsyncClient(api_key=api_key)
    try:
        print("  Submitting job to Speechmatics...")
        job = await client.submit_job(str(wav_path), transcription_config=config)
        print(f"  Job submitted (id={job.id}). Waiting for completion "
              f"(diarization roughly adds 10-50% to processing time)...")
        result = await client.wait_for_completion(job.id)
        return result
    finally:
        await client.close()


# --------------------------------------------------------------------------
# Step 4: turn word-level results into a clean speaker timeline
# --------------------------------------------------------------------------

def build_speaker_timeline(result) -> list[dict]:
    items = _get(result, "results", []) or []

    segments: list[dict] = []
    current: dict | None = None

    for item in items:
        item_type = _type_str(item)
        alternatives = _get(item, "alternatives", [])
        if not alternatives:
            continue
        alt = alternatives[0]
        content = _get(alt, "content", "")
        speaker = _get(alt, "speaker") or "UU"
        start = _get(item, "start_time")
        end = _get(item, "end_time")

        if item_type == "word":
            if current is None or current["speaker"] != speaker:
                if current is not None:
                    segments.append(current)
                current = {"speaker": speaker, "start": start, "end": end, "text": content}
            else:
                current["text"] += " " + content
                if end is not None:
                    current["end"] = end
        elif item_type == "punctuation":
            if current is not None:
                current["text"] += content
                if end is not None:
                    current["end"] = end
            # punctuation before any word has been seen is just dropped

    if current is not None:
        segments.append(current)

    return segments


def print_coverage_report(segments: list[dict], video_duration: float | None) -> None:
    """
    Compares the last segment's end time against the video's total duration
    and prints an explicit coverage summary. Warns if more than 5 seconds
    of the end of the video appears to be missing from the transcript.
    """
    print("\nCoverage check:")

    if not segments:
        print("  WARNING: No segments were produced at all — transcript is empty.")
        return

    last_end = segments[-1].get("end")
    first_start = segments[0].get("start")

    if last_end is None:
        print("  WARNING: Could not determine transcript end time (missing timestamp on last segment).")
        return

    print(f"  First word at : {format_timestamp(first_start)}")
    print(f"  Last word at  : {format_timestamp(last_end)}")

    if video_duration is None:
        # Still useful to show what we got even if we can't compare
        print("  Video duration: unknown (ffprobe couldn't read it) — cannot verify full coverage.")
        print(f"  Transcript end: {format_timestamp(last_end)} — check this against your video manually.")
        return

    print(f"  Video duration: {format_timestamp(video_duration)}")

    gap = video_duration - last_end
    coverage_pct = (last_end / video_duration) * 100 if video_duration > 0 else 0

    if gap <= 30.0:
        # Up to 30s of end-silence is normal: outros, music, credits, fade-out.
        # Only flag gaps larger than this as potentially suspicious.
        print(f"  Coverage      : {coverage_pct:.1f}% ✓  (last word {gap:.1f}s before end — looks complete)")
    else:
        print(
            f"  Coverage      : {coverage_pct:.1f}% ⚠  WARNING: transcript ends {gap:.1f}s before the video ends.\n"
            f"  Possible causes:\n"
            f"    - Job was truncated (check your Speechmatics usage/quota on the portal)\n"
            f"    - The final {gap:.1f}s of the video has no speech (music, long silence, credits)\n"
            f"  If speech continues past {format_timestamp(last_end)} in your video, check the portal."
        )


def print_preview(segments: list[dict], max_lines: int = 15) -> None:
    print("\nSpeaker timeline preview:")
    for seg in segments[:max_lines]:
        start = format_timestamp(seg["start"])
        end = format_timestamp(seg["end"])
        print(f"  [{start} - {end}] {seg['speaker']}: {seg['text']}")
    if len(segments) > max_lines:
        print(f"  ... ({len(segments) - max_lines} more segments in the output file)")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

async def run(args: argparse.Namespace) -> None:
    load_dotenv(Path(__file__).resolve().parent / "env.env")
    api_key = os.getenv("SPEECHMATICS_API_KEY")
    if not api_key:
        raise RuntimeError(
            "SPEECHMATICS_API_KEY not found. Create an env.env file next to this script "
            "(copy env.env.example) and paste your key in there."
        )

    video_path = Path(args.video).expanduser().resolve()
    if not video_path.exists():
        raise RuntimeError(f"Video file not found: {video_path}")

    output_path = Path(args.output) if args.output else video_path.with_suffix(".timeline.json")

    print("Step 1/4: Checking ffmpeg/ffprobe...")
    check_ffmpeg_available()

    print("Step 2/4: Probing and extracting audio...")
    probe_audio_stream(video_path)

    # Grab total duration now, before extraction, so it's available even if
    # we clean up the WAV later. ffprobe reads this from the container header.
    video_duration = get_video_duration(video_path)
    if video_duration is not None:
        print(f"  Video duration: {format_timestamp(video_duration)} ({video_duration:.1f}s total)")
    else:
        print("  Video duration: could not determine (coverage check will be limited)")

    if args.keep_audio:
        wav_path = video_path.with_suffix(".extracted.wav")
        extract_audio(video_path, wav_path)
        cleanup_wav = False
    else:
        tmp_dir = Path(tempfile.mkdtemp(prefix="diarization_"))
        wav_path = tmp_dir / "audio.wav"
        extract_audio(video_path, wav_path)
        cleanup_wav = True

    try:
        print("Step 3/4: Running Speechmatics diarization...")
        result = await transcribe_with_diarization(
            wav_path, api_key, args.language, args.sensitivity, args.prefer_current_speaker
        )
    finally:
        if cleanup_wav:
            shutil.rmtree(wav_path.parent, ignore_errors=True)

    print("Step 4/4: Building speaker timeline...")
    segments = build_speaker_timeline(result)
    speakers = sorted({seg["speaker"] for seg in segments})

    output_data = {
        "source_video": str(video_path),
        "video_duration_seconds": video_duration,
        "language": args.language,
        "num_speakers_detected": len(speakers),
        "speakers": speakers,
        "segments": segments,
    }

    output_path.write_text(json.dumps(output_data, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nDone. {len(segments)} segments, {len(speakers)} speaker(s) detected: {speakers}")
    print(f"Saved to: {output_path}")

    print_coverage_report(segments, video_duration)
    print_preview(segments, max_lines=len(segments))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a speaker timeline from a video file.")
    parser.add_argument("video", help="Path to the input video file")
    parser.add_argument("--output", help="Path for the output JSON timeline (default: <video>.timeline.json)")
    parser.add_argument("--language", default="en", help="Language code (default: en)")
    parser.add_argument(
        "--sensitivity", type=float, default=0.5,
        help="Speaker sensitivity 0-1 (default 0.5). Raise if distinct speakers are getting merged; "
             "lower if one speaker is being split into multiple labels.",
    )
    parser.add_argument(
        "--prefer-current-speaker", action=argparse.BooleanOptionalAction, default=True,
        help="Bias toward keeping the same speaker label across an utterance (default: on). "
             "Turn off with --no-prefer-current-speaker if quick speaker turn-changes are getting "
             "mislabeled as the previous speaker (a known trade-off of this setting).",
    )
    parser.add_argument(
        "--keep-audio", action="store_true",
        help="Keep the extracted WAV file next to the video instead of deleting it after the job.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        asyncio.run(run(parse_args()))
    except RuntimeError as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)
    except AuthenticationError:
        print(
            "\nError: Speechmatics rejected the API key. Double-check the "
            "value in your env.env file (no quotes, no extra spaces).",
            file=sys.stderr,
        )
        sys.exit(1)
    except (SMConnectionError, TransportError) as e:
        print(f"\nError: Network problem reaching Speechmatics: {e}", file=sys.stderr)
        sys.exit(1)
    except SMTimeoutError:
        print(
            "\nError: Job timed out waiting for completion. For long videos this can "
            "happen on the free tier - try a shorter clip or check your job status "
            "on the Speechmatics portal.",
            file=sys.stderr,
        )
        sys.exit(1)
    except (JobError, BatchError) as e:
        print(f"\nError: Speechmatics job failed: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:  # noqa: BLE001
        print(f"\nUnexpected error: {e}", file=sys.stderr)
        raise
