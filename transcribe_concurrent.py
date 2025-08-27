#!/usr/bin/env python3
import argparse
import asyncio
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

from tqdm import tqdm
from openai import AsyncOpenAI, OpenAIError

from dotenv import load_dotenv
load_dotenv()


# ---------- time utils ----------
def hhmmss_to_ms(t: str) -> int:
    hh, mm, ss_ms = t.split(":")
    ss, ms = ss_ms.split(",")
    return (int(hh)*3600 + int(mm)*60 + int(ss)) * 1000 + int(ms)

def ms_to_hhmmss(ms: int) -> str:
    s, ms = divmod(ms, 1000)
    h, s = divmod(s, 3600)
    m, s = divmod(s, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

@dataclass
class SRTEntry:
    start_ms: int
    end_ms: int
    text: str

def parse_and_offset_srt(srt_text: str, offset_ms: int) -> List[SRTEntry]:
    entries: List[SRTEntry] = []
    blocks = re.split(r"\n\s*\n", srt_text.strip())
    for b in blocks:
        lines = b.strip().splitlines()
        if len(lines) < 2:
            continue
        timing_idx = None
        for i, line in enumerate(lines[:3]):
            if "-->" in line:
                timing_idx = i
                break
        if timing_idx is None:
            continue
        try:
            left, right = [x.strip() for x in lines[timing_idx].split("-->")]
            start = hhmmss_to_ms(left) + offset_ms
            end = hhmmss_to_ms(right) + offset_ms
        except Exception:
            continue
        text = "\n".join(lines[timing_idx + 1:]).strip()
        if text:
            entries.append(SRTEntry(start, end, text))
    return entries

def write_srt(entries: List[SRTEntry], out_path: Path) -> None:
    out = []
    for idx, e in enumerate(entries, start=1):
        out.append(str(idx))
        out.append(f"{ms_to_hhmmss(e.start_ms)} --> {ms_to_hhmmss(e.end_ms)}")
        out.append(e.text)
        out.append("")
    out_path.write_text("\n".join(out), encoding="utf-8")

def which(cmd: str) -> bool:
    return shutil.which(cmd) is not None

# ---------- audio chunking ----------
def run_ffmpeg_segment(in_video: Path, chunks_dir: Path, chunk_sec: int) -> List[Path]:
    chunks_dir.mkdir(parents=True, exist_ok=True)
    out_pattern = str(chunks_dir / "chunk_%05d.wav")
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(in_video),
        "-map", "0:a:0?",
        "-vn", "-ac", "1", "-ar", "24000",
        "-c:a", "pcm_s16le",
        "-f", "segment", "-segment_time", str(chunk_sec),
        "-reset_timestamps", "1",
        out_pattern
    ]
    subprocess.run(cmd, check=True)
    files = sorted(chunks_dir.glob("chunk_*.wav"))
    if not files:
        raise RuntimeError("No chunks produced. Does your video have an audio track?")
    return files

# ---------- api ----------
def model_supports_srt(model: str) -> bool:
    return "whisper" in model.lower()  # whisper-1 supports srt/vtt; gpt-4o-transcribe does not

async def transcribe_one(
    client: AsyncOpenAI,
    wav_path: Path,
    model: str,
    response_format: str,
    language: str | None = None,
    max_retries: int = 4,
) -> str:
    for attempt in range(1, max_retries + 1):
        try:
            with wav_path.open("rb") as f:
                resp = await client.audio.transcriptions.create(
                    file=f,
                    model=model,
                    response_format=response_format,
                    **({"language": language} if language else {})
                )
            return resp if isinstance(resp, str) else getattr(resp, "text", str(resp))
        except OpenAIError as e:
            if attempt == max_retries:
                raise
            await asyncio.sleep(1.5 ** attempt)

async def bounded_map(n: int, coros):
    sem = asyncio.Semaphore(n)
    async def _with_sem(coro):
        async with sem:
            return await coro
    return await asyncio.gather(*(_with_sem(c) for c in coros))

# ---------- main ----------
async def main():
    p = argparse.ArgumentParser(description="Concurrent video transcriber (OpenAI)")
    p.add_argument("--video", required=True, type=Path, help="Input video/audio file")
    p.add_argument("--out", required=True, type=Path, help="Output folder")
    p.add_argument("--model", default="gpt-4o-transcribe", help="Transcription model")
    p.add_argument("--chunk-sec", type=int, default=60, help="Chunk length in seconds")
    p.add_argument("--concurrency", type=int, default=6, help="Max concurrent API calls")
    p.add_argument("--language", default=None, help="BCP-47 code hint, e.g. 'en', 'es'")
    args = p.parse_args()

    # Load key from the actual process env
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        print("ERROR: Set OPENAI_API_KEY in your environment", file=sys.stderr)
        sys.exit(1)

    if not which("ffmpeg"):
        print("ERROR: ffmpeg not found on PATH. Install ffmpeg first.", file=sys.stderr)
        sys.exit(1)

    args.out.mkdir(parents=True, exist_ok=True)
    chunks_dir = args.out / "chunks"

    print("🔧 Splitting with ffmpeg …")
    chunk_paths = run_ffmpeg_segment(args.video, chunks_dir, args.chunk_sec)

    client = AsyncOpenAI(api_key=api_key)

    # Decide on response format from model
    wants_srt = model_supports_srt(args.model)
    response_format = "srt" if wants_srt else "text"

    print(f"🗣️ Transcribing {len(chunk_paths)} chunks with {args.model} (format={response_format}) …")

    coros = [
        transcribe_one(
            client, p, model=args.model, response_format=response_format, language=args.language
        ) for p in chunk_paths
    ]

    srt_results_or_texts: List[str] = []
    # batch to limit concurrency + surface exceptions cleanly
    for batch in tqdm(range(0, len(coros), args.concurrency), desc="Batches"):
        batch_res = await bounded_map(args.concurrency, coros[batch:batch+args.concurrency])
        srt_results_or_texts.extend(batch_res)

    if wants_srt:
        print("🧵 Stitching SRT …")
        all_entries: List[SRTEntry] = []
        for i, srt_text in enumerate(srt_results_or_texts):
            offset_ms = i * args.chunk_sec * 1000
            all_entries.extend(parse_and_offset_srt(srt_text, offset_ms))
        srt_path = args.out / "transcript.srt"
        write_srt(all_entries, srt_path)

        txt_path = args.out / "transcript.txt"
        with txt_path.open("w", encoding="utf-8") as f:
            for e in all_entries:
                f.write(e.text.strip() + "\n")

        print(f"✅ Done.\n - {txt_path}\n - {srt_path}")
    else:
        # No timestamps available from this model/format; output plaintext only
        txt_path = args.out / "transcript.txt"
        with txt_path.open("w", encoding="utf-8") as f:
            for t in srt_results_or_texts:
                f.write(t.rstrip() + "\n")
        print(f"✅ Done.\n - {txt_path}\n(ℹ️ Use --model whisper-1 if you need .srt or .vtt with timestamps.)")

if __name__ == "__main__":
    asyncio.run(main())
