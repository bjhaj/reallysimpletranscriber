# Transcriber

This repository provides a concurrent audio transcription tool for MP3 files. It splits audio into chunks, transcribes them in parallel, and outputs the results in both SRT (subtitle) and plain text formats.

## Features
- Splits large MP3 audio files into smaller WAV chunks
- Concurrent transcription for faster processing
- Outputs transcripts in both `.srt` (subtitle) and `.txt` formats
- Organizes output files in a structured directory

## Requirements
Install dependencies with:

```bash
pip install -r requirements.txt
```

## Usage
1. Place your MP3 file (e.g., `mp3audio.mp3`) in the root directory.
2. Run the transcription script:

```bash
python transcribe_concurrent.py
```

3. Transcripts and audio chunks will be saved in the `transcripts/` directory:
   - `transcripts/transcript.srt`: Subtitle file
   - `transcripts/transcript.txt`: Plain text transcript
   - `transcripts/chunks/`: Contains all audio chunks as WAV files

## File Structure
```
.
├── mp3audio.mp3
├── requirements.txt
├── transcribe_concurrent.py
├── transcripts/
│   ├── transcript.srt
│   ├── transcript.txt
│   └── chunks/
│       ├── chunk_00000.wav
│       └── ...
```

## Customization
- Edit `transcribe_concurrent.py` to adjust chunk size, concurrency, or transcription model as needed.

## License
MIT License
