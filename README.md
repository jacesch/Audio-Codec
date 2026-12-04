# Educational perceptual audio codec

Python implementation of an educational AAC-style codec with a **baseline PAM** and an **improved PAM with temporal pre-echo control**. This is a custom EAC2 codec, not standard AAC or MP3. Both PAMs use the same compact metadata, raw/Rice coefficient coding, quantizer and fixed-rate budget. The improved PAM calculates a temporally controlled global masking curve per frequency bin before mapping it to bands.

This folder contains only source code, the dependency list, and these instructions. Audio, measurements, figures, reports, installed packages and virtual environments are not included. Running the commands below generates data and outputs locally.

```text
README.md
requirements.txt
source/
    codec.py             MDCT/IMDCT, baseline spectral masking, quantizer candidates
    codec_v2.py          Compact binary format, allocation, direct global PAM curves
    metrics.py           Numerical evaluation and reference-onset diagnostics
    pipeline.py          Encoding, decoding, reproduction, plots and verification
    prepare_inputs.py    Download verification, mono conversion and resampling
    tests_core.py        Core transform and codec tests
    tests_v2.py          Packing, temporal PAM and independent-decoder tests
    tests_inputs.py      Input preparation and verified-download tests
```

## 1. Install dependencies

Use **Python 3.11**. Open a terminal in this folder. In Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

No environment activation is needed. On macOS/Linux, use `.venv/bin/python` instead of `.venv\Scripts\python.exe` in the commands below. Dependencies are pinned in requirements.txt; no MATLAB, ffmpeg, external audio encoder or PDF software is required.

## 2. Run the tests

```powershell
.\.venv\Scripts\python.exe source/pipeline.py tests
```

The test groups should finish with `OK`. They check exact prequantization reconstruction, windowing, arbitrary lengths and boundaries, binary packing, malformed files, baseline compatibility, per-bin temporal control before band integration, fresh-process decoding, channel averaging and verified downloading. Tests do not require the SQAM recordings.

## 3. Prepare the assignment inputs

```powershell
.\.venv\Scripts\python.exe source/pipeline.py prepare
```

This downloads the three assignment-specified **original WAVs** from the QOA SQAM collection, verifies their SHA-256 checksums, and prepares their first 10 seconds as 48 kHz mono audio. It averages channels, uses polyphase resampling when needed, and applies no gain normalization. The actual headers are used, including for the speech URL whose name says mono but whose recording is stereo.

Generated locations:

```text
data/originals/           Downloaded original recordings
data/references/          Three prepared 48 kHz mono, 10-second WAVs
output/results/          Source provenance and generated evaluation metadata
```

Network access is required only to download missing originals and install missing dependencies. Cached originals are verified and reused. A checksum mismatch stops preparation rather than silently using a different recording. Prepared numerical-sample hashes are compared with the reference run; WAV metadata timestamps are not used for that comparison. Small platform/library differences may produce a warning about numerical sample hashes.

For offline use, provide a folder containing all three originals:

```powershell
.\.venv\Scripts\python.exe source/pipeline.py prepare --source-dir "C:\path\to\sqam_originals"
```

Accepted filenames are `speech_original.wav`, `harpsichord_original.wav`, and `castanets_original.wav`, or the original download filenames listed in prepare_inputs.py. This option requires the full originals, not the prepared 10-second excerpts.

The source URLs are:

- [English female speech](https://qoaformat.org/samples/sqam/49_female_speech_english_mono.wav)
- [Harpsichord](https://qoaformat.org/samples/sqam/40_harpsichord_arpegio_melodious_phrase_stereo.wav)
- [Castanets](https://qoaformat.org/samples/sqam/27_castanets_single_tone_rhythm_stereo.wav)

Use these recordings for educational sound-system evaluation and observe the [EBU SQAM usage terms](https://tech.ebu.ch/publications/sqamcd). No evaluation recordings are bundled in this repository.

## 4. Encode one file

Baseline PAM:

```powershell
.\.venv\Scripts\python.exe source/pipeline.py encode data/references/speech_48k_mono_10s.wav baseline.eac --model baseline --kbps 96
```

Improved PAM:

```powershell
.\.venv\Scripts\python.exe source/pipeline.py encode data/references/speech_48k_mono_10s.wav improved.eac --model improved --kbps 96
```

Input must be finite 48 kHz mono audio. Available target rates are **64, 96 and 128 kb/s**. The public model names are **baseline** and **improved**. Paths are relative to the repository folder; absolute paths are also accepted. Create any custom destination directory before using it.

Both versions use 2048-sample MDCT windows, 1024 coefficients and a 1024-sample hop. There is no long/short window switching. The improved PAM limits the global masking threshold at each frequency bin in detected attack frames, then sums those values into band distortion allowances. It does not reconstruct a display curve from band sums.

## 5. Decode in a separate process

```powershell
.\.venv\Scripts\python.exe source/pipeline.py decode baseline.eac baseline_decoded.wav
.\.venv\Scripts\python.exe source/pipeline.py decode improved.eac improved_decoded.wav
```

The decoder needs only the encoded file and the implementation, not the original WAV or encoder workspace. For a separate-folder demonstration, copy only `source/codec.py`, `source/codec_v2.py` and an `.eac` file into a new folder, then run this with the dependencies installed:

```powershell
python codec_v2.py decode file.eac decoded.wav
```

Decoded WAVs use **48 kHz mono, 32-bit float** to avoid an additional PCM clipping/rounding stage. Their WAV playback bitrate is therefore **1536 kb/s**, regardless of the compressed target. The compressed bitrate is measured from the `.eac` file. A decoded WAV's playback bitrate does not indicate how much information survived compression.

## 6. Reproduce the complete experiment

```powershell
.\.venv\Scripts\python.exe source/pipeline.py reproduce
```

This single command prepares inputs (downloading missing originals), encodes all **18 conditions** (three excerpts x two PAMs x three rates), decodes each in a new process, calculates measurements, generates the masking and attack figures, writes hashes/software versions, and verifies the results. It can take several minutes. It overwrites generated data/outputs on subsequent runs.

For an offline reproduction using existing original recordings:

```powershell
.\.venv\Scripts\python.exe source/pipeline.py reproduce --source-dir "C:\path\to\sqam_originals"
```

The generated outputs are:

```text
output/encoded/                        18 labeled EAC2 bitstreams
output/decoded/                        18 aligned, 10-second decoded WAVs
output/results/measurements.csv        Sizes, rates, ratios and numerical errors
output/results/figures/                Actual global masking curves and attack plot
output/results/masking_frame.json      Identified frame and plotted threshold values
output/results/source_provenance.json  Source URLs, preparation details and hashes
output/results/environment.json        Dependency versions and source hashes
output/results/sha256.json             Generated-file checksums
output/results/submission_audit.json   Verification outcome
```

For every 10-second condition, target and actual rates are exactly 64, 96 or 128 kb/s, corresponding to 80,000, 120,000 or 160,000 encoded bytes. These totals include headers, side information, coefficient words, framing and padding. Compression ratios use the assignment's **48 kHz mono, 16-bit PCM = 768 kb/s** reference: 12:1, 8:1 and 6:1. Very short inputs may exceed a nominal duration-based rate because of unavoidable framing costs.

The CSV also reports SNR, segmental SNR, common-baseline NMR, pre/post-attack error and complete bit accounting. These are numerical diagnostics, not human listening results. No listening outcomes are generated or inferred. Higher quality is not guaranteed merely because a model is called improved. The three excerpts were previously examined; no new unseen holdout is claimed. Small cross-platform numerical differences may affect quantizer choices even with pinned versions.

To verify generated results or regenerate figures without re-encoding:

```powershell
.\.venv\Scripts\python.exe source/pipeline.py verify
.\.venv\Scripts\python.exe source/pipeline.py figures
```

Verification checks hashes, file dimensions, exact bitrate/bit accounting, decoded samples and every plotted global threshold against the PAM output used by the encoder. After intentional source or figure changes, `source/pipeline.py manifest` refreshes the manifest; do not use it to hide unintended changes.

## Uploading to GitHub

Upload the files originally supplied in this folder: README.md, requirements.txt and source/. Keep locally generated `data/`, `output/`, `.venv/` and Python `__pycache__/` folders out of the upload. Reports and precomputed results are intentionally separate from this code-only project.
