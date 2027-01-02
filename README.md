![AstraF0_Light](assets/banner.jpg)

# AstraF0_Light

[![PyPI](https://img.shields.io/badge/PyPI-AstraF0__Light-3776AB?logo=pypi&logoColor=white)](https://pypi.org/project/AstraF0-Light/)
[![GitHub](https://img.shields.io/badge/GitHub-AstraF0_light-181717?logo=github)](https://github.com/KdaiP/AstraF0_light)
![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**AstraF0_Light** is an ultra-fast, lightweight, and accurate fundamental frequency (F0) estimator built on [AstraF0](https://github.com/KdaiP/AstraF0), combining a retrained, quantized model with a native C++ inference engine.

* **Choose [AstraF0](https://github.com/KdaiP/AstraF0)** for general-purpose, stable, and robust pitch estimation. Extensively validated across TTS and Voice Conversion (VC), it serves as a reliable general replacement for RMVPE or FCPE.
* **Choose AstraF0_Light** when targeting extreme CPU performance and top benchmark scores.

### Highlights

* **Top-tier accuracy:** Achieves the highest benchmark score (**84.01 Pitch F1@50**) while using only **1.08M parameters** and **0.136 GFLOPs/s**.
* **Extreme CPU speed:** Runs at **1,042× real time** on a single AVX2 core, **4,012×** on a single AMX core, and up to **30,906×** multi-threaded.
* **Native SIMD acceleration:** Automatically dispatches the fastest available instruction set across x86 (AMX, AVX-512, AVX2, SSE) and ARM64 (`i8mm`, `dotprod`, `neon`).
* **Padding-free batching:** Processes variable-length audio clips natively with multi-threaded batch inference.

## Results at a glance

| Tracker | [Pitch F1@50](#lars76-pitch-benchmark) ↑ | Parameters (M) ↓ | GFLOPs / s of audio ↓ | CPU speed (1 thread) ↑ |
| :--- | ---: | ---: | ---: | ---: |
| **[AstraF0_Light (AVX2)](./)** | **84.01** | 1.080 | **0.136** | **1,041.71×** |
| [HSPE (v2)](https://github.com/IAHispano/HSPE) | 83.04 | 1.115 | 0.551 | 20.85× |
| [AstraF0](https://github.com/KdaiP/AstraF0) | 78.46 | 1.080 | **0.136** | 246.88× |
| [SwiftF0](https://github.com/lars76/swift-f0) | 78.10 | **0.014** | 0.288 | 107.12× |
| [RMVPE](https://github.com/Dream-High/RMVPE) | 76.80 | 91.996 | 7.345 | 10.81× |
| [RobPitch](https://github.com/xinshengwang/robpitch) | 74.89 | 8.819 | 1.763 | 54.68× |
| [FCPE](https://github.com/CNChTu/FCPE) | 72.80 | 10.833 | 2.161 | 33.06× |
| [TorchCREPE](https://github.com/maxrmorrison/torchcrepe) | 69.16 | 22.240 | 282.287 | 0.18× |

![Single-core speed vs. pitch accuracy for 11 trackers. AstraF0_Light reaches 1,042× real time with AVX2 and 4,012× with AMX.](assets/pareto.png)

![Pitch F1 at 50 cents for 11 trackers on clean audio, three accompaniment conditions and singing with harmony and noise](assets/comparison.png)


## Installation

Requires **Python 3.9+**.

```bash
python -m pip install AstraF0_Light
```

<details>
<summary>Build from source</summary>

Ensure a **C++17-compatible compiler** is installed, then run from the repository root:

```bash
python -m pip install .
```

</details>

## Usage

The examples below use `librosa` to load mono audio at `f0.SAMPLE_RATE`(16 kHz). Any 1D NumPy array sampled at `f0.SAMPLE_RATE` works directly.

### Single recording

```python
import librosa
import numpy as np
import astraf0_light as f0

audio, _ = librosa.load("voice.wav", sr=f0.SAMPLE_RATE, mono=True)
hz, confidence = f0.predict(audio)
```

### Multiple recordings (batch inference)

`predict_batch` handles variable-length audio clips without padding. When running with multiple threads, it achieves higher throughput than calling `predict` in a loop (see [Supported Backends](#supported-backends)).

```python
import librosa
import astraf0_light as f0

paths = ["voice.wav", "voice2.wav"]
clips = [librosa.load(path, sr=f0.SAMPLE_RATE, mono=True)[0] for path in paths]

for path, (hz, confidence) in zip(paths, f0.predict_batch(clips)):
    print(f"{path}: {len(hz)} frames")
```

---

## Supported Backends

At runtime, AstraF0_Light automatically selects the first available backend for your CPU in the priority order below. Call `f0.backend()` to inspect the active backend.

| Platform | Backend | Single (1T) ↑ | Single (8T) ↑ | Batch (1T) ↑ | Batch (8T) ↑ |
| :--- | :--- | ---: | ---: | ---: | ---: |
| x86 | `amx` | **4,234.98×** | **19,542.12×** | **4,302.84×** | **30,905.81×** |
| x86 | `avx512` | 2,529.35× | 13,974.59× | 2,548.64× | 19,536.40× |
| x86 | `avxvnni` | 1,419.18× | 8,562.08× | 1,427.91× | 10,431.04× |
| x86 | `avx512bw` | 1,404.25× | 8,215.06× | 1,412.71× | 10,711.01× |
| x86 | `avx2` | 990.89× | 6,451.92× | 998.39× | 7,749.16× |
| x86 | `ssse3` | 521.94× | 3,644.33× | 524.80× | 4,088.07× |
| x86 | `sse2` | 381.35× | 2,664.55× | 383.77× | 2,864.64× |
| ARM64 | `i8mm` → `dotprod` → `neon` | — | — | — | — |
| Other | `portable` | — | — | — | — |

### Environment Variables

Set these variables **before launching Python** to override automatic configuration:

| Variable | Description |
| :--- | :--- |
| `ASTRAF0_BACKEND` | Force a specific backend (raises an error if unsupported on the current CPU). |
| `ASTRAF0_THREADS` | Cap the number of threads per inference call (recommended for multi-process workloads). |

Example—force `avx2` with a single thread per call:

```bash
ASTRAF0_BACKEND=avx2 ASTRAF0_THREADS=1 python your_script.py
```

## Detailed benchmarks

[Pitch range](#pitch-range) · [lars76 pitch-benchmark](#lars76-pitch-benchmark) · [Clean recordings](#clean-recordings) · [MIR-1K accompaniment](#mir-1k-accompaniment) · [Harmony and ambient noise](#harmony-and-ambient-noise)

**Metrics.** All scores are percentages unless noted. ↑ means higher is better, ↓ means lower is better.

| Metric | Meaning |
| --- | :--- |
| F1@50, F1@20 | Pitch F1 with a 50- or 20-cent tolerance. |
| RPA50, RPA20 | Raw pitch accuracy: share of reference voiced frames estimated within 50 or 20 cents. |
| OA | Overall accuracy across voiced and unvoiced frames. |
| VR | Voicing recall: how often voiced frames are detected. |
| VFA | Voicing false alarm rate: how often unvoiced frames are marked voiced. |
| Median (cents) | Median absolute pitch error on frames where both tracks are voiced. |

### Pitch range

![Raw pitch accuracy on synthesized vowels at 337 frequencies from 20 to 2,560 Hz](assets/range.png)

| Model | Maximum range (Hz) | Span (semitones) |
| --- | ---: | ---: |
| **AstraF0_Light** | **32.21–1,974.03** | **71.25** |
| HSPE (v2) | 34.13–2,121.83 | 71.50 |
| AstraF0 | 32.68–1,974.03 | 71.00 |
| SwiftF0 | 46.89–2,152.69 | 66.25 |
| RMVPE | 38.86–1,261.65 | 60.25 |
| RobPitch | 72.31–718.38 | 39.75 |
| FCPE | 41.17–1,124.00 | 57.25 |
| TorchCREPE | 32.21–1,945.73 | 71.00 |
| Praat | 20.00–2,523.30 | 83.75 |
| Harvest | 20.29–2,347.53 | 82.25 |
| DIO + StoneMask | 40.58–945.17 | 54.50 |

AstraF0_Light covers **71.25 semitones** (roughly **C1 to B6**), 14.00 more than FCPE and 11.00 more than RMVPE.

### lars76 pitch-benchmark

On [lars76/pitch-benchmark v2.1](https://github.com/lars76/pitch-benchmark), AstraF0_Light scores **84.00% Pitch F1** across ten datasets and eight equally weighted conditions, the highest of all 11 trackers.

| Tracker | Pitch F1 ↑ | Threshold | Wins | Losses | Unresolved |
| --- | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | **84.00** | 0.35 | **9** | **0** | 1 |
| HSPE (v2) | 83.04 | 0.45 | **9** | **0** | 1 |
| AstraF0 | 78.46 | 0.30 | 7 | 2 | 1 |
| SwiftF0 | 78.10 | 0.50 | 6 | 2 | 2 |
| RMVPE | 76.80 | 0.40 | 5 | 3 | 2 |
| RobPitch | 74.89 | 0.00 | 5 | 4 | 1 |
| FCPE | 72.80 | 0.35 | 4 | 6 | 0 |
| TorchCREPE | 69.16 | 0.50 | 3 | 7 | 0 |
| Praat | 65.06 | 0.45 | 2 | 8 | 0 |
| Harvest | 59.99 | 0.00 | 1 | 9 | 0 |
| DIO + [StoneMask](https://github.com/mmorise/World/blob/master/src/stonemask.cpp) | 55.99 | 0.45 | 0 | 10 | 0 |

<details>
<summary>Pitch F1 by dataset and recording condition for all 11 trackers</summary>

**By dataset.** Each score averages eight conditions within one dataset.

| Tracker | APLAWD | AVID | Bach10Synth | FDA | KEELE |
| --- | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | **83.70** | **82.75** | 91.37 | **80.21** | **82.38** |
| HSPE (v2) | 81.29 | 77.44 | **91.87** | 77.18 | 81.08 |
| AstraF0 | 77.69 | 79.20 | 83.51 | 76.03 | 80.14 |
| SwiftF0 | 73.21 | 73.92 | 90.46 | 70.70 | 76.92 |
| RMVPE | 72.71 | 75.90 | 84.11 | 71.91 | 77.18 |
| RobPitch | 74.73 | 73.16 | 84.13 | 70.17 | 76.80 |
| FCPE | 68.69 | 69.63 | 85.85 | 65.35 | 71.98 |
| TorchCREPE | 60.19 | 63.60 | 86.98 | 60.15 | 66.00 |
| Praat | 59.80 | 62.77 | 75.34 | 60.79 | 66.39 |
| Harvest | 55.91 | 54.57 | 79.10 | 49.89 | 58.18 |
| DIO + StoneMask | 54.09 | 51.61 | 68.99 | 48.60 | 57.53 |

| Tracker | OSFGlottis | SVD | SpeechSynth | URMP | Vocadito |
| --- | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | 76.91 | **81.59** | **90.22** | 81.02 | **89.86** |
| HSPE (v2) | **77.48** | 78.79 | 88.55 | **87.04** | 89.65 |
| AstraF0 | 73.59 | 77.65 | 85.54 | 64.59 | 86.67 |
| SwiftF0 | 70.33 | 76.11 | 80.89 | 83.79 | 84.67 |
| RMVPE | 71.41 | 75.53 | 84.20 | 68.88 | 86.21 |
| RobPitch | 70.80 | 72.41 | 80.25 | 68.86 | 77.59 |
| FCPE | 66.11 | 68.84 | 76.66 | 76.30 | 78.59 |
| TorchCREPE | 63.61 | 65.92 | 72.59 | 73.69 | 78.91 |
| Praat | 59.94 | 62.02 | 68.78 | 65.25 | 69.56 |
| Harvest | 47.13 | 59.06 | 59.09 | 67.43 | 69.49 |
| DIO + StoneMask | 48.59 | 54.99 | 60.32 | 54.15 | 60.98 |

**By condition.** Clean is the original recording and is excluded from the overall score. All eight scored conditions include level normalization. S adds a background scene, R adds room reverberation and M applies microphone filtering.

| Tracker | Clean | Level | S | R | M | S+R | S+M | R+M | S+R+M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | 94.74 | 94.86 | 78.89 | **89.27** | 94.81 | **73.68** | 78.37 | **89.53** | **72.61** |
| HSPE (v2) | **95.04** | 95.05 | **80.12** | 87.10 | 94.96 | 70.67 | **79.57** | 87.01 | 69.82 |
| AstraF0 | 94.36 | 94.41 | 77.22 | 79.08 | 94.01 | 65.09 | 75.39 | 79.63 | 62.86 |
| SwiftF0 | 94.86 | **95.63** | 75.36 | 78.40 | **95.57** | 63.63 | 75.15 | 78.31 | 62.75 |
| RMVPE | 94.30 | 94.46 | 74.88 | 78.64 | 94.41 | 60.42 | 74.01 | 78.49 | 59.13 |
| RobPitch | 92.34 | 92.39 | 65.64 | 83.34 | 92.45 | 56.43 | 67.33 | 83.11 | 58.42 |
| FCPE | 93.47 | 94.34 | 71.56 | 74.37 | 93.30 | 56.63 | 67.07 | 73.86 | 51.28 |
| TorchCREPE | 90.96 | 91.04 | 67.01 | 69.84 | 90.91 | 49.97 | 65.89 | 69.47 | 49.17 |
| Praat | 92.49 | 92.49 | 55.72 | 70.56 | 92.33 | 43.34 | 54.08 | 70.39 | 41.59 |
| Harvest | 82.61 | 82.71 | 55.83 | 61.13 | 82.40 | 41.84 | 54.37 | 61.23 | 40.37 |
| DIO + StoneMask | 88.04 | 88.04 | 43.60 | 63.65 | 87.96 | 30.30 | 42.13 | 63.39 | 28.82 |

</details>

<details>
<summary>Recording effects and pitch errors</summary>

**Effects on Pitch F1 in percentage points.** The first three columns show the average change from adding one factor. Interaction terms measure how one factor changes the effect of another. S, R and M denote scene, room and microphone.

| Tracker | S | R | M | S × R | S × M | R × M | S × R × M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | -16.23 | -5.46 | -0.35 | -0.05 | -0.90 | -0.12 | -0.84 |
| HSPE (v2) | -15.98 | -8.77 | -0.40 | -1.65 | -0.61 | -0.15 | -0.30 |
| AstraF0 | -16.64 | -13.59 | -0.98 | 2.53 | -2.11 | 0.26 | -1.35 |
| SwiftF0 | -17.76 | -14.65 | -0.31 | 5.18 | -0.47 | -0.35 | -0.63 |
| RMVPE | -19.39 | -15.27 | -0.59 | 1.20 | -0.99 | -0.26 | -0.32 |
| RobPitch | -25.87 | -9.13 | 0.88 | 0.13 | 1.93 | 0.01 | 0.58 |
| FCPE | -22.33 | -17.54 | -2.85 | 4.35 | -4.15 | -0.17 | -1.38 |
| TorchCREPE | -22.31 | -19.10 | -0.60 | 4.44 | -0.71 | 0.04 | 0.56 |
| Praat | -32.76 | -17.19 | -0.93 | 9.50 | -1.53 | -0.06 | -0.09 |
| Harvest | -23.76 | -17.69 | -0.79 | 7.38 | -1.36 | 0.21 | -0.42 |
| DIO + StoneMask | -39.55 | -18.89 | -0.83 | 11.17 | -1.30 | -0.10 | 0.17 |

**Pitch errors.** These percentages pool frames where both tracks are voiced and the reference pitch is verified and in range. The first four columns count errors below each tolerance in cents. Octave errors are 1,100–1,300 cents above or below the reference.

| Tracker | 10 cents ↑ | 25 cents ↑ | 50 cents ↑ | 200 cents ↑ | Octave up ↓ | Octave down ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | 74.32 | **88.47** | **93.51** | 96.60 | 0.25 | 0.16 |
| HSPE (v2) | **74.84** | 88.24 | 93.43 | **97.30** | **0.20** | **0.05** |
| AstraF0 | 69.84 | 85.11 | 91.71 | 96.10 | 0.26 | 0.16 |
| SwiftF0 | 67.73 | 84.82 | 91.44 | 95.57 | 0.34 | 0.42 |
| RMVPE | 68.49 | 83.29 | 89.81 | 94.64 | 0.76 | 0.52 |
| RobPitch | 60.90 | 82.41 | 90.58 | 94.84 | 0.46 | 0.68 |
| FCPE | 65.95 | 82.12 | 89.32 | 94.85 | 0.73 | 1.02 |
| TorchCREPE | 46.47 | 80.78 | 91.37 | 96.60 | 0.97 | 0.18 |
| Praat | 57.08 | 70.74 | 78.02 | 85.08 | 0.40 | 4.47 |
| Harvest | 56.23 | 71.80 | 81.00 | 90.64 | 0.64 | 0.68 |
| DIO + StoneMask | 53.52 | 70.19 | 79.54 | 88.59 | 1.67 | 1.07 |

</details>

### Clean recordings

The following tests use **AstraF0_Light's default threshold of 0.30**, 0.50 for HSPE (v2) and 0.06 for AstraF0 with period refinement off.

**Pitch F1 at 50 cents (F1@50 ↑).** [MIR-1K](https://zenodo.org/records/3532216) has 1,000 clips, [PTDB-TUG](https://www.spsc.tugraz.at/databases-and-tools/ptdb-tug-pitch-tracking-database-from-graz-university-of-technology.html) 640, [KEELE](https://zenodo.org/records/3921794) 10 and [Vocadito](https://zenodo.org/records/5578807) 40. The four datasets contribute equally to the mean.

| Tracker | MIR-1K | PTDB-TUG | KEELE | Vocadito | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | **97.54** | **87.34** | **89.18** | **95.33** | **92.35** |
| HSPE (v2) | 95.27 | 86.14 | 86.12 | 94.95 | 90.62 |
| AstraF0 | 96.92 | 86.52 | 88.14 | 94.67 | 91.56 |
| SwiftF0 | 94.15 | 85.88 | 87.27 | 94.60 | 90.47 |
| RMVPE | 93.98 | 84.80 | 83.03 | 91.17 | 88.25 |
| RobPitch | 93.12 | 79.12 | 83.49 | 92.43 | 87.04 |
| FCPE | 96.14 | 85.71 | 80.19 | 91.23 | 88.32 |
| TorchCREPE | 93.46 | 36.34 | 64.89 | 93.48 | 72.04 |
| Praat | 95.74 | 82.02 | 84.35 | 92.13 | 88.56 |
| Harvest | 81.67 | 59.78 | 70.54 | 85.23 | 74.30 |
| DIO + StoneMask | 68.22 | 69.10 | 78.53 | 86.43 | 75.57 |

<details>
<summary>All metrics on MIR-1K, PTDB-TUG, KEELE and Vocadito</summary>

**MIR-1K**

| Tracker | F1@50 ↑ | F1@20 ↑ | RPA50 ↑ | RPA20 ↑ | OA ↑ | VR ↑ | VFA ↓ | Median (cents) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | **97.54** | **92.79** | 97.85 | 93.08 | **97.14** | 98.72 | 4.52 | 6.72 |
| HSPE (v2) | 95.27 | 87.04 | 94.73 | 86.54 | 95.04 | 97.06 | **4.23** | 7.59 |
| AstraF0 | 96.92 | 92.27 | 98.48 | **93.75** | 96.37 | 99.57 | 8.63 | 6.71 |
| SwiftF0 | 94.15 | 86.02 | 94.37 | 86.22 | 93.54 | 96.90 | 8.43 | 7.62 |
| RMVPE | 93.98 | 85.81 | 97.49 | 89.01 | 92.89 | 99.87 | 17.98 | 7.66 |
| RobPitch | 93.12 | 79.75 | 93.46 | 80.04 | 93.46 | 97.97 | 6.54 | 9.76 |
| FCPE | 96.14 | 90.78 | **98.86** | 93.34 | 95.18 | **99.94** | 13.53 | **6.51** |
| TorchCREPE | 93.46 | 75.84 | 95.21 | 77.26 | 91.29 | 96.14 | 18.02 | 10.40 |
| Praat | 95.74 | 90.28 | 96.59 | 91.08 | 95.37 | 98.60 | 7.53 | 6.94 |
| Harvest | 81.67 | 74.52 | 93.33 | 85.16 | 75.10 | 99.81 | 68.04 | 7.95 |
| DIO + StoneMask | 68.22 | 61.06 | 74.20 | 66.41 | 66.68 | 95.93 | 51.11 | 10.81 |

**PTDB-TUG**

| Tracker | F1@50 ↑ | F1@20 ↑ | RPA50 ↑ | RPA20 ↑ | OA ↑ | VR ↑ | VFA ↓ | Median (cents) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | **87.34** | 73.77 | 90.40 | 76.34 | **95.10** | 95.44 | 3.48 | 7.09 |
| HSPE (v2) | 86.14 | 74.25 | 86.17 | 74.28 | 94.75 | 91.24 | 2.66 | 6.63 |
| AstraF0 | 86.52 | 72.87 | 91.45 | 77.03 | 94.65 | 96.83 | 4.39 | 7.04 |
| SwiftF0 | 85.88 | 73.68 | 85.93 | 73.72 | 94.71 | 91.36 | 2.64 | 7.32 |
| RMVPE | 84.80 | 74.92 | 93.21 | 82.36 | 93.44 | 98.29 | 6.50 | 5.76 |
| RobPitch | 79.12 | 56.74 | 83.69 | 60.02 | 92.50 | 95.49 | 4.85 | 14.32 |
| FCPE | 85.71 | **76.61** | **93.89** | **83.93** | 93.79 | 98.36 | 6.24 | **5.44** |
| TorchCREPE | 36.34 | 28.19 | 23.13 | 17.94 | 81.49 | 24.20 | **0.92** | 11.40 |
| Praat | 82.02 | 65.39 | 83.76 | 66.78 | 93.29 | 91.53 | 3.83 | 9.46 |
| Harvest | 59.78 | 46.66 | 84.81 | 66.21 | 76.78 | **98.66** | 25.64 | 11.14 |
| DIO + StoneMask | 69.10 | 53.94 | 79.47 | 62.04 | 86.82 | 93.62 | 10.97 | 11.62 |

**KEELE**

| Tracker | F1@50 ↑ | F1@20 ↑ | RPA50 ↑ | RPA20 ↑ | OA ↑ | VR ↑ | VFA ↓ | Median (cents) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | **89.18** | **72.55** | 88.87 | 72.29 | **92.91** | 96.82 | 2.70 | 9.92 |
| HSPE (v2) | 86.12 | 69.72 | 81.89 | 66.29 | 89.97 | 89.03 | 1.24 | **9.89** |
| AstraF0 | 88.14 | 71.61 | **89.56** | **72.77** | 92.09 | 98.49 | 5.17 | 9.98 |
| SwiftF0 | 87.27 | 69.14 | 84.10 | 66.63 | 91.27 | 91.88 | **0.94** | 10.48 |
| RMVPE | 83.03 | 64.41 | 87.72 | 68.05 | 87.28 | 99.16 | 13.19 | 11.49 |
| RobPitch | 83.49 | 52.41 | 82.59 | 51.85 | 88.86 | 93.89 | 4.33 | 17.75 |
| FCPE | 80.19 | 63.12 | 88.15 | 69.39 | 83.07 | **99.20** | 22.47 | 11.08 |
| TorchCREPE | 64.89 | 46.15 | 50.55 | 35.95 | 73.28 | 53.97 | 1.98 | 13.69 |
| Praat | 84.35 | 64.74 | 82.13 | 63.04 | 88.78 | 91.09 | 3.99 | 11.60 |
| Harvest | 70.54 | 52.42 | 84.05 | 62.46 | 71.13 | 98.86 | 42.92 | 13.62 |
| DIO + StoneMask | 78.53 | 59.39 | 77.18 | 58.37 | 84.80 | 90.22 | 6.89 | 13.17 |

**Vocadito**

| Tracker | F1@50 ↑ | F1@20 ↑ | RPA50 ↑ | RPA20 ↑ | OA ↑ | VR ↑ | VFA ↓ | Median (cents) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | **95.33** | **90.50** | 98.44 | 93.44 | 94.20 | 99.29 | 14.04 | 3.06 |
| HSPE (v2) | 94.95 | 88.82 | 96.99 | 90.73 | **94.29** | 98.66 | **10.97** | 3.24 |
| AstraF0 | 94.67 | 89.86 | **98.80** | **93.79** | 93.20 | 99.64 | 17.71 | 2.99 |
| SwiftF0 | 94.60 | 88.44 | 96.86 | 90.55 | 93.76 | 98.47 | 12.27 | 4.22 |
| RMVPE | 91.17 | 85.27 | 98.20 | 91.84 | 88.54 | 99.87 | 30.26 | 3.28 |
| RobPitch | 92.43 | 86.16 | 95.62 | 89.13 | 91.07 | 97.77 | 17.77 | 5.44 |
| FCPE | 91.23 | 85.06 | 98.67 | 92.00 | 88.31 | **99.95** | 31.85 | 3.72 |
| TorchCREPE | 93.48 | 81.05 | 97.08 | 84.17 | 91.65 | 97.97 | 18.92 | 8.92 |
| Praat | 92.13 | 89.74 | 94.94 | 92.48 | 90.92 | 97.42 | 16.92 | **1.90** |
| Harvest | 85.23 | 79.91 | 97.19 | 91.12 | 79.57 | 99.93 | 54.72 | 2.84 |
| DIO + StoneMask | 86.43 | 79.99 | 90.38 | 83.65 | 84.61 | 95.46 | 26.62 | 4.40 |

</details>

<details>
<summary>PTDB-TUG confirmation set and playback tests on KEELE and Vocadito</summary>

The separate PTDB-TUG set contains 640 clips. The playback tests add vocal effects, music and noise before MP3 encoding.

**PTDB-TUG confirmation**

| Tracker | F1@50 ↑ | F1@20 ↑ | RPA50 ↑ | RPA20 ↑ | OA ↑ | VR ↑ | VFA ↓ | Median (cents) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | **84.48** | 70.50 | 87.94 | 73.39 | **93.85** | 93.78 | 4.36 | 7.70 |
| HSPE (v2) | 83.71 | 71.70 | 84.34 | 72.25 | 93.72 | 90.17 | 3.44 | 7.10 |
| AstraF0 | 83.67 | 69.62 | 89.07 | 74.12 | 93.36 | 95.29 | 5.34 | 7.71 |
| SwiftF0 | 83.30 | 70.75 | 83.78 | 71.16 | 93.65 | 90.04 | 3.37 | 7.88 |
| RMVPE | 81.97 | 71.65 | 90.99 | 79.54 | 92.07 | 96.88 | 7.61 | 6.27 |
| RobPitch | 76.89 | 54.63 | 82.11 | 58.33 | 91.44 | 94.60 | 5.74 | 14.84 |
| FCPE | 83.20 | **73.56** | **91.76** | **81.13** | 92.57 | 96.87 | 7.18 | **5.92** |
| TorchCREPE | 31.86 | 24.09 | 19.89 | 15.04 | 80.50 | 21.02 | **1.15** | 12.07 |
| Praat | 79.43 | 62.74 | 81.43 | 64.32 | 92.19 | 89.97 | 4.55 | 10.11 |
| Harvest | 58.24 | 45.06 | 82.91 | 64.15 | 75.76 | **97.51** | 26.40 | 11.79 |
| DIO + StoneMask | 66.44 | 51.17 | 77.01 | 59.30 | 85.46 | 92.24 | 11.98 | 12.46 |

**KEELE playback**

| Tracker | F1@50 ↑ | F1@20 ↑ | RPA50 ↑ | RPA20 ↑ | OA ↑ | VR ↑ | VFA ↓ | Median (cents) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | **79.38** | **59.68** | 75.35 | 56.65 | **84.70** | 85.14 | 5.13 | **12.67** |
| HSPE (v2) | 68.36 | 51.85 | 61.10 | 46.35 | 75.94 | 71.52 | 7.91 | 12.77 |
| AstraF0 | 76.89 | 56.95 | **80.09** | **59.32** | 82.31 | 94.29 | 15.27 | 13.70 |
| SwiftF0 | 64.91 | 47.21 | 61.92 | 45.03 | 71.84 | 74.83 | 17.35 | 14.92 |
| RMVPE | 59.17 | 41.48 | 75.15 | 52.69 | 57.22 | **96.77** | 62.30 | 17.45 |
| RobPitch | 62.50 | 39.68 | 51.97 | 33.00 | 72.18 | 60.96 | 5.83 | 17.75 |
| FCPE | 52.52 | 36.64 | 69.40 | 48.41 | 48.69 | 96.43 | 73.85 | 19.85 |
| TorchCREPE | 13.22 | 8.82 | 7.37 | 4.92 | 50.19 | 8.54 | **3.21** | 16.21 |
| Praat | 40.75 | 28.76 | 38.32 | 27.05 | 54.03 | 61.57 | 28.86 | 25.68 |
| Harvest | 37.65 | 23.99 | 39.96 | 25.46 | 46.95 | 70.50 | 45.44 | 36.47 |
| DIO + StoneMask | 14.24 | 8.43 | 12.22 | 7.23 | 38.44 | 41.35 | 33.04 | 814.48 |

**Vocadito playback**

| Tracker | F1@50 ↑ | F1@20 ↑ | RPA50 ↑ | RPA20 ↑ | OA ↑ | VR ↑ | VFA ↓ | Median (cents) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | **90.16** | **81.41** | 90.28 | 81.52 | **88.83** | 93.08 | 14.00 | 5.54 |
| HSPE (v2) | 85.28 | 77.81 | 86.09 | 78.54 | 83.87 | 91.38 | 20.44 | **5.37** |
| AstraF0 | 88.46 | 79.23 | **92.90** | **83.20** | 86.47 | 96.65 | 26.03 | 5.68 |
| SwiftF0 | 76.39 | 67.66 | 76.26 | 67.54 | 74.67 | 85.03 | 28.43 | 7.63 |
| RMVPE | 76.56 | 66.74 | 90.84 | 79.19 | 68.66 | **99.01** | 74.50 | 7.06 |
| RobPitch | 70.96 | 61.70 | 60.97 | 53.01 | 70.13 | 65.66 | **12.03** | 8.01 |
| FCPE | 70.09 | 58.41 | 82.58 | 68.81 | 62.92 | 96.92 | 75.33 | 9.65 |
| TorchCREPE | 74.43 | 61.32 | 64.63 | 53.25 | 71.75 | 66.27 | 14.40 | 10.17 |
| Praat | 38.75 | 32.10 | 38.72 | 32.07 | 45.06 | 77.94 | 42.60 | 52.68 |
| Harvest | 47.31 | 35.56 | 46.69 | 35.09 | 47.63 | 71.41 | 50.52 | 20.78 |
| DIO + StoneMask | 12.81 | 7.70 | 10.01 | 6.02 | 29.09 | 38.88 | 33.77 | 1276.10 |

</details>

### MIR-1K accompaniment

Each condition uses the same 1,000 MIR-1K recordings. The 0 dB mix matches the RMS levels of the lead and backing tracks. The complex mix adds vocal effects, ambient sound and MP3 encoding. A simulated separation mask produces the stem.

On complex mixes, AstraF0_Light keeps false detections during vocal pauses at 7.17% VFA, against 65.04% for RMVPE, and reaches 82.19% overall accuracy against 75.63%.

**Pitch F1 at 50 cents (F1@50 ↑)**

| Tracker | 0 dB backing | Complex mix | Simulated stem |
| --- | ---: | ---: | ---: |
| **AstraF0_Light** | 87.18 | 84.21 | 89.54 |
| HSPE (v2) | 87.19 | 85.19 | 89.86 |
| AstraF0 | **89.71** | **87.05** | **91.41** |
| SwiftF0 | 70.01 | 67.90 | 84.97 |
| RMVPE | 83.90 | 81.72 | 89.03 |
| RobPitch | 62.07 | 60.47 | 72.87 |
| FCPE | 58.52 | 57.22 | 78.27 |
| TorchCREPE | 78.21 | 74.29 | 81.16 |
| Praat | 18.58 | 21.30 | 71.22 |
| Harvest | 32.32 | 31.74 | 65.09 |
| DIO + StoneMask | 9.45 | 12.48 | 46.69 |

<details>
<summary>All metrics with equal-level backing, complex mixes and simulated vocal stems</summary>

**0 dB backing**

| Tracker | F1@50 ↑ | F1@20 ↑ | RPA50 ↑ | RPA20 ↑ | OA ↑ | VR ↑ | VFA ↓ | Median (cents) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | 87.18 | 76.74 | 82.39 | 72.52 | 85.36 | 85.80 | **7.62** | 8.63 |
| HSPE (v2) | 87.19 | 76.58 | 82.96 | 72.87 | 85.57 | 86.81 | 8.24 | 8.75 |
| AstraF0 | **89.71** | **79.28** | 90.82 | 80.26 | **88.45** | 95.21 | 17.16 | **8.59** |
| SwiftF0 | 70.01 | 59.09 | 68.34 | 57.68 | 68.00 | 81.37 | 32.79 | 11.24 |
| RMVPE | 83.90 | 73.88 | **94.49** | **83.20** | 78.20 | **99.73** | 60.38 | 8.78 |
| RobPitch | 62.07 | 48.13 | 57.41 | 44.52 | 61.98 | 73.49 | 27.21 | 14.67 |
| FCPE | 58.52 | 44.41 | 69.51 | 52.75 | 51.40 | 98.92 | 91.45 | 17.78 |
| TorchCREPE | 78.21 | 59.21 | 74.74 | 56.58 | 73.24 | 78.32 | 30.31 | 12.19 |
| Praat | 18.58 | 14.01 | 20.32 | 15.33 | 22.12 | 87.62 | 73.63 | 1287.06 |
| Harvest | 32.32 | 22.99 | 33.09 | 23.54 | 33.48 | 77.04 | 65.62 | 227.64 |
| DIO + StoneMask | 9.45 | 5.38 | 8.58 | 4.89 | 19.77 | 58.94 | 53.74 | 1843.29 |

**Complex mix**

| Tracker | F1@50 ↑ | F1@20 ↑ | RPA50 ↑ | RPA20 ↑ | OA ↑ | VR ↑ | VFA ↓ | Median (cents) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | 84.21 | 72.68 | 77.69 | 67.05 | 82.19 | 81.49 | **7.17** | 9.13 |
| HSPE (v2) | 85.19 | 73.92 | 79.82 | 69.27 | 83.43 | 84.02 | 8.01 | 9.08 |
| AstraF0 | **87.05** | **75.64** | 86.95 | 75.55 | **85.45** | 92.10 | 18.10 | **9.07** |
| SwiftF0 | 67.90 | 56.55 | 64.66 | 53.85 | 66.10 | 77.58 | 30.48 | 11.73 |
| RMVPE | 81.72 | 70.08 | **92.82** | **79.60** | 75.63 | **99.70** | 65.04 | 9.52 |
| RobPitch | 60.47 | 46.38 | 54.53 | 41.82 | 60.82 | 70.10 | 24.29 | 15.21 |
| FCPE | 57.22 | 42.97 | 67.86 | 50.97 | 50.33 | 98.70 | 91.16 | 18.87 |
| TorchCREPE | 74.29 | 55.94 | 67.06 | 50.50 | 69.91 | 70.68 | 23.33 | 12.39 |
| Praat | 21.30 | 15.86 | 22.89 | 17.04 | 24.97 | 85.35 | 70.13 | 1213.73 |
| Harvest | 31.74 | 22.10 | 31.79 | 22.14 | 33.50 | 73.96 | 62.46 | 191.41 |
| DIO + StoneMask | 12.48 | 6.86 | 10.70 | 5.88 | 23.88 | 52.44 | 44.93 | 1588.49 |

**Simulated stem**

| Tracker | F1@50 ↑ | F1@20 ↑ | RPA50 ↑ | RPA20 ↑ | OA ↑ | VR ↑ | VFA ↓ | Median (cents) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | 89.54 | 78.20 | 84.07 | 73.43 | 87.99 | 86.64 | 2.73 | 8.72 |
| HSPE (v2) | 89.86 | 78.68 | 84.49 | 73.97 | 88.38 | 87.03 | **2.40** | 8.70 |
| AstraF0 | **91.41** | **80.79** | 90.90 | 80.34 | **90.67** | 94.71 | 9.87 | **8.60** |
| SwiftF0 | 84.97 | 71.49 | 82.76 | 69.62 | 82.91 | 87.71 | 16.74 | 9.89 |
| RMVPE | 89.03 | 77.87 | **94.41** | **82.58** | 87.17 | **99.44** | 29.97 | 8.89 |
| RobPitch | 72.87 | 57.41 | 60.50 | 47.67 | 71.51 | 65.04 | 2.44 | 11.54 |
| FCPE | 78.27 | 61.87 | 86.23 | 68.16 | 75.03 | 98.58 | 51.48 | 11.92 |
| TorchCREPE | 81.16 | 62.37 | 70.48 | 54.16 | 78.12 | 72.08 | 3.80 | 11.59 |
| Praat | 71.22 | 59.78 | 79.78 | 66.96 | 64.53 | 93.78 | 71.58 | 10.80 |
| Harvest | 65.09 | 48.97 | 69.16 | 52.03 | 62.69 | 90.25 | 52.63 | 15.88 |
| DIO + StoneMask | 46.69 | 29.43 | 37.38 | 23.56 | 51.61 | 53.89 | 14.70 | 24.48 |

</details>

### Harmony and ambient noise

We evaluated the middle five seconds of each singing clip using automatically generated pitch labels. We shifted each vocal by ±3, ±4 or ±7 semitones and mixed the harmony 6 dB below the lead. The ambient track used [ESC-50](https://github.com/karolpiczak/ESC-50) recordings at 0 dB SNR.

The first four score columns show RPA50; the last three refer to the combined (Both) condition. Harmony errors count reference voiced frames where the prediction lands within 50 cents of the harmony and misses the lead by at least 50 cents.

| Tracker | Dry RPA50 ↑ | Harmony RPA50 ↑ | Ambience RPA50 ↑ | Both RPA50 ↑ | Both OA ↑ | Both VFA ↓ | Both harmony errors ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | 98.67 | 96.34 | 95.73 | 86.26 | 89.90 | 1.52 | 0.44 |
| HSPE (v2) | 95.17 | 90.29 | 93.10 | 85.27 | 89.09 | 1.90 | 1.70 |
| AstraF0 | **99.19** | **98.52** | **97.93** | **94.73** | **94.92** | 4.63 | 0.16 |
| SwiftF0 | 93.81 | 80.51 | 89.95 | 74.36 | 80.92 | 3.60 | 2.70 |
| RMVPE | 98.03 | 96.16 | 97.39 | 93.20 | 89.79 | 18.26 | 1.67 |
| RobPitch | 93.72 | 75.15 | 77.90 | 45.91 | 61.65 | **1.22** | 0.39 |
| FCPE | 98.35 | 91.48 | 95.63 | 85.24 | 83.52 | 20.52 | 2.51 |
| TorchCREPE | 94.25 | 78.19 | 83.49 | 61.72 | 72.59 | 1.77 | 0.20 |
| Praat | 97.88 | 32.52 | 68.02 | 23.92 | 42.97 | 12.12 | **0.14** |
| Harvest | 95.10 | 70.58 | 83.46 | 51.53 | 58.71 | 24.36 | 0.30 |
| DIO + StoneMask | 93.17 | 36.24 | 71.19 | 24.69 | 45.28 | 6.18 | 0.36 |

<details>
<summary>Pitch and voicing scores for all four singing conditions</summary>

**Singing · Dry**

| Tracker | F1@50 ↑ | F1@20 ↑ | RPA50 ↑ | RPA20 ↑ | OA ↑ | VR ↑ | VFA ↓ | Median (cents) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | **98.76** | **97.34** | 98.67 | 97.25 | **98.51** | 99.03 | 1.86 | 1.44 |
| HSPE (v2) | 96.26 | 91.43 | 95.17 | 90.39 | 96.18 | 97.13 | **1.42** | 2.34 |
| AstraF0 | 98.35 | 96.89 | **99.19** | **97.72** | 98.00 | 99.66 | 4.81 | **1.26** |
| SwiftF0 | 95.36 | 90.76 | 93.81 | 89.28 | 95.11 | 95.97 | 1.81 | 3.17 |
| RMVPE | 94.87 | 89.59 | 98.03 | 92.58 | 93.79 | 99.79 | 16.21 | 2.82 |
| RobPitch | 93.42 | 85.11 | 93.72 | 85.39 | 93.68 | 97.92 | 6.42 | 5.77 |
| FCPE | 94.48 | 89.99 | 98.35 | 93.67 | 93.06 | **99.96** | 19.41 | 2.05 |
| TorchCREPE | 95.47 | 85.58 | 94.25 | 84.49 | 94.02 | 94.69 | 6.53 | 8.32 |
| Praat | 96.45 | 94.40 | 97.88 | 95.80 | 95.70 | 98.96 | 9.45 | 1.45 |
| Harvest | 86.87 | 81.70 | 95.10 | 89.43 | 83.18 | 99.89 | 44.94 | 2.54 |
| DIO + StoneMask | 92.04 | 86.44 | 93.17 | 87.50 | 91.63 | 97.36 | 12.00 | 3.47 |

**Singing · Harmony**

| Tracker | F1@50 ↑ | F1@20 ↑ | RPA50 ↑ | RPA20 ↑ | OA ↑ | VR ↑ | VFA ↓ | Median (cents) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | 97.41 | 95.28 | 96.34 | 94.23 | 97.13 | 97.38 | 1.00 | 2.42 |
| HSPE (v2) | 93.21 | 89.54 | 90.29 | 86.74 | 92.93 | 93.38 | **0.86** | 2.41 |
| AstraF0 | **98.00** | **95.72** | **98.52** | **96.23** | **97.79** | 99.39 | 3.95 | **1.99** |
| SwiftF0 | 82.89 | 79.17 | 80.51 | 76.90 | 85.86 | 93.62 | 1.52 | 4.95 |
| RMVPE | 93.30 | 88.84 | 96.16 | 91.56 | 92.81 | 99.72 | 15.09 | 3.06 |
| RobPitch | 81.21 | 69.17 | 75.15 | 64.01 | 81.76 | 83.95 | 2.65 | 8.89 |
| FCPE | 88.41 | 82.48 | 91.48 | 85.34 | 88.96 | **99.74** | 17.00 | 4.58 |
| TorchCREPE | 86.49 | 76.89 | 78.19 | 69.50 | 83.94 | 79.73 | 2.49 | 8.65 |
| Praat | 32.54 | 23.47 | 32.52 | 23.45 | 50.42 | 96.76 | 7.38 | 1200.66 |
| Harvest | 73.62 | 61.01 | 70.58 | 58.48 | 70.38 | 78.97 | 30.09 | 9.26 |
| DIO + StoneMask | 46.54 | 25.99 | 36.24 | 20.24 | 53.88 | 53.82 | 4.50 | 29.76 |

**Singing · Ambience**

| Tracker | F1@50 ↑ | F1@20 ↑ | RPA50 ↑ | RPA20 ↑ | OA ↑ | VR ↑ | VFA ↓ | Median (cents) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | 97.05 | 94.59 | 95.73 | 93.30 | 96.37 | 96.39 | **2.11** | 2.12 |
| HSPE (v2) | 95.02 | 90.25 | 93.10 | 88.43 | 94.43 | 94.94 | 2.43 | 2.80 |
| AstraF0 | **97.48** | **94.61** | **97.93** | **95.04** | **97.10** | 98.85 | 4.85 | **1.94** |
| SwiftF0 | 92.61 | 88.04 | 89.95 | 85.51 | 91.73 | 92.54 | 4.08 | 3.76 |
| RMVPE | 93.78 | 88.60 | 97.39 | 92.01 | 92.38 | **99.46** | 19.41 | 3.07 |
| RobPitch | 85.72 | 77.44 | 77.90 | 70.37 | 83.84 | 80.84 | 2.14 | 6.20 |
| FCPE | 91.82 | 86.45 | 95.63 | 90.04 | 90.40 | 99.01 | 21.93 | 3.20 |
| TorchCREPE | 90.09 | 79.93 | 83.49 | 74.07 | 87.42 | 83.94 | 3.32 | 8.50 |
| Praat | 73.41 | 66.44 | 68.02 | 61.56 | 73.80 | 79.97 | 12.57 | 3.23 |
| Harvest | 81.27 | 73.15 | 83.46 | 75.12 | 77.75 | 90.25 | 35.70 | 4.27 |
| DIO + StoneMask | 77.27 | 64.00 | 71.19 | 58.96 | 77.01 | 80.33 | 9.28 | 7.27 |

**Singing · Both**

| Tracker | F1@50 ↑ | F1@20 ↑ | RPA50 ↑ | RPA20 ↑ | OA ↑ | VR ↑ | VFA ↓ | Median (cents) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | 89.80 | 87.18 | 86.26 | 83.74 | 89.90 | 91.47 | 1.52 | 3.21 |
| HSPE (v2) | 89.21 | 85.59 | 85.27 | 81.81 | 89.09 | 90.36 | 1.90 | 2.92 |
| AstraF0 | **94.78** | **91.35** | **94.73** | **91.30** | **94.92** | 97.93 | 4.63 | **2.69** |
| SwiftF0 | 79.09 | 75.43 | 74.36 | 70.91 | 80.92 | 86.50 | 3.60 | 5.27 |
| RMVPE | 90.05 | 85.27 | 93.20 | 88.25 | 89.79 | **99.26** | 18.26 | 3.65 |
| RobPitch | 60.50 | 51.76 | 45.91 | 39.28 | 61.65 | 51.26 | **1.22** | 8.77 |
| FCPE | 82.48 | 74.09 | 85.24 | 76.57 | 83.52 | 97.98 | 20.52 | 6.06 |
| TorchCREPE | 75.39 | 66.50 | 61.72 | 54.44 | 72.59 | 62.98 | 1.77 | 8.79 |
| Praat | 26.15 | 18.54 | 23.92 | 16.96 | 42.97 | 77.84 | 12.12 | 1201.13 |
| Harvest | 59.91 | 47.81 | 51.53 | 41.12 | 58.71 | 61.70 | 24.36 | 11.35 |
| DIO + StoneMask | 34.62 | 18.64 | 24.69 | 13.30 | 45.28 | 40.05 | 6.18 | 34.99 |

</details>

<details>
<summary>Speech and the equal-weight average of speech and singing</summary>

We applied the same four conditions to speech recordings. The table shows AstraF0_Light, HSPE (v2) and AstraF0 scores for speech and the average of speech and singing, with 50% weight per group. A dash (—) marks a metric that does not apply to that condition.

| Tracker | Condition | F1@50 ↑ | RPA50 ↑ | RPA20 ↑ | OA ↑ | VR ↑ | VFA ↓ | Harmony errors ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | Speech · Dry | 96.25 | 96.06 | 91.46 | 96.82 | 97.57 | 2.31 | — |
| HSPE (v2) | Speech · Dry | 88.47 | 82.28 | 72.52 | 90.06 | 85.01 | 1.12 | — |
| AstraF0 | Speech · Dry | 95.32 | 97.55 | 92.86 | 95.99 | 99.59 | 5.78 | — |
| **AstraF0_Light** | Speech · Harmony | 92.92 | 89.51 | 82.32 | 94.00 | 91.87 | 0.90 | 0.21 |
| HSPE (v2) | Speech · Harmony | 76.26 | 63.95 | 57.34 | 80.54 | 67.15 | 0.66 | 1.43 |
| AstraF0 | Speech · Harmony | 93.71 | 94.61 | 86.44 | 95.21 | 98.29 | 4.12 | 0.11 |
| **AstraF0_Light** | Speech · Ambience | 93.14 | 90.53 | 83.69 | 93.96 | 92.50 | 2.16 | — |
| HSPE (v2) | Speech · Ambience | 78.40 | 67.31 | 59.26 | 81.66 | 69.89 | 2.08 | — |
| AstraF0 | Speech · Ambience | 93.44 | 94.69 | 87.01 | 94.60 | 97.83 | 5.50 | — |
| **AstraF0_Light** | Speech · Both | 87.67 | 81.37 | 73.41 | 89.58 | 84.63 | 1.12 | 0.31 |
| HSPE (v2) | Speech · Both | 66.07 | 51.63 | 45.98 | 73.60 | 54.96 | 1.52 | 1.07 |
| AstraF0 | Speech · Both | 90.72 | 90.65 | 80.54 | 93.01 | 96.02 | 4.33 | 0.18 |
| **AstraF0_Light** | Equal weight · Dry | 97.51 | 97.36 | 94.36 | 97.67 | 98.30 | 2.08 | — |
| HSPE (v2) | Equal weight · Dry | 92.37 | 88.72 | 81.46 | 93.12 | 91.07 | 1.27 | — |
| AstraF0 | Equal weight · Dry | 96.83 | 98.37 | 95.29 | 96.99 | 99.63 | 5.30 | — |
| **AstraF0_Light** | Equal weight · Harmony | 95.16 | 92.92 | 88.28 | 95.57 | 94.62 | 0.95 | 0.25 |
| HSPE (v2) | Equal weight · Harmony | 84.73 | 77.12 | 72.04 | 86.73 | 80.27 | 0.76 | 1.77 |
| AstraF0 | Equal weight · Harmony | 95.86 | 96.57 | 91.33 | 96.50 | 98.84 | 4.03 | 0.08 |
| **AstraF0_Light** | Equal weight · Ambience | 95.09 | 93.13 | 88.50 | 95.17 | 94.44 | 2.14 | — |
| HSPE (v2) | Equal weight · Ambience | 86.71 | 80.21 | 73.84 | 88.05 | 82.41 | 2.25 | — |
| AstraF0 | Equal weight · Ambience | 95.46 | 96.31 | 91.03 | 95.85 | 98.34 | 5.18 | — |
| **AstraF0_Light** | Equal weight · Both | 88.74 | 83.81 | 78.57 | 89.74 | 88.05 | 1.32 | 0.37 |
| HSPE (v2) | Equal weight · Both | 77.64 | 68.45 | 63.89 | 81.34 | 72.66 | 1.71 | 1.38 |
| AstraF0 | Equal weight · Both | 92.75 | 92.69 | 85.92 | 93.96 | 96.98 | 4.48 | 0.17 |

**Speech RPA50 and combined-condition metrics**

| Tracker | Dry RPA50 ↑ | Harmony RPA50 ↑ | Ambience RPA50 ↑ | Both RPA50 ↑ | Both OA ↑ | Both VFA ↓ | Both harmony errors ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | 96.06 | 89.51 | 90.53 | 81.37 | 89.58 | 1.12 | 0.31 |
| HSPE (v2) | 82.28 | 63.95 | 67.31 | 51.63 | 73.60 | 1.52 | 1.07 |
| AstraF0 | **97.55** | **94.61** | **94.69** | **90.65** | **93.01** | 4.33 | 0.18 |
| SwiftF0 | 84.94 | 66.22 | 76.99 | 61.10 | 77.90 | 3.08 | 2.78 |
| RMVPE | 96.21 | 89.98 | 92.73 | 85.29 | 83.61 | 18.28 | 1.46 |
| RobPitch | 85.82 | 65.34 | 71.40 | 46.87 | 71.23 | 1.16 | 0.57 |
| FCPE | 95.78 | 84.27 | 90.22 | 77.60 | 77.79 | 22.00 | 2.19 |
| TorchCREPE | 35.72 | 11.37 | 17.42 | 5.07 | 49.38 | **0.42** | **0.00** |
| Praat | 85.50 | 47.95 | 60.26 | 33.61 | 59.34 | 11.50 | 0.38 |
| Harvest | 88.24 | 63.55 | 77.02 | 47.05 | 59.84 | 25.68 | 0.59 |
| DIO + StoneMask | 77.83 | 25.21 | 54.95 | 16.12 | 52.50 | 6.28 | 0.25 |

**Speech and singing**

| Tracker | Dry RPA50 ↑ | Harmony RPA50 ↑ | Ambience RPA50 ↑ | Both RPA50 ↑ | Both OA ↑ | Both VFA ↓ | Both harmony errors ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **AstraF0_Light** | 97.36 | 92.92 | 93.13 | 83.81 | 89.74 | 1.32 | 0.37 |
| HSPE (v2) | 88.72 | 77.12 | 80.21 | 68.45 | 81.34 | 1.71 | 1.38 |
| AstraF0 | **98.37** | **96.57** | **96.31** | **92.69** | **93.96** | 4.48 | 0.17 |
| SwiftF0 | 89.37 | 73.37 | 83.47 | 67.73 | 79.41 | 3.34 | 2.74 |
| RMVPE | 97.12 | 93.07 | 95.06 | 89.25 | 86.70 | 18.27 | 1.56 |
| RobPitch | 89.77 | 70.25 | 74.65 | 46.39 | 66.44 | 1.19 | 0.48 |
| FCPE | 97.07 | 87.87 | 92.93 | 81.42 | 80.65 | 21.26 | 2.35 |
| TorchCREPE | 64.99 | 44.78 | 50.45 | 33.40 | 60.98 | **1.10** | **0.10** |
| Praat | 91.69 | 40.24 | 64.14 | 28.77 | 51.15 | 11.81 | 0.26 |
| Harvest | 91.67 | 67.06 | 80.24 | 49.29 | 59.27 | 25.02 | 0.45 |
| DIO + StoneMask | 85.50 | 30.72 | 63.07 | 20.41 | 48.89 | 6.23 | 0.30 |

</details>

## References

[FCPE](https://github.com/CNChTu/FCPE) ([paper](https://arxiv.org/abs/2509.15140))

[RMVPE](https://github.com/Dream-High/RMVPE) ([paper](https://arxiv.org/abs/2306.15412))

[DDSP-SVC](https://github.com/yxlllc/DDSP-SVC)

[SwiftF0](https://github.com/lars76/swift-f0) ([paper](https://arxiv.org/abs/2508.18440))

[RobPitch](https://github.com/xinshengwang/robpitch)

[LynxNet2 (DDSP-SVC)](https://github.com/yxlllc/DDSP-SVC/blob/6.3/reflow/lynxnet2.py)

[pitch-benchmark](https://github.com/lars76/pitch-benchmark)

[HSPE (v2)](https://github.com/IAHispano/HSPE)

## License

The [MIT License](LICENSE) covers the code and bundled model weights. Benchmark tables and figures are adapted from [AstraF0](https://github.com/KdaiP/AstraF0#license) (© 2026 AstraF0 contributors).