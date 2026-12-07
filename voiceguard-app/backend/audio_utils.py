"""
Pure-Python audio metadata, waveform, Goertzel spectrogram, and playable WAV demo helpers.
Used when librosa/soundfile are not installed in the local Python environment.
"""

from __future__ import annotations

import io
import math
import struct
import wave
from typing import Any


def read_wav_samples(data: bytes) -> tuple[list[float], int, float]:
    """Decode PCM WAV bytes into normalized mono float samples [-1, 1], sample_rate, and duration."""
    with wave.open(io.BytesIO(data), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if n_frames == 0 or sr == 0:
        return [], sr or 16000, 0.0

    # Downsample reading stride for large clips to stay fast in pure Python
    step = max(1, n_frames // 48000)
    samples: list[float] = []

    if sampwidth == 2:
        fmt = f"<{n_frames * n_channels}h"
        vals = struct.unpack(fmt, raw)
        scale = 32768.0
    elif sampwidth == 1:
        vals = [b - 128 for b in raw]
        scale = 128.0
    elif sampwidth == 4:
        fmt = f"<{n_frames * n_channels}i"
        vals = struct.unpack(fmt, raw)
        scale = 2147483648.0
    elif sampwidth == 3:
        vals = []
        for idx in range(0, len(raw), 3):
            b = raw[idx : idx + 3]
            val = int.from_bytes(b, "little", signed=True)
            vals.append(val)
        scale = 8388608.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth * 8}-bit")

    for frame_idx in range(0, n_frames, step):
        base = frame_idx * n_channels
        mono = sum(vals[base : base + n_channels]) / (n_channels * scale)
        samples.append(max(-1.0, min(1.0, mono)))

    return samples, sr, round(n_frames / sr, 2)


def read_flac_header(data: bytes) -> tuple[int, float] | None:
    """Parse FLAC STREAMINFO metadata block (bytes 8..42) for sample_rate and duration."""
    if len(data) < 42 or data[:4] != b"fLaC":
        return None
    # STREAMINFO starts at byte 8 (4-byte fLaC + 4-byte block header)
    # Bytes 18..25 inside STREAMINFO pack: 20-bit sample_rate, 3-bit channels-1, 5-bit bps-1, 36-bit total_samples
    packed = int.from_bytes(data[18:26], "big")
    sr = (packed >> 44) & 0xFFFFF
    total_samples = packed & 0xFFFFFFFFF
    if sr == 0:
        return None
    return sr, round(total_samples / sr, 2)


def compute_waveform_bars(samples: list[float], n_bars: int = 44) -> list[int]:
    """Compute normalized bar heights in [18, 64] px matching Figma's 44-bar strip."""
    if not samples:
        return [24] * n_bars
    chunk = max(1, len(samples) // n_bars)
    rms_vals: list[float] = []
    for i in range(n_bars):
        seg = samples[i * chunk : (i + 1) * chunk] or samples[-chunk:]
        rms = math.sqrt(sum(s * s for s in seg) / len(seg))
        rms_vals.append(rms)
    peak = max(rms_vals) or 1.0
    return [max(18, min(64, int(round(18 + (v / peak) * 46)))) for v in rms_vals]


def _goertzel_power(segment: list[float], sr: int, target_hz: float) -> float:
    """Compute DFT bin power at target_hz using Goertzel's algorithm."""
    n = len(segment)
    if n == 0 or sr <= 0:
        return 0.0
    omega = 2.0 * math.pi * target_hz / sr
    coeff = 2.0 * math.cos(omega)
    s_prev = 0.0
    s_prev2 = 0.0
    for x in segment:
        s = x + coeff * s_prev - s_prev2
        s_prev2 = s_prev
        s_prev = s
    power = s_prev2 * s_prev2 + s_prev * s_prev - coeff * s_prev * s_prev2
    return max(0.0, power) / max(1, n)


def compute_spectrogram_grid(samples: list[float], sr: int, rows: int = 6, cols: int = 20) -> list[list[int]]:
    """
    Compute a 6x20 discrete energy-level matrix (levels 0..5) from high-to-low Mel-like bands.
    Row 0 = highest frequency band (5600 Hz), Row 5 = lowest band (220 Hz).
    """
    if not samples:
        return [[0] * cols for _ in range(rows)]

    band_freqs = [5600.0, 3800.0, 2400.0, 1400.0, 720.0, 260.0][:rows]
    chunk = max(1, len(samples) // cols)
    raw_grid: list[list[float]] = []

    for freq in band_freqs:
        row_vals: list[float] = []
        for c in range(cols):
            seg = samples[c * chunk : (c + 1) * chunk] or samples[-chunk:]
            # Cap segment to 256 samples for fast Goertzel evaluation
            seg_slice = seg[:256]
            p = _goertzel_power(seg_slice, sr, min(freq, sr * 0.45))
            row_vals.append(math.log10(1.0 + p * 120.0))
        raw_grid.append(row_vals)

    max_val = max(max(r) for r in raw_grid) or 1.0
    levels: list[list[int]] = []
    for r in raw_grid:
        levels.append([min(5, int((v / max_val) * 5.99)) for v in r])
    return levels


def downsample_matrix_to_grid(matrix, rows: int = 6, cols: int = 20) -> list[list[int]]:
    """Convert a numpy (40, 200) MFCC or Mel-Spectrogram array into a 6x20 visual grid (levels 0..5)."""
    import numpy as np

    arr = np.asarray(matrix, dtype=float)
    # Flip vertically so row 0 corresponds to higher frequencies at the top
    arr = np.flipud(arr)
    r_bins = np.array_split(arr, rows, axis=0)
    pooled = np.array([[block.mean() for block in np.array_split(r_block, cols, axis=1)] for r_block in r_bins])
    lo, hi = float(pooled.min()), float(pooled.max())
    span = (hi - lo) or 1.0
    norm = (pooled - lo) / span
    return [[min(5, max(0, int(val * 5.99))) for val in row] for row in norm]


def synthesize_demo_wav(kind: str = "spoof", duration_sec: float = 2.8, sr: int = 16000) -> bytes:
    """
    Generate a clean 16 kHz mono WAV clip for interactive playback testing in the UI.
    - 'spoof': harmonic formant tone with periodic high-frequency vocoder buzz
    - 'bonafide': smooth natural-prosody harmonic formant glide
    """
    n_samples = int(duration_sec * sr)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            t = i / sr
            env = 0.55 * (1.0 - math.exp(-t * 8.0)) * (0.65 + 0.35 * math.sin(2.0 * math.pi * 2.2 * t))
            if kind == "spoof":
                f0 = 155.0 + 18.0 * math.sin(2.0 * math.pi * 3.0 * t)
                sig = (
                    0.50 * math.sin(2.0 * math.pi * f0 * t)
                    + 0.25 * math.sin(2.0 * math.pi * (3 * f0) * t)
                )
                # Inject synthetic high-frequency vocoder phase artifact in mid-clip (0.8s..1.7s)
                if 0.8 <= t <= 1.7:
                    sig += 0.32 * math.sin(2.0 * math.pi * 3950.0 * t) + 0.22 * math.sin(2.0 * math.pi * 5400.0 * t)
            else:
                f0 = 142.0 + 26.0 * math.sin(2.0 * math.pi * 1.4 * t)
                sig = (
                    0.55 * math.sin(2.0 * math.pi * f0 * t)
                    + 0.28 * math.sin(2.0 * math.pi * (2 * f0) * t)
                    + 0.14 * math.sin(2.0 * math.pi * (3 * f0) * t)
                )
            sample_int = max(-32767, min(32767, int(env * sig * 24000)))
            frames.extend(struct.pack("<h", sample_int))
        wf.writeframes(bytes(frames))
    return buf.getvalue()
