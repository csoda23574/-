import os
import wave
from typing import Iterable

import lameenc
import numpy as np


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def encode_pcm_to_mp3(pcm: np.ndarray, sample_rate: int, output_path: str, bit_rate: int = 192) -> str:
    if pcm.ndim != 1:
        raise ValueError("PCM data must be a 1D mono array.")

    encoder = lameenc.Encoder()
    encoder.set_bit_rate(bit_rate)
    encoder.set_in_sample_rate(sample_rate)
    encoder.set_channels(1)
    encoder.set_quality(2)

    mp3_data = encoder.encode(pcm.astype(np.int16).tobytes())
    mp3_data += encoder.flush()

    ensure_dir(os.path.dirname(output_path))
    with open(output_path, "wb") as output_file:
        output_file.write(mp3_data)

    return output_path


def merge_pcm_segments(segments: Iterable[np.ndarray]) -> np.ndarray:
    pcm_segments = [segment.astype(np.int16) for segment in segments if segment.size > 0]
    if not pcm_segments:
        return np.array([], dtype=np.int16)
    return np.concatenate(pcm_segments)


def write_pcm_to_wav(pcm: np.ndarray, sample_rate: int, output_path: str) -> str:
    if pcm.ndim != 1:
        raise ValueError("PCM data must be a 1D mono array.")

    ensure_dir(os.path.dirname(output_path))
    with wave.open(output_path, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.astype(np.int16).tobytes())

    return output_path
