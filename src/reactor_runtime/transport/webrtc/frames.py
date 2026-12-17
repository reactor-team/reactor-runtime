"""Frame conversion between the runtime's NumPy media and libwebrtc's buffers.

libwebrtc exchanges video as tightly packed BGRA and audio as interleaved signed
16-bit PCM. These helpers translate the runtime's ``(H, W, 3)`` uint8 RGB frames
and ``(1, M)`` int16 mono audio to that wire form on the way out, and back to the
same NumPy shapes on the way in.
"""

from __future__ import annotations

from typing import Any

import av
import numpy as np
import numpy.typing as npt

_INT16_MAX = 32767.0
_ALPHA_OPAQUE = 255


def rgb_to_bgra(frame: npt.NDArray[Any]) -> tuple[bytes, int, int]:
    """Pack an ``(H, W, 3)`` RGB frame into opaque BGRA bytes for libwebrtc.

    Args:
        frame: A ``(H, W, 3)`` uint8 RGB frame, or an ``(N, H, W, 3)`` batch of
            which only the last frame is taken.

    Returns:
        The BGRA bytes together with the frame's ``(width, height)``.

    Raises:
        ValueError: If the input is not a 3-channel image once debatched.
    """
    if frame.ndim == 4:
        frame = frame[-1]
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"expected an (H, W, 3) RGB frame, got shape {frame.shape}")
    height, width = int(frame.shape[0]), int(frame.shape[1])
    bgra = np.empty((height, width, 4), dtype=np.uint8)
    bgra[:, :, 0] = frame[:, :, 2]
    bgra[:, :, 1] = frame[:, :, 1]
    bgra[:, :, 2] = frame[:, :, 0]
    bgra[:, :, 3] = _ALPHA_OPAQUE
    return bgra.tobytes(), width, height


def bgra_to_rgb(bgra: bytes, width: int, height: int) -> npt.NDArray[np.uint8]:
    """Copy a libwebrtc BGRA buffer into a tightly packed ``(H, W, 3)`` RGB array.

    The result is an owned copy: the source buffer is only valid for the duration
    of the libwebrtc callback that delivers it, so the returned array must not
    alias it.
    """
    arr = np.frombuffer(bgra, dtype=np.uint8).reshape(height, width, 4)
    return np.ascontiguousarray(arr[:, :, [2, 1, 0]])


def to_int16_mono(data: npt.NDArray[Any]) -> npt.NDArray[np.int16]:
    """Reduce an outbound audio payload to a 1-D int16 mono stream.

    Accepts ``(M,)``, ``(1, M)``, or ``(C, M)`` arrays. Float input (assumed in
    ``[-1, 1]``) is scaled to the int16 range; multi-channel input is mixed down
    to mono.

    Raises:
        ValueError: If the array is neither 1-D nor 2-D.
    """
    # Decide the scaling from the input dtype: mixing a multi-channel integer
    # array with ``mean`` promotes it to float, but those samples are still in
    # the int16 value range and must not be rescaled as if normalised.
    is_float = np.issubdtype(data.dtype, np.floating)
    if data.ndim == 1:
        samples = data
    elif data.ndim == 2:
        samples = data[0] if data.shape[0] == 1 else data.mean(axis=0)
    else:
        raise ValueError(f"expected a 1-D or 2-D audio array, got shape {data.shape}")
    if is_float:
        return (samples * _INT16_MAX).clip(-_INT16_MAX - 1, _INT16_MAX).astype(np.int16)
    return np.rint(samples).astype(np.int16)


def inbound_audio_to_mono(pcm: bytes, channels: int) -> npt.NDArray[np.int16]:
    """Decode interleaved int16 PCM from libwebrtc into ``(1, M)`` mono samples."""
    samples = np.frombuffer(pcm, dtype=np.int16)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1).round().astype(np.int16)
    return samples.reshape(1, -1)


class AudioRateConverter:
    """Bring one track's mono samples to a fixed sample rate.

    An inbound track is brought to the rate it declares; an outbound track to
    the rate the wire carries. Samples already at the target rate pass through
    untouched. Any other rate is resampled, by a resampler that keeps its state
    from one frame to the next so the stream stays continuous, and that starts
    again whenever the arriving rate changes, a return to the target rate
    included. Used from one thread at a time.

    Args:
        target_rate: The sample rate every converted frame comes out at, in Hz.
    """

    def __init__(self, target_rate: int) -> None:
        self._target_rate = target_rate
        self._source_rate = 0
        self._resampler: av.AudioResampler | None = None

    def convert(self, samples: npt.NDArray[np.int16], sample_rate: int) -> npt.NDArray[np.int16]:
        """Return *samples*, ``(1, M)`` at *sample_rate*, as ``(1, K)`` at the target rate.

        A resampled frame can come out empty while the resampler fills its
        delay line. Empty *samples* come back as they are, and leave the
        resampler untouched.
        """
        if not samples.size:
            return samples
        if sample_rate == self._target_rate:
            # The next resampled frame belongs to a new stretch of audio.
            self._resampler = None
            return samples
        if self._resampler is None or sample_rate != self._source_rate:
            self._resampler = av.AudioResampler(format="s16", layout="mono", rate=self._target_rate)
            self._source_rate = sample_rate
        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout="mono")
        frame.sample_rate = sample_rate
        out = [chunk.to_ndarray().reshape(-1) for chunk in self._resampler.resample(frame)]
        if not out:
            return np.empty((1, 0), dtype=np.int16)
        return np.concatenate(out).astype(np.int16).reshape(1, -1)


class InboundSilence:
    """Count the silent frames an inbound audio track is owed.

    The engine hands a received audio track one frame per period of playout
    (10 ms), but none for a period whose samples are all zero, so a client's
    digital silence arrives as no frames at all. From its first frame on, a
    track is owed one silent frame for each period that passed with no frame:
    those before a frame, when it arrives, and while none arrives, each period
    once it is *holdback* old, so a frame that is only late is not counted as
    silence. Before its first frame a track is owed nothing: a client that
    sends no audio gives no frames either. Used from one thread at a time.

    Args:
        holdback: How long a period waits for a late frame before it counts as
            silence, in seconds.
    """

    def __init__(self, holdback: float) -> None:
        self._holdback = holdback
        # When the newest frame, received or owed, was due, and the period
        # the last received frame covered. None before the first frame.
        self._last: float | None = None
        self._period = 0.0

    def received(self, now: float, period: float) -> int:
        """Note a frame of *period* seconds received at *now*.

        Returns:
            How many silent frames are owed for the periods before it.
        """
        owed = 0
        if self._last is not None:
            owed = max(0, round((now - self._last) / self._period) - 1)
        self._last = now
        self._period = period
        return owed

    def due(self, now: float) -> int:
        """Return how many silent frames are owed at *now*, and count them as delivered."""
        if self._last is None:
            return 0
        owed = int((now - self._holdback - self._last) / self._period)
        if owed <= 0:
            return 0
        self._last += owed * self._period
        return owed
