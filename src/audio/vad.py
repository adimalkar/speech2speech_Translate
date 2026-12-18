# Save this file as: src/audio/vad.py
import math
import time
from typing import Tuple

import numpy as np
import torch

from src.utils.logger import logger


class StreamingVAD:
    """
    Real-time Voice Activity Detection using Silero VAD
    """

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_duration_ms: int = 20,
        silence_duration_ms: int = 500,  # Lower wait time for snappier response
        speech_threshold: float = 0.5,  # High threshold to ignore noise
    ):
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if frame_duration_ms <= 0:
            raise ValueError(
                f"frame_duration_ms must be positive, got {frame_duration_ms}"
            )
        if silence_duration_ms < 0:
            raise ValueError(
                f"silence_duration_ms must be non-negative, got {silence_duration_ms}"
            )
        if not math.isfinite(speech_threshold) or not (0.0 <= speech_threshold <= 1.0):
            raise ValueError(
                f"speech_threshold must be in [0.0, 1.0], got {speech_threshold}"
            )

        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.frame_size = int(sample_rate * frame_duration_ms / 1000)
        if self.frame_size <= 0:
            raise ValueError(
                f"Computed frame_size must be positive, got {self.frame_size}"
            )

        self.silence_duration_ms = silence_duration_ms
        self.silence_frames_threshold = max(
            1, int(silence_duration_ms / frame_duration_ms)
        )
        self.speech_threshold = speech_threshold
        
        # Load Silero VAD model
        try:
            self.model, utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False,
                trust_repo=True
            )
            self.model.eval()
            logger.info("Silero VAD model loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load Silero VAD model: {e}")
            logger.error("Please check your internet connection or PyTorch setup.")
            raise
        
        self.get_speech_timestamps, \
        self.save_audio, \
        self.read_audio, \
        self.VADIterator, \
        self.collect_chunks = utils
        
        # State tracking
        self.silence_frames = 0
        self.is_speech_active = False  # Has speech started for this utterance?
        self.frame_buffer = np.zeros(self.frame_size, dtype=np.float32)
        self.frame_count = 0

    def process_frame(self, audio_frame: np.ndarray) -> Tuple[bool, float]:
        """
        Process single audio frame and return speech/silence info
        """
        start_time = time.time()

        frame = np.asarray(audio_frame, dtype=np.float32).reshape(-1)
        if frame.size > 0 and not np.all(np.isfinite(frame)):
            frame = np.nan_to_num(frame, nan=0.0, posinf=0.0, neginf=0.0).astype(
                np.float32, copy=False
            )

        # Ensure exact frame size expected by Silero VAD
        if len(frame) < self.frame_size:
            frame = np.pad(
                frame,
                (0, self.frame_size - len(frame)),
                mode='constant',
            )
        elif len(frame) > self.frame_size:
            frame = frame[: self.frame_size]

        # Convert to tensor
        audio_tensor = torch.from_numpy(frame).float()
        
        # Get speech probability
        with torch.no_grad():
            speech_prob = float(self.model(audio_tensor, self.sample_rate).item())
        
        # Determine if speech
        is_speech = speech_prob > self.speech_threshold
        
        # Update state
        if is_speech:
            self.silence_frames = 0
            self.is_speech_active = True  # Mark that speech has started!
        else:
            self.silence_frames += 1
        
        self.frame_count += 1
        
        latency = (time.time() - start_time) * 1000
        if latency > 10:
            logger.debug(f"PERF: VAD processing took {latency:.1f}ms")
        
        return is_speech, speech_prob

    def should_end_utterance(self) -> bool:
        """
        Check if enough silence detected to mark end of utterance.
        FIX: Only return True if speech was actually active!
        """
        return self.is_speech_active and (
            self.silence_frames >= self.silence_frames_threshold
        )

    def reset(self):
        """Reset VAD state for next utterance"""
        self.silence_frames = 0
        self.is_speech_active = False
        self.frame_count = 0
        reset_states = getattr(self.model, "reset_states", None)
        if callable(reset_states):
            reset_states()

    def get_state_dict(self) -> dict:
        """Get current VAD state for monitoring"""
        return {
            'silence_frames': self.silence_frames,
            'silence_frames_threshold': self.silence_frames_threshold,
            'is_speech_active': self.is_speech_active,
            'frame_count': self.frame_count
        }