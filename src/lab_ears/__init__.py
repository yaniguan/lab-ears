"""Lab-Ears package surface exposing `AcousticJEPA` world model and interlock planner."""

from .world_model_jepa import (
    INTERLOCK_ACTIONS,
    AcousticJEPA,
    AcousticJEPASpec,
    AcousticTransitionDataset,
    ConformalSurpriseCalibrator,
    TrainOnlyRobustNormalizer,
    build_instrument_acoustic_dataset,
    evaluate_acoustic_jepa_benchmark,
    extract_privacy_safe_spectrogram_patches,
    verify_spectrogram_speech_band_stripped,
)

__all__ = [
    "INTERLOCK_ACTIONS",
    "AcousticJEPA",
    "AcousticJEPASpec",
    "AcousticTransitionDataset",
    "ConformalSurpriseCalibrator",
    "TrainOnlyRobustNormalizer",
    "build_instrument_acoustic_dataset",
    "evaluate_acoustic_jepa_benchmark",
    "extract_privacy_safe_spectrogram_patches",
    "verify_spectrogram_speech_band_stripped",
]
