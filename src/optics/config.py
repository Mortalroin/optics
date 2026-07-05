"""Shared project constants."""

CHANNEL_WAVELENGTHS = (450, 500, 550, 600, 650, 750)

GRADE_NAMES = ("G0", "G1", "G2", "G3", "G4", "G5")

GRADE_DESCRIPTIONS = {
    "G0": "unaged",
    "G1": "slight",
    "G2": "mild",
    "G3": "moderate",
    "G4": "severe",
    "G5": "very_severe",
}

DEFAULT_REGRESSION_TARGETS = ("YI", "deltaE", "haze", "ftir_index")

