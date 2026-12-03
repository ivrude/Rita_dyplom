"""Структурні властивості та функції відстані (KS, JSD, Вассерштейн...)."""
from pps.metrics.compare import DISTANCES, compare_profiles
from pps.metrics.properties import PROPERTIES, Profile, profile

__all__ = ["DISTANCES", "PROPERTIES", "Profile", "compare_profiles", "profile"]
