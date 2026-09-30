"""Project locations, in one place.

Defaults are the Gadi paths the experiments were run with. To run the code
somewhere else, set MEDHALLU_ROOT (this folder) and MEDHALLU_MODEL (the
Qwen3-8B snapshot) instead of editing scripts.
"""
import os

ROOT = os.environ.get("MEDHALLU_ROOT", "/scratch/pp62/yf1199")
MODEL = os.environ.get("MEDHALLU_MODEL", "/scratch/pp62/models/Qwen3-8B")
