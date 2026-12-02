"""Select installed Arial faces or the project user's locally cached copies."""
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.ft2font import FT2Font


LEGEND_SIZE = 8
EXPORT_DPI = 900


def use_arial():
    cache = Path.home() / ".cache" / "bbb-course-project" / "fonts"
    for face in ("Arial.TTF", "Arialbd.TTF"):
        if (cache / face).is_file():
            font_manager.fontManager.addfont(cache / face)
    for weight in ("normal", "bold"):
        face = font_manager.FontProperties(family="Arial", weight=weight)
        path = font_manager.findfont(face, fallback_to_default=False)
        font = FT2Font(path)
        if font.family_name != "Arial" or ("bold" in font.style_name.lower()) != (weight == "bold"):
            raise RuntimeError(f"Install genuine Arial {weight} to render these figures.")
    mpl.rcParams["font.family"] = "Arial"
