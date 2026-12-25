"""Shared settings for the Mid-Atlantic Bight data pipeline."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Box:
    lon0: float
    lat0: float
    lon1: float
    lat1: float

    def contains(self, lon: float, lat: float) -> bool:
        return self.lon0 <= lon <= self.lon1 and self.lat0 <= lat <= self.lat1


# Whole model domain (matches the v2 training code)
DOMAIN = Box(-76.0, 35.0, -69.0, 42.0)
# Highest-resolution nest: Manasquan Inlet to Little Egg Inlet (Island Beach, Seaside, LBI)
FOCUS = Box(-74.36, 39.46, -73.97, 40.13)
# New Jersey coast band for the ~15 m tiles
NJ_COAST = Box(-75.2, 38.85, -73.85, 40.55)

# Mean high water in NAVD88 for the focus coast, between CO-OPS Atlantic City (0.479 m) and Sandy Hook (0.634 m)
MHW_NAVD88 = 0.55

# CUDEM / CRM tile encoding used by the viewer: elevation = R*25.6 + G*0.1 - 5300  (0.1 m steps, -5300..+1253 m)
DEM_SHIFT = 5300.0
DEM_STEP = 0.1


@dataclass
class Paths:
    root: Path = field(default_factory=lambda: Path(os.environ.get("MAB_DATA", "mab_build")))

    @property
    def cache(self) -> Path:
        p = self.root / "cache"; p.mkdir(parents=True, exist_ok=True); return p

    @property
    def web(self) -> Path:
        p = self.root / "web"; p.mkdir(parents=True, exist_ok=True); return p

    @property
    def web_data(self) -> Path:
        p = self.web / "data"; p.mkdir(parents=True, exist_ok=True); return p

    @property
    def web_models(self) -> Path:
        p = self.web_data / "models"; p.mkdir(parents=True, exist_ok=True); return p

    @property
    def web_dem(self) -> Path:
        p = self.web / "dem"; p.mkdir(parents=True, exist_ok=True); return p


PATHS = Paths()

# NDBC buoys held out for verification in the v2 training code
HELD_OUT_BUOYS = ["44091", "44065", "44025", "44009", "44014", "44097", "44066"]
