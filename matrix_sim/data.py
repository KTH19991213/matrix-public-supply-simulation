from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_ZONE_COLUMNS = {"zone_id", "district", "population", "latitude", "longitude"}
REQUIRED_PHARMACY_COLUMNS = {"pharmacy_id", "district", "latitude", "longitude"}


@dataclass(frozen=True)
class Dataset:
    zones: pd.DataFrame
    pharmacies: pd.DataFrame
    source: str


def _validate(frame: pd.DataFrame, required: set[str], label: str) -> pd.DataFrame:
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{label} input is missing columns: {sorted(missing)}")
    result = frame.copy()
    for column in ("latitude", "longitude"):
        result[column] = pd.to_numeric(result[column], errors="raise")
    if not result["latitude"].between(33, 39).all() or not result["longitude"].between(124, 132).all():
        raise ValueError(f"{label} coordinates must be Korean latitude/longitude values.")
    if result[["latitude", "longitude"]].duplicated().all():
        raise ValueError(f"{label} coordinates are all duplicated; location analysis is not valid.")
    return result


def load_dataset(data_dir: str | Path, district: str | None = None) -> Dataset:
    base = Path(data_dir)
    zones_path = base / "zones.csv"
    pharmacies_path = base / "pharmacies.csv"
    if not zones_path.exists() or not pharmacies_path.exists():
        raise FileNotFoundError(
            "Real input files are required: data/raw/zones.csv and data/raw/pharmacies.csv. "
            "Use --demo only for development verification."
        )
    zones = _validate(pd.read_csv(zones_path), REQUIRED_ZONE_COLUMNS, "zones")
    pharmacies = _validate(pd.read_csv(pharmacies_path), REQUIRED_PHARMACY_COLUMNS, "pharmacies")
    zones["population"] = pd.to_numeric(zones["population"], errors="raise")
    if (zones["population"] <= 0).any():
        raise ValueError("zone population must be positive.")
    if district:
        zones = zones.loc[zones["district"] == district].reset_index(drop=True)
        pharmacies = pharmacies.loc[pharmacies["district"] == district].reset_index(drop=True)
    if zones.empty or pharmacies.empty:
        raise ValueError("Selected district has no usable zones or pharmacies.")
    return Dataset(zones=zones, pharmacies=pharmacies, source="real")


def demo_dataset() -> Dataset:
    base = Path(__file__).resolve().parent / "data" / "demo"
    return Dataset(
        zones=_validate(pd.read_csv(base / "zones.csv"), REQUIRED_ZONE_COLUMNS, "demo zones"),
        pharmacies=_validate(pd.read_csv(base / "pharmacies.csv"), REQUIRED_PHARMACY_COLUMNS, "demo pharmacies"),
        source="demo",
    )


def haversine_minutes(zones: pd.DataFrame, pharmacies: pd.DataFrame, speed_kmh: float, detour: float) -> np.ndarray:
    lat1 = np.radians(zones["latitude"].to_numpy())[:, None]
    lon1 = np.radians(zones["longitude"].to_numpy())[:, None]
    lat2 = np.radians(pharmacies["latitude"].to_numpy())[None, :]
    lon2 = np.radians(pharmacies["longitude"].to_numpy())[None, :]
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    km = 6371.0 * 2 * np.arcsin(np.sqrt(a)) * detour
    return km / speed_kmh * 60.0


def load_travel_minutes(
    zones: pd.DataFrame,
    pharmacies: pd.DataFrame,
    speed_kmh: float,
    detour: float,
    matrix_path: str | Path | None = None,
) -> tuple[np.ndarray, str]:
    """Load an optional real walking-time matrix or use the documented fallback.

    A matrix may be either wide (first column ``zone_id``, pharmacy IDs as the
    remaining column names) or long (``zone_id,pharmacy_id,minutes``).  Values
    must be one-way walking minutes and match the current input IDs exactly.
    """
    if matrix_path is None:
        return haversine_minutes(zones, pharmacies, speed_kmh, detour), "haversine_adjusted"

    path = Path(matrix_path)
    if not path.exists():
        raise FileNotFoundError(f"Walking-time matrix not found: {path}")
    raw = pd.read_csv(path)
    zone_ids = zones["zone_id"].astype(str).tolist()
    pharmacy_ids = pharmacies["pharmacy_id"].astype(str).tolist()
    if {"zone_id", "pharmacy_id", "minutes"}.issubset(raw.columns):
        expected = len(zone_ids) * len(pharmacy_ids)
        if raw.duplicated(["zone_id", "pharmacy_id"]).any() or len(raw) != expected:
            raise ValueError("Long walking-time matrix must contain exactly one row for every zone-pharmacy pair.")
        pivot = raw.pivot(index="zone_id", columns="pharmacy_id", values="minutes")
    else:
        if "zone_id" not in raw.columns:
            raise ValueError("Walking-time matrix must contain a zone_id column.")
        pivot = raw.set_index("zone_id")
    missing_zones = set(zone_ids).difference(pivot.index.astype(str))
    missing_pharmacies = set(pharmacy_ids).difference(pivot.columns.astype(str))
    if missing_zones or missing_pharmacies:
        raise ValueError(
            f"Walking-time matrix IDs do not match inputs: missing zones={len(missing_zones)}, "
            f"missing pharmacies={len(missing_pharmacies)}."
        )
    matrix = pivot.loc[zone_ids, pharmacy_ids].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("Walking-time matrix must contain finite, non-negative minutes only.")
    return matrix, f"walking_matrix:{path.name}"
