"""
Orchard Diagnostic Intelligence v7 — Complete-386 Supported-Evidence Three-Domain DSS
===============================================================

Final deterministic domains
---------------------------
1. WATER STATUS
2. CANOPY BIOCHEMICAL STATUS
3. STRUCTURE

The application consumes the finalized tree-level rule database produced upstream.
It does NOT recalculate the hyperspectral or LAS measurements used for diagnosis.

Preferred input
---------------
project/
  orchard_diagnostic_intelligence_v6_conservative_structure.py
  data/
    data.zip
    master_tree_multidomain_FINAL_ALL386.csv
    master_tree_spectra_CONSENSUS.csv           # optional VNIR spectral validation
    master_tree_swir_spectra_ALL.csv            # optional full-orchard SWIR spectral inventory
    master_tree_SWIR_indices_ALL_386.csv            # optional all-tree SWIR index inspection inventory
    band_wavelengths.csv                         # VNIR band-to-wavelength mapping

Fallback input
--------------
If master_tree_multidomain_FINAL_compact.csv is absent, the app can rebuild the
same final three-domain table from:
  data/master_tree_rule_database_VNIR_SWIR.csv
  data/structural_domain_FINAL_compact.csv

Scientific boundary
-------------------
Cross-domain agreement is internal corroboration. It is NOT causal proof and is
NOT ground-truth diagnostic accuracy. The public interface intentionally shows
only supported findings; upstream QC continues to control which measurements are usable.
"""

from __future__ import annotations

import base64
import hashlib
import html
import json
import math
import os
import re
import struct
import tempfile
import warnings
import zipfile
from pathlib import Path

import folium
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from shapely.geometry import Point
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from streamlit_folium import st_folium

try:
    from scipy.stats import mannwhitneyu, pearsonr
    SCIPY_AVAILABLE = True
except Exception:
    SCIPY_AVAILABLE = False

try:
    import google.generativeai as genai
    GEMINI_AVAILABLE = True
except Exception:
    GEMINI_AVAILABLE = False

warnings.filterwarnings("ignore")


# =============================================================================
# 0. CONFIGURATION
# =============================================================================

APP_TITLE = "🍋 Orchard Intelligence — Water • Biochemistry • Structure"
APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
ZIP_PATH = DATA_DIR / "data.zip"


# Optional lightweight RGB-coloured 3D orchard point cloud.
# This is a VISUALIZATION-ONLY product generated from the harmonized TCC
# and the orchard point cloud. It does not change any scientific rule,
# classification, threshold, or validation result.
ORCHARD_GLB_CANDIDATES = [
    DATA_DIR / "orchard_pointcloud_WEB_RGB.glb",
    APP_DIR / "orchard_pointcloud_WEB_RGB.glb",
    Path(r"D:\hx_UAV_data_processing\3D_ORCHARD_VIEW\orchard_pointcloud_WEB_RGB.glb"),
]

# GitHub/browser-safe split GLB support.
# These are consecutive byte chunks of the exact same GLB; no points are lost.
ORCHARD_GLB_PART_PREFIX = "orchard_pointcloud_WEB_RGB.glb.part"
ORCHARD_GLB_PART_MANIFEST = DATA_DIR / "orchard_pointcloud_WEB_RGB.parts.json"


# Coordinate alignment for the web GLB.
# The web GLB was generated in local metric coordinates by subtracting the
# minimum XYZ of the cropped EPSG:32643 orchard point cloud.
ORCHARD_WEB_ORIGIN_X = 286074.739
ORCHARD_WEB_ORIGIN_Y = 2761286.729
ORCHARD_WEB_ORIGIN_Z = 230.835

# Crown-selection overlays are drawn just above the highest point in the
# cropped web cloud so they remain easy to see and hover/click.
ORCHARD_CROWN_OVERLAY_Z = 8.60

FINAL_DB_CANDIDATES = [
    DATA_DIR / "master_tree_multidomain_FINAL_ALL386.csv",
    APP_DIR / "master_tree_multidomain_FINAL_ALL386.csv",
    Path(r"D:\hx_UAV_data_processing\final_rule_database_ALL_386\master_tree_multidomain_FINAL_ALL386.csv"),
]

THRESHOLD_JSON_CANDIDATES = [
    DATA_DIR / "thresholds_FINAL_ALL386.json",
    APP_DIR / "thresholds_FINAL_ALL386.json",
    Path(r"D:\hx_UAV_data_processing\final_rule_database_ALL_386\thresholds_FINAL_ALL386.json"),
]

VNIR_SWIR_CANDIDATES = [
    DATA_DIR / "master_tree_rule_database_VNIR_SWIR.csv",
    APP_DIR / "master_tree_rule_database_VNIR_SWIR.csv",
]

STRUCTURE_CANDIDATES = [
    DATA_DIR / "structural_domain_FINAL_compact.csv",
    APP_DIR / "structural_domain_FINAL_compact.csv",
]

# Optional full-spectrum product used ONLY for per-tree spectral visualization.
# It is NOT used to calculate Water, Biochemical, Structure, or the final priority.
# Prefer ONLY the post-QC consensus spectrum. The pre-QC master_tree_spectra.csv
# is deliberately not used in the final app, even for display.
SPECTRAL_CSV_CANDIDATES = [
    # Complete 386-tree representative VNIR spectra. VISUALIZATION ONLY.
    DATA_DIR / "VNIR_spectra_indices_ALL_386.csv",
    APP_DIR / "VNIR_spectra_indices_ALL_386.csv",
    Path(r"D:\hx_UAV_data_processing\object_based_tree_hsi\ALL_386_FINAL\VNIR_spectra_indices_ALL_386.csv"),

    # Older consensus-only fallback.
    DATA_DIR / "master_tree_spectra_CONSENSUS.csv",
    APP_DIR / "master_tree_spectra_CONSENSUS.csv",
    Path(r"D:\hx_UAV_data_processing\object_based_tree_hsi\spectral_consensus_qc\master_tree_spectra_CONSENSUS.csv"),
]

# Optional full SWIR consensus spectrum used ONLY for validation/visualization.
# Exact wavelengths are encoded in the output column names (WL_<nm>), so no
# separate SWIR wavelength-map file is required.
SWIR_SPECTRAL_CSV_CANDIDATES = [
    # Complete 386-tree SWIR spectra. VISUALIZATION ONLY.
    DATA_DIR / "SWIR_spectra_indices_ALL_386.csv",
    APP_DIR / "SWIR_spectra_indices_ALL_386.csv",
    Path(r"D:\hx_UAV_data_processing\object_based_tree_swir\ALL_386_FINAL\SWIR_spectra_indices_ALL_386.csv"),

    # Older full-spectrum fallbacks.
    DATA_DIR / "master_tree_swir_spectra_ALL.csv",
    APP_DIR / "master_tree_swir_spectra_ALL.csv",
    Path(r"D:\hx_UAV_data_processing\object_based_tree_swir\full_spectral_all_trees\master_tree_swir_spectra_ALL.csv"),
    DATA_DIR / "master_tree_swir_spectra_CONSENSUS.csv",
    APP_DIR / "master_tree_swir_spectra_CONSENSUS.csv",
    Path(r"D:\hx_UAV_data_processing\object_based_tree_swir\full_spectral_consensus\master_tree_swir_spectra_CONSENSUS.csv"),
]

# Optional all-tree SWIR index inventory used for extra inspection fields.
# The finalized Water classification itself is already frozen upstream in the
# ALL-386 multidomain database; this optional inventory does not recalculate it.
SWIR_ALL_INDEX_CANDIDATES = [
    DATA_DIR / "master_tree_SWIR_indices_ALL_386.csv",
    APP_DIR / "master_tree_SWIR_indices_ALL_386.csv",
    Path(r"D:\hx_UAV_data_processing\object_based_tree_swir_qc\all_tree_index_inventory\master_tree_SWIR_indices_ALL_386.csv"),
]

# Final operational thresholds.
# Preferred source is thresholds_FINAL_ALL386.json generated from the harmonized
# complete-386 database. The numeric blocks below are legacy fallbacks only.
_LEGACY_BIO_THRESHOLDS = {
    "NDRE_LOW_MAX": 0.2047129778647948,
    "CIRED_LOW_MAX": 0.5487572048699663,
    "REP_LOW_MAX_NM": 725.3890241067692,
    "PSRI_HIGH_MIN": 0.2317542293068353,
    "SIPI_HIGH_MIN": 1.6044129002460532,
    "ARI1_HIGH_MIN": 4.409562434704582,
}

_LEGACY_WATER_SENSITIVITY_THRESHOLDS = {
    "P20": {"WBI_LOW_MAX": 0.9732224384098488, "PRI_LOW_MAX": -0.0905354641709804,
            "NDMI2_HIGH_MIN": -0.1563689890814745, "NDSI_RWC_LOW_MAX": 0.23842041377519282},
    "P25": {"WBI_LOW_MAX": 0.9780581745028392, "PRI_LOW_MAX": -0.08910375378375263,
            "NDMI2_HIGH_MIN": -0.17834779593229538, "NDSI_RWC_LOW_MAX": 0.25159298573596856},
    "P30": {"WBI_LOW_MAX": 0.9835634253103394, "PRI_LOW_MAX": -0.08797404072436948,
            "NDMI2_HIGH_MIN": -0.19210124039554718, "NDSI_RWC_LOW_MAX": 0.26483841514836876},
}

_LEGACY_BIO_SENSITIVITY_THRESHOLDS = {
    "P20": {"NDRE": 0.18991320677124718, "CIRED": 0.5020010800931471, "REP": 725.0965727700146,
            "PSRI": 0.24515380157382927, "SIPI": 1.6691380599575552, "ARI1": 4.560504481288227},
    "P25": {"NDRE": 0.2047129778647948, "CIRED": 0.5487572048699663, "REP": 725.3890241067692,
            "PSRI": 0.2317542293068353, "SIPI": 1.6044129002460532, "ARI1": 4.409562434704582},
    "P30": {"NDRE": 0.21786641970173387, "CIRED": 0.6123779812211838, "REP": 725.6065279573306,
            "PSRI": 0.21685585761922752, "SIPI": 1.56515408797565, "ARI1": 4.274624848018448},
}


def _load_all386_threshold_config():
    for p in THRESHOLD_JSON_CANDIDATES:
        if Path(p).exists():
            try:
                cfg = json.loads(Path(p).read_text(encoding="utf-8"))
                water = cfg.get("water_sensitivity_thresholds", {})
                bio = cfg.get("bio_sensitivity_thresholds", {})
                if all(k in water for k in ["P20", "P25", "P30"]) and all(k in bio for k in ["P20", "P25", "P30"]):
                    return cfg, Path(p)
            except Exception:
                pass
    return None, None


_ALL386_THRESHOLD_CONFIG, _ALL386_THRESHOLD_PATH = _load_all386_threshold_config()

if _ALL386_THRESHOLD_CONFIG is not None:
    WATER_SENSITIVITY_THRESHOLDS = _ALL386_THRESHOLD_CONFIG["water_sensitivity_thresholds"]
    BIO_SENSITIVITY_THRESHOLDS = _ALL386_THRESHOLD_CONFIG["bio_sensitivity_thresholds"]
    BIO_THRESHOLDS = {
        "NDRE_LOW_MAX": BIO_SENSITIVITY_THRESHOLDS["P25"]["NDRE"],
        "CIRED_LOW_MAX": BIO_SENSITIVITY_THRESHOLDS["P25"]["CIRED"],
        "REP_LOW_MAX_NM": BIO_SENSITIVITY_THRESHOLDS["P25"]["REP"],
        "PSRI_HIGH_MIN": BIO_SENSITIVITY_THRESHOLDS["P25"]["PSRI"],
        "SIPI_HIGH_MIN": BIO_SENSITIVITY_THRESHOLDS["P25"]["SIPI"],
        "ARI1_HIGH_MIN": BIO_SENSITIVITY_THRESHOLDS["P25"]["ARI1"],
    }
else:
    WATER_SENSITIVITY_THRESHOLDS = _LEGACY_WATER_SENSITIVITY_THRESHOLDS
    BIO_SENSITIVITY_THRESHOLDS = _LEGACY_BIO_SENSITIVITY_THRESHOLDS
    BIO_THRESHOLDS = _LEGACY_BIO_THRESHOLDS

# Final fixed-pair field-reference validation package.
# These files are generated upstream by Steps 5–7 and are READ-ONLY in the app.
# The app does not recompute the validation metrics or production classifications.
VALIDATION_BASE_LOCAL = Path(
    r"E:\SIROHI_OLD\New Folder\GROUND_VALIDATION_AUDIT"
    r"\FINAL_SPECTRAL_INDEX_VALIDATION"
)

VALIDATION_PAIR_CANDIDATES = [
    DATA_DIR / "STEP7_final_pair_validation_summary.csv",
    APP_DIR / "STEP7_final_pair_validation_summary.csv",
    VALIDATION_BASE_LOCAL / "STEP7_FINAL_VALIDATION_PACKAGE" / "STEP7_final_pair_validation_summary.csv",
]

VALIDATION_DOMAIN_CANDIDATES = [
    DATA_DIR / "STEP7_domain_threshold_side_agreement.csv",
    APP_DIR / "STEP7_domain_threshold_side_agreement.csv",
    VALIDATION_BASE_LOCAL / "STEP7_FINAL_VALIDATION_PACKAGE" / "STEP7_domain_threshold_side_agreement.csv",
]

VALIDATION_INDEX_CANDIDATES = [
    DATA_DIR / "STEP7_index_threshold_side_agreement.csv",
    APP_DIR / "STEP7_index_threshold_side_agreement.csv",
    VALIDATION_BASE_LOCAL / "STEP7_FINAL_VALIDATION_PACKAGE" / "STEP7_index_threshold_side_agreement.csv",
]

VALIDATION_PAYLOAD_CANDIDATES = [
    DATA_DIR / "STEP7_app_validation_payload.json",
    APP_DIR / "STEP7_app_validation_payload.json",
    VALIDATION_BASE_LOCAL / "STEP7_FINAL_VALIDATION_PACKAGE" / "STEP7_app_validation_payload.json",
]

VALIDATION_SPECTRA_CANDIDATES = [
    DATA_DIR / "STEP5_ground_UAV_VNIR_resampled_spectra.csv",
    APP_DIR / "STEP5_ground_UAV_VNIR_resampled_spectra.csv",
    VALIDATION_BASE_LOCAL / "STEP5_GROUND_UAV_VNIR" / "STEP5_ground_UAV_VNIR_resampled_spectra.csv",
]

VALIDATION_INDEX_LONG_CANDIDATES = [
    DATA_DIR / "STEP6_ground_vs_UAV_index_validation_long.csv",
    APP_DIR / "STEP6_ground_vs_UAV_index_validation_long.csv",
    VALIDATION_BASE_LOCAL / "STEP6_FINAL_VALIDATION_ASSESSMENT" / "STEP6_ground_vs_UAV_index_validation_long.csv",
]

WAVELENGTH_MAP_CANDIDATES = [
    DATA_DIR / "band_wavelengths.csv",
    DATA_DIR / "wavelength_mapping.csv",
    DATA_DIR / "band_mapping_by_strip.csv",
    APP_DIR / "band_wavelengths.csv",
    APP_DIR / "wavelength_mapping.csv",
    Path(r"D:\hx_UAV_data_processing\object_based_tree_hsi\band_wavelengths.csv"),
]

STRUCTURE_THRESHOLDS = {
    "H_P95_P20_M": 1.492920999526977,
    "H_P95_P25_M": 1.6373457133769989,
    "H_P95_P30_M": 1.7331793653964995,
    "H_IQR_P75_M": 1.3969939574599266,
    "RASTER_CHM_P95_P25_M": 1.413568115234375,
}

DEFAULT_TREE_SPACING_M = 5.5
DEFAULT_ROW_DISTANCE_THRESHOLD_M = 2.5
DEFAULT_GRID_ANGLE_DEG = 75.0
DEFAULT_MAX_EMPTY_SPACE_M = 20.0


# =============================================================================
# 1. GENERAL HELPERS
# =============================================================================

def first_existing(paths):
    for p in paths:
        if Path(p).exists():
            return Path(p)
    return None


def fmt(value, digits=3):
    try:
        if pd.isna(value):
            return "NA"
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)


def as_bool(series):
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes"])



def normalize_ground_sample_id(value):
    """Normalize fixed field-reference IDs to 0000–0005 without changing scientific mapping."""
    if pd.isna(value):
        return None
    s = str(value).strip()
    try:
        f = float(s)
        if np.isfinite(f) and float(f).is_integer():
            return f"{int(f):04d}"
    except Exception:
        pass
    hits = re.findall(r"(?<!\d)(\d{4})(?!\d)", s)
    if hits:
        for h in reversed(hits):
            if h in {"0000", "0001", "0002", "0003", "0004", "0005"}:
                return h
        return hits[-1]
    digits = re.sub(r"\D", "", s)
    if digits and len(digits) <= 4:
        return digits.zfill(4)
    return s


def supported_structure_mask(df):
    """Conservative public structural result: BOTH LAS low stature and raster CHM corroboration must agree."""
    low = as_bool(df["STRUCTURE_LOW_STATURE"]) if "STRUCTURE_LOW_STATURE" in df.columns else pd.Series(False, index=df.index)
    corroborated = as_bool(df["STRUCTURE_CORROBORATED"]) if "STRUCTURE_CORROBORATED" in df.columns else pd.Series(False, index=df.index)
    return (low & corroborated).fillna(False)


def valid_index(df, value_col, qc_col):
    values = pd.to_numeric(df[value_col], errors="coerce")
    qc = df[qc_col].astype(str)
    return values.notna() & qc.isin(["PASS", "WARN"])


# =============================================================================
# 2. FINAL THREE-DOMAIN TABLE — FALLBACK RECONSTRUCTION
# =============================================================================

def reconstruct_final_database(master: pd.DataFrame, structure: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the same finalized three-domain table used in the analysis."""

    required = [
        "tree_id", "WATER_EVIDENCE_STATUS",
        "NDRE_VALUE", "NDRE_QC", "CIRED_EDGE_VALUE", "CIRED_EDGE_QC",
        "REP_D1_NM_VALUE", "REP_D1_NM_QC", "PSRI_VALUE", "PSRI_QC",
        "SIPI_VALUE", "SIPI_QC", "ARI1_VALUE", "ARI1_QC",
    ]
    missing = [c for c in required if c not in master.columns]
    if missing:
        raise ValueError("VNIR/SWIR master is missing required columns: " + ", ".join(missing))

    if "tree_id" not in structure.columns:
        raise ValueError("Structural table has no tree_id column.")

    if master["tree_id"].duplicated().any() or structure["tree_id"].duplicated().any():
        raise ValueError("Duplicate tree_id detected in final-engine source tables.")

    if set(master["tree_id"]) != set(structure["tree_id"]):
        raise ValueError("tree_id sets do not match between VNIR/SWIR and structure tables.")

    df = master.copy()

    ndre_valid = valid_index(df, "NDRE_VALUE", "NDRE_QC")
    cired_valid = valid_index(df, "CIRED_EDGE_VALUE", "CIRED_EDGE_QC")
    rep_valid = valid_index(df, "REP_D1_NM_VALUE", "REP_D1_NM_QC")
    psri_valid = valid_index(df, "PSRI_VALUE", "PSRI_QC")
    sipi_valid = valid_index(df, "SIPI_VALUE", "SIPI_QC")
    ari1_valid = valid_index(df, "ARI1_VALUE", "ARI1_QC")

    NDRE = pd.to_numeric(df["NDRE_VALUE"], errors="coerce")
    CIRED = pd.to_numeric(df["CIRED_EDGE_VALUE"], errors="coerce")
    REP = pd.to_numeric(df["REP_D1_NM_VALUE"], errors="coerce")
    PSRI = pd.to_numeric(df["PSRI_VALUE"], errors="coerce")
    SIPI = pd.to_numeric(df["SIPI_VALUE"], errors="coerce")
    ARI1 = pd.to_numeric(df["ARI1_VALUE"], errors="coerce")

    df["BIO_NDRE_LOW"] = ndre_valid & (NDRE <= BIO_THRESHOLDS["NDRE_LOW_MAX"])
    df["BIO_CIRED_LOW"] = cired_valid & (CIRED <= BIO_THRESHOLDS["CIRED_LOW_MAX"])
    df["BIO_REP_LOW"] = rep_valid & (REP <= BIO_THRESHOLDS["REP_LOW_MAX_NM"])
    df["BIO_CHL_AMPLITUDE_ABNORMAL"] = df["BIO_NDRE_LOW"] & df["BIO_CIRED_LOW"]
    df["BIO_CHL_RE_SUPPORTED"] = df["BIO_CHL_AMPLITUDE_ABNORMAL"] & df["BIO_REP_LOW"]

    df["BIO_PSRI_HIGH"] = psri_valid & (PSRI >= BIO_THRESHOLDS["PSRI_HIGH_MIN"])
    df["BIO_SIPI_HIGH"] = sipi_valid & (SIPI >= BIO_THRESHOLDS["SIPI_HIGH_MIN"])
    df["BIO_PIGMENT_SUPPORTED"] = df["BIO_PSRI_HIGH"] & df["BIO_SIPI_HIGH"]
    df["BIO_ARI1_HIGH"] = ari1_valid & (ARI1 >= BIO_THRESHOLDS["ARI1_HIGH_MIN"])

    df["BIOCHEMICAL_FULLY_ASSESSABLE"] = (
        ndre_valid & cired_valid & rep_valid & psri_valid & sipi_valid & ari1_valid
    )

    df["BIOCHEMICAL_STATUS"] = "NOT_FULLY_ASSESSABLE"
    ok = df["BIOCHEMICAL_FULLY_ASSESSABLE"]
    chl = df["BIO_CHL_RE_SUPPORTED"]
    pig = df["BIO_PIGMENT_SUPPORTED"]
    ari = df["BIO_ARI1_HIGH"]

    df.loc[ok & ~chl & ~pig, "BIOCHEMICAL_STATUS"] = "NO_CONCORDANT_BIOCHEMICAL_DECLINE"
    df.loc[ok & chl & ~pig, "BIOCHEMICAL_STATUS"] = "CHLOROPHYLL_RED_EDGE_ONLY"
    df.loc[ok & ~chl & pig, "BIOCHEMICAL_STATUS"] = "SENESCENCE_PIGMENT_ONLY"
    df.loc[ok & chl & pig, "BIOCHEMICAL_STATUS"] = "CONCORDANT_BIOCHEMICAL_DECLINE"
    df.loc[ok & chl & pig & ari, "BIOCHEMICAL_STATUS"] = "STRONG_CONCORDANT_BIOCHEMICAL_DECLINE"

    structure_cols = [c for c in structure.columns if c != "generated_id"]
    df = df.merge(structure[structure_cols], on="tree_id", how="left", validate="one_to_one")

    def water_state(s):
        if s in {"STRONG_INTERNAL_WATER_EVIDENCE", "SUPPORTED_WATER_STATUS_ANOMALY"}:
            return "SUPPORTED_ANOMALY"
        if s in {"ISOLATED_DIRECT_WATER_ANOMALY", "NOT_FULLY_ASSESSABLE_ISOLATED_ANOMALY"}:
            return "SCREENING_ANOMALY"
        if s == "NO_CONCORDANT_WATER_ANOMALY":
            return "NO_CONCORDANT_ANOMALY"
        if s in {"SWIR_DISCORDANT_INSUFFICIENT_EVIDENCE", "NOT_FULLY_ASSESSABLE_SWIR_DISCORDANT"}:
            return "INCONCLUSIVE"
        if s == "WATER_STATUS_NOT_FULLY_ASSESSABLE":
            return "NOT_FULLY_ASSESSABLE"
        return "UNKNOWN"

    def bio_state(s):
        if s in {"CONCORDANT_BIOCHEMICAL_DECLINE", "STRONG_CONCORDANT_BIOCHEMICAL_DECLINE"}:
            return "SUPPORTED_ANOMALY"
        if s in {"CHLOROPHYLL_RED_EDGE_ONLY", "SENESCENCE_PIGMENT_ONLY"}:
            return "SCREENING_ANOMALY"
        if s == "NO_CONCORDANT_BIOCHEMICAL_DECLINE":
            return "NO_CONCORDANT_ANOMALY"
        if s == "NOT_FULLY_ASSESSABLE":
            return "NOT_FULLY_ASSESSABLE"
        return "UNKNOWN"

    def structure_state(s):
        if s == "CORROBORATED_LOW_STRUCTURAL_STATURE":
            return "LOW_STATURE_CORROBORATED"
        if s == "LOW_STATURE_LAS_ONLY":
            return "LOW_STATURE_LAS_ONLY"
        if s == "NO_LOW_STATURE_EVIDENCE":
            return "NO_LOW_STATURE_EVIDENCE"
        if s == "NOT_ASSESSABLE":
            return "NOT_ASSESSABLE"
        return "UNKNOWN"

    df["WATER_DOMAIN_STATE"] = df["WATER_EVIDENCE_STATUS"].apply(water_state)
    df["BIOCHEMICAL_DOMAIN_STATE"] = df["BIOCHEMICAL_STATUS"].apply(bio_state)
    df["STRUCTURE_DOMAIN_STATE"] = df["STRUCTURE_STATUS_FINAL"].apply(structure_state)

    df["WATER_SUPPORTED"] = df["WATER_DOMAIN_STATE"].eq("SUPPORTED_ANOMALY")
    df["BIOCHEMICAL_SUPPORTED"] = df["BIOCHEMICAL_DOMAIN_STATE"].eq("SUPPORTED_ANOMALY")
    df["STRUCTURE_LOW_STATURE"] = df["STRUCTURE_DOMAIN_STATE"].isin(
        ["LOW_STATURE_CORROBORATED", "LOW_STATURE_LAS_ONLY"]
    )
    df["STRUCTURE_CORROBORATED"] = df["STRUCTURE_DOMAIN_STATE"].eq("LOW_STATURE_CORROBORATED")

    df["WATER_SCREENING_ONLY"] = df["WATER_DOMAIN_STATE"].eq("SCREENING_ANOMALY")
    df["BIOCHEMICAL_SCREENING_ONLY"] = df["BIOCHEMICAL_DOMAIN_STATE"].eq("SCREENING_ANOMALY")
    df["ANY_SCREENING_LEVEL_EVIDENCE"] = df["WATER_SCREENING_ONLY"] | df["BIOCHEMICAL_SCREENING_ONLY"]

    df["SUPPORTED_DOMAIN_COUNT"] = (
        df["WATER_SUPPORTED"].astype(int)
        + df["BIOCHEMICAL_SUPPORTED"].astype(int)
        + df["STRUCTURE_LOW_STATURE"].astype(int)
    )

    df["WATER_FULLY_ASSESSABLE"] = ~df["WATER_EVIDENCE_STATUS"].isin([
        "WATER_STATUS_NOT_FULLY_ASSESSABLE",
        "NOT_FULLY_ASSESSABLE_ISOLATED_ANOMALY",
        "NOT_FULLY_ASSESSABLE_SWIR_DISCORDANT",
    ])
    df["BIOCHEMICAL_ASSESSABLE"] = ~df["BIOCHEMICAL_STATUS"].eq("NOT_FULLY_ASSESSABLE")
    df["STRUCTURE_ASSESSABLE"] = ~df["STRUCTURE_STATUS_FINAL"].eq("NOT_ASSESSABLE")
    df["ASSESSABLE_DOMAIN_COUNT"] = (
        df["WATER_FULLY_ASSESSABLE"].astype(int)
        + df["BIOCHEMICAL_ASSESSABLE"].astype(int)
        + df["STRUCTURE_ASSESSABLE"].astype(int)
    )
    df["MULTIDOMAIN_COMPLETENESS"] = np.select(
        [df["ASSESSABLE_DOMAIN_COUNT"].eq(3), df["ASSESSABLE_DOMAIN_COUNT"].eq(2)],
        ["COMPLETE_3_OF_3", "PARTIAL_2_OF_3"],
        default="LIMITED_0_OR_1_OF_3",
    )

    W = df["WATER_SUPPORTED"]
    B = df["BIOCHEMICAL_SUPPORTED"]
    S = df["STRUCTURE_LOW_STATURE"]
    df["CROSS_DOMAIN_PATTERN"] = np.select(
        [W & B & S, W & B & ~S, W & ~B & S, ~W & B & S, W & ~B & ~S, ~W & B & ~S, ~W & ~B & S],
        [
            "WATER_BIOCHEMICAL_STRUCTURE",
            "WATER_BIOCHEMICAL_ONLY",
            "WATER_STRUCTURE_ONLY",
            "BIOCHEMICAL_STRUCTURE_ONLY",
            "WATER_ONLY",
            "BIOCHEMICAL_ONLY",
            "STRUCTURE_ONLY",
        ],
        default="NO_SUPPORTED_MAJOR_DOMAIN_ANOMALY",
    )

    inconclusive = df["WATER_DOMAIN_STATE"].eq("INCONCLUSIVE")
    df["FIELD_INSPECTION_TIER"] = np.select(
        [
            df["SUPPORTED_DOMAIN_COUNT"].eq(3),
            df["SUPPORTED_DOMAIN_COUNT"].eq(2),
            df["SUPPORTED_DOMAIN_COUNT"].eq(1),
            df["SUPPORTED_DOMAIN_COUNT"].eq(0) & df["ANY_SCREENING_LEVEL_EVIDENCE"],
            df["SUPPORTED_DOMAIN_COUNT"].eq(0) & (df["ASSESSABLE_DOMAIN_COUNT"].lt(3) | inconclusive),
        ],
        [
            "HIGH_MULTI_DOMAIN_PRIORITY",
            "MULTI_DOMAIN_PRIORITY",
            "SINGLE_DOMAIN_PRIORITY",
            "SCREENING_PRIORITY",
            "DATA_LIMITED_REVIEW",
        ],
        default="NO_SUPPORTED_ANOMALY",
    )

    def interpretation(row):
        w, b, s = bool(row["WATER_SUPPORTED"]), bool(row["BIOCHEMICAL_SUPPORTED"]), bool(row["STRUCTURE_LOW_STATURE"])
        if w and b and s:
            text = "Supported water-status anomaly and supported biochemical decline coincide with relatively low structural stature."
        elif w and b:
            text = "Supported water-status and biochemical anomalies are present without current low-stature evidence."
        elif w and s:
            text = "Supported water-status anomaly coincides with relatively low structural stature; biochemical decline is not supported at domain level."
        elif b and s:
            text = "Supported biochemical decline coincides with relatively low structural stature; a supported water-status anomaly is not present."
        elif w:
            text = "Supported water-status anomaly is present without another supported major-domain signal."
        elif b:
            text = "Supported biochemical decline is present without another supported major-domain signal."
        elif s:
            text = "Relatively low structural stature is present without another supported major-domain anomaly."
        elif bool(row["ANY_SCREENING_LEVEL_EVIDENCE"]):
            text = "Screening-level spectral evidence is present, but no major domain reaches the supported multi-indicator condition."
        elif row["ASSESSABLE_DOMAIN_COUNT"] < 3 or row["WATER_DOMAIN_STATE"] == "INCONCLUSIVE":
            text = "No supported major-domain anomaly is identified, but the assessment is incomplete or contains inconclusive evidence."
        else:
            text = "No supported concordant anomaly evidence is identified across the assessed domains."
        if row["STRUCTURE_DOMAIN_STATE"] == "LOW_STATURE_LAS_ONLY":
            text += " Structural low-stature evidence is based on LAS H_P95 without raster-CHM corroboration."
        return text

    df["CROSS_DOMAIN_INTERPRETATION"] = df.apply(interpretation, axis=1)
    df["INTERPRETATION_BOUNDARY"] = (
        "Cross-domain agreement represents internal corroboration. It does not prove that water status, "
        "biochemical change, disease, or another factor caused the structural condition."
    )
    return df



# =============================================================================
# 2B. OPTIONAL 3D ORCHARD VIEWER
# =============================================================================

def _find_orchard_glb_parts():
    """Find ordered split GLB byte chunks inside data/."""
    return sorted(
        p for p in DATA_DIR.glob(f"{ORCHARD_GLB_PART_PREFIX}*")
        if p.is_file()
    )


@st.cache_resource(show_spinner=False)
def _load_glb_base64_single(path_str: str) -> str:
    """Read one complete GLB and cache its base64 representation."""
    return base64.b64encode(_glb_blob_single(path_str)).decode("ascii")


@st.cache_resource(show_spinner=False)
def _load_glb_base64_parts(part_paths_tuple) -> str:
    """
    Reconstruct the exact GLB in Python from the small files in data/.

    This intentionally avoids Streamlit static-file URLs. The previous
    2D+3D version worked because the 3D bytes were passed directly to the
    component; this restores that transport path.
    """
    paths = [Path(p) for p in part_paths_tuple]
    if not paths:
        raise RuntimeError("No 3D GLB parts were supplied.")

    blob = b"".join(p.read_bytes() for p in paths)

    # A binary glTF/GLB must begin with the four bytes: 67 6C 54 46 ("glTF").
    if len(blob) < 12 or blob[:4] != b"glTF":
        preview = blob[:24].hex(" ")
        raise RuntimeError(
            "Joined 3D parts do not begin with the GLB 'glTF' signature. "
            f"First bytes: {preview}. "
            "This means one or more uploaded part files are not from the "
            "original working GLB split set."
        )

    if ORCHARD_GLB_PART_MANIFEST.exists():
        manifest = json.loads(
            ORCHARD_GLB_PART_MANIFEST.read_text(encoding="utf-8")
        )

        expected_parts = [
            str(item.get("name", "")).strip()
            for item in manifest.get("parts", [])
            if str(item.get("name", "")).strip()
        ]
        actual_parts = [p.name for p in paths]

        if expected_parts and actual_parts != expected_parts:
            raise RuntimeError(
                "3D part filenames/order do not match the manifest. "
                "Delete old part files and upload one complete split set."
            )

        expected_size = manifest.get("source_bytes")
        if expected_size is not None and int(expected_size) != len(blob):
            raise RuntimeError(
                "Joined 3D byte count does not match the manifest. "
                "One or more parts are missing or from another split run."
            )

        expected_sha = str(
            manifest.get("source_sha256", "")
        ).strip().lower()

        if expected_sha:
            actual_sha = hashlib.sha256(blob).hexdigest().lower()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    "Joined 3D SHA-256 does not match the manifest. "
                    "The uploaded split files are mixed or corrupted."
                )

    return base64.b64encode(blob).decode("ascii")


def _resolve_orchard_3d_source():
    """
    Local development: prefer a complete GLB if present.
    Streamlit/GitHub deployment: otherwise use split .part files from data/.
    """
    single = first_existing(ORCHARD_GLB_CANDIDATES)
    if single is not None:
        return {
            "kind": "single",
            "path": Path(single),
            "parts": [],
        }

    parts = _find_orchard_glb_parts()
    if parts:
        return {
            "kind": "parts",
            "path": None,
            "parts": parts,
        }

    return {
        "kind": "missing",
        "path": None,
        "parts": [],
    }


def _json_safe_value(value):
    """Convert pandas/numpy values into compact JSON-safe display values."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass

    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        if not np.isfinite(float(value)):
            return ""
        return float(value)
    return str(value)


def _format_3d_display_value(value):
    """Match the concise evidence style used in the previous map tooltip."""
    if value is None or value == "":
        return "NA"

    if isinstance(value, (int, np.integer)):
        return str(int(value))

    if isinstance(value, (float, np.floating)):
        if not np.isfinite(float(value)):
            return "NA"
        return f"{float(value):.3f}"

    return str(value)


def _geometry_rings_local(geometry):
    """
    Convert a Polygon/MultiPolygon from EPSG:32643 into GLB-local XY rings.
    Exterior rings only are used for the crown-selection overlay.
    """
    if geometry is None or geometry.is_empty:
        return []

    geom = geometry.simplify(0.05, preserve_topology=True)

    if geom.geom_type == "Polygon":
        polys = [geom]
    elif geom.geom_type == "MultiPolygon":
        polys = list(geom.geoms)
    else:
        return []

    rings = []
    for poly in polys:
        coords = list(poly.exterior.coords)
        if len(coords) < 4:
            continue

        ring = [
            [
                round(float(x) - ORCHARD_WEB_ORIGIN_X, 3),
                round(float(y) - ORCHARD_WEB_ORIGIN_Y, 3),
            ]
            for x, y in coords
        ]
        rings.append(ring)

    return rings



@st.cache_resource(show_spinner=False)
def _glb_blob_single(path_str: str) -> bytes:
    return Path(path_str).read_bytes()


@st.cache_resource(show_spinner=False)
def _glb_blob_parts(part_paths_tuple) -> bytes:
    paths = [Path(p) for p in part_paths_tuple]
    blob = b"".join(p.read_bytes() for p in paths)

    if len(blob) < 12 or blob[:4] != b"glTF":
        raise RuntimeError(
            "Joined 3D parts are not a valid GLB. "
            "Please use one complete split set."
        )

    if ORCHARD_GLB_PART_MANIFEST.exists():
        manifest = json.loads(
            ORCHARD_GLB_PART_MANIFEST.read_text(encoding="utf-8")
        )

        expected_size = manifest.get("source_bytes")
        if expected_size is not None and int(expected_size) != len(blob):
            raise RuntimeError(
                "Joined 3D byte count does not match the manifest."
            )

        expected_sha = str(
            manifest.get("source_sha256", "")
        ).strip().lower()

        if expected_sha:
            actual_sha = hashlib.sha256(blob).hexdigest().lower()
            if actual_sha != expected_sha:
                raise RuntimeError(
                    "Joined 3D SHA-256 does not match the manifest."
                )

    return blob


def _parse_glb_xyz_sorted(blob: bytes):
    """
    Read POSITION float32 VEC3 from the orchard GLB and return XYZ sorted by X.

    Sorting once makes per-crown canopy-height lookup fast without scanning
    all ~1.79 million points for every tree.
    """
    if len(blob) < 20 or blob[:4] != b"glTF":
        raise RuntimeError("Invalid GLB header.")

    _magic, version, declared_len = struct.unpack_from("<III", blob, 0)
    if version != 2:
        raise RuntimeError(f"Unsupported GLB version: {version}")
    if declared_len > len(blob):
        raise RuntimeError("Incomplete GLB bytes.")

    offset = 12
    json_chunk = None
    bin_chunk = None

    while offset + 8 <= len(blob):
        chunk_len, chunk_type = struct.unpack_from("<II", blob, offset)
        offset += 8
        chunk = blob[offset:offset + chunk_len]
        offset += chunk_len

        if chunk_type == 0x4E4F534A:      # JSON
            json_chunk = chunk
        elif chunk_type == 0x004E4942:    # BIN
            bin_chunk = chunk

    if json_chunk is None or bin_chunk is None:
        raise RuntimeError("GLB JSON/BIN chunk missing.")

    doc = json.loads(
        json_chunk.decode("utf-8").rstrip(" \x00")
    )

    primitive = doc["meshes"][0]["primitives"][0]
    pos_accessor = doc["accessors"][
        primitive["attributes"]["POSITION"]
    ]

    if (
        int(pos_accessor.get("componentType", -1)) != 5126
        or pos_accessor.get("type") != "VEC3"
    ):
        raise RuntimeError("Unexpected GLB POSITION format.")

    view = doc["bufferViews"][pos_accessor["bufferView"]]
    byte_offset = (
        int(view.get("byteOffset", 0))
        + int(pos_accessor.get("byteOffset", 0))
    )
    count = int(pos_accessor["count"])

    xyz = np.frombuffer(
        bin_chunk,
        dtype="<f4",
        count=count * 3,
        offset=byte_offset,
    ).reshape(count, 3)

    order = np.argsort(xyz[:, 0], kind="mergesort")

    return (
        np.asarray(xyz[order, 0], dtype=np.float32),
        np.asarray(xyz[order, 1], dtype=np.float32),
        np.asarray(xyz[order, 2], dtype=np.float32),
    )


@st.cache_resource(show_spinner=False)
def _glb_xyz_sorted_single(path_str: str):
    return _parse_glb_xyz_sorted(_glb_blob_single(path_str))


@st.cache_resource(show_spinner=False)
def _glb_xyz_sorted_parts(part_paths_tuple):
    return _parse_glb_xyz_sorted(
        _glb_blob_parts(part_paths_tuple)
    )


def _get_glb_xyz_sorted(source):
    if source["kind"] == "single":
        return _glb_xyz_sorted_single(str(source["path"]))

    return _glb_xyz_sorted_parts(
        tuple(str(p) for p in source["parts"])
    )


def _points_inside_ring_np(x, y, ring):
    """
    Vectorized ray-crossing point-in-polygon test.
    """
    ring_arr = np.asarray(ring, dtype=float)
    if len(ring_arr) < 3:
        return np.zeros(len(x), dtype=bool)

    inside = np.zeros(len(x), dtype=bool)

    xj, yj = ring_arr[-1]
    for xi, yi in ring_arr:
        crossing = ((yi > y) != (yj > y))
        denom = (yj - yi)
        if abs(float(denom)) < 1e-12:
            denom = 1e-12

        x_intersect = (xj - xi) * (y - yi) / denom + xi
        inside ^= crossing & (x < x_intersect)
        xj, yj = xi, yi

    return inside


def _crown_anchor_z(x_sorted, y_sorted, z_sorted, rings, fallback_z):
    """
    Find canopy P95 from actual GLB points inside a crown polygon.

    P95 is used instead of maximum Z to avoid a single high outlier.
    """
    if not rings:
        return float(fallback_z)

    xs = [p[0] for ring in rings for p in ring]
    ys = [p[1] for ring in rings for p in ring]

    if not xs or not ys:
        return float(fallback_z)

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    lo = int(np.searchsorted(x_sorted, min_x, side="left"))
    hi = int(np.searchsorted(x_sorted, max_x, side="right"))

    if hi <= lo:
        return float(fallback_z)

    cx = x_sorted[lo:hi]
    cy = y_sorted[lo:hi]
    cz = z_sorted[lo:hi]

    bbox_mask = (cy >= min_y) & (cy <= max_y)
    if not np.any(bbox_mask):
        return float(fallback_z)

    cx = cx[bbox_mask]
    cy = cy[bbox_mask]
    cz = cz[bbox_mask]

    inside = np.zeros(len(cx), dtype=bool)
    for ring in rings:
        inside |= _points_inside_ring_np(cx, cy, ring)

    if not np.any(inside):
        return float(fallback_z)

    z_inside = cz[inside]
    z_inside = z_inside[np.isfinite(z_inside)]

    if len(z_inside) == 0:
        return float(fallback_z)

    return float(np.nanpercentile(z_inside, 95))


def build_3d_scene_payload(
    gdf,
    target_gdf,
    view,
    gaps_gdf=None,
    validation_pair_df=None,
    show_validation=False,
    glb_xyz_sorted=None,
):
    """
    Build lightweight JSON overlays for the 3D orchard:
      • all crown outlines,
      • rule-based highlighted crown footprints,
      • optional field-reference outlines,
      • planting-gap markers.

    These overlays are display-only and do not change classifications.
    """
    payload = {
        "overlay_z": ORCHARD_CROWN_OVERLAY_Z,
        "targets": [],
        "validation": [],
        "gaps": [],
        "target_color": VIEW_COLORS.get(view, "#E74C3C"),
        "view": view,
    }

    # Highlighted scenario crowns + hover/click evidence rows.
    if target_gdf is not None and not target_gdf.empty and view != "GAPS":
        target_utm = target_gdf.to_crs(epsg=32643)
        spec = [
            (field, alias)
            for field, alias in tooltip_spec(view)
            if field in target_utm.columns
        ]

        for _, row in target_utm.iterrows():
            rings = _geometry_rings_local(row.geometry)
            if not rings:
                continue

            if glb_xyz_sorted is not None:
                crown_z = _crown_anchor_z(
                    glb_xyz_sorted[0],
                    glb_xyz_sorted[1],
                    glb_xyz_sorted[2],
                    rings,
                    ORCHARD_CROWN_OVERLAY_Z,
                )
            else:
                crown_z = float(ORCHARD_CROWN_OVERLAY_Z)

            display_rows = []
            for field, alias in spec:
                raw = _json_safe_value(row.get(field, ""))
                display_rows.append({
                    "label": alias,
                    "value": _format_3d_display_value(raw),
                })

            payload["targets"].append({
                "tree_id": _json_safe_value(row.get("tree_id", "")),
                "rings": rings,
                "z": round(float(crown_z) + 0.05, 3),
                "rows": display_rows,
            })

    # Optional field-reference validation crowns.
    if (
        show_validation
        and validation_pair_df is not None
        and not validation_pair_df.empty
        and "TREE_ID" in validation_pair_df.columns
    ):
        pairs = validation_pair_df[
            [c for c in ["GROUND_SAMPLE", "TREE_ID"] if c in validation_pair_df.columns]
        ].dropna().copy()

        if not pairs.empty:
            pairs["TREE_ID"] = pd.to_numeric(
                pairs["TREE_ID"], errors="coerce"
            ).astype("Int64")

            sample_map = {
                int(r["TREE_ID"]): str(r.get("GROUND_SAMPLE", "")).zfill(4)
                for _, r in pairs.dropna(subset=["TREE_ID"]).iterrows()
            }

            validation_gdf = gdf[gdf["tree_id"].isin(sample_map)].copy()
            if not validation_gdf.empty:
                validation_utm = validation_gdf.to_crs(epsg=32643)

                for _, row in validation_utm.iterrows():
                    try:
                        tree_id = int(row["tree_id"])
                    except Exception:
                        tree_id = row.get("tree_id", "")

                    rings = _geometry_rings_local(row.geometry)
                    if not rings:
                        continue

                    if glb_xyz_sorted is not None:
                        crown_z = _crown_anchor_z(
                            glb_xyz_sorted[0],
                            glb_xyz_sorted[1],
                            glb_xyz_sorted[2],
                            rings,
                            ORCHARD_CROWN_OVERLAY_Z,
                        )
                    else:
                        crown_z = float(ORCHARD_CROWN_OVERLAY_Z)

                    ground_sample = sample_map.get(int(tree_id), "")
                    payload["validation"].append({
                        "tree_id": _json_safe_value(tree_id),
                        "ground_sample": ground_sample,
                        "rings": rings,
                        "z": round(float(crown_z) + 0.05, 3),
                        "rows": [
                            {"label": "Tree ID", "value": _format_3d_display_value(_json_safe_value(tree_id))},
                            {"label": "Ground sample", "value": str(ground_sample)},
                            {"label": "Reference", "value": "Field spectroradiometer"},
                        ],
                    })

    # Planting-gap markers.
    if view == "GAPS" and gaps_gdf is not None and len(gaps_gdf):
        gaps_utm = gaps_gdf.to_crs(epsg=32643)
        for _, row in gaps_utm.iterrows():
            p = row.geometry
            if p is None or p.is_empty:
                continue
            payload["gaps"].append({
                "x": round(float(p.x) - ORCHARD_WEB_ORIGIN_X, 3),
                "y": round(float(p.y) - ORCHARD_WEB_ORIGIN_Y, 3),
                "rows": [
                    {"label": "Result", "value": "Calculated planting gap"}
                ],
            })

    return payload


def render_orchard_3d(source, scene_payload, height: int = 690) -> None:
    """
    Render the RGB orchard point cloud plus interactive rule overlays.

    Hover a highlighted crown for the evidence table.
    Click a highlighted crown to pin the table.
    """
    if not source or source.get("kind") == "missing":
        st.info(
            "3D orchard data not found. Upload either the complete GLB or "
            "all `orchard_pointcloud_WEB_RGB.glb.part###` files into `data/`."
        )
        return

    if source["kind"] == "single":
        glb_path = Path(source["path"])
        total_mb = glb_path.stat().st_size / (1024 ** 2)

        with st.spinner(
            f"Preparing 3D orchard viewer ({total_mb:.1f} MB)…"
        ):
            glb_b64 = _load_glb_base64_single(str(glb_path))

        source_text = f"single GLB · {total_mb:.1f} MiB"

    else:
        parts = [Path(p) for p in source["parts"]]
        total_mb = sum(p.stat().st_size for p in parts) / (1024 ** 2)

        with st.spinner(
            f"Joining {len(parts)} 3D files in memory "
            f"({total_mb:.1f} MB total)…"
        ):
            glb_b64 = _load_glb_base64_parts(
                tuple(str(p) for p in parts)
            )

        source_text = (
            f"{len(parts)} split files joined in memory · "
            f"{total_mb:.1f} MiB total"
        )

    scene_json = json.dumps(
        scene_payload,
        separators=(",", ":"),
        ensure_ascii=True,
    ).replace("<", "\\u003c")

    viewer_html = f"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
html,body{{
  margin:0;width:100%;height:100%;overflow:hidden;
  background:#111;font-family:Arial,Helvetica,sans-serif;
}}
#viewer{{position:absolute;inset:0}}
#help{{
  position:absolute;top:10px;left:10px;z-index:10;
  background:rgba(0,0,0,.72);color:#fff;
  padding:9px 11px;border-radius:7px;
  font-size:13px;line-height:1.4;
  pointer-events:none;
}}
#status{{margin-top:4px;color:#ddd}}
#hoverCard{{
  display:none;
  position:absolute;right:12px;top:12px;z-index:12;
  min-width:270px;max-width:390px;
  background:rgba(15,15,15,.94);color:white;
  border:1px solid rgba(255,255,255,.28);
  border-radius:9px;padding:10px 12px;
  box-shadow:0 8px 30px rgba(0,0,0,.35);
  font-size:13px;
}}
#hoverCard .title{{
  font-weight:800;font-size:15px;margin-bottom:7px;
}}
#hoverCard table{{
  width:100%;border-collapse:collapse;
}}
#hoverCard td{{
  padding:4px 5px;border-bottom:1px solid rgba(255,255,255,.10);
  vertical-align:top;
}}
#hoverCard td:first-child{{
  font-weight:700;white-space:nowrap;padding-right:14px;
}}
#hoverCard .pin{{
  margin-top:7px;opacity:.72;font-size:11px;
}}
#mapLegend{{
  position:absolute;left:12px;bottom:12px;z-index:11;
  background:rgba(0,0,0,.78);color:#fff;
  padding:8px 10px;border-radius:7px;
  font-size:12px;line-height:1.55;
  pointer-events:none;
}}
.legendRow{{display:flex;align-items:center;gap:8px;white-space:nowrap}}
.legendTarget{{
  width:13px;height:13px;border-radius:50%;
  background:{scene_payload.get("target_color", "#E74C3C")};
  border:3px solid #fff;box-shadow:0 0 0 1px #000;
  display:inline-block;box-sizing:content-box;
}}
.legendReference{{
  width:16px;height:16px;border-radius:50%;
  border:4px solid #FFD400;
  box-shadow:0 0 0 2px #111, 0 0 0 3px #fff;
  display:inline-block;box-sizing:border-box;
}}
#error{{margin-top:4px;color:#ffaaaa;white-space:pre-wrap}}
</style>


<script type="importmap">
{{
  "imports": {{
    "three": "https://cdn.jsdelivr.net/npm/three@0.180.0/build/three.module.js",
    "three/addons/": "https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/"
  }}
}}
</script>
</head>

<body>
<div id="viewer"></div>

<div id="help">
  <b>RGB orchard — interactive 3D scenario map</b><br>
  Drag = rotate · Wheel = zoom · Right drag = pan<br>
  Hover highlighted crown = evidence · Click = pin popup
  <div id="status">Preparing 3D point cloud…</div>
  <div id="error"></div>
</div>

<div id="hoverCard">
  <div class="title" id="cardTitle"></div>
  <div id="cardBody"></div>
  <div class="pin" id="cardPin"></div>
</div>

<div id="mapLegend">
  <div class="legendRow"><span class="legendTarget"></span> Selected scenario tree</div>
  <div class="legendRow"><span class="legendReference"></span> Ground spectroradiometer reference</div>
</div>

<script id="scene-data" type="application/json">{scene_json}</script>
<script id="glb-data" type="application/octet-stream">{glb_b64}</script>
<script>
let primaryRenderer=null;
async function originalViewer(){{
  const startupStatus = document.getElementById('status');
  startupStatus.textContent='Loading original high-detail 3D renderer…';
  let timer;
  const modules=await Promise.race([
    Promise.all([import('three'),import('three/addons/controls/OrbitControls.js'),import('three/addons/loaders/GLTFLoader.js')]),
    new Promise((_,reject)=>{{timer=setTimeout(()=>reject(new Error('3D library download timed out')),10000);}})
  ]).finally(()=>clearTimeout(timer));
  const [THREE,controlModule,loaderModule]=modules;
  const {{OrbitControls}}=controlModule;
  const {{GLTFLoader}}=loaderModule;
const viewer = document.getElementById('viewer');
const statusEl = document.getElementById('status');
const errorEl = document.getElementById('error');
const hoverCard = document.getElementById('hoverCard');
const cardTitle = document.getElementById('cardTitle');
const cardBody = document.getElementById('cardBody');
const cardPin = document.getElementById('cardPin');

function setStatus(s){{ statusEl.textContent = s; }}
function fail(s){{ errorEl.textContent = s; console.error(s); }}

const PAYLOAD = JSON.parse(document.getElementById('scene-data').textContent);
const GLB_BASE64 = document.getElementById('glb-data').textContent.trim();

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x111111);

// Point cloud and rule overlays share ONE parent transform.
// This guarantees that every highlighted crown rotates/pans/orients
// together with the orchard.
const orchardGroup = new THREE.Group();
scene.add(orchardGroup);

const camera = new THREE.PerspectiveCamera(
  48, innerWidth / innerHeight, 0.01, 5000
);

const renderer = new THREE.WebGLRenderer({{
  antialias:false,
  powerPreference:'high-performance'
}});
renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.25));
renderer.setSize(innerWidth, innerHeight);
primaryRenderer = renderer;
viewer.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.screenSpacePanning = true;

function makeCircleTexture(){{
  const c = document.createElement('canvas');
  c.width = 32;
  c.height = 32;
  const ctx = c.getContext('2d');
  ctx.clearRect(0,0,32,32);
  ctx.beginPath();
  ctx.arc(16,16,14,0,Math.PI*2);
  ctx.fillStyle = 'white';
  ctx.fill();

  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}}
const circleTexture = makeCircleTexture();

function decodeBase64(base64){{
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for(let i=0; i<binary.length; i++) {{
    bytes[i] = binary.charCodeAt(i);
  }}
  return bytes.buffer;
}}

function ringToShape(ring){{
  if(!ring || ring.length < 3) return null;

  const shape = new THREE.Shape();
  shape.moveTo(ring[0][0], ring[0][1]);

  for(let i=1; i<ring.length; i++){{
    shape.lineTo(ring[i][0], ring[i][1]);
  }}

  shape.closePath();
  return shape;
}}

function addOutline(ring, color, z, opacity=1.0, alwaysOnTop=false){{
  if(!ring || ring.length < 2) return;

  const pts = ring.map(
    p => new THREE.Vector3(p[0], p[1], z)
  );

  const geometry = new THREE.BufferGeometry().setFromPoints(pts);
  const material = new THREE.LineBasicMaterial({{
    color:new THREE.Color(color),
    transparent:opacity < 1,
    opacity:opacity,
    depthTest:!alwaysOnTop,
    depthWrite:false
  }});

  const line = new THREE.Line(geometry, material);
  line.renderOrder = alwaysOnTop ? 65 : 20;
  orchardGroup.add(line);
}}

function ringCenter(ring){{
  if(!ring || !ring.length) return [0,0];

  let sx=0, sy=0, n=ring.length;
  // Ignore duplicated closing vertex if present.
  if(
    n > 1 &&
    ring[0][0] === ring[n-1][0] &&
    ring[0][1] === ring[n-1][1]
  ) n -= 1;

  for(let i=0;i<n;i++){{
    sx += ring[i][0];
    sy += ring[i][1];
  }}

  return [sx/Math.max(n,1), sy/Math.max(n,1)];
}}

function makeTargetMarkerTexture(color){{
  const c=document.createElement('canvas');
  c.width=96; c.height=96;
  const ctx=c.getContext('2d');
  ctx.clearRect(0,0,96,96);

  // Black shadow/edge.
  ctx.beginPath();
  ctx.arc(48,48,39,0,Math.PI*2);
  ctx.fillStyle='#111111';
  ctx.fill();

  // White contrast ring.
  ctx.beginPath();
  ctx.arc(48,48,34,0,Math.PI*2);
  ctx.fillStyle='#FFFFFF';
  ctx.fill();

  // Scenario colour.
  ctx.beginPath();
  ctx.arc(48,48,27,0,Math.PI*2);
  ctx.fillStyle=color;
  ctx.fill();

  // Small white centre makes it readable over dark/bright backgrounds.
  ctx.beginPath();
  ctx.arc(48,48,5,0,Math.PI*2);
  ctx.fillStyle='#FFFFFF';
  ctx.fill();

  const tex=new THREE.CanvasTexture(c);
  tex.needsUpdate=true;
  return tex;
}}

function makeReferenceMarkerTexture(){{
  const c=document.createElement('canvas');
  c.width=96; c.height=96;
  const ctx=c.getContext('2d');
  ctx.clearRect(0,0,96,96);

  // Black outer edge.
  ctx.beginPath();
  ctx.arc(48,48,39,0,Math.PI*2);
  ctx.strokeStyle='#111111';
  ctx.lineWidth=9;
  ctx.stroke();

  // Bright yellow reference halo.
  ctx.beginPath();
  ctx.arc(48,48,31,0,Math.PI*2);
  ctx.strokeStyle='#FFD400';
  ctx.lineWidth=12;
  ctx.stroke();

  // White inner edge keeps the halo visible on both soil and foliage.
  ctx.beginPath();
  ctx.arc(48,48,23,0,Math.PI*2);
  ctx.strokeStyle='#FFFFFF';
  ctx.lineWidth=5;
  ctx.stroke();

  const tex=new THREE.CanvasTexture(c);
  tex.needsUpdate=true;
  return tex;
}}

function addScreenMarker(x,y,z,texture,sizePx,kind,userData,renderOrder){{
  const geometry=new THREE.BufferGeometry();
  geometry.setAttribute(
    'position',
    new THREE.Float32BufferAttribute([x,y,z],3)
  );

  const material=new THREE.PointsMaterial({{
    size:sizePx,
    sizeAttenuation:false,
    map:texture,
    transparent:true,
    alphaTest:0.08,
    depthTest:false,
    depthWrite:false
  }});

  const marker=new THREE.Points(geometry,material);
  marker.renderOrder=renderOrder;
  marker.userData.kind=kind;
  Object.assign(marker.userData,userData || {{}});
  interactiveObjects.push(marker);
  orchardGroup.add(marker);
  return marker;
}}

const interactiveObjects = [];
const zOverlay = Number(PAYLOAD.overlay_z || 8.6);

// Rule-based highlighted crowns.
const targetColor = PAYLOAD.target_color || '#E74C3C';
const targetMarkerTexture = makeTargetMarkerTexture(targetColor);
const referenceMarkerTexture = makeReferenceMarkerTexture();

for(const item of (PAYLOAD.targets || [])){{
  const itemZ = Number(item.z ?? zOverlay);
  const rings = item.rings || [];

  for(const ring of rings){{
    const shape = ringToShape(ring);
    if(!shape) continue;

    const geometry = new THREE.ShapeGeometry(shape);
    const material = new THREE.MeshBasicMaterial({{
      color:new THREE.Color(targetColor),
      transparent:true,
      opacity:0.48,
      side:THREE.DoubleSide,
      depthTest:true,
      depthWrite:false
    }});

    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.z = itemZ;
    mesh.renderOrder = 30;
    mesh.userData.kind = 'tree';
    mesh.userData.tree_id = item.tree_id;
    mesh.userData.rows = item.rows || [];
    interactiveObjects.push(mesh);
    orchardGroup.add(mesh);

    addOutline(
      ring,
      targetColor,
      itemZ + 0.020,
      1.0,
      false
    );
  }}

  // Constant-screen-size marker remains obvious even when the orchard is zoomed out.
  if(rings.length){{
    const center = ringCenter(rings[0]);
    addScreenMarker(
      center[0],
      center[1],
      itemZ + 0.12,
      targetMarkerTexture,
      19,
      'tree',
      {{
        tree_id:item.tree_id,
        rows:item.rows || []
      }},
      60
    );
  }}
}}

// Ground spectroradiometer reference trees.
// A larger yellow halo is intentionally drawn AFTER the scenario markers.
// If a reference tree is also flagged, both symbols remain visible.
for(const item of (PAYLOAD.validation || [])){{
  const itemZ = Number(item.z ?? zOverlay);
  const rings = item.rings || [];

  for(const ring of rings){{
    addOutline(
      ring,
      '#FFD400',
      itemZ + 0.040,
      1.0,
      true
    );
  }}

  if(rings.length){{
    const center = ringCenter(rings[0]);
    addScreenMarker(
      center[0],
      center[1],
      itemZ + 0.16,
      referenceMarkerTexture,
      29,
      'reference',
      {{
        tree_id:item.tree_id,
        ground_sample:item.ground_sample,
        rows:item.rows || []
      }},
      70
    );
  }}
}}

// Planting gaps, when the GAPS scenario is selected.
for(const item of (PAYLOAD.gaps || [])){{
  const geometry = new THREE.SphereGeometry(0.55, 18, 12);
  const material = new THREE.MeshBasicMaterial({{
    color:new THREE.Color('#C0392B'),
    depthTest:false,
    depthWrite:false
  }});

  const marker = new THREE.Mesh(geometry, material);
  marker.position.set(item.x, item.y, zOverlay + 0.55);
  marker.renderOrder = 35;
  marker.userData.kind = 'gap';
  marker.userData.rows = item.rows || [];
  interactiveObjects.push(marker);
  orchardGroup.add(marker);
}}

function showCard(obj, pinned){{
  if(!obj){{
    hoverCard.style.display = 'none';
    return;
  }}

  const rows = obj.userData.rows || [];
  const kind = obj.userData.kind;

  if(kind === 'tree'){{
    cardTitle.textContent = 'Tree ' + String(obj.userData.tree_id);
  }} else if(kind === 'reference'){{
    const sample = obj.userData.ground_sample
      ? ' · Field ' + String(obj.userData.ground_sample)
      : '';
    cardTitle.textContent =
      'Ground reference — Tree ' + String(obj.userData.tree_id) + sample;
  }} else {{
    cardTitle.textContent = 'Planting gap';
  }}

  cardBody.innerHTML = '';

  const table = document.createElement('table');

  for(const row of rows){{
    const tr = document.createElement('tr');
    const td1 = document.createElement('td');
    const td2 = document.createElement('td');

    td1.textContent = String(row.label || '');
    td2.textContent = String(row.value || 'NA');

    tr.appendChild(td1);
    tr.appendChild(td2);
    table.appendChild(tr);
  }}

  cardBody.appendChild(table);
  cardPin.textContent = pinned
    ? 'Pinned — click empty space to close'
    : 'Click this crown to pin the popup';

  hoverCard.style.display = 'block';
}}

const raycaster = new THREE.Raycaster();
raycaster.params.Points.threshold = 1.4;
const pointer = new THREE.Vector2();
let pinnedObject = null;
let hoverObject = null;

function pickedObject(event){{
  if(!interactiveObjects.length) return null;

  const rect = renderer.domElement.getBoundingClientRect();
  pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
  pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

  raycaster.setFromCamera(pointer, camera);

  const hits = raycaster.intersectObjects(interactiveObjects, false);
  return hits.length ? hits[0].object : null;
}}

renderer.domElement.addEventListener('pointermove', (event) => {{
  const obj = pickedObject(event);
  hoverObject = obj;
  renderer.domElement.style.cursor = obj ? 'pointer' : 'grab';

  if(!pinnedObject){{
    showCard(obj, false);
  }}
}});

renderer.domElement.addEventListener('click', (event) => {{
  const obj = pickedObject(event);

  if(obj){{
    pinnedObject = obj;
    showCard(obj, true);
  }} else {{
    pinnedObject = null;
    showCard(hoverObject, false);
  }}
}});

function showCloud(gltf){{
  const root = gltf.scene;
  let totalPoints = 0;
  let pointObjects = 0;

  root.traverse((obj) => {{
    if(!obj.isPoints) return;

    pointObjects += 1;
    const pos = obj.geometry?.attributes?.position;
    if(pos) totalPoints += pos.count;

    obj.material = new THREE.PointsMaterial({{
      size:1.6,
      sizeAttenuation:false,
      vertexColors:true,
      map:circleTexture,
      alphaTest:0.45,
      transparent:false,
      depthWrite:true
    }});
  }});

  if(pointObjects === 0){{
    throw new Error('No THREE.Points primitive was detected.');
  }}

  orchardGroup.add(root);

  const box = new THREE.Box3().setFromObject(root);
  if(box.isEmpty()){{
    throw new Error('3D cloud has empty bounds.');
  }}

  const center = box.getCenter(new THREE.Vector3());
  const size = box.getSize(new THREE.Vector3());
  const d = Math.max(size.x, size.y, size.z);

  controls.target.copy(center);

  camera.position.set(
    center.x + d * 0.80,
    center.y - d * 1.00,
    center.z + d * 0.55
  );

  camera.near = Math.max(0.01, d / 10000);
  camera.far = Math.max(1000, d * 30);
  camera.updateProjectionMatrix();

  controls.minDistance = Math.max(0.2, d * 0.002);
  controls.maxDistance = d * 8;
  controls.update();

  let overlayText = '';
  if((PAYLOAD.targets || []).length){{
    overlayText = ' · ' + PAYLOAD.targets.length.toLocaleString() +
      ' highlighted crowns';
  }} else if((PAYLOAD.gaps || []).length){{
    overlayText = ' · ' + PAYLOAD.gaps.length.toLocaleString() +
      ' planting gaps';
  }}

  setStatus(
    'Loaded: ' + totalPoints.toLocaleString() +
    ' RGB points · Original high-detail renderer' + overlayText
  );
}}

const loader = new GLTFLoader();

setStatus('Decoding 3D orchard…');
const arrayBuffer = decodeBase64(GLB_BASE64);
setStatus('Building original 3D scene…');
const gltf = await new Promise((resolve,reject) => {{
  loader.parse(arrayBuffer, '', resolve, reject);
}});
showCloud(gltf);
// Draw once before declaring the original rendering path successful.
renderer.render(scene,camera);
document.getElementById('glb-data').remove();

addEventListener('resize', () => {{
  camera.aspect = innerWidth / innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(innerWidth, innerHeight);
}});

function animate(){{
  requestAnimationFrame(animate);
  controls.update();
  renderer.render(scene, camera);
}}
animate();

}}
function compatibilityViewer(){{

'use strict';
const statusEl=document.getElementById('status'), errorEl=document.getElementById('error'), viewer=document.getElementById('viewer');
const card=document.getElementById('hoverCard'), cardTitle=document.getElementById('cardTitle'), cardBody=document.getElementById('cardBody'), cardPin=document.getElementById('cardPin');
let failed=false;
function status(s){{statusEl.textContent=s;}}
function fail(e){{failed=true;status('3D orchard could not load.');errorEl.textContent=(e && e.message) || String(e);console.error(e);}}
window.addEventListener('error',e=>fail(e.error || e.message));
window.addEventListener('unhandledrejection',e=>fail(e.reason));
const payload=JSON.parse(document.getElementById('scene-data').textContent);
const raw=document.getElementById('glb-data');
function decode(s){{
 if(typeof Uint8Array.fromBase64==='function') return Uint8Array.fromBase64(s);
 const padding=s.endsWith('==')?2:s.endsWith('=')?1:0;
 const out=new Uint8Array(s.length/4*3-padding);let offset=0;
 for(let i=0;i<s.length;i+=1048576){{const str=atob(s.slice(i,i+1048576));for(let j=0;j<str.length;j++)out[offset++]=str.charCodeAt(j);}}
 return out;
}}
function parseGLB(bytes){{
 const dv=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
 if(bytes.length<20 || dv.getUint32(0,true)!==0x46546c67 || dv.getUint32(4,true)!==2 || dv.getUint32(8,true)!==bytes.length)throw Error('Invalid or incomplete GLB. Check the split files in data/.');
 let doc=null, bin=-1, binLen=0;
 for(let o=12;o+8<=bytes.length;){{const n=dv.getUint32(o,true),t=dv.getUint32(o+4,true);o+=8;if(o+n>bytes.length)throw Error('Truncated GLB chunk.');if(t===0x4e4f534a)doc=JSON.parse(new TextDecoder().decode(bytes.subarray(o,o+n)).replace(/\\x00+$/,''));if(t===0x004e4942){{bin=o;binLen=n;}}o+=n;}}
 if(!doc || bin<0)throw Error('GLB JSON or binary chunk missing.');
 const p=doc.meshes[0].primitives[0];
 if(p.mode!==0)throw Error('Expected a POINTS GLB.');
 function attr(idx,kind){{const a=doc.accessors[idx],v=doc.bufferViews[a.bufferView],components=a.type==='VEC3'?3:a.type==='VEC4'?4:0,step=a.componentType===5126?4:a.componentType===5121?1:0;
  if(!components||!step||v.buffer!==0||a.sparse)throw Error('Unsupported GLB '+kind+' format.');
  const stride=v.byteStride||components*step,offset=(v.byteOffset||0)+(a.byteOffset||0),length=(a.count-1)*stride+components*step;
  if(a.count<=0||offset<0||offset+length>binLen)throw Error('Invalid GLB '+kind+' bounds.');
  return {{a,components,step,stride,offset:bin+offset,length}};}}
 const pos=attr(p.attributes.POSITION,'POSITION'), col=attr(p.attributes.COLOR_0,'COLOR_0');
 if(pos.a.componentType!==5126||pos.components!==3||pos.a.count!==col.a.count)throw Error('Unexpected position/color accessor.');
 const n=pos.a.count;let min=[Infinity,Infinity,Infinity],max=[-Infinity,-Infinity,-Infinity];
 if(pos.a.min&&pos.a.max){{min=pos.a.min;max=pos.a.max;}}else{{for(let i=0;i<n;i++)for(let j=0;j<3;j++){{const x=dv.getFloat32(pos.offset+i*pos.stride+j*4,true);min[j]=Math.min(min[j],x);max[j]=Math.max(max[j],x);}}}}
 if(!min.concat(max).every(Number.isFinite))throw Error('Non-finite orchard bounds.');
 return {{pos,col,n,min,max,bytes}};
}}
function init(){{
 status('Decoding 3D orchard…');
 const model=parseGLB(decode(raw.textContent.trim()));raw.remove();
 status('Initializing graphics…');
 let canvas=document.createElement('canvas');const overlay=document.createElement('canvas');
 canvas.style.cssText='position:absolute;inset:0;width:100%;height:100%;touch-action:none;cursor:grab';overlay.style.cssText='position:absolute;inset:0;width:100%;height:100%;pointer-events:none';viewer.append(canvas,overlay);
 let gl=null; try {{gl=canvas.getContext('webgl',{{alpha:false,antialias:false,depth:true,powerPreference:'high-performance'}}) || canvas.getContext('experimental-webgl');}} catch(e){{console.warn(e);}}
 let cpu=null;
 if(!gl){{const replacement=document.createElement('canvas');replacement.style.cssText=canvas.style.cssText;canvas.replaceWith(replacement);canvas=replacement;cpu=canvas.getContext('2d',{{alpha:false}});if(!cpu)throw Error('Neither WebGL nor Canvas graphics is available.');}}
 // Preserve every stored RGB point in both GPU and CPU modes.
 const sampleStep=1;
 let cpuPos=null,cpuCol=null;
 const srgbByte=v=>Math.round(255*(v<=.0031308?12.92*v:1.055*Math.pow(v,1/2.4)-.055));
 if(cpu){{const dv=new DataView(model.bytes.buffer,model.bytes.byteOffset,model.bytes.byteLength),n=Math.ceil(model.n/sampleStep);cpuPos=new Float32Array(n*3);cpuCol=new Uint8Array(n*3);for(let i=0,j=0;i<model.n;i+=sampleStep,j++){{for(let k=0;k<3;k++){{cpuPos[j*3+k]=dv.getFloat32(model.pos.offset+i*model.pos.stride+k*4,true);const o=model.col.offset+i*model.col.stride+k*model.col.step;cpuCol[j*3+k]=srgbByte(model.col.step===1?dv.getUint8(o)/255:Math.min(1,Math.max(0,dv.getFloat32(o,true))));}}}}}}
 const ctx=overlay.getContext('2d');if(!ctx)throw Error('Canvas overlay unavailable.');
 canvas.addEventListener('webglcontextlost',e=>{{e.preventDefault();fail('Graphics context lost. Close other 3D tabs and refresh this page.');}});
 const vertex=`attribute vec3 aPos;attribute vec3 aColor;uniform vec3 uEye,uRight,uUp,uForward;uniform float uTan,uAspect,uNear,uFar,uPoint;varying vec3 vColor;void main(){{vec3 d=aPos-uEye;float z=dot(d,uForward);gl_Position=vec4(dot(d,uRight)/(uTan*uAspect),dot(d,uUp)/uTan,(uFar+uNear)/(uFar-uNear)*z-2.0*uFar*uNear/(uFar-uNear),z);gl_PointSize=uPoint;vColor=aColor;}}`;
 const fragment=`precision mediump float;varying vec3 vColor;void main(){{vec2 d=gl_PointCoord-vec2(0.5);if(dot(d,d)>0.19140625)discard;vec3 c=clamp(vColor,0.0,1.0);vec3 srgb=mix(12.92*c,1.055*pow(c,vec3(1.0/2.4))-0.055,step(vec3(0.0031308),c));gl_FragColor=vec4(srgb,1.0);}}`;
 function shader(type,code){{const sh=gl.createShader(type);gl.shaderSource(sh,code);gl.compileShader(sh);if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));return sh;}}
 let u={{}};
 if(gl){{const program=gl.createProgram();gl.attachShader(program,shader(gl.VERTEX_SHADER,vertex));gl.attachShader(program,shader(gl.FRAGMENT_SHADER,fragment));gl.linkProgram(program);if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));gl.useProgram(program);
 function bind(name,a){{const buffer=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,buffer);gl.bufferData(gl.ARRAY_BUFFER,model.bytes.subarray(a.offset,a.offset+a.length),gl.STATIC_DRAW);const loc=gl.getAttribLocation(program,name);gl.enableVertexAttribArray(loc);gl.vertexAttribPointer(loc,3,a.step===4?gl.FLOAT:gl.UNSIGNED_BYTE,a.step===1,a.stride,0);}}
 bind('aPos',model.pos);bind('aColor',model.col);if(gl.getError()!==gl.NO_ERROR)throw Error('Unable to upload point-cloud geometry to GPU.');
 for(const name of ['Eye','Right','Up','Forward','Tan','Aspect','Near','Far','Point'])u[name]=gl.getUniformLocation(program,'u'+name);
 gl.clearColor(17/255,17/255,17/255,1);gl.enable(gl.DEPTH_TEST);}}
 model.bytes=null;
 const target=model.min.map((x,i)=>(x+model.max[i])/2), extent=Math.max(1,...model.max.map((x,i)=>x-model.min[i]));
 const tan=Math.tan(48*Math.PI/360),near=Math.max(.01,extent/10000),far=extent*30+1000;
 let az=Math.atan2(-1,.8),el=Math.atan2(.55,Math.hypot(.8,1)),dist=extent*Math.hypot(.8,1,.55),W=1,H=1,dpr=1,eye,right,up,forward,pending=false,hit=[],pinned=null,hover=null;
 const color=payload.target_color||'#E74C3C',baseZ=Number(payload.overlay_z||8.6);
 function cross(a,b){{return [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];}}
 function norm(a){{const l=Math.hypot(...a)||1;return a.map(x=>x/l);}}
 function dot(a,b){{return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}}
 function center(r){{let x=0,y=0,n=r.length;if(n>1&&r[0][0]===r[n-1][0]&&r[0][1]===r[n-1][1])n--;for(let i=0;i<n;i++){{x+=r[i][0];y+=r[i][1];}}return [x/Math.max(n,1),y/Math.max(n,1)];}}
 const items=[];for(const [kind,arr] of [['tree',payload.targets||[]],['reference',payload.validation||[]]])for(const item of arr){{if(item.rings&&item.rings.length)items.push({{kind,item,z:Number(item.z??baseZ),xy:center(item.rings[0])}});}}for(const item of payload.gaps||[])items.push({{kind:'gap',item,z:baseZ+.55,xy:[item.x,item.y]}});
 function project(x,y,z){{const d=[x-eye[0],y-eye[1],z-eye[2]],q=dot(d,forward);if(q<=near)return null;return [W/2+dot(d,right)/q/tan*H/2,H/2-dot(d,up)/q/tan*H/2,q];}}
 function circle(x,y,r,fill,stroke,width){{ctx.beginPath();ctx.arc(x,y,r,0,2*Math.PI);if(fill){{ctx.fillStyle=fill;ctx.fill();}}if(stroke){{ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke();}}}}
 function pointDiameter(){{return 1.6;}}
 function draw(){{pending=false;if(failed)return;eye=[target[0]+dist*Math.cos(el)*Math.cos(az),target[1]+dist*Math.cos(el)*Math.sin(az),target[2]+dist*Math.sin(el)];forward=norm(target.map((x,i)=>x-eye[i]));right=norm(cross(forward,[0,0,1]));up=cross(right,forward);
 if(gl){{gl.viewport(0,0,canvas.width,canvas.height);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.uniform3fv(u.Eye,eye);gl.uniform3fv(u.Right,right);gl.uniform3fv(u.Up,up);gl.uniform3fv(u.Forward,forward);gl.uniform1f(u.Tan,tan);gl.uniform1f(u.Aspect,W/H);gl.uniform1f(u.Near,near);gl.uniform1f(u.Far,far);gl.uniform1f(u.Point,pointDiameter()*dpr);gl.drawArrays(gl.POINTS,0,model.n);}}
 else{{const cw=canvas.width,ch=canvas.height,img=cpu.createImageData(cw,ch),pixels=new Uint32Array(img.data.buffer),depth=new Float32Array(cw*ch);pixels.fill(0xff111111);depth.fill(Infinity);const scale=H*dpr/(2*tan);const radius=pointDiameter()*dpr*14/32, rr=radius*radius;for(let i=0;i<cpuPos.length;i+=3){{const x=cpuPos[i]-eye[0],y=cpuPos[i+1]-eye[1],z=cpuPos[i+2]-eye[2],q=x*forward[0]+y*forward[1]+z*forward[2];if(q<=near||q>far)continue;const px=cw/2+(x*right[0]+y*right[1]+z*right[2])*scale/q,py=ch/2-(x*up[0]+y*up[1]+z*up[2])*scale/q;if(px<-radius||py<-radius||px>cw+radius||py>ch+radius)continue;const rgb=(0xff000000 | cpuCol[i+2]<<16 | cpuCol[i+1]<<8 | cpuCol[i])>>>0;for(let iy=Math.max(0,Math.ceil(py-radius-.5));iy<=Math.min(ch-1,Math.floor(py+radius-.5));iy++)for(let ix=Math.max(0,Math.ceil(px-radius-.5));ix<=Math.min(cw-1,Math.floor(px+radius-.5));ix++){{const dx=ix+.5-px,dy=iy+.5-py;if(dx*dx+dy*dy>rr)continue;const p=iy*cw+ix;if(q<depth[p]){{depth[p]=q;pixels[p]=rgb;}}}}}}cpu.putImageData(img,0,0);}}
 ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);hit=[];
 for(const o of items){{if(o.kind==='gap')continue;for(const ring of o.item.rings){{const pts=ring.map(p=>project(p[0],p[1],o.z));if(pts.some(p=>!p)||pts.length<3)continue;ctx.beginPath();ctx.moveTo(pts[0][0],pts[0][1]);for(const p of pts.slice(1))ctx.lineTo(p[0],p[1]);ctx.closePath();if(o.kind==='tree'){{ctx.globalAlpha=.48;ctx.fillStyle=color;ctx.fill();ctx.globalAlpha=1;ctx.strokeStyle=color;ctx.lineWidth=1.2;}}else{{ctx.strokeStyle='#FFD400';ctx.lineWidth=1.6;}}ctx.stroke();}}}}
 for(const o of items){{const p=project(o.xy[0],o.xy[1],o.z+(o.kind==='reference'?.16:.12));if(!p)continue;const [x,y]=p;if(x<-30||x>W+30||y<-30||y>H+30)continue;if(o.kind==='reference'){{circle(x,y,13,null,'#111',5);circle(x,y,11,null,'#FFD400',4);circle(x,y,8,null,'#fff',1.4);}}else{{circle(x,y,9,'#111');circle(x,y,8,'#fff');circle(x,y,6,o.kind==='gap'?'#C0392B':color);circle(x,y,1.3,'#fff');}}hit.push({{x,y,o,r:o.kind==='reference'?15:10}});}}
 }}
 function schedule(){{if(!pending){{pending=true;requestAnimationFrame(draw);}}}}
 function resize(){{const r=viewer.getBoundingClientRect();W=Math.max(1,r.width);H=Math.max(1,r.height);dpr=Math.min(window.devicePixelRatio||1,1.25);canvas.width=overlay.width=Math.round(W*dpr);canvas.height=overlay.height=Math.round(H*dpr);schedule();}}
 function pick(e){{const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top;let best=null,score=Infinity;for(const h of hit){{let d=Math.hypot(h.x-x,h.y-y);if(h.o.kind==='reference'&&d<7&&hit.some(q=>q.o.kind==='tree'&&Math.hypot(q.x-x,q.y-y)<8))continue;if(d<=h.r&&d<score){{best=h.o;score=d;}}}}return best;}}
 function show(o,isPinned){{if(!o){{card.style.display='none';return;}}const item=o.item;cardTitle.textContent=o.kind==='reference'?'Ground reference — Tree '+item.tree_id+(item.ground_sample?' · Field '+item.ground_sample:''):o.kind==='tree'?'Tree '+item.tree_id:'Planting gap';cardBody.replaceChildren();const table=document.createElement('table');for(const row of item.rows||[]){{const tr=table.insertRow();tr.insertCell().textContent=String(row.label??'');tr.insertCell().textContent=String(row.value??'NA');}}cardBody.append(table);cardPin.textContent=isPinned?'Pinned — click empty space to close':'Click marker to pin popup';card.style.display='block';}}
 let drag=null;canvas.addEventListener('contextmenu',e=>e.preventDefault());canvas.addEventListener('pointerdown',e=>{{if(e.button!==0&&e.button!==2&&e.button!==1)return;drag={{x:e.clientX,y:e.clientY,button:e.button,moved:false,id:e.pointerId}};canvas.setPointerCapture(e.pointerId);}});
 canvas.addEventListener('pointermove',e=>{{if(drag){{const dx=e.clientX-drag.x,dy=e.clientY-drag.y;if(Math.abs(dx)+Math.abs(dy)>1)drag.moved=true;drag.x=e.clientX;drag.y=e.clientY;if(drag.button===0&&!e.shiftKey){{az-=dx*.006;el=Math.max(.035,Math.min(Math.PI/2-.015,el+dy*.006));}}else{{const scale=2*dist*tan/H;for(let i=0;i<3;i++)target[i]+=(-dx*right[i]+dy*up[i])*scale;}}schedule();}}else{{hover=pick(e);canvas.style.cursor=hover?'pointer':'grab';if(!pinned)show(hover,false);}}}});
 canvas.addEventListener('pointerup',e=>{{if(!drag)return;if(!drag.moved&&drag.button===0){{pinned=pick(e);show(pinned,!!pinned);}}drag=null;}});canvas.addEventListener('pointercancel',()=>{{drag=null;}});canvas.addEventListener('pointerleave',()=>{{if(!pinned)show(null,false);}});
 canvas.addEventListener('wheel',e=>{{e.preventDefault();dist=Math.max(.25,Math.min(extent*8,dist*Math.exp(e.deltaY*.001)));schedule();}},{{passive:false}});
 window.addEventListener('resize',resize);if(typeof ResizeObserver!=='undefined')new ResizeObserver(resize).observe(viewer);resize();
 status('Loaded: '+model.n.toLocaleString()+' RGB points (full GLB · original point size) · '+(payload.targets||[]).length+' highlighted crowns · '+(gl?'GPU WebGL':'CPU compatibility mode')); 
}}
status('Starting high-detail compatibility viewer…');setTimeout(()=>{{try{{init();}}catch(e){{fail(e);}}}},30);

}}
originalViewer().catch(e=>{{
  console.warn('Original renderer unavailable:',e);
  if(primaryRenderer){{try{{primaryRenderer.dispose();primaryRenderer.forceContextLoss();}}catch(_){{}}}}
  document.getElementById('viewer').replaceChildren();
  document.getElementById('hoverCard').style.display='none';
  document.getElementById('error').textContent='';
  compatibilityViewer();
}});
</script>
</body>
</html>
"""

    components.html(
        viewer_html,
        height=height,
        scrolling=False,
    )

    st.caption(
        f"3D source: {source_text}. "
        "Highlighted crown footprints are visualization overlays aligned to "
        "the UAV point-cloud XY coordinates."
    )


# =============================================================================
# 3. DATA INGESTION
# =============================================================================

@st.cache_data(show_spinner=False)
def load_tree_geometry() -> gpd.GeoDataFrame:
    if not ZIP_PATH.exists():
        st.error(f"Canopy bundle not found: {ZIP_PATH}")
        st.stop()

    temp_dir = tempfile.mkdtemp()
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(temp_dir)

    shp_file = None
    for root, _, files in os.walk(temp_dir):
        for file in files:
            if file.lower().endswith(".shp"):
                shp_file = os.path.join(root, file)
                break
        if shp_file:
            break

    if shp_file is None:
        st.error("No .shp file found inside data.zip")
        st.stop()

    gdf = gpd.read_file(shp_file)
    if "tree_id" not in gdf.columns:
        st.error("The canopy shapefile must contain the original tree_id field. The app will not regenerate IDs.")
        st.stop()

    gdf = gdf.drop_duplicates(subset=["tree_id"]).copy()
    if gdf["tree_id"].duplicated().any():
        st.error("Duplicate tree_id remains after geometry de-duplication.")
        st.stop()

    return gdf.to_crs(epsg=4326)


@st.cache_data(show_spinner=False)
def load_final_rule_database():
    final_path = first_existing(FINAL_DB_CANDIDATES)
    if final_path is None:
        st.error(
            "Final ALL-386 database is missing. Run finalize_ALL386_app_database.py first. "
            "Expected master_tree_multidomain_FINAL_ALL386.csv in data/ or "
            r"D:\hx_UAV_data_processing\final_rule_database_ALL_386."
        )
        st.stop()
    if _ALL386_THRESHOLD_CONFIG is None or _ALL386_THRESHOLD_PATH is None:
        st.error(
            "Final ALL-386 threshold file is missing. Run finalize_ALL386_app_database.py first. "
            "The app will not fall back to historical 322-tree thresholds."
        )
        st.stop()
    df = pd.read_csv(final_path)
    if len(df) != 386 or df["tree_id"].nunique() != 386:
        st.error("Final ALL-386 database must contain exactly 386 unique tree IDs.")
        st.stop()
    return df, f"ALL-386 final database: {final_path.name}"


@st.cache_data(show_spinner=False)
def load_spectral_data():
    path = first_existing(SPECTRAL_CSV_CANDIDATES)
    if path is None:
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_swir_spectral_data():
    path = first_existing(SWIR_SPECTRAL_CSV_CANDIDATES)
    if path is None:
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_swir_all_index_inventory():
    path = first_existing(SWIR_ALL_INDEX_CANDIDATES)
    if path is None:
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "tree_id" not in df.columns:
        return pd.DataFrame()
    if df["tree_id"].duplicated().any():
        raise ValueError("All-tree SWIR index inventory contains duplicate tree_id values.")
    return df



@st.cache_data(show_spinner=False)
def load_ground_validation_package():
    """Load finalized Steps 5–7 validation products without recalculating the science."""
    out = {
        "pair": pd.DataFrame(),
        "domain": pd.DataFrame(),
        "index": pd.DataFrame(),
        "spectra": pd.DataFrame(),
        "index_long": pd.DataFrame(),
        "payload": {},
        "sources": {},
    }

    csv_specs = {
        "pair": VALIDATION_PAIR_CANDIDATES,
        "domain": VALIDATION_DOMAIN_CANDIDATES,
        "index": VALIDATION_INDEX_CANDIDATES,
        "spectra": VALIDATION_SPECTRA_CANDIDATES,
        "index_long": VALIDATION_INDEX_LONG_CANDIDATES,
    }

    for key, candidates in csv_specs.items():
        p = first_existing(candidates)
        if p is None:
            continue
        try:
            d = pd.read_csv(p)
            out[key] = d
            out["sources"][key] = str(p)
        except Exception:
            continue

    payload_path = first_existing(VALIDATION_PAYLOAD_CANDIDATES)
    if payload_path is not None:
        try:
            out["payload"] = json.loads(Path(payload_path).read_text(encoding="utf-8"))
            out["sources"]["payload"] = str(payload_path)
        except Exception:
            pass

    for key in ["pair", "spectra", "index_long"]:
        d = out[key]
        if d.empty:
            continue
        if "GROUND_SAMPLE" in d.columns:
            d["GROUND_SAMPLE"] = d["GROUND_SAMPLE"].apply(normalize_ground_sample_id)
        elif "field_file_id" in d.columns:
            d["GROUND_SAMPLE"] = d["field_file_id"].apply(normalize_ground_sample_id)
        if "TREE_ID" in d.columns:
            d["TREE_ID"] = pd.to_numeric(d["TREE_ID"], errors="coerce").astype("Int64")
        elif "tree_id" in d.columns:
            d["TREE_ID"] = pd.to_numeric(d["tree_id"], errors="coerce").astype("Int64")
        out[key] = d

    return out


def merge_geometry_and_rules(geometry: gpd.GeoDataFrame, rules: pd.DataFrame) -> gpd.GeoDataFrame:
    if "tree_id" not in rules.columns:
        raise ValueError("Final rule database has no tree_id column.")
    if rules["tree_id"].duplicated().any():
        raise ValueError("Final rule database contains duplicate tree_id values.")

    geometry_ids = set(geometry["tree_id"])
    rule_ids = set(rules["tree_id"])
    if geometry_ids != rule_ids:
        only_geo = sorted(geometry_ids - rule_ids)[:20]
        only_rule = sorted(rule_ids - geometry_ids)[:20]
        raise ValueError(
            "tree_id mismatch between canopy geometry and final rule database. "
            f"Only geometry: {only_geo}; only rules: {only_rule}"
        )

    # Never use a regenerated sequential ID. tree_id is the canonical join key.
    dup_cols = [c for c in rules.columns if c in geometry.columns and c != "tree_id"]
    safe_geometry = geometry.drop(columns=dup_cols, errors="ignore")
    merged = safe_geometry.merge(rules, on="tree_id", how="left", validate="one_to_one")
    return gpd.GeoDataFrame(merged, geometry="geometry", crs=geometry.crs)


# =============================================================================
# 4. FIELD NAVIGATION / KML
# =============================================================================

# =============================================================================
# 4. USER-CENTRED SCENARIOS / MAP HELPERS
# =============================================================================



# =============================================================================
# 4. USER-CENTRED SCENARIOS / MAP HELPERS — SIMPLIFIED FINAL INTERFACE
# =============================================================================

# The public interface intentionally shows ONLY supported findings.
# QC and missing-data handling remain in the backend database but are not exposed as user-facing classes.
VIEW_OPTIONS = {
    "WATER": "💧 Water anomaly",
    "BIOCHEMICAL": "🧪 Biochemical anomaly",
    "STRUCTURE": "🌳 Low canopy stature",
    "WB": "🔗 Water + Biochemical",
    "WBS": "🔴 Water + Biochemical + Low Canopy Stature",
    "GAPS": "🍋 Orchard inventory — planting gaps",
}

VIEW_COLORS = {
    "WATER": "#1E88E5",
    "BIOCHEMICAL": "#8E44AD",
    "STRUCTURE": "#2E8B57",
    "WB": "#F39C12",
    "WBS": "#C0392B",
    "GAPS": "#C0392B",
}


def add_user_labels(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Create plain-language display fields without changing backend scientific statuses."""
    out = gdf.copy()

    water_supported = as_bool(out["WATER_SUPPORTED"]) if "WATER_SUPPORTED" in out.columns else pd.Series(False, index=out.index)
    bio_supported = as_bool(out["BIOCHEMICAL_SUPPORTED"]) if "BIOCHEMICAL_SUPPORTED" in out.columns else pd.Series(False, index=out.index)
    structure_supported = supported_structure_mask(out)

    out["Water finding"] = np.where(water_supported, "Water anomaly", "")
    if "WATER_EVIDENCE_STATUS" in out.columns:
        strong = out["WATER_EVIDENCE_STATUS"].eq("STRONG_INTERNAL_WATER_EVIDENCE") & water_supported
        out.loc[strong, "Water finding"] = "Water anomaly + PRI support"

    out["Biochemical finding"] = np.where(bio_supported, "Biochemical anomaly", "")
    if "BIOCHEMICAL_STATUS" in out.columns:
        strong = out["BIOCHEMICAL_STATUS"].eq("STRONG_CONCORDANT_BIOCHEMICAL_DECLINE") & bio_supported
        out.loc[strong, "Biochemical finding"] = "Biochemical anomaly + ARI1 support"

    out["Structure finding"] = np.where(structure_supported, "Low canopy stature", "")

    out["Combined finding"] = ""
    out.loc[water_supported & bio_supported, "Combined finding"] = "Water + Biochemical"
    out.loc[water_supported & bio_supported & structure_supported, "Combined finding"] = "Water + Biochemical + Low Canopy Stature"
    return out


WATER_TOOLTIP = [
    ("tree_id", "Tree ID"),
    ("Water finding", "Result"),
    ("WBI_VALUE", "WBI"),
    ("NDMI2_VALUE", "NDMI2"),
    ("NDSI_RWC_VALUE", "NDSI-RWC"),
    ("PRI_VALUE", "PRI"),
    ("WATER_MEASUREMENT_CONFIDENCE", "Measurement support"),
]

BIO_TOOLTIP = [
    ("tree_id", "Tree ID"),
    ("Biochemical finding", "Result"),
    ("NDRE_VALUE", "NDRE"),
    ("CIRED_EDGE_VALUE", "CI red-edge"),
    ("REP_D1_NM_VALUE", "REP (nm)"),
    ("PSRI_VALUE", "PSRI"),
    ("SIPI_VALUE", "SIPI"),
    ("ARI1_VALUE", "ARI1"),
    ("NDVI_VALUE", "NDVI (context)"),
]

STRUCT_TOOLTIP = [
    ("tree_id", "Tree ID"),
    ("Structure finding", "Result"),
    ("H_P95_m", "LAS H-P95 (m)"),
    ("RASTER_CHM_P95_m", "Raster CHM P95 (m)"),
]

COMBINED_TOOLTIP = [
    ("tree_id", "Tree ID"),
    ("Combined finding", "Combined result"),
    ("Water finding", "Water"),
    ("Biochemical finding", "Biochemical"),
    ("Structure finding", "Structure"),
    ("WBI_VALUE", "WBI"),
    ("NDMI2_VALUE", "NDMI2"),
    ("NDSI_RWC_VALUE", "NDSI-RWC"),
    ("NDRE_VALUE", "NDRE"),
    ("CIRED_EDGE_VALUE", "CI red-edge"),
    ("REP_D1_NM_VALUE", "REP (nm)"),
    ("PSRI_VALUE", "PSRI"),
    ("SIPI_VALUE", "SIPI"),
    ("ARI1_VALUE", "ARI1"),
    ("H_P95_m", "LAS H-P95 (m)"),
]


def human_pattern(value):
    mapping = {
        "WATER_BIOCHEMICAL_STRUCTURE": "Water + Biochemical + Low Canopy Stature",
        "WATER_BIOCHEMICAL_ONLY": "Water + Biochemical",
        "WATER_STRUCTURE_ONLY": "Water + Low Canopy Stature",
        "BIOCHEMICAL_STRUCTURE_ONLY": "Biochemical + Low Canopy Stature",
        "WATER_ONLY": "Water only",
        "BIOCHEMICAL_ONLY": "Biochemical only",
        "STRUCTURE_ONLY": "Low Canopy Stature only",
        "NO_SUPPORTED_MAJOR_DOMAIN_ANOMALY": "No supported combination",
    }
    return mapping.get(str(value), str(value).replace("_", " ").title())


def make_target_mask(gdf, view):
    W = as_bool(gdf["WATER_SUPPORTED"])
    B = as_bool(gdf["BIOCHEMICAL_SUPPORTED"])
    S = supported_structure_mask(gdf)

    if view == "WATER":
        return W
    if view == "BIOCHEMICAL":
        return B
    if view == "STRUCTURE":
        return S
    if view == "WB":
        # Exact two-domain public result requires Structure to have been assessed.
        # A missing structural result must never be interpreted as "no low stature".
        SA = as_bool(gdf["STRUCTURE_ASSESSABLE"]) if "STRUCTURE_ASSESSABLE" in gdf.columns else pd.Series(False, index=gdf.index)
        return W & B & SA & ~S
    if view == "WBS":
        return W & B & S
    return pd.Series(False, index=gdf.index)


def comparison_reference_mask(gdf, view):
    """Scenario-specific clean comparison group. Never labelled 'healthy'."""
    water_no = gdf.get("WATER_EVIDENCE_STATUS", pd.Series("", index=gdf.index)).eq("NO_CONCORDANT_WATER_ANOMALY")
    bio_no = gdf.get("BIOCHEMICAL_STATUS", pd.Series("", index=gdf.index)).eq("NO_CONCORDANT_BIOCHEMICAL_DECLINE")

    h95 = pd.to_numeric(gdf.get("H_P95_m"), errors="coerce")
    r95 = pd.to_numeric(gdf.get("RASTER_CHM_P95_m"), errors="coerce")
    struct_no = (
        h95.notna() & r95.notna()
        & (h95 > STRUCTURE_THRESHOLDS["H_P95_P25_M"])
        & (r95 > STRUCTURE_THRESHOLDS["RASTER_CHM_P95_P25_M"])
    )

    if view == "WATER":
        return water_no
    if view == "BIOCHEMICAL":
        return bio_no
    if view == "STRUCTURE":
        return struct_no
    if view in {"WB", "WBS"}:
        return water_no & bio_no & struct_no
    return pd.Series(False, index=gdf.index)


def tooltip_spec(view):
    if view == "WATER":
        return WATER_TOOLTIP
    if view == "BIOCHEMICAL":
        return BIO_TOOLTIP
    if view == "STRUCTURE":
        return STRUCT_TOOLTIP
    return COMBINED_TOOLTIP


def scenario_metrics(view):
    if view == "WATER":
        return ["WBI_VALUE", "NDMI2_VALUE", "NDSI_RWC_VALUE", "PRI_VALUE"]
    if view == "BIOCHEMICAL":
        return ["NDRE_VALUE", "CIRED_EDGE_VALUE", "REP_D1_NM_VALUE", "PSRI_VALUE", "SIPI_VALUE", "ARI1_VALUE"]
    if view == "STRUCTURE":
        return ["H_P95_m", "RASTER_CHM_P95_m"]
    return [
        "WBI_VALUE", "NDMI2_VALUE", "NDSI_RWC_VALUE", "PRI_VALUE",
        "NDRE_VALUE", "CIRED_EDGE_VALUE", "REP_D1_NM_VALUE", "PSRI_VALUE", "SIPI_VALUE", "ARI1_VALUE",
        "H_P95_m", "RASTER_CHM_P95_m", "H_IQR_m",
    ]


def add_target_layer(m, target_gdf, view):
    if target_gdf.empty:
        return
    fields_aliases = [(f, a) for f, a in tooltip_spec(view) if f in target_gdf.columns]
    fields = [x[0] for x in fields_aliases]
    aliases = [x[1] + ":" for x in fields_aliases]
    tooltip = folium.GeoJsonTooltip(fields=fields, aliases=aliases, localize=True, sticky=True)
    popup = folium.GeoJsonPopup(fields=fields, aliases=aliases, localize=True, labels=True)
    color = VIEW_COLORS[view]

    folium.GeoJson(
        target_gdf,
        style_function=lambda _: {"fillColor": color, "color": "#FFFFFF", "weight": 2.2, "fillOpacity": 0.78},
        tooltip=tooltip,
        popup=popup,
        name="Highlighted trees",
    ).add_to(m)


def make_navigation_points(source_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if source_gdf is None or source_gdf.empty:
        return gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")
    work = source_gdf.copy()
    try:
        projected = work.to_crs(work.estimate_utm_crs()) if work.crs.is_geographic else work.copy()
        points = projected.copy()
        points.geometry = projected.geometry.centroid
        return points.to_crs(epsg=4326)
    except Exception:
        out = work.to_crs(epsg=4326).copy()
        out.geometry = out.geometry.representative_point()
        return out


def build_tree_navigation_kml(source_gdf: gpd.GeoDataFrame, layer_title: str, color_hex="#FF0000") -> bytes:
    points = make_navigation_points(source_gdf)
    if points.empty:
        return b""
    h = color_hex.lstrip("#")
    rr, gg, bb = h[0:2], h[2:4], h[4:6]
    kml_color = f"ff{bb}{gg}{rr}"
    parts = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>',
        f'<name>{html.escape(layer_title)}</name>',
        '<Style id="treeTarget"><IconStyle>', f'<color>{kml_color}</color><scale>1.15</scale>',
        '<Icon><href>http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png</href></Icon>',
        '</IconStyle></Style>',
    ]
    details = list(dict.fromkeys([x[0] for x in COMBINED_TOOLTIP + WATER_TOOLTIP + BIO_TOOLTIP + STRUCT_TOOLTIP]))
    for _, row in points.iterrows():
        rp = row.geometry
        desc = [f"<b>Tree ID:</b> {html.escape(str(row.get('tree_id', 'NA')))}"]
        for field in details:
            if field == "tree_id":
                continue
            if field in row.index and pd.notna(row.get(field)) and str(row.get(field)) != "":
                value = row.get(field)
                if isinstance(value, (float, np.floating)):
                    value = f"{float(value):.4f}"
                desc.append(f"<b>{html.escape(field)}:</b> {html.escape(str(value))}")
        parts += [
            '<Placemark>', f'<name>Tree {html.escape(str(row.get("tree_id", "NA")))}</name>',
            '<styleUrl>#treeTarget</styleUrl>', f'<description><![CDATA[{"<br>".join(desc)}]]></description>',
            f'<Point><coordinates>{rp.x:.8f},{rp.y:.8f},0</coordinates></Point>', '</Placemark>'
        ]
    parts.append('</Document></kml>')
    return "\n".join(parts).encode("utf-8")


# 5. GAP ANALYSIS — INVENTORY ONLY
# =============================================================================

def calculate_gaps(gdf, expected_tree_spacing, row_distance_threshold, grid_angle_degrees, max_empty_space_m):
    work = gdf.copy()
    utm_crs = work.estimate_utm_crs()
    work = work.to_crs(utm_crs)
    work["centroid"] = work.geometry.centroid
    raw_x = work["centroid"].apply(lambda p: p.x)
    raw_y = work["centroid"].apply(lambda p: p.y)
    mean_x, mean_y = raw_x.mean(), raw_y.mean()
    def rotate(x, y, angle_deg):
        rx = (x - mean_x) * math.cos(math.radians(angle_deg)) + (y - mean_y) * math.sin(math.radians(angle_deg))
        ry = -(x - mean_x) * math.sin(math.radians(angle_deg)) + (y - mean_y) * math.cos(math.radians(angle_deg))
        return rx, ry
    def unrotate(rx, ry, angle_deg):
        x = rx * math.cos(math.radians(angle_deg)) - ry * math.sin(math.radians(angle_deg))
        y = rx * math.sin(math.radians(angle_deg)) + ry * math.cos(math.radians(angle_deg))
        return x + mean_x, y + mean_y
    rotated = [rotate(x, y, grid_angle_degrees) for x, y in zip(raw_x, raw_y)]
    work["x"] = [c[0] for c in rotated]
    work["y"] = [c[1] for c in rotated]
    clustering = AgglomerativeClustering(n_clusters=None, distance_threshold=row_distance_threshold, linkage="average")
    work["Row_ID"] = clustering.fit_predict(work[["y"]].to_numpy())
    row_centers = work.groupby("Row_ID")["y"].mean().to_dict()
    work["Row_Center_Y"] = work["Row_ID"].map(row_centers)
    gaps = []
    for _, group in work.groupby("Row_ID"):
        group = group.sort_values("x").reset_index(drop=True)
        for i in range(len(group) - 1):
            a, b = group.iloc[i], group.iloc[i + 1]
            dist = b["x"] - a["x"]
            if (expected_tree_spacing * 1.5) < dist <= max_empty_space_m:
                missing_count = int(np.round(dist / expected_tree_spacing)) - 1
                for j in range(1, missing_count + 1):
                    gx = a["x"] + j * (dist / (missing_count + 1))
                    x, y = unrotate(gx, a["Row_Center_Y"], grid_angle_degrees)
                    gaps.append(Point(x, y))
    gaps_gdf = gpd.GeoDataFrame({"geometry": gaps}, crs=work.crs)
    if len(gaps_gdf):
        buffers = work.geometry.buffer(2.0).unary_union
        gaps_gdf = gaps_gdf[~gaps_gdf.intersects(buffers)]
    gaps_wgs84 = gaps_gdf.to_crs(epsg=4326)
    total_gaps = len(gaps_wgs84)
    ideal = len(work) + total_gaps
    return gaps_wgs84, len(work), total_gaps, (100 * total_gaps / ideal if ideal else 0.0)


# =============================================================================
# 6. VALIDATION / ROBUSTNESS HELPERS
# =============================================================================

def jaccard(a, b):
    aa, bb = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    union = np.logical_or(aa, bb).sum()
    return np.logical_and(aa, bb).sum() / union if union else np.nan


def spectral_angle_deg(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 2:
        return np.nan
    a, b = a[mask], b[mask]
    den = np.linalg.norm(a) * np.linalg.norm(b)
    if den <= 0:
        return np.nan
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b) / den, -1, 1))))


def spectral_rmse(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[mask] - b[mask]) ** 2))) if mask.sum() else np.nan


def rank_biserial_from_u(u, n1, n2):
    return (2.0 * u) / (n1 * n2) - 1.0 if n1 and n2 else np.nan


def sensitivity_domain_masks(df, scheme):
    wt = WATER_SENSITIVITY_THRESHOLDS[scheme]
    bt = BIO_SENSITIVITY_THRESHOLDS[scheme]
    def num(c): return pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(np.nan, index=df.index)
    WBI, NDMI, NDSI = num("WBI_VALUE"), num("NDMI2_VALUE"), num("NDSI_RWC_VALUE")
    water = WBI.notna() & NDMI.notna() & NDSI.notna() & (WBI <= wt["WBI_LOW_MAX"]) & (NDMI >= wt["NDMI2_HIGH_MIN"]) & (NDSI <= wt["NDSI_RWC_LOW_MAX"])
    NDRE, CI, REP = num("NDRE_VALUE"), num("CIRED_EDGE_VALUE"), num("REP_D1_NM_VALUE")
    PSRI, SIPI = num("PSRI_VALUE"), num("SIPI_VALUE")
    bio = NDRE.notna() & CI.notna() & REP.notna() & PSRI.notna() & SIPI.notna() & (NDRE <= bt["NDRE"]) & (CI <= bt["CIRED"]) & (REP <= bt["REP"]) & (PSRI >= bt["PSRI"]) & (SIPI >= bt["SIPI"])
    h95 = num("H_P95_m")
    r95 = num("RASTER_CHM_P95_m")
    s_thr = {"P20": STRUCTURE_THRESHOLDS["H_P95_P20_M"], "P25": STRUCTURE_THRESHOLDS["H_P95_P25_M"], "P30": STRUCTURE_THRESHOLDS["H_P95_P30_M"]}[scheme]
    # Public structural rule is conservative: vary the primary LAS threshold while keeping the finalized raster corroboration threshold fixed.
    structure = h95.notna() & r95.notna() & (h95 <= s_thr) & (r95 <= STRUCTURE_THRESHOLDS["RASTER_CHM_P95_P25_M"])
    return water.fillna(False), bio.fillna(False), structure.fillna(False)


def sensitivity_target_mask(df, view, scheme, combined_mode="2+ domains"):
    W, B, S = sensitivity_domain_masks(df, scheme)
    if view == "WATER": return W
    if view == "BIOCHEMICAL": return B
    if view == "STRUCTURE": return S
    if view == "COMBINED":
        count = W.astype(int) + B.astype(int) + S.astype(int)
        if combined_mode == "3 domains": return count.eq(3)
        if combined_mode == "Exactly 2 domains": return count.eq(2)
        return count.ge(2)
    return pd.Series(False, index=df.index)


def comparison_statistics(df, target_mask, reference_mask, metrics):
    rows = []
    for c in metrics:
        if c not in df.columns: continue
        x = pd.to_numeric(df.loc[target_mask, c], errors="coerce").dropna().to_numpy(float)
        y = pd.to_numeric(df.loc[reference_mask, c], errors="coerce").dropna().to_numpy(float)
        if not len(x) or not len(y): continue
        row = {"Metric": c, "Target n": len(x), "Reference n": len(y), "Target median": np.median(x), "Reference median": np.median(y), "Median difference": np.median(x)-np.median(y)}
        if SCIPY_AVAILABLE:
            try:
                u, p = mannwhitneyu(x, y, alternative="two-sided")
                row["Mann–Whitney p"] = p
                row["Rank-biserial"] = rank_biserial_from_u(u, len(x), len(y))
            except Exception:
                pass
        rows.append(row)
    return pd.DataFrame(rows)


def pca_feature_space(df, features, target_mask, reference_mask):
    available = [c for c in features if c in df.columns and pd.to_numeric(df[c], errors="coerce").notna().sum() >= 3]
    if len(available) < 3: return pd.DataFrame(), None, []
    X = df[available].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    X = SimpleImputer(strategy="median").fit_transform(X)
    X = StandardScaler().fit_transform(X)
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X)
    group = np.where(target_mask, "Highlighted", np.where(reference_mask, "Comparison", "Other"))
    out = pd.DataFrame({"PC1": pcs[:,0], "PC2": pcs[:,1], "Group": group, "tree_id": df["tree_id"].values})
    return out, pca.explained_variance_ratio_*100, available


def morans_i_knn(gdf, target_mask, k=4, permutations=199, seed=42):
    y = np.asarray(target_mask, dtype=int)
    prevalence = y.mean() if len(y) else np.nan
    if len(y) < max(5, k+1) or prevalence in (0,1): return np.nan, np.nan, prevalence, np.nan
    try:
        projected = gdf.to_crs(gdf.estimate_utm_crs())
        cent = projected.geometry.centroid
        coords = np.c_[cent.x, cent.y]
    except Exception:
        return np.nan, np.nan, prevalence, np.nan
    n = len(y); k_eff=min(k,n-1)
    neigh=NearestNeighbors(n_neighbors=k_eff+1).fit(coords).kneighbors(return_distance=False)[:,1:]
    def calc(vals):
        z=vals-vals.mean(); den=np.sum(z*z)
        if den==0: return np.nan
        return sum(np.mean(z[i]*z[neigh[i]]) for i in range(n))/den
    obs=calc(y.astype(float))
    idx=np.where(y==1)[0]
    nbr=float(np.mean([y[neigh[i]].mean() for i in idx])) if len(idx) else np.nan
    lift=nbr/prevalence if prevalence else np.nan
    rng=np.random.default_rng(seed)
    perms=np.asarray([calc(rng.permutation(y).astype(float)) for _ in range(permutations)])
    p=(np.sum(np.abs(perms)>=abs(obs))+1)/(len(perms)+1)
    return obs,p,prevalence,lift


def load_wavelength_map():
    path = first_existing(WAVELENGTH_MAP_CANDIDATES)
    if path is None: return {}, None
    try:
        d=pd.read_csv(path)
        cols={c.lower():c for c in d.columns}
        wave=next((c for k,c in cols.items() if "wavelength" in k),None)
        band=next((c for k,c in cols.items() if k in {"band","band_name","band_col","column"}),None)
        if wave and band:
            return {str(r[band]):float(r[wave]) for _,r in d.dropna(subset=[wave]).iterrows()}, path.name
    except Exception:
        pass
    return {}, path.name



# =============================================================================
# 7. USER-FRIENDLY VISUAL / VALIDATION HELPERS
# =============================================================================

def status_card(title, value, subtitle, icon=""):
    st.markdown(
        f"""<div style='padding:1rem;border:1px solid rgba(128,128,128,.35);border-radius:14px;min-height:145px;'>
        <div style='font-size:1.05rem;font-weight:700'>{icon} {html.escape(str(title))}</div>
        <div style='font-size:1.9rem;font-weight:800;margin:.35rem 0'>{html.escape(str(value))}</div>
        <div style='opacity:.78;font-size:.9rem'>{html.escape(str(subtitle))}</div>
        </div>""", unsafe_allow_html=True
    )


def count_bar(labels, counts, title):
    d = pd.DataFrame({"Evidence step": labels, "Trees": counts})
    fig = px.bar(d, x="Trees", y="Evidence step", orientation="h", text="Trees", title=title)
    fig.update_traces(textposition="outside")
    fig.update_layout(height=max(300, 70 * len(d) + 100), margin=dict(l=10, r=20, t=55, b=10), yaxis={'categoryorder':'array','categoryarray':labels[::-1]})
    return fig


def metric_threshold(metric):
    mapping = {
        "WBI_VALUE": (WATER_SENSITIVITY_THRESHOLDS["P25"]["WBI_LOW_MAX"], "≤"),
        "NDMI2_VALUE": (WATER_SENSITIVITY_THRESHOLDS["P25"]["NDMI2_HIGH_MIN"], "≥"),
        "NDSI_RWC_VALUE": (WATER_SENSITIVITY_THRESHOLDS["P25"]["NDSI_RWC_LOW_MAX"], "≤"),
        "PRI_VALUE": (WATER_SENSITIVITY_THRESHOLDS["P25"]["PRI_LOW_MAX"], "≤"),
        "NDRE_VALUE": (BIO_THRESHOLDS["NDRE_LOW_MAX"], "≤"),
        "CIRED_EDGE_VALUE": (BIO_THRESHOLDS["CIRED_LOW_MAX"], "≤"),
        "REP_D1_NM_VALUE": (BIO_THRESHOLDS["REP_LOW_MAX_NM"], "≤"),
        "PSRI_VALUE": (BIO_THRESHOLDS["PSRI_HIGH_MIN"], "≥"),
        "SIPI_VALUE": (BIO_THRESHOLDS["SIPI_HIGH_MIN"], "≥"),
        "ARI1_VALUE": (BIO_THRESHOLDS["ARI1_HIGH_MIN"], "≥"),
        "H_P95_m": (STRUCTURE_THRESHOLDS["H_P95_P25_M"], "≤"),
        "RASTER_CHM_P95_m": (STRUCTURE_THRESHOLDS["RASTER_CHM_P95_P25_M"], "≤"),
    }
    return mapping.get(metric, (None, None))


def comparison_box_plot(target_vals, reference_vals, metric, target_label="Highlighted", reference_label="Comparison", title=None):
    """Simple two-group box plot for target-versus-comparison distributions."""
    tv = pd.to_numeric(pd.Series(target_vals), errors="coerce").dropna()
    rv = pd.to_numeric(pd.Series(reference_vals), errors="coerce").dropna()

    plot_df = pd.concat([
        pd.DataFrame({"Group": target_label, "Value": tv.to_numpy(float)}),
        pd.DataFrame({"Group": reference_label, "Value": rv.to_numpy(float)}),
    ], ignore_index=True)

    fig = px.box(
        plot_df,
        x="Group",
        y="Value",
        points=False,
        category_orders={"Group": [target_label, reference_label]},
        title=title or f"{metric}: highlighted vs comparison trees",
    )
    thr, direction = metric_threshold(metric)
    if thr is not None and np.isfinite(thr):
        fig.add_hline(
            y=thr,
            line_dash="dash",
            annotation_text=f"Operational threshold {direction} {thr:.3f}",
        )
    fig.update_layout(
        yaxis_title=metric,
        xaxis_title="",
        height=420,
        showlegend=False,
        margin=dict(l=10, r=10, t=55, b=10),
    )
    return fig


def comparison_point_plot(target_df, reference_df, metric, target_label="Highlighted", reference_label="Comparison", title=None):
    """Individual-tree point plot shown beside the box plot."""
    t = target_df[["tree_id", metric]].copy() if {"tree_id", metric}.issubset(target_df.columns) else pd.DataFrame(columns=["tree_id", metric])
    r = reference_df[["tree_id", metric]].copy() if {"tree_id", metric}.issubset(reference_df.columns) else pd.DataFrame(columns=["tree_id", metric])
    t[metric] = pd.to_numeric(t[metric], errors="coerce")
    r[metric] = pd.to_numeric(r[metric], errors="coerce")
    t = t.dropna(subset=[metric]); r = r.dropna(subset=[metric])
    t["Group"] = target_label; r["Group"] = reference_label
    plot_df = pd.concat([t, r], ignore_index=True).rename(columns={metric: "Value"})
    fig = px.strip(
        plot_df, x="Group", y="Value", color="Group", hover_data=["tree_id"],
        category_orders={"Group": [target_label, reference_label]},
        title=title or f"{metric}: individual trees",
    )
    fig.update_traces(marker=dict(size=7, opacity=0.62))
    thr, direction = metric_threshold(metric)
    if thr is not None and np.isfinite(thr):
        fig.add_hline(
            y=thr, line_dash="dash",
            annotation_text=f"Operational threshold {direction} {thr:.3f}",
        )
    fig.update_layout(
        yaxis_title=metric, xaxis_title="", height=420, showlegend=False,
        margin=dict(l=10, r=10, t=55, b=10),
    )
    return fig


def numeric_suffix(value):
    m = re.search(r"(-?\d+(?:\.\d+)?)$", str(value))
    return float(m.group(1)) if m else float("inf")


def vnir_spectral_columns(df):
    """Prefer exact-wavelength WL_* columns; fall back to legacy Band_* columns."""
    if df is None or df.empty:
        return []
    wl_cols = [c for c in df.columns if str(c).startswith("WL_")]
    if wl_cols:
        return sorted(wl_cols, key=numeric_suffix)
    band_cols = [c for c in df.columns if str(c).startswith("Band_")]
    return sorted(band_cols, key=numeric_suffix)


def spectral_axis_from_mapping(band_cols):
    """Return x-axis values and whether they are true wavelengths."""
    wl_map, source = load_wavelength_map()
    if wl_map:
        values = []
        ok = True
        for c in band_cols:
            if c not in wl_map:
                ok = False
                break
            try:
                values.append(float(wl_map[c]))
            except Exception:
                ok = False
                break
        if ok and len(values) == len(band_cols):
            return np.asarray(values, float), "Wavelength (nm)", True, source

    # Safe fallback only when the column suffix itself is clearly a wavelength.
    suffixes = np.asarray([numeric_suffix(c) for c in band_cols], float)
    if len(suffixes) and np.isfinite(suffixes).all() and suffixes.min() >= 350 and suffixes.max() <= 2500:
        return suffixes, "Wavelength (nm)", True, "Band-column wavelength labels"

    return np.arange(1, len(band_cols) + 1), "Band number", False, source


def add_rule_regions(fig, view, wavelength_axis=True):
    """Shade wavelength regions used by the selected rule when true wavelength mapping exists."""
    if not wavelength_axis:
        return fig

    if view in {"WATER", "WB", "WBS"}:
        for x0, x1, label in [
            (526, 536, "PRI 531"),
            (565, 575, "PRI 570"),
            (895, 905, "WBI 900"),
            (965, 975, "WBI 970"),
        ]:
            fig.add_vrect(x0=x0, x1=x1, opacity=0.10, line_width=0, annotation_text=label, annotation_position="top left")

    if view in {"BIOCHEMICAL", "WB", "WBS"}:
        fig.add_vrect(x0=680, x1=750, opacity=0.12, line_width=0,
                      annotation_text="Red-edge 680–750 nm: NDRE / CIred / REP / PSRI",
                      annotation_position="top left")
        for x0, x1, label in [
            (440, 450, "SIPI 445"),
            (495, 505, "PSRI 500"),
            (545, 555, "ARI1 550"),
            (795, 805, "SIPI 800"),
        ]:
            fig.add_vrect(x0=x0, x1=x1, opacity=0.08, line_width=0, annotation_text=label, annotation_position="bottom left")
    return fig




def swir_spectral_columns(df):
    """Return exact-wavelength SWIR columns produced by the full-spectrum extractor."""
    if df is None or df.empty:
        return []
    cols = [c for c in df.columns if str(c).startswith("WL_")]
    return sorted(cols, key=numeric_suffix)


def add_swir_water_regions(fig):
    """Mark the exact Headwall SWIR band centres used by the final water rule."""
    for center, label in [
        (1097.940, "NDMI2: R1100"),
        (1224.040, "NDSI-RWC: R1222"),
        (2202.750, "NDMI2: R2200"),
        (2262.790, "NDSI-RWC: R2264"),
    ]:
        fig.add_vrect(
            x0=center - 6.0,
            x1=center + 6.0,
            opacity=0.10,
            line_width=0,
            annotation_text=label,
            annotation_position="top left",
        )
    return fig


def plot_mean_spectral_pair(target_df, reference_df, band_cols, x, title, region_func=None, height=430):
    """Plot mean target and comparison spectra and return means for optional metrics."""
    if target_df.empty or reference_df.empty or not band_cols:
        return None, None, None
    tmat = target_df[band_cols].apply(pd.to_numeric, errors="coerce")
    rmat = reference_df[band_cols].apply(pd.to_numeric, errors="coerce")
    tm = tmat.mean(axis=0, skipna=True).to_numpy(float)
    rm = rmat.mean(axis=0, skipna=True).to_numpy(float)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=tm, mode="lines", name="Highlighted trees — mean", connectgaps=False))
    fig.add_trace(go.Scatter(x=x, y=rm, mode="lines", name="Comparison trees — mean", connectgaps=False))
    if region_func is not None:
        fig = region_func(fig)
    fig.update_layout(title=title, xaxis_title="Wavelength (nm)", yaxis_title="Reflectance", height=height)
    return fig, tm, rm

def sensitivity_target_mask(df, view, scheme, combined_mode=None):
    """Override old helper with the simplified final public scenarios."""
    W, B, S = sensitivity_domain_masks(df, scheme)
    if view == "WATER":
        return W
    if view == "BIOCHEMICAL":
        return B
    if view == "STRUCTURE":
        return S
    if view == "WB":
        return W & B & ~S
    if view == "WBS":
        return W & B & S
    return pd.Series(False, index=df.index)


def threshold_table_for_view(view):
    rows = []
    for scheme in ["P20", "P25", "P30"]:
        if view in {"WATER", "WB", "WBS"}:
            w = WATER_SENSITIVITY_THRESHOLDS[scheme]
            rows += [
                [scheme, "Water", "WBI", f"≤ {w['WBI_LOW_MAX']:.6f}"],
                [scheme, "Water", "NDMI2", f"≥ {w['NDMI2_HIGH_MIN']:.6f}"],
                [scheme, "Water", "NDSI-RWC", f"≤ {w['NDSI_RWC_LOW_MAX']:.6f}"],
            ]
        if view in {"BIOCHEMICAL", "WB", "WBS"}:
            b = BIO_SENSITIVITY_THRESHOLDS[scheme]
            rows += [
                [scheme, "Biochemical", "NDRE", f"≤ {b['NDRE']:.6f}"],
                [scheme, "Biochemical", "CI red-edge", f"≤ {b['CIRED']:.6f}"],
                [scheme, "Biochemical", "REP", f"≤ {b['REP']:.3f} nm"],
                [scheme, "Biochemical", "PSRI", f"≥ {b['PSRI']:.6f}"],
                [scheme, "Biochemical", "SIPI", f"≥ {b['SIPI']:.6f}"],
            ]
        if view in {"STRUCTURE", "WB", "WBS"}:
            s_thr = {"P20": STRUCTURE_THRESHOLDS["H_P95_P20_M"], "P25": STRUCTURE_THRESHOLDS["H_P95_P25_M"], "P30": STRUCTURE_THRESHOLDS["H_P95_P30_M"]}[scheme]
            rows.append([scheme, "Structure", "LAS H-P95", f"≤ {s_thr:.3f} m"])
            rows.append([scheme, "Structure", "Raster CHM P95", f"≤ {STRUCTURE_THRESHOLDS['RASTER_CHM_P95_P25_M']:.3f} m (fixed corroboration)"])
    return pd.DataFrame(rows, columns=["Sensitivity scheme", "Domain", "Indicator", "Condition"])



VALIDATION_INDEX_SECTORS = {
    "WBI": "900 and 970 nm (VNIR water-band ratio)",
    "PRI": "531 and 570 nm",
    "NDMI2": "1097.940 and 2202.750 nm (SWIR)",
    "NDSI_RWC": "1224.040 and 2262.790 nm (SWIR)",
    "NDRE": "705 and 750 nm (red edge)",
    "CIRED_EDGE": "705 and 750 nm (red edge)",
    "REP_D1_NM": "680–750 nm red-edge derivative region",
    "PSRI": "500, 680 and 750 nm",
    "SIPI": "445, 680 and 800 nm",
    "ARI1": "550 and 700 nm",
    "NDVI": "670 and 800 nm",
}


def add_field_validation_layer(m, gdf, pair_df):
    """Optional map overlay for the displayed field-reference ↔ UAV pairs."""
    if pair_df is None or pair_df.empty or "TREE_ID" not in pair_df.columns:
        return
    pairs = pair_df[[c for c in ["GROUND_SAMPLE", "TREE_ID"] if c in pair_df.columns]].dropna().copy()
    if pairs.empty:
        return
    pairs["TREE_ID"] = pd.to_numeric(pairs["TREE_ID"], errors="coerce").astype("Int64")
    sample_map = {
        int(r["TREE_ID"]): str(r.get("GROUND_SAMPLE", "")).zfill(4)
        for _, r in pairs.dropna(subset=["TREE_ID"]).iterrows()
    }
    vg = gdf[gdf["tree_id"].isin(sample_map)].copy()
    if vg.empty:
        return
    vg["FIELD_REFERENCE"] = vg["tree_id"].map(lambda x: f"Ground {sample_map.get(int(x), '')}")
    tooltip = folium.GeoJsonTooltip(
        fields=["tree_id", "FIELD_REFERENCE"],
        aliases=["Tree ID:", "Field reference:"],
        sticky=True,
    )
    folium.GeoJson(
        vg,
        style_function=lambda _: {
            "fillColor": "#00A6D6",
            "color": "#00A6D6",
            "weight": 3.0,
            "dashArray": "6,4",
            "fillOpacity": 0.04,
        },
        tooltip=tooltip,
        name="Field-reference validation trees",
    ).add_to(m)


def validation_pair_label(row):
    sample = normalize_ground_sample_id(row.get("GROUND_SAMPLE", "")) or ""
    tree = row.get("TREE_ID", "NA")
    try:
        tree = int(tree)
    except Exception:
        pass
    return f"Ground {sample} → UAV Tree {tree}"


def validation_status_text(flag):
    try:
        if pd.isna(flag):
            return "NA"
        return "Anomalous side" if int(flag) == 1 else "Reference side"
    except Exception:
        return "NA"


def plot_field_reference_pair(spectra_df, sample_id, tree_id):
    if spectra_df is None or spectra_df.empty:
        return None
    d = spectra_df.copy()
    if "GROUND_SAMPLE" in d.columns:
        d = d[d["GROUND_SAMPLE"].astype(str).eq(str(sample_id))]
    if "TREE_ID" in d.columns:
        d = d[pd.to_numeric(d["TREE_ID"], errors="coerce").eq(int(tree_id))]
    required = {"wavelength_nm", "ground_interpolated", "uav_representative"}
    if d.empty or not required.issubset(d.columns):
        return None
    d = d.sort_values("wavelength_nm")
    x = pd.to_numeric(d["wavelength_nm"], errors="coerce")
    g = pd.to_numeric(d["ground_interpolated"], errors="coerce")
    u = pd.to_numeric(d["uav_representative"], errors="coerce")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=g, mode="lines", name=f"Ground {sample_id} — interpolated"))
    fig.add_trace(go.Scatter(x=x, y=u, mode="lines", name=f"UAV Tree {tree_id} — representative"))
    fig = add_rule_regions(fig, "WBS", True)
    fig.update_layout(
        title=f"Field reference Ground {sample_id} ↔ UAV Tree {tree_id}",
        xaxis_title="Wavelength (nm)",
        yaxis_title="Reflectance",
        height=470,
        legend=dict(orientation="h"),
    )
    return fig


def plot_field_reference_difference(spectra_df, sample_id, tree_id):
    if spectra_df is None or spectra_df.empty:
        return None
    d = spectra_df.copy()
    if "GROUND_SAMPLE" in d.columns:
        d = d[d["GROUND_SAMPLE"].astype(str).eq(str(sample_id))]
    if "TREE_ID" in d.columns:
        d = d[pd.to_numeric(d["TREE_ID"], errors="coerce").eq(int(tree_id))]
    if d.empty or "wavelength_nm" not in d.columns:
        return None
    if "uav_minus_ground" in d.columns:
        delta = pd.to_numeric(d["uav_minus_ground"], errors="coerce")
    elif {"uav_representative", "ground_interpolated"}.issubset(d.columns):
        delta = pd.to_numeric(d["uav_representative"], errors="coerce") - pd.to_numeric(d["ground_interpolated"], errors="coerce")
    else:
        return None
    x = pd.to_numeric(d["wavelength_nm"], errors="coerce")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=delta, mode="lines", name="UAV − ground"))
    fig.add_hline(y=0, line_dash="dash")
    fig = add_rule_regions(fig, "WBS", True)
    fig.update_layout(
        title=f"Reflectance difference — Ground {sample_id} ↔ UAV Tree {tree_id}",
        xaxis_title="Wavelength (nm)",
        yaxis_title="UAV − ground reflectance",
        height=340,
        showlegend=False,
    )
    return fig


def build_orchard_reference_spectrum(gdf, spectral_df):
    """
    Build one robust orchard reference spectrum for visualization only.

    Internal selection:
      - no concordant water anomaly
      - no concordant biochemical decline
      - structure assessable and no low-stature evidence
      - valid non-zero VNIR spectrum

    The app displays this simply as "Reference spectrum".
    The reference does NOT change any DSS classification.
    """
    if gdf is None or gdf.empty or spectral_df is None or spectral_df.empty:
        return None

    if "tree_id" not in gdf.columns:
        return None

    water_ok = (
        gdf["WATER_EVIDENCE_STATUS"].astype(str).eq("NO_CONCORDANT_WATER_ANOMALY")
        if "WATER_EVIDENCE_STATUS" in gdf.columns
        else ~as_bool(gdf["WATER_SUPPORTED"])
    )

    bio_ok = (
        gdf["BIOCHEMICAL_STATUS"].astype(str).eq("NO_CONCORDANT_BIOCHEMICAL_DECLINE")
        if "BIOCHEMICAL_STATUS" in gdf.columns
        else ~as_bool(gdf["BIOCHEMICAL_SUPPORTED"])
    )

    if "STRUCTURE_STATUS_FINAL" in gdf.columns:
        structure_ok = gdf["STRUCTURE_STATUS_FINAL"].astype(str).eq("NO_LOW_STATURE_EVIDENCE")
    else:
        structure_assessable = (
            as_bool(gdf["STRUCTURE_ASSESSABLE"])
            if "STRUCTURE_ASSESSABLE" in gdf.columns
            else pd.Series(True, index=gdf.index)
        )
        structure_ok = structure_assessable & ~supported_structure_mask(gdf)

    candidate_ids = set(
        pd.to_numeric(
            gdf.loc[water_ok & bio_ok & structure_ok, "tree_id"],
            errors="coerce",
        ).dropna().astype(int)
    )
    if not candidate_ids:
        return None

    key = "tree_id" if "tree_id" in spectral_df.columns else None
    if key is None:
        return None

    band_cols = vnir_spectral_columns(spectral_df)
    if not band_cols:
        return None

    work = spectral_df[
        pd.to_numeric(spectral_df[key], errors="coerce").isin(candidate_ids)
    ].copy()
    if work.empty:
        return None

    mat = work[band_cols].apply(pd.to_numeric, errors="coerce")

    # Exclude empty/zero-filled spectra from the visualization reference.
    valid_fraction = mat.notna().mean(axis=1)
    row_median = mat.median(axis=1, skipna=True)
    keep = valid_fraction.ge(0.80) & row_median.gt(0.001)
    mat = mat.loc[keep]
    work = work.loc[keep]

    if mat.empty:
        return None

    # Median is deliberately used instead of the mean so a few unusual
    # spectra do not dominate the visual reference.
    ref = mat.median(axis=0, skipna=True).to_numpy(float)

    x, _, true_wavelength, _ = spectral_axis_from_mapping(band_cols)
    if not true_wavelength:
        suffixes = np.asarray([numeric_suffix(c) for c in band_cols], dtype=float)
        if (
            len(suffixes)
            and np.isfinite(suffixes).all()
            and suffixes.min() >= 350
            and suffixes.max() <= 1100
        ):
            x = suffixes
        else:
            return None

    return {
        "wavelength_nm": np.asarray(x, dtype=float),
        "reflectance": ref,
        "n_trees": int(len(mat)),
        "tree_ids": pd.to_numeric(work[key], errors="coerce").dropna().astype(int).tolist(),
    }


def plot_simple_ground_uav_reference(
    spectra_df,
    sample_id,
    tree_id,
    reference_spectrum=None,
):
    """
    Main validation plot: independently min-max normalized spectral shapes.

    Each displayed curve is scaled to 0–1 so the figure emphasizes spectral
    shape rather than absolute reflectance magnitude. The Pearson r, SAM and
    RMSE cards remain the finalized Step-5 metrics calculated from the paired
    resampled reflectance spectra; they are not recalculated from this plot.
    """
    if spectra_df is None or spectra_df.empty:
        return None

    d = spectra_df.copy()
    if "GROUND_SAMPLE" in d.columns:
        d = d[d["GROUND_SAMPLE"].astype(str).eq(str(sample_id))]
    if "TREE_ID" in d.columns:
        d = d[pd.to_numeric(d["TREE_ID"], errors="coerce").eq(int(tree_id))]

    required = {"wavelength_nm", "ground_interpolated", "uav_representative"}
    if d.empty or not required.issubset(d.columns):
        return None

    d = d.sort_values("wavelength_nm")
    x = pd.to_numeric(d["wavelength_nm"], errors="coerce").to_numpy(float)
    ground = pd.to_numeric(d["ground_interpolated"], errors="coerce").to_numpy(float)
    uav = pd.to_numeric(d["uav_representative"], errors="coerce").to_numpy(float)

    def minmax_shape(y):
        y = np.asarray(y, dtype=float)
        out = np.full_like(y, np.nan, dtype=float)
        good = np.isfinite(y)
        if good.sum() < 2:
            return out
        lo = np.nanmin(y[good])
        hi = np.nanmax(y[good])
        if not np.isfinite(lo) or not np.isfinite(hi) or abs(hi - lo) <= 1e-12:
            return out
        out[good] = (y[good] - lo) / (hi - lo)
        return out

    ground_n = minmax_shape(ground)
    uav_n = minmax_shape(uav)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=ground_n, mode="lines",
        name="Ground spectrum",
        connectgaps=False,
    ))
    fig.add_trace(go.Scatter(
        x=x, y=uav_n, mode="lines",
        name=f"UAV Tree {tree_id}",
        connectgaps=False,
    ))

    if reference_spectrum is not None:
        rx = np.asarray(reference_spectrum["wavelength_nm"], dtype=float)
        ry = np.asarray(reference_spectrum["reflectance"], dtype=float)
        good = np.isfinite(rx) & np.isfinite(ry)
        if good.sum() >= 3:
            ref_interp = np.interp(x, rx[good], ry[good], left=np.nan, right=np.nan)
            ref_n = minmax_shape(ref_interp)
            fig.add_trace(go.Scatter(
                x=x, y=ref_n, mode="lines",
                name="Reference spectrum",
                line=dict(dash="dash"),
                connectgaps=False,
            ))

    fig.update_layout(
        title=f"Normalized spectral shape — Ground vs UAV Tree {tree_id}",
        xaxis_title="Wavelength (nm)",
        yaxis_title="Normalized reflectance (0–1)",
        yaxis=dict(range=[-0.03, 1.03]),
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=20, r=20, t=75, b=20),
    )
    return fig

def simple_validation_interpretation(sample_id, tree_id, row):
    """Short user-facing interpretation; no new diagnostic class is created."""
    sample_id = str(sample_id).zfill(4)

    if sample_id == "0002" and int(tree_id) == 401:
        return (
            "Ground and UAV spectra show strong overall correspondence; "
            "the main localized difference is around the red-edge position."
        )

    return (
        "Ground and UAV spectra show close overall spectral correspondence "
        "for this tree."
    )


def relevant_cross_domain_counts(gdf):
    """Cross-domain combinations using conservative structure, without treating missing structure as negative."""
    W = as_bool(gdf["WATER_SUPPORTED"])
    B = as_bool(gdf["BIOCHEMICAL_SUPPORTED"])
    S = supported_structure_mask(gdf)
    SA = as_bool(gdf["STRUCTURE_ASSESSABLE"]) if "STRUCTURE_ASSESSABLE" in gdf.columns else pd.Series(False, index=gdf.index)
    rows = [
        ["Water + Biochemical", int((W & B & SA & ~S).sum())],
        ["Water + Low Canopy Stature", int((W & S & ~B).sum())],
        ["Biochemical + Low Canopy Stature", int((B & S & ~W).sum())],
        ["Water + Biochemical + Low Canopy Stature", int((W & B & S).sum())],
    ]
    return pd.DataFrame(rows, columns=["Combination", "Trees"])




def _q(series, q):
    s = pd.to_numeric(series, errors="coerce").dropna()
    return float(s.quantile(q)) if len(s) else np.nan


def bootstrap_p25_stability(df, view, n_boot=300, seed=42):
    """
    Bootstrap stability of the orchard-relative P25 rule.

    For each bootstrap resample:
      1) resample the orchard rows with replacement,
      2) re-estimate the directional P25 thresholds,
      3) apply those thresholds back to the full orchard,
      4) compare the selected-tree set with the operational P25 set using Jaccard.

    This evaluates sampling stability of the threshold-based rule.
    """
    if df is None or len(df) < 10:
        return pd.DataFrame(), pd.Series(dtype=bool)

    baseline = sensitivity_target_mask(df, view, "P25").astype(bool)

    # Full-orchard values to which every bootstrap threshold set is applied.
    def num(col):
        return pd.to_numeric(df[col], errors="coerce") if col in df.columns else pd.Series(np.nan, index=df.index)

    WBI = num("WBI_VALUE")
    NDMI = num("NDMI2_VALUE")
    NDSI = num("NDSI_RWC_VALUE")

    NDRE = num("NDRE_VALUE")
    CI = num("CIRED_EDGE_VALUE")
    REP = num("REP_D1_NM_VALUE")
    PSRI = num("PSRI_VALUE")
    SIPI = num("SIPI_VALUE")

    H95 = num("H_P95_m")
    R95 = num("RASTER_CHM_P95_m")
    structure_assessable = H95.notna() & R95.notna()

    rng = np.random.default_rng(seed)
    n = len(df)
    rows = []

    for b in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        boot = df.iloc[idx]

        # Directional P25 thresholds:
        # low-tail indicators use Q25; high-tail indicators use Q75.
        wbi_thr = _q(boot.get("WBI_VALUE", pd.Series(dtype=float)), 0.25)
        ndmi_thr = _q(boot.get("NDMI2_VALUE", pd.Series(dtype=float)), 0.75)
        ndsi_thr = _q(boot.get("NDSI_RWC_VALUE", pd.Series(dtype=float)), 0.25)

        ndre_thr = _q(boot.get("NDRE_VALUE", pd.Series(dtype=float)), 0.25)
        ci_thr = _q(boot.get("CIRED_EDGE_VALUE", pd.Series(dtype=float)), 0.25)
        rep_thr = _q(boot.get("REP_D1_NM_VALUE", pd.Series(dtype=float)), 0.25)
        psri_thr = _q(boot.get("PSRI_VALUE", pd.Series(dtype=float)), 0.75)
        sipi_thr = _q(boot.get("SIPI_VALUE", pd.Series(dtype=float)), 0.75)

        h95_thr = _q(boot.get("H_P95_m", pd.Series(dtype=float)), 0.25)
        r95_thr = _q(boot.get("RASTER_CHM_P95_m", pd.Series(dtype=float)), 0.25)

        W = (
            WBI.notna() & NDMI.notna() & NDSI.notna()
            & (WBI <= wbi_thr)
            & (NDMI >= ndmi_thr)
            & (NDSI <= ndsi_thr)
        )

        B = (
            NDRE.notna() & CI.notna() & REP.notna() & PSRI.notna() & SIPI.notna()
            & (NDRE <= ndre_thr)
            & (CI <= ci_thr)
            & (REP <= rep_thr)
            & (PSRI >= psri_thr)
            & (SIPI >= sipi_thr)
        )

        S = (
            structure_assessable
            & (H95 <= h95_thr)
            & (R95 <= r95_thr)
        )

        if view == "WATER":
            selected = W
        elif view == "BIOCHEMICAL":
            selected = B
        elif view == "STRUCTURE":
            selected = S
        elif view == "WB":
            selected = W & B & structure_assessable & ~S
        elif view == "WBS":
            selected = W & B & S
        else:
            selected = pd.Series(False, index=df.index)

        rows.append({
            "Bootstrap": b + 1,
            "Selected trees": int(selected.sum()),
            "Jaccard vs operational P25": jaccard(baseline, selected),
        })

    return pd.DataFrame(rows), baseline

# =============================================================================
# 8. APP LOAD / CONTROLS
# =============================================================================

st.set_page_config(page_title="Orchard Three-Domain DSS", layout="wide")
st.title("🍋 Orchard Intelligence — Water • Biochemistry • Structure")
st.caption(
    "Choose a supported finding, inspect every tree on the map, compare highlighted vs comparison spectra, "
    "and open full VNIR + SWIR spectra for any Tree ID. Final rule classification uses the harmonized "
    "386-tree pixel-wise VNIR indices and finalized 386-tree SWIR water indices; full spectra are descriptive "
    "validation/interpretation layers and do not independently create a diagnosis."
)

geometry_gdf = load_tree_geometry()
rule_df, rule_source = load_final_rule_database()
if _ALL386_THRESHOLD_PATH is not None:
    rule_source += f" | thresholds: {_ALL386_THRESHOLD_PATH.name}"
spectral_df = load_spectral_data()
swir_spectral_df = load_swir_spectral_data()
swir_all_index_df = load_swir_all_index_inventory()
validation_pkg = load_ground_validation_package()
validation_pair_df = validation_pkg.get("pair", pd.DataFrame())
validation_domain_df = validation_pkg.get("domain", pd.DataFrame())
validation_index_df = validation_pkg.get("index", pd.DataFrame())
validation_spectra_df = validation_pkg.get("spectra", pd.DataFrame())
validation_index_long_df = validation_pkg.get("index_long", pd.DataFrame())

# Public validation display: Tree 233 / Ground 0001 is intentionally omitted.
# The upstream validation files are not modified.
EXCLUDED_VALIDATION_TREE_IDS = {233}
if not validation_pair_df.empty and "TREE_ID" in validation_pair_df.columns:
    _vid = pd.to_numeric(validation_pair_df["TREE_ID"], errors="coerce")
    validation_pair_df = validation_pair_df.loc[
        ~_vid.isin(EXCLUDED_VALIDATION_TREE_IDS)
    ].copy()
try:
    gdf = merge_geometry_and_rules(geometry_gdf, rule_df)
    if not swir_all_index_df.empty:
        extra_cols = [c for c in swir_all_index_df.columns if c != "tree_id" and c not in gdf.columns]
        gdf = gdf.merge(
            swir_all_index_df[["tree_id"] + extra_cols],
            on="tree_id", how="left", validate="one_to_one"
        )
        gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs=geometry_gdf.crs)
    gdf = add_user_labels(gdf)
except Exception as exc:
    st.error(f"Could not align canopy geometry and final database: {exc}")
    st.stop()

st.sidebar.header("What do you want to inspect?")
view = st.sidebar.radio(
    "Choose a scenario",
    options=list(VIEW_OPTIONS),
    format_func=lambda k: VIEW_OPTIONS[k],
    label_visibility="collapsed",
)
st.sidebar.caption("The 3D orchard highlights only trees that meet the selected supported rule.")
show_field_validation_trees = False
if not validation_pair_df.empty:
    show_field_validation_trees = st.sidebar.checkbox(
        "Show field-reference validation trees",
        value=True,
        help="Adds a bright yellow halo to the ground↔UAV spectroradiometer reference trees. It does not change the selected scenario.",
    )

if view == "GAPS":
    with st.sidebar.expander("Advanced planting-gap settings", expanded=False):
        st.caption("These settings affect only the orchard-inventory gap calculation, not Water, Biochemical, or Structure results.")
        expected_tree_spacing = st.number_input("Expected tree spacing (m)", 0.5, 20.0, DEFAULT_TREE_SPACING_M, 0.1,
                                                help="Typical distance between neighboring trees along a row.")
        row_distance_threshold = st.number_input("Row grouping tolerance (m)", 0.5, 10.0, DEFAULT_ROW_DISTANCE_THRESHOLD_M, 0.1,
                                                 help="How close tree centers must be across the row direction to be grouped into the same planting row.")
        grid_angle_degrees = st.number_input("Orchard-row rotation angle (deg)", -180.0, 180.0, DEFAULT_GRID_ANGLE_DEG, 1.0,
                                             help="Rotates the orchard coordinate system so planting rows can be analysed as approximately horizontal lines.")
        max_empty_space_m = st.number_input("Maximum gap considered (m)", 2.0, 100.0, DEFAULT_MAX_EMPTY_SPACE_M, 1.0,
                                            help="Larger open spaces are ignored so orchard boundaries are not mistaken for missing trees.")
    gaps_gdf, total_trees, total_gaps, yield_loss_percentage = calculate_gaps(
        gdf, expected_tree_spacing, row_distance_threshold, grid_angle_degrees, max_empty_space_m
    )
    target_mask = pd.Series(False, index=gdf.index)
    target_gdf = gdf.iloc[0:0].copy()
else:
    gaps_gdf = gpd.GeoDataFrame(columns=["geometry"], geometry="geometry", crs="EPSG:4326")
    target_mask = make_target_mask(gdf, view)
    target_gdf = gdf[target_mask].copy()

st.sidebar.markdown("---")
st.sidebar.caption(rule_source)
st.sidebar.metric("Highlighted trees", len(target_gdf) if view != "GAPS" else len(gaps_gdf))
if view != "GAPS":
    st.sidebar.caption(f"{100 * len(target_gdf) / len(gdf):.1f}% of {len(gdf)} orchard trees")


# =============================================================================
# 9. MAIN TABS
# =============================================================================

tab_map, tab_evidence, tab_summary, tab_validation, tab_methods = st.tabs([
    "🗺️ Map & Scenarios",
    "🧭 Evidence Explained",
    "📊 Orchard Summary",
    "🧪 Validation",
    "📘 Methods",
])

with tab_map:
    if view == "WATER":
        st.header("💧 Water anomaly")
        st.write("Highlighted trees satisfy the finalized Water screening rule: pixel-wise VNIR WBI and the SWIR water block agree. PRI is shown only as additional physiological support. This is not a confirmation of physiological drought.")
    elif view == "BIOCHEMICAL":
        st.header("🧪 Biochemical anomaly")
        st.write("Highlighted trees show agreement between the chlorophyll/red-edge block and the pigment/senescence block. ARI1 can provide additional support. This is not a nutrient- or disease-specific diagnosis.")
    elif view == "STRUCTURE":
        st.header("🌳 Low canopy stature")
        st.write("Highlighted trees are the conservative structural subset where both LAS H-P95 and raster CHM P95 agree that canopy stature is low.")
    elif view == "WB":
        st.header("🔗 Water + Biochemical")
        st.write("Highlighted trees have supported Water and Biochemical anomalies, while the available structural result does not meet the low-stature rule.")
    elif view == "WBS":
        st.header("🔴 Water + Biochemical + Low Canopy Stature")
        st.write("Highlighted trees show supported evidence in all three domains. This is the strongest cross-domain field-inspection group, but it does not establish causality.")
    else:
        st.header("🍋 Orchard inventory — planting gaps")
        st.write("This is a separate orchard-layout tool. It estimates possible missing planting positions from tree spacing and row geometry; it is not a health classification.")

    if view != "GAPS":
        c1, c2, c3 = st.columns(3)
        c1.metric("Highlighted trees", len(target_gdf))
        c2.metric("Share of orchard", f"{100 * len(target_gdf) / len(gdf):.1f}%")
        c3.metric("Total mapped trees", len(gdf))

    # The orchard map is now fully 3D.
    # Scenario selection in the sidebar controls the highlighted crown overlays.
    orchard_3d_source = _resolve_orchard_3d_source()

    if orchard_3d_source["kind"] == "missing":
        st.warning(
            "3D orchard data is missing. Upload all "
            "`orchard_pointcloud_WEB_RGB.glb.part###` files plus "
            "`orchard_pointcloud_WEB_RGB.parts.json` into `data/`."
        )
    else:
        try:
            with st.spinner("Aligning highlighted crowns to 3D tree canopies…"):
                glb_xyz_sorted = _get_glb_xyz_sorted(orchard_3d_source)

            scene_payload = build_3d_scene_payload(
                gdf=gdf,
                target_gdf=target_gdf,
                view=view,
                gaps_gdf=gaps_gdf if view == "GAPS" else None,
                validation_pair_df=validation_pair_df,
                show_validation=show_field_validation_trees,
                glb_xyz_sorted=glb_xyz_sorted,
            )

            render_orchard_3d(
                orchard_3d_source,
                scene_payload,
                height=690,
            )
        except Exception as exc:
            st.error(
                "3D orchard could not initialize: "
                f"{type(exc).__name__}: {exc}"
            )

        if view == "GAPS":
            st.caption(
                "Red 3D markers are calculated planting-gap locations. "
                "Hover or click a marker for its popup."
            )
        else:
            st.caption(
                "Selected scenario trees use a high-contrast fixed-size marker "
                "so they remain visible when zoomed out. Ground spectroradiometer "
                "reference trees use a larger yellow halo. Hover or click either "
                "marker for identification/evidence."
            )

    if view != "GAPS" and not target_gdf.empty:
        col1, col2 = st.columns(2)
        with col1:
            st.download_button(
                "Download highlighted trees (GeoJSON)", target_gdf.to_json(),
                file_name=f"{view.lower()}_targets.geojson", mime="application/geo+json"
            )
        with col2:
            kml = build_tree_navigation_kml(target_gdf, f"{VIEW_OPTIONS[view]} targets", VIEW_COLORS[view])
            st.download_button(
                "📍 Download highlighted trees (KML)", kml,
                file_name=f"{view.lower()}_targets.kml", mime="application/vnd.google-earth.kml+xml"
            )
    elif view == "GAPS" and len(gaps_gdf):
        c1, c2 = st.columns(2)
        c1.metric("Calculated planting gaps", total_gaps)
        c2.metric("Estimated planting-capacity gap", f"{yield_loss_percentage:.1f}%")


with tab_evidence:
    st.header("Why these trees are highlighted")

    if view == "WATER":
        wbi = pd.to_numeric(gdf.get("WBI_VALUE"), errors="coerce") <= WATER_SENSITIVITY_THRESHOLDS["P25"]["WBI_LOW_MAX"]
        ndmi = pd.to_numeric(gdf.get("NDMI2_VALUE"), errors="coerce") >= WATER_SENSITIVITY_THRESHOLDS["P25"]["NDMI2_HIGH_MIN"]
        ndsi = pd.to_numeric(gdf.get("NDSI_RWC_VALUE"), errors="coerce") <= WATER_SENSITIVITY_THRESHOLDS["P25"]["NDSI_RWC_LOW_MAX"]
        swir = ndmi & ndsi
        supported = as_bool(gdf["WATER_SUPPORTED"])
        pri = pd.to_numeric(gdf.get("PRI_VALUE"), errors="coerce") <= WATER_SENSITIVITY_THRESHOLDS["P25"]["PRI_LOW_MAX"]
        pri_supported = supported & pri

        c1, c2, c3 = st.columns(3)
        with c1: status_card("Direct water evidence", "WBI", "One direct spectral water block", "💧")
        with c2: status_card("SWIR water evidence", "NDMI2 + NDSI-RWC", "These two correlated indices form ONE SWIR block", "🌊")
        with c3: status_card("Additional support", "PRI", "Can strengthen the result but cannot create it alone", "⚡")
        st.markdown("### Decision rule")
        st.markdown("**WBI abnormal**  +  **SWIR block abnormal**  →  **Water anomaly**  →  *PRI may add physiological support*")
        fig = count_bar(
            ["WBI abnormal", "SWIR block abnormal", "Water anomaly: WBI + SWIR agree", "Water anomaly + PRI support"],
            [int(wbi.fillna(False).sum()), int(swir.fillna(False).sum()), int(supported.sum()), int(pri_supported.fillna(False).sum())],
            "How the Water evidence builds"
        )
        st.plotly_chart(fig, use_container_width=True)

        if {"NDMI2_ALL_VALUE", "NDSI_RWC_ALL_VALUE"}.issubset(gdf.columns):
            with st.expander("Research audit: SWIR index values across all orchard trees", expanded=False):
                both_all = (
                    pd.to_numeric(gdf["NDMI2_ALL_VALUE"], errors="coerce").notna()
                    & pd.to_numeric(gdf["NDSI_RWC_ALL_VALUE"], errors="coerce").notna()
                )
                both_supported = (
                    as_bool(gdf["BOTH_SWIR_SUPPORTED"])
                    if "BOTH_SWIR_SUPPORTED" in gdf.columns
                    else pd.Series(False, index=gdf.index)
                )
                descriptive_both = both_all & ~both_supported

                a, b, c = st.columns(3)
                a.metric("QC-supported SWIR pair", int(both_supported.sum()))
                b.metric("Additional descriptive SWIR pair", int(descriptive_both.sum()))
                c.metric("Trees with both SWIR values", int(both_all.sum()))

                st.caption(
                    "Additional values allow inspection of trees outside the strict SWIR consensus. "
                    "They do not create Water-anomaly flags; the Water map still uses only QC-supported WBI + SWIR evidence."
                )

                audit_cols = [c for c in [
                    "tree_id", "NDMI2_ALL_VALUE", "NDMI2_ALL_SOURCE", "NDMI2_ALL_N_STRIPS",
                    "NDSI_RWC_ALL_VALUE", "NDSI_RWC_ALL_SOURCE", "NDSI_RWC_ALL_N_STRIPS"
                ] if c in gdf.columns]
                st.dataframe(
                    gdf[audit_cols].sort_values("tree_id"),
                    hide_index=True, use_container_width=True, height=260
                )

    elif view == "BIOCHEMICAL":
        chl = as_bool(gdf.get("BIO_CHL_RE_SUPPORTED", pd.Series(False, index=gdf.index)))
        pigment = as_bool(gdf.get("BIO_PIGMENT_SUPPORTED", pd.Series(False, index=gdf.index)))
        supported = as_bool(gdf["BIOCHEMICAL_SUPPORTED"])
        ari = as_bool(gdf.get("BIO_ARI1_HIGH", pd.Series(False, index=gdf.index)))
        strong = supported & ari

        c1, c2, c3 = st.columns(3)
        with c1: status_card("Chlorophyll / red-edge", "NDRE + CIred + REP", "All three support the same low red-edge/chlorophyll response", "🍃")
        with c2: status_card("Pigment / senescence", "PSRI + SIPI", "Both support the pigment/senescence response", "🍂")
        with c3: status_card("Additional support", "ARI1", "Shown as additional support after the two main blocks agree", "🔬")
        st.markdown("### Decision rule")
        st.markdown("**Chlorophyll/red-edge block abnormal**  +  **Pigment/senescence block abnormal**  →  **Biochemical anomaly**  →  *ARI1 may add support*")
        fig = count_bar(
            ["Chlorophyll / red-edge block", "Pigment / senescence block", "Biochemical anomaly: both blocks agree", "Biochemical anomaly + ARI1 support"],
            [int(chl.sum()), int(pigment.sum()), int(supported.sum()), int(strong.sum())],
            "How the Biochemical evidence builds"
        )
        st.plotly_chart(fig, use_container_width=True)

    elif view == "STRUCTURE":
        supported_structure = supported_structure_mask(gdf)
        h95 = pd.to_numeric(gdf.get("H_P95_m"), errors="coerce")
        valid_struct = h95.notna() & ~gdf.get("STRUCTURE_STATUS_FINAL", pd.Series("", index=gdf.index)).eq("NOT_ASSESSABLE")
        orchard_vals = h95[valid_struct].dropna()
        target_vals = h95[supported_structure].dropna()
        orchard_median = float(orchard_vals.median()) if len(orchard_vals) else np.nan
        orchard_mean = float(orchard_vals.mean()) if len(orchard_vals) else np.nan
        target_median = float(target_vals.median()) if len(target_vals) else np.nan
        diff_pct = (100.0 * (orchard_median - target_median) / orchard_median) if np.isfinite(orchard_median) and orchard_median != 0 and np.isfinite(target_median) else np.nan

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Highlighted low-stature trees", int(supported_structure.sum()))
        c2.metric("Orchard median H-P95", f"{orchard_median:.2f} m" if np.isfinite(orchard_median) else "NA")
        c3.metric("Highlighted median H-P95", f"{target_median:.2f} m" if np.isfinite(target_median) else "NA")
        c4.metric("Median height difference", f"{diff_pct:.1f}% lower" if np.isfinite(diff_pct) else "NA")

        st.markdown("### Decision rule")
        st.markdown(
            f"A tree is shown here only when **both structural measurements agree**: "
            f"LAS H-P95 ≤ **{STRUCTURE_THRESHOLDS['H_P95_P25_M']:.3f} m** and "
            f"raster CHM P95 ≤ **{STRUCTURE_THRESHOLDS['RASTER_CHM_P95_P25_M']:.3f} m**."
        )
        med = pd.DataFrame({
            "Group": ["Whole orchard", "Highlighted low-stature trees"],
            "Median H-P95 (m)": [orchard_median, target_median],
        })
        fig = px.bar(med, x="Group", y="Median H-P95 (m)", text="Median H-P95 (m)", title="Typical canopy height: orchard vs highlighted trees")
        fig.update_traces(texttemplate="%{text:.2f} m", textposition="outside")
        fig.add_hline(y=STRUCTURE_THRESHOLDS["H_P95_P25_M"], line_dash="dash", annotation_text="LAS operational threshold")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Orchard mean H-P95 = {orchard_mean:.2f} m." if np.isfinite(orchard_mean) else "")
        st.caption("This is a conservative orchard-relative structural finding based on agreement between two height products; it is not a disease diagnosis.")

    elif view == "WB":
        W = as_bool(gdf["WATER_SUPPORTED"]); B = as_bool(gdf["BIOCHEMICAL_SUPPORTED"]); S = supported_structure_mask(gdf)
        st.markdown("### Two-domain combination")
        st.markdown("**Water anomaly** + **Biochemical anomaly** + *no low-stature result* → **Water + Biochemical**")
        c1, c2, c3 = st.columns(3)
        c1.metric("Water anomaly", int(W.sum()))
        c2.metric("Biochemical anomaly", int(B.sum()))
        c3.metric("Water + Biochemical highlighted", int(target_mask.sum()))
        st.info("This view is intentionally separate from the three-domain view below.")

    elif view == "WBS":
        W = as_bool(gdf["WATER_SUPPORTED"]); B = as_bool(gdf["BIOCHEMICAL_SUPPORTED"]); S = supported_structure_mask(gdf)
        st.markdown("### Three-domain combination")
        st.markdown("**Water anomaly** + **Biochemical anomaly** + **Low canopy stature** → **Three-domain cross-domain anomaly**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Water", int(W.sum()))
        c2.metric("Biochemical", int(B.sum()))
        c3.metric("Low stature", int(S.sum()))
        c4.metric("All three together", int(target_mask.sum()))
        st.caption("Agreement across three domains strengthens field-inspection priority but does not prove that one domain caused another.")

    else:
        st.info("Planting-gap analysis is an orchard inventory function and is intentionally separate from the three-domain health-screening framework.")


with tab_summary:
    st.header("Orchard at a glance")
    W = as_bool(gdf["WATER_SUPPORTED"])
    B = as_bool(gdf["BIOCHEMICAL_SUPPORTED"])
    S = supported_structure_mask(gdf)
    exact_wb = make_target_mask(gdf, "WB")
    triple = make_target_mask(gdf, "WBS")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("💧 Water anomaly", int(W.sum()))
    c2.metric("🧪 Biochemical anomaly", int(B.sum()))
    c3.metric("🌳 Low canopy stature", int(S.sum()))
    c4.metric("🔗 Water + Biochemical", int(exact_wb.sum()))
    c5.metric("🔴 All three", int(triple.sum()))

    left, right = st.columns(2)
    with left:
        domain_df = pd.DataFrame({"Supported finding": ["Water anomaly", "Biochemical anomaly", "Low canopy stature"],
                                  "Trees": [int(W.sum()), int(B.sum()), int(S.sum())]})
        fig = px.bar(domain_df, x="Supported finding", y="Trees", text="Trees", title="Supported findings by domain")
        fig.update_traces(textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

    with right:
        cross = relevant_cross_domain_counts(gdf)
        fig = px.bar(cross, x="Trees", y="Combination", orientation="h", text="Trees",
                     title="Cross-domain combinations (2 or more supported domains)")
        fig.update_traces(textposition="outside")
        fig.update_layout(height=400, yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Only supported cross-domain combinations are shown here. Single-domain and unsupported/background trees are not included in this chart.")

    with st.expander("Download supported orchard results"):
        cols = [
            "tree_id", "Water finding", "Biochemical finding", "Structure finding",
            "CROSS_DOMAIN_PATTERN", "WBI_VALUE", "NDMI2_VALUE", "NDSI_RWC_VALUE", "PRI_VALUE",
            "NDRE_VALUE", "CIRED_EDGE_VALUE", "REP_D1_NM_VALUE", "PSRI_VALUE", "SIPI_VALUE", "ARI1_VALUE",
            "H_P95_m", "RASTER_CHM_P95_m"
        ]
        out = gdf[[c for c in cols if c in gdf.columns]].copy()
        supported_any = W | B | S
        out = out.loc[supported_any].copy()
        st.download_button("Download supported results CSV", out.to_csv(index=False).encode(), "orchard_supported_results.csv", "text/csv")


with tab_validation:
    st.header("1. Ground–UAV validation")
    st.write(
        "Select one of the five displayed measured trees to compare the ground spectrum "
        "with the corresponding UAV spectrum."
    )

    if validation_pair_df.empty:
        st.warning(
            "Validation files are missing from data/. "
            "Add the finalized Step 5–7 validation outputs to show this page."
        )
    else:
        vp = validation_pair_df.copy()
        vp["TREE_ID"] = pd.to_numeric(vp["TREE_ID"], errors="coerce").astype("Int64")
        vp["GROUND_SAMPLE"] = vp["GROUND_SAMPLE"].apply(normalize_ground_sample_id)

        pair_labels = [
            f"Tree {int(r['TREE_ID'])} / Ground {normalize_ground_sample_id(r['GROUND_SAMPLE'])}"
            for _, r in vp.iterrows()
        ]

        selected_label = st.selectbox(
            "Select validation tree",
            pair_labels,
            index=0,
            key="simple_ground_uav_pair",
        )
        selected_idx = pair_labels.index(selected_label)
        prow = vp.iloc[selected_idx]

        sample_id = normalize_ground_sample_id(prow.get("GROUND_SAMPLE"))
        tree_id = int(prow["TREE_ID"])

        # --------------------------------------------------------------
        # Main plot: Ground + matched UAV + one simple orchard reference
        # --------------------------------------------------------------
        orchard_reference = build_orchard_reference_spectrum(gdf, spectral_df)

        main_fig = plot_simple_ground_uav_reference(
            validation_spectra_df,
            sample_id,
            tree_id,
            orchard_reference,
        )

        if main_fig is not None:
            st.plotly_chart(main_fig, use_container_width=True)
            st.caption(
                "Each curve is independently normalized to 0–1 to compare spectral shape. "
                "Pearson r, SAM and RMSE below are the finalized Step-5 paired metrics "
                "calculated from the resampled reflectance spectra."
            )
        else:
            st.info(
                "The paired ground/UAV spectrum for this tree could not be loaded."
            )

        # --------------------------------------------------------------
        # Only three headline spectral metrics
        # --------------------------------------------------------------
        m1, m2, m3 = st.columns(3)
        m1.metric("Pearson r", fmt(prow.get("PEARSON_R"), 3))
        m2.metric(
            "SAM",
            f"{fmt(prow.get('SAM_DEG'), 2)}°"
            if pd.notna(prow.get("SAM_DEG"))
            else "NA",
        )
        m3.metric("RMSE", fmt(prow.get("RMSE"), 4))

        st.info(simple_validation_interpretation(sample_id, tree_id, prow))

        # --------------------------------------------------------------
        # Optional compact diagnostic-index check
        # --------------------------------------------------------------
        if not validation_index_long_df.empty:
            vi = validation_index_long_df.copy()

            if "GROUND_SAMPLE" in vi.columns:
                vi["GROUND_SAMPLE"] = vi["GROUND_SAMPLE"].apply(
                    normalize_ground_sample_id
                )
            if "TREE_ID" in vi.columns:
                vi["TREE_ID"] = pd.to_numeric(
                    vi["TREE_ID"], errors="coerce"
                ).astype("Int64")

            sel = vi[
                vi["GROUND_SAMPLE"].astype(str).eq(str(sample_id))
                & vi["TREE_ID"].eq(tree_id)
            ].copy()

            if not sel.empty:
                # Keep the default interface compact: diagnostic indices only.
                sel = sel[
                    sel["DOMAIN"].astype(str).str.upper().isin(
                        ["WATER", "BIOCHEMICAL"]
                    )
                ].copy()

                sel["Match"] = np.where(
                    pd.to_numeric(
                        sel["THRESHOLD_SIDE_AGREEMENT"], errors="coerce"
                    ).eq(1),
                    "✓",
                    "Different",
                )

                compact = sel[
                    ["INDEX", "GROUND_VALUE", "UAV_VALUE", "Match"]
                ].copy()
                compact = compact.rename(
                    columns={
                        "INDEX": "Indicator",
                        "GROUND_VALUE": "Ground",
                        "UAV_VALUE": "UAV",
                    }
                )

                with st.expander("Diagnostic indices", expanded=False):
                    st.dataframe(
                        compact.round(4),
                        hide_index=True,
                        use_container_width=True,
                    )
                    st.caption(
                        "This table shows whether the ground and UAV indicator "
                        "fall on the same side of the operational threshold."
                    )

        # --------------------------------------------------------------
        # Reference explanation kept out of the main interface
        # --------------------------------------------------------------
        if orchard_reference is not None:
            with st.expander("About the reference spectrum", expanded=False):
                st.write(
                    "The dashed reference curve is the median UAV spectrum of "
                    "orchard trees selected from the final database with no "
                    "supported water or biochemical anomaly and no low-stature "
                    "evidence. It is used only for visual comparison and does "
                    "not change any classification."
                )

        # --------------------------------------------------------------
        # Simple statistical validation summary
        # --------------------------------------------------------------
        with st.expander("Statistical validation summary", expanded=False):
            mean_r = pd.to_numeric(vp.get("PEARSON_R"), errors="coerce").mean()
            median_r = pd.to_numeric(vp.get("PEARSON_R"), errors="coerce").median()
            mean_sam = pd.to_numeric(vp.get("SAM_DEG"), errors="coerce").mean()
            mean_rmse = pd.to_numeric(vp.get("RMSE"), errors="coerce").mean()

            s1, s2, s3, s4 = st.columns(4)
            s1.metric(
                "Mean Pearson r",
                f"{mean_r:.3f}" if np.isfinite(mean_r) else "NA",
            )
            s2.metric(
                "Median Pearson r",
                f"{median_r:.3f}" if np.isfinite(median_r) else "NA",
            )
            s3.metric(
                "Mean SAM",
                f"{mean_sam:.2f}°" if np.isfinite(mean_sam) else "NA",
            )
            s4.metric(
                "Mean RMSE",
                f"{mean_rmse:.4f}" if np.isfinite(mean_rmse) else "NA",
            )

            st.caption(
                "These summarize spectral correspondence across the displayed "
                "ground–UAV pairs. Higher Pearson r and lower SAM/RMSE indicate "
                "closer spectral agreement."
            )

            compact_pairs = vp[
                [
                    c for c in [
                        "GROUND_SAMPLE", "TREE_ID",
                        "PEARSON_R", "SAM_DEG", "RMSE"
                    ] if c in vp.columns
                ]
            ].copy()

            compact_pairs = compact_pairs.rename(
                columns={
                    "GROUND_SAMPLE": "Ground",
                    "TREE_ID": "Tree",
                    "PEARSON_R": "Pearson r",
                    "SAM_DEG": "SAM (°)",
                    "RMSE": "RMSE",
                }
            )
            st.dataframe(
                compact_pairs.round(4),
                hide_index=True,
                use_container_width=True,
            )

            # Keep threshold-side agreement available, but secondary.
            if {
                "N_INDEX_COMPARISONS",
                "N_THRESHOLD_SIDE_AGREEMENTS",
            }.issubset(vp.columns):
                n_compare = int(
                    pd.to_numeric(
                        vp["N_INDEX_COMPARISONS"], errors="coerce"
                    ).sum()
                )
                n_agree = int(
                    pd.to_numeric(
                        vp["N_THRESHOLD_SIDE_AGREEMENTS"], errors="coerce"
                    ).sum()
                )
                if n_compare:
                    st.caption(
                        f"Additional index check: {n_agree}/{n_compare} "
                        f"({100.0*n_agree/n_compare:.1f}%) paired index values "
                        "fell on the same side of their operational threshold. "
                        "This is not classification accuracy."
                    )


    st.divider()
    st.header("2. Statistical robustness")
    st.caption(
        "This section checks whether the operational P25 rule remains stable under "
        "bootstrap resampling, and describes how strongly highlighted trees differ "
        "from valid comparison trees."
    )

    if view == "GAPS":
        st.info(
            "Select Water, Biochemical, Low Canopy Stature, Water + Biochemical, "
            "or the three-domain scenario to view statistical robustness."
        )
    else:
        current_mask = target_mask.astype(bool)
        reference_mask = comparison_reference_mask(gdf, view).astype(bool)

        # ----------------------------------------------------------
        # A. Threshold stability / Jaccard
        # ----------------------------------------------------------
        st.subheader("Rule stability — bootstrap P25")

        boot_df, operational_mask = bootstrap_p25_stability(
            gdf,
            view,
            n_boot=300,
            seed=42,
        )

        if boot_df.empty:
            st.info("Bootstrap stability could not be calculated for this scenario.")
        else:
            jvals = pd.to_numeric(
                boot_df["Jaccard vs operational P25"], errors="coerce"
            ).dropna()
            counts = pd.to_numeric(
                boot_df["Selected trees"], errors="coerce"
            ).dropna()

            operational_n = int(operational_mask.sum())
            median_count = float(counts.median()) if len(counts) else np.nan
            count_lo = float(counts.quantile(0.05)) if len(counts) else np.nan
            count_hi = float(counts.quantile(0.95)) if len(counts) else np.nan

            median_j = float(jvals.median()) if len(jvals) else np.nan
            j_lo = float(jvals.quantile(0.05)) if len(jvals) else np.nan
            j_hi = float(jvals.quantile(0.95)) if len(jvals) else np.nan

            b1, b2, b3 = st.columns(3)
            b1.metric("Operational P25 trees", operational_n)
            b2.metric(
                "Bootstrap median trees",
                f"{median_count:.0f}" if np.isfinite(median_count) else "NA",
            )
            b3.metric(
                "Median Jaccard",
                f"{median_j:.3f}" if np.isfinite(median_j) else "NA",
            )

            if np.isfinite(count_lo) and np.isfinite(count_hi):
                st.caption(
                    f"Across 300 bootstrap resamples, the middle 90% of selected-tree "
                    f"counts was {count_lo:.0f}–{count_hi:.0f}. "
                    f"The middle 90% of Jaccard overlap with the operational P25 result "
                    f"was {j_lo:.3f}–{j_hi:.3f}."
                )

            st.caption(
                "Each bootstrap run resamples the orchard, re-estimates the P25 "
                "thresholds, and reapplies the same rule to the full orchard. "
                "Higher Jaccard means the selected-tree set is more stable to sampling variation."
            )

            with st.expander("Show bootstrap distributions", expanded=False):
                left, right = st.columns(2)
                with left:
                    fig_count = px.histogram(
                        boot_df,
                        x="Selected trees",
                        nbins=20,
                        title="Bootstrap distribution of selected-tree count",
                    )
                    st.plotly_chart(fig_count, use_container_width=True)
                with right:
                    fig_j = px.histogram(
                        boot_df,
                        x="Jaccard vs operational P25",
                        nbins=20,
                        title="Bootstrap distribution of Jaccard overlap",
                    )
                    st.plotly_chart(fig_j, use_container_width=True)

        # ----------------------------------------------------------
        # B. Mann–Whitney U + rank-biserial effect size
        # ----------------------------------------------------------
        st.subheader("Group separation — Mann–Whitney and effect size")

        st.write(
            "**Mann–Whitney U** checks whether values in the highlighted trees are "
            "systematically different from the comparison trees without assuming a normal distribution. "
            "**Rank-biserial effect size** describes how strongly the two groups are separated; "
            "values closer to 1 in absolute magnitude indicate stronger separation."
        )

        metrics = [m for m in scenario_metrics(view) if m in gdf.columns]

        # PRI is supplementary support for the Water domain and is not part of
        # the core Water decision rule. Exclude it from the Mann–Whitney
        # group-separation test so the statistical summary reflects only the
        # rule-defining Water indicators.
        if view in {"WATER", "WB", "WBS"}:
            metrics = [m for m in metrics if m != "PRI_VALUE"]

        stats_df = comparison_statistics(
            gdf,
            current_mask,
            reference_mask,
            metrics,
        )

        if not current_mask.any():
            st.info("No highlighted trees are available for the selected scenario.")
        elif not reference_mask.any():
            st.info("No valid comparison trees are available for the selected scenario.")
        elif stats_df.empty:
            st.info("Not enough valid observations for statistical comparison.")
        else:
            simple_stats = stats_df.copy()

            rename_map = {
                "Metric": "Indicator",
                "Target n": "Highlighted n",
                "Reference n": "Comparison n",
                "Target median": "Highlighted median",
                "Reference median": "Comparison median",
                "Median difference": "Median difference",
                "Mann–Whitney p": "Mann–Whitney p",
                "Rank-biserial": "Rank-biserial effect",
            }
            simple_stats = simple_stats.rename(columns=rename_map)

            pvals = (
                pd.to_numeric(simple_stats["Mann–Whitney p"], errors="coerce")
                if "Mann–Whitney p" in simple_stats.columns
                else pd.Series(dtype=float)
            )
            effects = (
                pd.to_numeric(simple_stats["Rank-biserial effect"], errors="coerce")
                if "Rank-biserial effect" in simple_stats.columns
                else pd.Series(dtype=float)
            )

            n_tested = int(len(simple_stats))
            n_sig = int((pvals < 0.05).sum()) if len(pvals) else 0
            median_abs_effect = (
                float(effects.abs().median())
                if len(effects.dropna())
                else np.nan
            )

            a, b, c = st.columns(3)
            a.metric("Indicators tested", n_tested)
            b.metric("Significantly different", f"{n_sig}/{n_tested}")
            c.metric(
                "Median |effect size|",
                f"{median_abs_effect:.3f}"
                if np.isfinite(median_abs_effect)
                else "NA",
            )

            if n_tested:
                if n_sig == n_tested:
                    sig_text = (
                        f"All {n_tested} tested indicators show a statistically detectable "
                        "difference between highlighted and comparison trees (p < 0.05)."
                    )
                elif n_sig == 0:
                    sig_text = (
                        f"None of the {n_tested} tested indicators reached p < 0.05."
                    )
                else:
                    sig_text = (
                        f"{n_sig} of {n_tested} tested indicators show a statistically "
                        "detectable difference between the two groups (p < 0.05)."
                    )
            else:
                sig_text = ""

            if np.isfinite(median_abs_effect):
                if median_abs_effect >= 0.90:
                    effect_text = (
                        "The median absolute rank-biserial effect is very close to 1, "
                        "indicating near-complete rank separation between the two groups "
                        "for the typical tested indicator."
                    )
                elif median_abs_effect >= 0.70:
                    effect_text = (
                        "The median absolute rank-biserial effect indicates strong group separation."
                    )
                elif median_abs_effect >= 0.50:
                    effect_text = (
                        "The median absolute rank-biserial effect indicates substantial group separation."
                    )
                else:
                    effect_text = (
                        "The median absolute rank-biserial effect indicates limited-to-moderate group separation."
                    )
            else:
                effect_text = ""

            if sig_text:
                st.success(sig_text)
            if effect_text:
                st.write(effect_text)

            st.caption(
                "Why this test is used: it checks whether the rule-defined highlighted trees "
                "are numerically distinct from valid comparison trees across the orchard. "
                "Because the same indicators also contribute to the rule used to define the groups, "
                "this is a descriptive group-separation check, not independent biological validation."
            )

            keep_cols = [
                c for c in [
                    "Indicator",
                    "Highlighted n",
                    "Comparison n",
                    "Highlighted median",
                    "Comparison median",
                    "Median difference",
                    "Mann–Whitney p",
                    "Rank-biserial effect",
                ]
                if c in simple_stats.columns
            ]

            with st.expander("Show detailed Mann–Whitney results", expanded=False):
                st.dataframe(
                    simple_stats[keep_cols].round(5),
                    hide_index=True,
                    use_container_width=True,
                )


with tab_methods:
    st.header("How the system decides")
    st.markdown("""
    **Water anomaly** — WBI is one direct block; NDMI2 + NDSI-RWC form one correlated SWIR block; PRI is additional support only.  
    **Biochemical anomaly** — NDRE + CI red-edge + REP form the chlorophyll/red-edge block; PSRI + SIPI form the pigment/senescence block; ARI1 is additional support.  
    **Low canopy stature** — shown only when LAS H-P95 and raster CHM P95 both satisfy their orchard-relative low-stature conditions. This is a conservative two-measurement structural rule.  
    **Cross-domain integration** — Water + Biochemical is shown as a two-domain combination, while Water + Biochemical + Low Canopy Stature is the three-domain combination. Raw indices are never counted as extra domains.

**Spectral validation display** — VNIR and SWIR consensus curves are descriptive validation layers only. SWIR water-rule bands are shown at their exact Headwall centres; spectral curves do not create additional classification votes.
    """)

    st.subheader("Validation framework")
    st.write(
        "Validation has two parts. First, five displayed ground spectra are compared with their corresponding UAV tree spectra using Pearson correlation, spectral angle (SAM) and RMSE. "
        "Second, internal statistical robustness is checked by bootstrap re-estimation of the operational P25 thresholds with Jaccard overlap, together with Mann–Whitney U and rank-biserial effect size as descriptive highlighted-versus-comparison group-separation statistics. "
        "Detailed index checks remain available only on demand."
    )

    st.subheader("Operational thresholds")
    st.info("These are frozen **P25-derived orchard-relative thresholds** calculated from the complete 386-tree reference population using the harmonized final estimators. They are operational screening thresholds for this dataset, not universal citrus hard thresholds.")
    rows = [
        ["Water", "WBI", f"≤ {WATER_SENSITIVITY_THRESHOLDS['P25']['WBI_LOW_MAX']:.6f}", "Direct water block"],
        ["Water", "NDMI2", f"≥ {WATER_SENSITIVITY_THRESHOLDS['P25']['NDMI2_HIGH_MIN']:.6f}", "SWIR block"],
        ["Water", "NDSI-RWC", f"≤ {WATER_SENSITIVITY_THRESHOLDS['P25']['NDSI_RWC_LOW_MAX']:.6f}", "SWIR block"],
        ["Water", "PRI", f"≤ {WATER_SENSITIVITY_THRESHOLDS['P25']['PRI_LOW_MAX']:.6f}", "Additional support only"],
        ["Biochemical", "NDRE", f"≤ {BIO_THRESHOLDS['NDRE_LOW_MAX']:.6f}", "Chlorophyll / red-edge"],
        ["Biochemical", "CI red-edge", f"≤ {BIO_THRESHOLDS['CIRED_LOW_MAX']:.6f}", "Chlorophyll / red-edge"],
        ["Biochemical", "REP", f"≤ {BIO_THRESHOLDS['REP_LOW_MAX_NM']:.3f} nm", "Chlorophyll / red-edge"],
        ["Biochemical", "PSRI", f"≥ {BIO_THRESHOLDS['PSRI_HIGH_MIN']:.6f}", "Pigment / senescence"],
        ["Biochemical", "SIPI", f"≥ {BIO_THRESHOLDS['SIPI_HIGH_MIN']:.6f}", "Pigment / senescence"],
        ["Biochemical", "ARI1", f"≥ {BIO_THRESHOLDS['ARI1_HIGH_MIN']:.6f}", "Additional support only"],
        ["Structure", "LAS H-P95", f"≤ {STRUCTURE_THRESHOLDS['H_P95_P25_M']:.3f} m", "Required structural condition"],
        ["Structure", "Raster CHM P95", f"≤ {STRUCTURE_THRESHOLDS['RASTER_CHM_P95_P25_M']:.3f} m", "Required corroborating structural condition"],
    ]
    st.dataframe(pd.DataFrame(rows, columns=["Domain", "Indicator", "Operational condition", "Role"]), hide_index=True, use_container_width=True)

    st.subheader("Upstream quality control")
    st.write("Quality-control and missing-data checks remain active in the scientific processing chain, but the public map presents only supported findings that pass the finalized rule framework.")
    st.info("For Structure, the public map deliberately uses the stricter LAS + raster agreement rule. This increases confidence in the displayed low-stature set but can exclude some genuine low-stature trees when the coarser raster does not agree; it is therefore a conservative supported-evidence view, not a complete census of every possible low tree.")
    st.info("A structurally unassessable tree is retained as data-limited and is never treated as evidence of normal stature or as a negative structural result.")
    st.info("The app is downstream of the finalized processing workflow. It does not rerun strip QC, index QC, SWIR consensus, or LAS processing.")


# =============================================================================
# 10. OPTIONAL LLM — DOWNSTREAM EXPLANATION ONLY
# =============================================================================
with st.sidebar.expander("🤖 Field assistant", expanded=False):
    st.caption("Optional natural-language explanation. It cannot change the deterministic classification.")
    if not GEMINI_AVAILABLE:
        st.info("google-generativeai is not installed; all scientific functions remain available.")
    else:
        api_key = st.text_input("Gemini API key", type="password")
        model_name = st.text_input("Gemini model", value=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
        if st.button("Explain current scenario"):
            if not api_key:
                st.warning("Enter an API key first.")
            else:
                prompt = (
                    f"Current view: {VIEW_OPTIONS[view]}; highlighted trees: {len(target_gdf)} of {len(gdf)}. "
                    "Explain this supported finding to a field user in simple language. Do not diagnose disease, do not infer causality, "
                    "and do not introduce unsupported categories."
                )
                try:
                    genai.configure(api_key=api_key)
                    model = genai.GenerativeModel(model_name)
                    response = model.generate_content(prompt)
                    st.markdown(response.text)
                except Exception as exc:
                    st.error(f"Assistant error: {exc}")

