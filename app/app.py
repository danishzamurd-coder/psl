"""
Batter Dismissal-Risk Analysis System for PSL
=============================================
BS Computer Science - Artificial Intelligence project, 2026.

The app loads the saved Random Forest artifact and the processed PSL dataset,
builds the exact 18 model features for a user-defined future-match scenario and
returns the model's class-1 (dismissal) probability.

Nothing here retrains the model or modifies the dataset.

Visual theme: "PSL Premium Green" - the same palette, typography and card style as the
project presentation (forest green, teal, mint, amber accent; Cambria/Calibri look).
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# PAGE CONFIGURATION (must be the first Streamlit call)
# =========================================================

st.set_page_config(
    page_title="PSL Batter Risk Analytics",
    page_icon="🏏",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# PROJECT PATHS & MODEL FEATURES
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "final_random_forest.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "psl_model_dataset.csv"

# Exact feature set and order used by the saved model. Do not reorder.
FEATURE_COLUMNS = [
    "season",
    "innings",
    "batting_team",
    "over",
    "actual_delivery",
    "batter",
    "bowler",
    "non_striker",
    "is_super_over",
    "innings_phase",
    "previous_runs",
    "previous_delivery_records",
    "previous_strike_rate",
    "previous_innings_dismissals",
    "previous_match_runs",
    "previous_match_delivery_records",
    "previous_match_dismissals",
    "previous_match_strike_rate",
]

# feature -> (where the value comes from, plain-language meaning)
FEATURE_INFO = {
    "season": ("Selected", "PSL season of the scenario."),
    "innings": ("Selected", "Innings number: 1-2 for regular play, 3-4 for Super Overs."),
    "batting_team": ("Selected", "Team currently batting."),
    "over": ("Selected", "Over number, 1-20 (always 1 in a Super Over)."),
    "actual_delivery": ("Derived", "Position in the innings, encoded as (over - 1) + ball / 10."),
    "batter": ("Selected", "Batter on strike."),
    "bowler": ("Selected", "Bowler delivering the ball."),
    "non_striker": ("Selected", "Batter at the non-striker's end."),
    "is_super_over": ("Derived", "True when the match format is Super Over."),
    "innings_phase": ("Derived", "Powerplay (1-6), Middle (7-15), Death (16-20) or Super Over."),
    "previous_runs": ("Entered by you", "Runs the batter has scored earlier in this innings."),
    "previous_delivery_records": ("Entered by you", "Delivery records the batter has faced earlier in this innings."),
    "previous_strike_rate": ("Derived", "previous_runs / previous_delivery_records x 100."),
    "previous_innings_dismissals": ("Entered by you", "Dismissal records earlier in this innings, as defined in the training notebook."),
    "previous_match_runs": ("Calculated", "Batter's total runs in dataset matches from earlier seasons."),
    "previous_match_delivery_records": ("Calculated", "Batter's delivery records in dataset matches from earlier seasons."),
    "previous_match_dismissals": ("Calculated", "Batter's recorded dismissals in dataset matches from earlier seasons."),
    "previous_match_strike_rate": ("Calculated", "previous_match_runs / previous_match_delivery_records x 100."),
}

REQUIRED_COLUMNS = [
    "season", "innings", "batting_team", "over", "actual_delivery",
    "batter", "bowler", "non_striker", "innings_phase",
    "batter_runs", "batter_dismissed", "is_super_over",
]

# Presentation bands for readability only (not statistically calibrated).
RISK_BANDS = [
    (10, "Low", "#5FD4C4",
     "The model rates this delivery as lower risk for the batter in this situation."),
    (25, "Moderate", "#F2A33A",
     "The model sees a noticeable, but not dominant, chance of dismissal."),
    (45, "Elevated", "#EE7A35",
     "The model sees a clearly above-typical chance of dismissal in this situation."),
    (101, "High", "#F0553B",
     "The model sees a high chance of dismissal in this situation."),
]

NAV_ITEMS = [
    ("Dashboard", "🏠"),
    ("Batter Analysis", "🎯"),
    ("Model Information", "🧠"),
    ("About Project", "📘"),
    ("About Author", "👤"),
]

AUTHOR_CREDIT = "Designed & Developed by Danish Zamurd | 2026"


# =========================================================
# LOAD MODEL & DATASET
# =========================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


model_artifact = None
model = None
dataset = None
model_loaded = False
dataset_loaded = False
load_errors = []

try:
    model_artifact = load_model()
    model = model_artifact["model"]
    model_loaded = True
except Exception as error:  # noqa: BLE001 - surfaced to the user
    load_errors.append(f"Model loading failed: {error}")

try:
    dataset = load_dataset()
    dataset_loaded = True
except Exception as error:  # noqa: BLE001
    load_errors.append(f"Dataset loading failed: {error}")


# =========================================================
# SEASON HELPERS
# =========================================================

def season_start_year(value):
    """First four-digit year in a season label ('2023' or '2023/24'), else None."""
    match = re.search(r"(\d{4})", str(value))
    return int(match.group(1)) if match else None


def sort_seasons(labels):
    return sorted(
        {str(label) for label in labels},
        key=lambda label: (season_start_year(label) or 0, label),
    )


def future_season_labels(season_labels, count=3):
    """Season labels after the latest dataset season, in the dataset's own style."""
    years = [season_start_year(s) for s in season_labels]
    years = [y for y in years if y is not None]
    if not years:
        return []
    uses_split_year = any("/" in str(s) for s in season_labels)
    last_year = max(years)
    labels = []
    for year in range(last_year + 1, last_year + 1 + count):
        labels.append(f"{year}/{str(year + 1)[-2:]}" if uses_split_year else str(year))
    return labels


# =========================================================
# HISTORICAL FEATURES (season-based, no match dates)
# =========================================================

@st.cache_data(show_spinner=False)
def prepare_history_frame(_source):
    """Lightweight copy of the dataset used for historical lookups."""
    wanted = ["season", "batter", "bowler", "batter_runs", "batter_dismissed", "match_file"]
    frame = _source[[c for c in wanted if c in _source.columns]].copy()
    frame["season"] = frame["season"].astype(str)
    frame["season_year"] = pd.to_numeric(
        frame["season"].str.extract(r"(\d{4})")[0], errors="coerce"
    )
    frame["batter"] = frame["batter"].astype(str)
    frame["bowler"] = frame["bowler"].astype(str)
    frame["batter_runs"] = pd.to_numeric(frame["batter_runs"], errors="coerce")
    dismissed = frame["batter_dismissed"]
    if dismissed.dtype == bool:
        frame["batter_dismissed"] = dismissed.astype(int)
    else:
        frame["batter_dismissed"] = pd.to_numeric(dismissed, errors="coerce").fillna(0)
    return frame


def get_previous_season_history(history, batter, season):
    """
    Previous-match features for a batter using ONLY seasons strictly earlier than
    the selected season. Rows from the selected season (or any later season) are
    never used, so no future or same-season data can leak into the features.
    """
    cutoff = season_start_year(season)
    if cutoff is None:
        raise ValueError(f"Season '{season}' has no recognisable year, so earlier seasons cannot be identified.")

    earlier = history[history["season_year"] < cutoff]
    eligible = earlier[earlier["batter"] == str(batter)]

    runs = int(eligible["batter_runs"].sum())
    records = int(eligible["batter_runs"].count())
    dismissals = int(eligible["batter_dismissed"].sum())
    strike_rate = runs / records * 100 if records > 0 else 0.0

    return {
        "previous_match_runs": runs,
        "previous_match_delivery_records": records,
        "previous_match_dismissals": dismissals,
        "previous_match_strike_rate": float(strike_rate),
        "matches_used": (
            int(eligible["match_file"].nunique()) if "match_file" in eligible.columns else None
        ),
        "seasons_used": sort_seasons(eligible["season"].unique()),
        "seasons_available": sort_seasons(earlier["season"].unique()),
    }


def get_matchup_history(history, batter, bowler, season):
    """Display-only batter-vs-bowler record from earlier seasons (not a model input)."""
    cutoff = season_start_year(season)
    empty = {"runs": 0, "deliveries": 0, "dismissals": 0, "strike_rate": 0.0}
    if cutoff is None:
        return empty
    pair = history[
        (history["season_year"] < cutoff)
        & (history["batter"] == str(batter))
        & (history["bowler"] == str(bowler))
    ]
    deliveries = int(pair["batter_runs"].count())
    if deliveries == 0:
        return empty
    runs = int(pair["batter_runs"].sum())
    return {
        "runs": runs,
        "deliveries": deliveries,
        "dismissals": int(pair["batter_dismissed"].sum()),
        "strike_rate": runs / deliveries * 100,
    }


# =========================================================
# FEATURE BUILDING & PREDICTION
# =========================================================

def get_innings_phase(over, is_super_over):
    if is_super_over:
        return "Super Over"
    return "Powerplay" if over <= 6 else "Middle" if over <= 15 else "Death"


def build_prediction_features(
    season,
    innings,
    batting_team,
    over,
    ball_number,
    batter,
    bowler,
    non_striker,
    is_super_over,
    previous_runs,
    previous_delivery_records,
    previous_innings_dismissals,
    historical_stats,
):
    if is_super_over:
        if innings not in (3, 4) or over != 1:
            raise ValueError("Super Over requires innings 3 or 4 and over 1.")
    else:
        if innings not in (1, 2) or not 1 <= over <= 20:
            raise ValueError("Regular innings require innings 1 or 2 and over 1 through 20.")
    innings_phase = get_innings_phase(over, is_super_over)

    if not 1 <= ball_number <= 6:
        raise ValueError("Ball number must be between 1 and 6.")

    previous_strike_rate = (
        previous_runs / previous_delivery_records * 100
        if previous_delivery_records > 0
        else 0.0
    )
    actual_delivery = round((over - 1) + ball_number / 10, 1)

    return {
        "season": str(season),
        "innings": int(innings),
        "batting_team": batting_team,
        "over": int(over),
        "actual_delivery": actual_delivery,
        "batter": batter,
        "bowler": bowler,
        "non_striker": non_striker,
        "is_super_over": bool(is_super_over),
        "innings_phase": innings_phase,
        "previous_runs": int(previous_runs),
        "previous_delivery_records": int(previous_delivery_records),
        "previous_strike_rate": float(previous_strike_rate),
        "previous_innings_dismissals": int(previous_innings_dismissals),
        "previous_match_runs": int(historical_stats["previous_match_runs"]),
        "previous_match_delivery_records": int(historical_stats["previous_match_delivery_records"]),
        "previous_match_dismissals": int(historical_stats["previous_match_dismissals"]),
        "previous_match_strike_rate": float(historical_stats["previous_match_strike_rate"]),
    }


def make_input_frame(features, reference=None):
    """One-row DataFrame in the exact model feature order, typed like the dataset."""
    frame = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    if reference is not None:
        for column in FEATURE_COLUMNS:
            if column in reference.columns:
                frame[column] = frame[column].astype(reference[column].dtype)
    return frame


def predict_dismissal_probability(fitted_model, input_data):
    """Return the class-1 (dismissal) probability as a percentage."""
    probabilities = fitted_model.predict_proba(input_data)[0]
    classes = list(fitted_model.classes_)
    if 1 not in classes:
        raise ValueError("The saved model has no positive class (1).")
    return float(probabilities[classes.index(1)] * 100)


def validate_scenario(
    batter, bowler, non_striker, is_super_over,
    previous_runs, previous_delivery_records, previous_innings_dismissals,
):
    errors = []
    if not batter:
        errors.append("Select a batter.")
    if not bowler:
        errors.append("Select a bowler.")
    if not non_striker:
        errors.append("Select a non-striker.")
    if errors:
        return errors
    if batter == bowler:
        errors.append("Batter and bowler cannot be the same player.")
    if batter == non_striker:
        errors.append("Batter and non-striker must be different players.")
    if bowler == non_striker:
        errors.append("The bowler cannot also be the non-striker.")
    if previous_delivery_records == 0 and previous_runs > 0:
        errors.append("Delivery records faced must be greater than zero when runs have been scored.")
    if previous_runs > previous_delivery_records * 6:
        errors.append("Batter runs are inconsistent with the entered delivery-record count.")
    max_dismissals = 2 if is_super_over else 10
    if previous_innings_dismissals > max_dismissals:
        errors.append(f"Earlier dismissals cannot exceed {max_dismissals} for this format.")
    return errors


def risk_band(probability):
    for upper, label, color, text in RISK_BANDS:
        if probability < upper:
            return label, color, text
    return RISK_BANDS[-1][1], RISK_BANDS[-1][2], RISK_BANDS[-1][3]


# =========================================================
# MODEL / ARTIFACT INSPECTION (real values only)
# =========================================================

def final_estimator(fitted_model):
    steps = getattr(fitted_model, "steps", None)
    return steps[-1][1] if steps else fitted_model


def verify_feature_order():
    """Compare FEATURE_COLUMNS with any feature list stored by the model or artifact."""
    checks = []
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        checks.append(("Model feature names", list(names) == FEATURE_COLUMNS))
    if isinstance(model_artifact, dict):
        for key in ("feature_columns", "features", "feature_names"):
            stored = model_artifact.get(key)
            if isinstance(stored, (list, tuple)):
                checks.append((f"Artifact '{key}'", list(stored) == FEATURE_COLUMNS))
    return checks


METRIC_HINTS = (
    "accuracy", "precision", "recall", "f1", "roc", "auc", "average_precision",
    "brier", "log_loss", "logloss", "balanced", "metric", "eval", "score",
)


def extract_artifact_metrics(artifact):
    """Numeric evaluation values that the saved artifact actually contains."""
    found = {}

    def walk(value, path):
        if isinstance(value, dict):
            for key, inner in value.items():
                walk(inner, f"{path} / {key}" if path else str(key))
        elif isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
            if any(hint in path.lower() for hint in METRIC_HINTS):
                found[path] = float(value)

    if isinstance(artifact, dict):
        for key, value in artifact.items():
            if key != "model":
                walk(value, str(key))
    return found


def artifact_detail_rows(skip_keys):
    """Scalar or short-list entries stored in the model file, excluding the model object."""
    rows = []
    if not isinstance(model_artifact, dict):
        return rows
    for key, value in model_artifact.items():
        if key == "model" or key in skip_keys:
            continue
        if isinstance(value, (str, int, float, bool, np.integer, np.floating)):
            rows.append((str(key), str(value)))
        elif isinstance(value, (list, tuple)) and 0 < len(value) <= 30 and all(
            isinstance(item, (str, int, float, bool)) for item in value
        ):
            rows.append((str(key), ", ".join(str(item) for item in value)))
    return rows


def model_parameter_rows():
    estimator = final_estimator(model)

    def pick(artifact_key, attribute):
        if isinstance(model_artifact, dict) and model_artifact.get(artifact_key) is not None:
            return model_artifact[artifact_key]
        if hasattr(estimator, attribute):
            value = getattr(estimator, attribute)
            return "None" if value is None else value
        return "Not available"

    return [
        ("Model type", pick("model_type", "__class__.__name__") if False else (
            model_artifact.get("model_type") if isinstance(model_artifact, dict) and model_artifact.get("model_type")
            else type(estimator).__name__
        )),
        ("Number of trees", pick("number_of_estimators", "n_estimators")),
        ("Maximum depth", pick("max_depth", "max_depth")),
        ("Minimum samples to split", pick("min_samples_split", "min_samples_split")),
        ("Minimum samples per leaf", pick("min_samples_leaf", "min_samples_leaf")),
        ("Class weight", pick("class_weight", "class_weight")),
        ("Random state", pick("random_state", "random_state")),
    ]


# =========================================================
# DATASET SUMMARY (all numbers come from the real dataset)
# =========================================================

@st.cache_data(show_spinner=False)
def summarize_dataset(_source):
    frame = prepare_history_frame(_source)
    dismissed = frame["batter_dismissed"]
    records = int(len(frame))
    dismissals = int(dismissed.sum())

    summary = {
        "records": records,
        "dismissals": dismissals,
        "non_dismissals": records - dismissals,
        "rate": dismissals / records * 100 if records else 0.0,
        "matches": int(_source["match_file"].nunique()) if "match_file" in _source.columns else None,
        "batters": int(_source["batter"].nunique()),
        "bowlers": int(_source["bowler"].nunique()),
        "seasons": sort_seasons(frame["season"].unique()),
    }

    if "innings_phase" in _source.columns:
        phase = pd.DataFrame(
            {"Phase": _source["innings_phase"].astype(str).values, "Dismissed": dismissed.values}
        )
        table = phase.groupby("Phase", as_index=False).agg(
            Records=("Dismissed", "size"), Dismissals=("Dismissed", "sum")
        )
        table["Rate"] = table["Dismissals"] / table["Records"] * 100
        order = [p for p in ["Powerplay", "Middle", "Death", "Super Over"] if p in set(table["Phase"])]
        summary["phase"] = table
        summary["phase_order"] = order

    by_season = frame.groupby("season", as_index=False).agg(
        Records=("batter_dismissed", "size"), Dismissals=("batter_dismissed", "sum")
    )
    by_season["Rate"] = by_season["Dismissals"] / by_season["Records"] * 100
    summary["season_table"] = by_season
    return summary


summary = summarize_dataset(dataset) if dataset_loaded and all(
    c in dataset.columns for c in ("season", "batter", "bowler", "batter_runs", "batter_dismissed")
) else None


# =========================================================
# VISUAL DESIGN
# =========================================================

STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Caladea:wght@400;700&family=Carlito:wght@400;700&display=swap');
:root{
/* PSL Premium Green - same palette as the project presentation */
--forest:#0B4A43; --forest2:#093F39; --ink:#0F2F2B;
--teal:#0F7B72; --teal2:#2BA39A; --mint:#EAF5F2; --mint2:#BFE3DC;
--amber:#D97706; --amber2:#F2A33A; --coral:#C2410C; --coral2:#F0553B; --blue:#2F6DB5;
--line:rgba(234,245,242,.16); --glass:rgba(255,255,255,.08); --glass2:rgba(255,255,255,.12);
--text:#ffffff; --muted:#BFE3DC;
--display:'Cambria','Caladea','Georgia',serif;
--body:'Calibri','Carlito','Segoe UI',system-ui,sans-serif;
}
html, body, .stApp, [class*="css"]{font-family:var(--body);}
.stApp{
background:
radial-gradient(circle at 97% 5%, rgba(255,255,255,.055) 0 290px, transparent 291px),
radial-gradient(circle at 0% 100%, rgba(15,123,114,.36) 0 240px, transparent 241px),
linear-gradient(180deg,#0B4A43 0%,#093F39 100%);
background-attachment:fixed;
color:var(--text);
}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stDecoration"], #MainMenu, footer{display:none !important;}
.block-container{max-width:1240px;padding-top:2rem;padding-bottom:3rem;}
.stApp h1,.stApp h2,.stApp h3,.stApp h4{color:#fff;font-family:var(--display);font-weight:700;letter-spacing:.1px;}
.stApp p,.stApp li,.stApp label,.stApp .stMarkdown{color:var(--mint);}
.stApp label p{color:var(--mint2) !important;font-weight:700;font-size:.9rem;}
.stApp a{color:#7FE0D3;}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{
background:linear-gradient(180deg,#0A3F39 0%,#0F2F2B 100%);
border-right:1px solid var(--line);
}
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarContent"]{padding-top:1.2rem;}
.brand{display:flex;align-items:center;gap:12px;padding:4px 6px 16px;margin-bottom:10px;border-bottom:1px solid var(--line);}
.brand-title{font-family:var(--display);font-weight:700;font-size:23px;color:#fff;line-height:1.05;}
.brand-sub{font-size:13px;color:var(--mint2);margin-top:2px;}
.stApp [data-testid="stSidebar"] .stButton > button{
justify-content:flex-start;text-align:left;background:transparent;border:1px solid transparent;
color:var(--mint2);border-radius:12px;min-height:46px;font-weight:700;padding-left:14px;
transition:background .2s ease,color .2s ease,transform .2s ease,border-color .2s ease;box-shadow:none;
}
.stApp [data-testid="stSidebar"] .stButton > button p{text-align:left;width:100%;color:inherit;}
.stApp [data-testid="stSidebar"] .stButton > button:hover{background:rgba(43,163,154,.16);color:#fff;transform:translateX(3px);}
.stApp [data-testid="stSidebar"] .stButton > button[kind="primary"],
.stApp [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"]{
background:linear-gradient(90deg,rgba(15,123,114,.95),rgba(15,123,114,.35));
border:1px solid rgba(43,163,154,.55);border-left:4px solid var(--amber);color:#fff;box-shadow:0 6px 18px rgba(0,0,0,.18);
}
.stApp [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover,
.stApp [data-testid="stSidebar"] .stButton > button[data-testid="stBaseButton-primary"]:hover{
background:linear-gradient(90deg,rgba(15,123,114,1),rgba(15,123,114,.5));transform:translateX(3px);box-shadow:0 6px 18px rgba(0,0,0,.22);filter:none;}
.side-status{margin-top:18px;padding:12px 14px;border:1px solid var(--line);border-radius:12px;background:var(--glass);font-size:13px;color:var(--mint2);}
.side-status div{display:flex;align-items:center;gap:8px;margin:3px 0;}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block;}
.dot-ok{background:#5FD4C4;box-shadow:0 0 8px rgba(95,212,196,.75);}
.dot-bad{background:var(--coral2);}

/* ---------- hero ---------- */
.hero{
display:flex;gap:28px;align-items:stretch;justify-content:space-between;flex-wrap:wrap;
padding:32px 36px;margin-bottom:22px;border-radius:22px;border:1px solid rgba(234,245,242,.18);
background:
radial-gradient(circle at 90% 18%, rgba(255,255,255,.08) 0 150px, transparent 151px),
linear-gradient(120deg,#0F7B72 0%,#0B5F58 45%,#0B4A43 100%);
box-shadow:0 20px 50px rgba(0,0,0,.28);animation:rise .55s cubic-bezier(.2,.7,.2,1) both;
}
.hero-main{flex:1 1 380px;min-width:0;}
.hero-kicker{display:inline-block;font-size:12px;font-weight:700;letter-spacing:1.2px;text-transform:uppercase;color:#fff;padding:7px 16px;border-radius:999px;background:rgba(255,255,255,.16);}
.hero h1{font-size:clamp(34px,5vw,54px);line-height:1.05;margin:16px 0 12px;font-weight:700;color:#fff;}
.hero p{font-size:16.5px;line-height:1.6;color:var(--mint);max-width:62ch;margin:0;}
.hero-aside{flex:0 0 230px;padding:20px 22px;border-radius:18px;background:#fff;box-shadow:0 14px 34px rgba(0,0,0,.28);display:flex;flex-direction:column;justify-content:center;}
.aside-label{font-size:13px;color:#4D6F6A;font-weight:600;}
.aside-num{font-family:var(--display);font-weight:700;font-size:52px;line-height:1.05;color:var(--teal);}
.aside-note{font-size:13.5px;color:var(--ink);line-height:1.5;}

/* ---------- cards ---------- */
.card{
background:var(--glass);
border:1px solid var(--line);border-radius:16px;padding:18px 20px;height:100%;
box-shadow:0 10px 28px rgba(0,0,0,.16);
}
.card.lift{margin-bottom:16px;transition:transform .25s ease,border-color .25s ease,box-shadow .25s ease,background .25s ease;animation:rise .5s cubic-bezier(.2,.7,.2,1) both;animation-delay:calc(var(--i,0) * 70ms);}
.card.lift:hover{transform:translateY(-4px);border-color:rgba(43,163,154,.75);background:var(--glass2);box-shadow:0 16px 36px rgba(0,0,0,.30);}
.m-label{font-size:14px;color:var(--mint2);font-weight:700;}
.m-label::before{content:"";display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--amber);margin-right:8px;vertical-align:middle;}
.m-value{font-family:var(--display);font-size:42px;font-weight:700;color:#fff;line-height:1.1;margin-top:4px;}
.m-value.m-long{font-size:25px;line-height:1.25;overflow-wrap:anywhere;margin-top:8px;}
.m-note{font-size:13px;color:var(--mint2);opacity:.85;margin-top:2px;}
.card-title{font-family:var(--display);font-size:23px;font-weight:700;color:#fff;margin-bottom:6px;}
.card-copy{font-size:15px;line-height:1.65;color:var(--mint);}
.card-copy b{color:#fff;}
.card ul, .card-copy ul{margin:6px 0 0 18px;padding:0;}
.card li{margin:4px 0;color:var(--mint);font-size:15px;line-height:1.6;}

/* ---------- panels (sections of the prediction form) ---------- */
div[data-testid="stVerticalBlock"]:has(> div.element-container .panel-anchor),
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .panel-anchor){
background:rgba(255,255,255,.07);
border:1px solid var(--line);border-radius:18px;padding:22px 24px 18px;margin-bottom:6px;
box-shadow:0 10px 30px rgba(0,0,0,.16);
}
div.element-container:has(.panel-anchor), div[data-testid="stElementContainer"]:has(.panel-anchor),
div.element-container:has(.cta-anchor), div[data-testid="stElementContainer"]:has(.cta-anchor){display:none;}
.sec-head{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap;margin-bottom:8px;}
.sec-title{font-family:var(--display);font-size:25px;font-weight:700;color:#fff;line-height:1.15;}
.sec-title::before{content:"";display:inline-block;width:11px;height:11px;border-radius:50%;background:var(--amber);margin-right:11px;vertical-align:middle;position:relative;top:-2px;}
.sec-sub{font-size:14.5px;color:var(--mint2);margin-top:3px;max-width:70ch;padding-left:22px;}
.badge{font-size:12px;font-weight:700;letter-spacing:.3px;padding:5px 13px;border-radius:999px;white-space:nowrap;}
.badge-user{color:#fff;border:1px solid var(--amber);background:rgba(217,119,6,.55);}
.badge-auto{color:#fff;border:1px solid var(--teal2);background:rgba(15,123,114,.75);}
.badge-select{color:var(--mint);border:1px solid var(--line);background:rgba(255,255,255,.10);}
.chips{display:flex;gap:10px;flex-wrap:wrap;margin:8px 0 4px;}
.chip{font-size:13.5px;color:var(--mint);padding:6px 14px;border-radius:999px;background:rgba(255,255,255,.09);border:1px solid var(--line);}
.chip b{color:#fff;margin-left:6px;}
.callout{padding:13px 18px;border-radius:14px;font-size:14.5px;line-height:1.6;margin:10px 0;border:1px solid rgba(43,163,154,.55);color:#fff;background:rgba(15,123,114,.62);}
.callout b{color:#fff;}
.callout.warn{background:rgba(217,119,6,.16);border-color:rgba(242,163,58,.6);color:var(--mint);}
.callout.warn b{color:#fff;}
.mini{padding:14px 16px;border-radius:14px;background:rgba(43,163,154,.14);border:1px solid rgba(43,163,154,.5);}
.mini .m-label::before{background:var(--teal2);}
.mini .m-value{font-size:30px;}

/* ---------- inputs ---------- */
div[data-baseweb="select"] > div, div[data-baseweb="input"], div[data-baseweb="base-input"]{
background:#0C3D37 !important;border-color:rgba(234,245,242,.24) !important;border-radius:11px !important;color:#fff !important;
}
div[data-baseweb="select"] > div:hover, div[data-baseweb="input"]:hover{border-color:var(--teal2) !important;}
div[data-baseweb="select"] *, div[data-baseweb="input"] input{color:#fff !important;}
div[data-baseweb="select"] svg{fill:var(--mint2) !important;}
input::placeholder{color:#8FB8B0 !important;}
div[data-baseweb="popover"] ul, div[data-baseweb="menu"]{background:#0F3B36 !important;}
div[data-baseweb="popover"] li{color:#fff !important;}
div[data-baseweb="popover"] li:hover{background:rgba(43,163,154,.28) !important;}
.stNumberInput button{background:#0C3D37 !important;color:var(--mint) !important;border-color:rgba(234,245,242,.24) !important;}
div[role="radiogroup"]{gap:8px;}
div[role="radiogroup"] > label{background:#0C3D37;border:1px solid var(--line);padding:7px 16px;border-radius:999px;transition:border-color .2s ease,background .2s ease;}
div[role="radiogroup"] > label:hover{border-color:var(--teal2);}
div[role="radiogroup"] > label:has(input:checked){border-color:var(--teal2);background:rgba(15,123,114,.85);}
[data-testid="stExpander"]{background:rgba(255,255,255,.06);border:1px solid var(--line);border-radius:14px;}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p{color:#fff !important;font-weight:700;}
.stSpinner > div > div{border-top-color:var(--amber) !important;}


/* ---------- widgets (current Streamlit widget structure) ---------- */
[data-testid="stSelectbox"] div:has(> input), [data-testid="stSelectbox"] div[data-baseweb="select"] > div{
background:#0C3D37 !important;border:1px solid rgba(234,245,242,.24) !important;border-radius:11px !important;
}
[data-testid="stSelectbox"] div:has(> input):hover{border-color:var(--teal2) !important;}
[data-testid="stSelectbox"] input, [data-testid="stSelectbox"] [data-baseweb="select"] span,
[data-testid="stNumberInputField"]{color:#fff !important;-webkit-text-fill-color:#fff !important;caret-color:#fff;}
[data-testid="stSelectbox"] svg{fill:var(--mint2) !important;color:var(--mint2) !important;}
[data-testid="stNumberInputContainer"]{background:#0C3D37 !important;border:1px solid rgba(234,245,242,.24) !important;border-radius:11px !important;overflow:hidden;}
[data-testid="stNumberInputContainer"]:hover, [data-testid="stNumberInputContainer"]:focus-within{border-color:var(--teal2) !important;}
[data-testid="stNumberInputContainer"] button{background:rgba(15,123,114,.55) !important;color:#fff !important;border:0 !important;}
[data-testid="stNumberInputContainer"] button:hover{background:var(--teal) !important;}
[data-testid="stNumberInputContainer"] svg{fill:#fff !important;color:#fff !important;}
[data-baseweb="popover"] [role="listbox"], [data-baseweb="popover"] ul{background:#0F3B36 !important;}
[data-baseweb="popover"] li, [data-baseweb="popover"] [role="option"]{color:#fff !important;background:transparent !important;}
[data-baseweb="popover"] [role="option"]:hover, [data-baseweb="popover"] [aria-selected="true"]{background:rgba(43,163,154,.30) !important;}
[data-testid="stTooltipIcon"], [data-testid="stTooltipIcon"] svg{color:var(--mint2) !important;fill:var(--mint2) !important;}
div[role="radiogroup"] label:has(input:checked) > div:first-child, div[role="radiogroup"] label:has(input:checked) > div:first-child *{
background-color:var(--amber) !important;border-color:var(--amber) !important;}
div[role="radiogroup"] label p, div[role="radiogroup"] label span{color:#fff !important;}
.stApp [data-testid="stSidebar"] .stButton > button{justify-content:flex-start !important;}


[data-testid="stSelectboxVirtualDropdown"], [data-testid="stSelectboxVirtualDropdown"] [role="listbox"]{background:#0F3B36 !important;}
[data-testid="stSelectboxVirtualDropdown"] [role="option"]{background:transparent !important;color:#fff !important;}
[data-testid="stSelectboxVirtualDropdown"] [role="option"] *{color:#fff !important;}
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover, [data-testid="stSelectboxVirtualDropdown"] [role="option"][aria-selected="true"]{background:rgba(43,163,154,.32) !important;}
label[data-testid="stRadioOption"] > span{background:transparent !important;border-color:var(--mint2) !important;}
label[data-testid="stRadioOption"] > div > div:first-child{background-color:rgba(234,245,242,.14) !important;border:1px solid var(--mint2) !important;}
label[data-testid="stRadioOption"]:has(input:checked) > span{border-color:var(--amber) !important;}
label[data-testid="stRadioOption"]:has(input:checked) > div > div:first-child{background-color:var(--amber) !important;border-color:var(--amber) !important;}
.stApp [data-testid="stSidebar"] .stButton > button > div, .stApp [data-testid="stSidebar"] .stButton [data-testid="stMarkdownContainer"]{width:100%;justify-content:flex-start !important;text-align:left !important;}

[data-testid="stSidebarCollapseButton"] button, [data-testid="stSidebarCollapseButton"] span, [data-testid="stSidebarCollapseButton"] svg,
[data-testid="stExpandSidebarButton"] button, [data-testid="stExpandSidebarButton"] span, [data-testid="stExpandSidebarButton"] svg,
[data-testid="stSidebarCollapsedControl"] svg{color:var(--mint) !important;fill:var(--mint) !important;}
[data-testid="stToolbar"] *, [data-testid="stHeader"] button{color:var(--mint2) !important;}

/* ---------- buttons ---------- */
.stApp .stButton > button{border-radius:12px;min-height:44px;font-weight:700;border:1px solid rgba(234,245,242,.30);background:rgba(255,255,255,.08);color:#fff;transition:transform .18s ease,box-shadow .2s ease,filter .2s ease,border-color .2s ease,background .2s ease;}
.stApp .stButton > button:hover{border-color:var(--teal2);background:rgba(43,163,154,.20);color:#fff;transform:translateY(-1px);}
.stApp .stButton > button[kind="primary"], .stApp .stButton > button[data-testid="stBaseButton-primary"]{
background:linear-gradient(135deg,#F2A33A,#D97706 55%,#B45309);color:#fff;border:0;box-shadow:0 6px 20px rgba(217,119,6,.32);
}
.stApp .stButton > button[kind="primary"]:hover, .stApp .stButton > button[data-testid="stBaseButton-primary"]:hover{
transform:translateY(-2px);box-shadow:0 12px 32px rgba(217,119,6,.5);filter:brightness(1.07);color:#fff;
}
.stApp .stButton > button:active{transform:translateY(0) scale(.99);}
.stApp .stButton > button p{color:inherit;}
div[data-testid="stVerticalBlock"]:has(> div.element-container .cta-anchor) .stButton > button,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .cta-anchor) .stButton > button{
min-height:68px;font-size:1.2rem;border-radius:999px;letter-spacing:.4px;
}
div[data-testid="stVerticalBlock"]:has(> div.element-container .cta-anchor) .stButton > button p,
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .cta-anchor) .stButton > button p{font-size:1.2rem;font-weight:800;}

/* ---------- result ---------- */
.result{animation:rise .6s cubic-bezier(.2,.7,.2,1) both;}
.gauge{width:100%;max-width:380px;display:block;margin:0 auto;}
.gauge-num{font-family:var(--display);font-size:40px;font-weight:700;fill:#fff;}
.gauge-cap{font-size:10.5px;fill:#BFE3DC;font-family:var(--body);}
.gauge-fill{animation:gaugeFill 1.2s cubic-bezier(.2,.7,.2,1) both;}
.risk-chip{display:inline-block;font-family:var(--display);font-weight:700;font-size:22px;padding:4px 18px;border-radius:999px;border:1px solid currentColor;background:rgba(0,0,0,.14);}
.rail{position:relative;height:10px;border-radius:99px;background:rgba(234,245,242,.16);margin:22px 0 8px;}
.rail-fill{position:absolute;left:0;top:0;bottom:0;border-radius:99px;animation:grow 1.1s cubic-bezier(.2,.7,.2,1) both;}
.rail-mark{position:absolute;top:-6px;width:2px;height:22px;background:#fff;border-radius:2px;}
.rail-legend{display:flex;justify-content:space-between;font-size:12.5px;color:var(--mint2);}

/* ---------- tables ---------- */
.tbl-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:14px;background:rgba(15,47,43,.45);}
.tbl{width:100%;border-collapse:collapse;font-size:14.5px;}
.tbl th{text-align:left;color:#fff;font-weight:700;padding:12px 14px;border-bottom:1px solid var(--line);background:rgba(15,123,114,.85);white-space:nowrap;}
.tbl td{padding:10px 14px;border-bottom:1px solid rgba(234,245,242,.09);color:var(--mint);vertical-align:top;}
.tbl, .tbl th, .tbl td{border-left:0 !important;border-right:0 !important;}
.tbl{border:0 !important;}
.tbl tr:last-child td{border-bottom:0;}
.tbl tr:hover td{background:rgba(43,163,154,.12);}
.tbl td:first-child{color:#fff;font-weight:700;}

/* ---------- author ---------- */
.avatar{width:84px;height:84px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-family:var(--display);font-weight:700;font-size:36px;color:#fff;background:linear-gradient(135deg,#F2A33A,#D97706 60%,#B45309);box-shadow:0 10px 30px rgba(217,119,6,.35);}
.kv{display:grid;grid-template-columns:170px 1fr;gap:10px 18px;margin-top:8px;}
.kv .k{color:var(--mint2);font-size:14.5px;}
.kv .v{color:#fff;font-weight:700;font-size:16px;}

.site-footer{margin-top:40px;padding:18px 0 4px;border-top:1px solid var(--line);text-align:center;font-size:14px;color:var(--mint2);}
.site-footer b{color:var(--amber2);font-weight:700;}

@keyframes rise{from{opacity:0;transform:translateY(12px);}to{opacity:1;transform:none;}}
@keyframes gaugeFill{from{stroke-dashoffset:251.327;}}
@keyframes grow{from{width:0;}}
@media (prefers-reduced-motion: reduce){
.hero,.card.lift,.result,.gauge-fill,.rail-fill{animation:none !important;}
*{transition:none !important;}
}
@media (max-width:768px){
.block-container{padding-left:1rem !important;padding-right:1rem !important;}
.hero{padding:22px 18px;}
.hero-aside{flex-basis:100%;}
.kv{grid-template-columns:1fr;gap:2px 0;}
.kv .v{margin-bottom:8px;}
.sec-sub{padding-left:0;}
div[data-testid="stVerticalBlock"]:has(> div.element-container .panel-anchor),
div[data-testid="stVerticalBlock"]:has(> div[data-testid="stElementContainer"] .panel-anchor){padding:16px 14px;}
}
</style>
"""


# =========================================================
# UI HELPERS
# =========================================================

def esc(value):
    return html.escape(str(value))


def compact(markup):
    """Strip indentation and blank lines so Markdown never treats HTML as code."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


def render(markup):
    st.markdown(compact(markup), unsafe_allow_html=True)


def hero(kicker, title, text, aside=""):
    render(
        f'<div class="hero"><div class="hero-main">'
        f'<div class="hero-kicker">{esc(kicker)}</div><h1>{esc(title)}</h1><p>{esc(text)}</p>'
        f'</div>{aside}</div>'
    )


def metric_card(label, value, note="", index=0):
    note_html = f'<div class="m-note">{esc(note)}</div>' if note else ""
    return (
        f'<div class="card lift" style="--i:{index}"><div class="m-label">{esc(label)}</div>'
        f'<div class="m-value{" m-long" if len(str(value)) > 11 else ""}">{esc(value)}</div>{note_html}</div>'
    )


def info_card(title, body_html, index=0):
    return (
        f'<div class="card lift" style="--i:{index}"><div class="card-title">{esc(title)}</div>'
        f'<div class="card-copy">{body_html}</div></div>'
    )


def section_header(title, subtitle="", badge=None, kind="select"):
    badge_html = f'<span class="badge badge-{kind}">{esc(badge)}</span>' if badge else ""
    sub = f'<div class="sec-sub">{esc(subtitle)}</div>' if subtitle else ""
    render(
        f'<div class="sec-head"><div><div class="sec-title">{esc(title)}</div>{sub}</div>{badge_html}</div>'
    )


def callout(text, warn=False):
    render(f'<div class="callout{" warn" if warn else ""}">{text}</div>')


def panel():
    """Container that the stylesheet turns into a card (progressive enhancement)."""
    box = st.container()
    with box:
        render('<div class="panel-anchor"></div>')
    return box


def html_table(headers, rows):
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{esc(cell)}</td>" for cell in row) + "</tr>" for row in rows
    )
    return (
        f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{head}</tr></thead>'
        f'<tbody>{body}</tbody></table></div>'
    )


def searchable_select(label, options, key, placeholder, help_text=None):
    """Type-to-search selectbox with no pre-selected value."""
    try:
        return st.selectbox(
            label, options, index=None, placeholder=placeholder, key=key, help=help_text
        )
    except TypeError:  # older Streamlit without index=None / placeholder
        sentinel = "- Select -"
        choice = st.selectbox(label, [sentinel, *options], key=f"{key}_legacy", help=help_text)
        return None if choice == sentinel else choice


def themed_chart(chart, height=260):
    return (
        chart.properties(height=height)
        .configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#BFE3DC", titleColor="#BFE3DC",
            gridColor="rgba(234,245,242,.10)", domainColor="rgba(234,245,242,.28)",
            tickColor="rgba(234,245,242,.28)", labelFontSize=12, titleFontSize=12,
        )
        .configure_legend(labelColor="#EAF5F2", titleColor="#BFE3DC", orient="bottom", labelFontSize=13)
    )


def show_chart(chart):
    st.altair_chart(chart, use_container_width=True, theme=None)


def gauge_svg(probability, color):
    length = 251.327  # half circumference for r = 80
    clamped = min(max(probability, 0.0), 100.0)
    offset = length * (1 - clamped / 100)
    return (
        f'<svg viewBox="0 0 200 124" class="gauge" role="img" '
        f'aria-label="Dismissal probability {probability:.1f} percent">'
        f'<path d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="rgba(234,245,242,.18)" '
        f'stroke-width="14" stroke-linecap="round"/>'
        f'<path class="gauge-fill" d="M 20 100 A 80 80 0 0 1 180 100" fill="none" stroke="{color}" '
        f'stroke-width="14" stroke-linecap="round" stroke-dasharray="{length}" '
        f'style="stroke-dashoffset:{offset:.3f}"/>'
        f'<text x="100" y="90" text-anchor="middle" class="gauge-num">{probability:.1f}%</text>'
        f'<text x="100" y="108" text-anchor="middle" class="gauge-cap">estimated dismissal probability</text>'
        f'<text x="20" y="121" text-anchor="middle" class="gauge-cap">0</text>'
        f'<text x="180" y="121" text-anchor="middle" class="gauge-cap">100</text>'
        f'</svg>'
    )


BALL_LOGO = (
    '<svg width="42" height="42" viewBox="0 0 42 42" aria-hidden="true">'
    '<defs><radialGradient id="ballg" cx="35%" cy="30%"><stop offset="0" stop-color="#F7B955"/>'
    '<stop offset="1" stop-color="#B45309"/></radialGradient></defs>'
    '<circle cx="21" cy="21" r="19" fill="url(#ballg)"/>'
    '<path d="M9 9 C17 16 17 26 9 33" stroke="#FFFFFF" stroke-width="1.5" fill="none" stroke-dasharray="2 2.4"/>'
    '<path d="M33 9 C25 16 25 26 33 33" stroke="#FFFFFF" stroke-width="1.5" fill="none" stroke-dasharray="2 2.4"/>'
    '</svg>'
)


# =========================================================
# NAVIGATION
# =========================================================

if "active_page" not in st.session_state:
    st.session_state.active_page = "Dashboard"


def navigate(page_name):
    st.session_state.active_page = page_name


st.markdown(compact(STYLES), unsafe_allow_html=True)

with st.sidebar:
    render(
        f'<div class="brand">{BALL_LOGO}<div><div class="brand-title">PSL Risk Lab</div>'
        f'<div class="brand-sub">Batter dismissal analytics</div></div></div>'
    )
    for name, icon in NAV_ITEMS:
        st.button(
            f"{icon}   {name}",
            key=f"nav_{name}",
            use_container_width=True,
            type="primary" if st.session_state.active_page == name else "secondary",
            on_click=navigate,
            args=(name,),
        )
    render(
        f'<div class="side-status">'
        f'<div><span class="dot {"dot-ok" if model_loaded else "dot-bad"}"></span>'
        f'Random Forest model {"ready" if model_loaded else "unavailable"}</div>'
        f'<div><span class="dot {"dot-ok" if dataset_loaded else "dot-bad"}"></span>'
        f'PSL dataset {"ready" if dataset_loaded else "unavailable"}</div></div>'
    )

page = st.session_state.active_page


# =========================================================
# PAGE: DASHBOARD
# =========================================================

def render_dashboard():
    aside = ""
    if summary and summary["dismissals"] > 0:
        one_in = summary["records"] / summary["dismissals"]
        aside = (
            '<div class="hero-aside"><div class="aside-label">Across the full dataset</div>'
            f'<div class="aside-num">1 in {one_in:,.0f}</div>'
            '<div class="aside-note">delivery records is a recorded batter dismissal</div></div>'
        )
    hero(
        "Pakistan Super League analytics",
        "Batter dismissal risk",
        "Estimate how likely a batter is to be dismissed in a chosen match situation, "
        "using ball-by-ball PSL history and a trained Random Forest classifier.",
        aside,
    )

    for message in load_errors:
        st.error(message)
    if not summary:
        callout("Dataset statistics are unavailable. Check that the processed PSL dataset loads correctly.", warn=True)
        return

    n_features = (
        model_artifact.get("number_of_features", len(FEATURE_COLUMNS))
        if model_loaded and isinstance(model_artifact, dict) else len(FEATURE_COLUMNS)
    )
    cards = [
        ("Delivery records", f"{summary['records']:,}", "Rows in the processed dataset"),
        ("Matches", f"{summary['matches']:,}" if summary["matches"] is not None else "N/A", "Unique matches in the dataset"),
        ("Batters", f"{summary['batters']:,}", "Distinct batters"),
        ("Bowlers", f"{summary['bowlers']:,}", "Distinct bowlers"),
        ("Recorded dismissals", f"{summary['dismissals']:,}", f"{summary['rate']:.2f}% of delivery records"),
        ("Model input features", f"{n_features}", "Fixed feature set and order"),
    ]
    for row_start in (0, 3):
        cols = st.columns(3)
        for offset, col in enumerate(cols):
            label, value, note = cards[row_start + offset]
            with col:
                render(metric_card(label, value, note, row_start + offset))
    st.write("")

    left, right = st.columns(2)
    with left:
        with panel():
            section_header("Dismissal and non-dismissal records", "Share of delivery records by outcome.")
            donut_df = pd.DataFrame({
                "Outcome": ["No dismissal", "Dismissal"],
                "Records": [summary["non_dismissals"], summary["dismissals"]],
            })
            donut_df["Share"] = (donut_df["Records"] / donut_df["Records"].sum() * 100).round(2).astype(str) + "%"
            donut = alt.Chart(donut_df).mark_arc(innerRadius=62, outerRadius=105, stroke="#0B4A43", strokeWidth=2).encode(
                theta=alt.Theta("Records:Q"),
                color=alt.Color("Outcome:N", scale=alt.Scale(
                    domain=["No dismissal", "Dismissal"], range=["#2BA39A", "#D97706"]), legend=alt.Legend(title=None)),
                tooltip=["Outcome:N", alt.Tooltip("Records:Q", format=","), "Share:N"],
            )
            show_chart(themed_chart(donut, 280))
            callout(
                f"Only {summary['rate']:.2f}% of delivery records are dismissals, so the target is heavily "
                "imbalanced. See Model Information for how this affects the model."
            )
    with right:
        with panel():
            section_header("Dismissal rate by innings phase", "Share of delivery records in each phase that are dismissals.")
            if "phase" in summary:
                bars = alt.Chart(summary["phase"]).mark_bar(
                    cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#D97706"
                ).encode(
                    x=alt.X("Phase:N", sort=summary["phase_order"], title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Rate:Q", title="Dismissal rate (%)"),
                    tooltip=[
                        "Phase:N",
                        alt.Tooltip("Records:Q", format=","),
                        alt.Tooltip("Dismissals:Q", format=","),
                        alt.Tooltip("Rate:Q", title="Rate (%)", format=".2f"),
                    ],
                )
                show_chart(themed_chart(bars, 280))
            else:
                callout("The dataset has no innings_phase column, so this chart is unavailable.", warn=True)

    with panel():
        section_header("Delivery records by season", "Hover a bar for dismissals and the dismissal rate in that season.")
        season_df = summary["season_table"]
        order = sort_seasons(season_df["season"])
        season_chart = alt.Chart(season_df).mark_bar(
            cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#2BA39A"
        ).encode(
            x=alt.X("season:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Records:Q", title="Delivery records"),
            tooltip=[
                alt.Tooltip("season:N", title="Season"),
                alt.Tooltip("Records:Q", format=","),
                alt.Tooltip("Dismissals:Q", format=","),
                alt.Tooltip("Rate:Q", title="Dismissal rate (%)", format=".2f"),
            ],
        )
        show_chart(themed_chart(season_chart, 260))

    st.write("")
    nav_cards = [
        ("Batter Analysis", "Set up a match scenario and get a dismissal-risk estimate."),
        ("Model Information", "See the model settings, the 18 input features and the limits of the model."),
        ("About Project", "Read the problem, objectives, data and method behind the project."),
    ]
    cols = st.columns(3)
    for index, (col, (title, text)) in enumerate(zip(cols, nav_cards)):
        with col:
            render(info_card(title, esc(text), index))
            st.button("Open", key=f"dash_open_{index}", use_container_width=True,
                      on_click=navigate, args=(title,))


# =========================================================
# PAGE: BATTER ANALYSIS (PREDICTION)
# =========================================================

def render_prediction_page():
    hero(
        "Prediction workspace",
        "Batter dismissal-risk analyzer",
        "Describe a future match situation, then enter the batter's innings figures just before "
        "the delivery. The saved Random Forest returns the estimated chance of a dismissal.",
    )
    for message in load_errors:
        st.error(message)
    if not (model_loaded and dataset_loaded):
        st.error("The model or dataset is unavailable. Check the project paths and files.")
        return
    missing = [c for c in REQUIRED_COLUMNS if c not in dataset.columns]
    if missing:
        st.error(f"Required dataset columns are missing: {missing}")
        return

    history = prepare_history_frame(dataset)
    players = sorted(
        set(dataset["batter"].dropna().astype(str))
        | set(dataset["bowler"].dropna().astype(str))
        | set(dataset["non_striker"].dropna().astype(str))
    )
    teams = sorted(dataset["batting_team"].dropna().astype(str).unique())
    dataset_seasons = sort_seasons(dataset["season"].dropna().astype(str).unique())
    future_seasons = future_season_labels(dataset_seasons)
    season_options = dataset_seasons + future_seasons
    if not players or not teams or not season_options:
        st.error("Player, team or season information is unavailable in the dataset.")
        return

    # ---- 1. Match scenario -------------------------------------------------
    with panel():
        section_header("Match scenario", "Pick the season, format and the exact point in the innings.",
                       "Your selection", "select")
        c1, c2 = st.columns(2)
        with c1:
            season = st.selectbox(
                "Season",
                season_options,
                index=min(len(dataset_seasons), len(season_options) - 1),
                format_func=lambda s: f"{s} (not in dataset)" if s in future_seasons else s,
                key="pred_season",
                help="The only season/date input. Historical statistics use earlier seasons only.",
            )
        with c2:
            match_format = st.radio("Match format", ["Regular", "Super Over"], horizontal=True, key="pred_format")
        is_super_over = match_format == "Super Over"
        tag = "so" if is_super_over else "reg"

        c3, c4, c5, c6 = st.columns(4)
        with c3:
            innings = st.selectbox("Innings", [3, 4] if is_super_over else [1, 2], key=f"pred_innings_{tag}")
        with c4:
            batting_team = st.selectbox("Batting team", teams, key="pred_team")
        with c5:
            over = st.selectbox(
                "Over", [1] if is_super_over else list(range(1, 21)),
                key=f"pred_over_{tag}", disabled=is_super_over,
                help="A Super Over is always over 1." if is_super_over else "Regular innings: overs 1-20.",
            )
        with c6:
            ball_number = st.selectbox("Ball", list(range(1, 7)), key="pred_ball",
                                       format_func=lambda v: f"Ball {v}")

        phase = get_innings_phase(int(over), is_super_over)
        position = round((int(over) - 1) + int(ball_number) / 10, 1)
        render(
            f'<div class="chips"><span class="chip">Phase<b>{esc(phase)}</b></span>'
            f'<span class="chip">Model position<b>over {int(over)}, actual_delivery {position}</b></span></div>'
        )
        if season in future_seasons:
            callout(
                f"Season {esc(season)} is not in the dataset, so the model has not seen this season label. "
                "Whether it can score an unseen season depends on how the saved pipeline encodes categories; "
                "an error will be shown if it cannot.", warn=True)

    # ---- 2. Players --------------------------------------------------------
    with panel():
        section_header("Players", "Type to search any player in the dataset.", "Your selection", "select")
        p1, p2, p3 = st.columns(3)
        with p1:
            batter = searchable_select("Batter", players, "pred_batter", "Search for a batter")
        with p2:
            bowler = searchable_select("Bowler", players, "pred_bowler", "Search for a bowler")
        with p3:
            non_striker = searchable_select(
                "Non-striker", [p for p in players if p != batter],
                f"pred_non_striker_{batter}", "Search for a non-striker",
            )

    # ---- 3. Current innings (entered by the user) --------------------------
    with panel():
        section_header(
            "Current innings",
            "Enter the figures immediately before the delivery. These are your inputs; the app cannot verify them.",
            "Entered by you", "user",
        )
        s1, s2, s3 = st.columns(3)
        with s1:
            previous_runs = st.number_input(
                "Batter runs so far", min_value=0, max_value=30 if is_super_over else 500,
                value=0, step=1, key=f"pred_runs_{tag}")
        with s2:
            previous_delivery_records = st.number_input(
                "Batter delivery records so far", min_value=0, max_value=5 if is_super_over else 300,
                value=0, step=1, key=f"pred_records_{tag}",
                help="Use the dataset's record-count convention, not official balls faced.")
        with s3:
            previous_innings_dismissals = st.number_input(
                "Dismissals earlier this innings", min_value=0, max_value=2 if is_super_over else 10,
                value=0, step=1, key=f"pred_dismissals_{tag}",
                help="Counts batter_dismissed records before this delivery, as in the training notebook.")

    # ---- 4. Historical record (calculated) ---------------------------------
    historical_stats = None
    with panel():
        section_header(
            "Historical record before this season",
            "Calculated automatically from dataset seasons earlier than the selected one.",
            "Calculated automatically", "auto",
        )
        if not batter:
            callout("Select a batter to see their historical record.")
        else:
            try:
                historical_stats = get_previous_season_history(history, batter, season)
            except ValueError as error:
                st.error(str(error))
            if historical_stats:
                h = st.columns(4)
                items = [
                    ("Runs", f"{historical_stats['previous_match_runs']:,}"),
                    ("Delivery records", f"{historical_stats['previous_match_delivery_records']:,}"),
                    ("Dismissals", f"{historical_stats['previous_match_dismissals']:,}"),
                    ("Strike rate", f"{historical_stats['previous_match_strike_rate']:.2f}"),
                ]
                for col, (label, value) in zip(h, items):
                    with col:
                        render(f'<div class="mini"><div class="m-label">{label}</div><div class="m-value">{value}</div></div>')
                used = historical_stats["seasons_used"]
                available = historical_stats["seasons_available"]
                if not available:
                    basis = (f"No dataset season is earlier than {esc(season)}, so these values are 0 because no "
                             "earlier records exist, not because the batter scored 0.")
                elif not used:
                    basis = (f"This batter has no records in the earlier seasons ({esc(available[0])} to "
                             f"{esc(available[-1])}), so these values are 0.")
                else:
                    matches = historical_stats["matches_used"]
                    match_text = f" across {matches:,} matches" if matches is not None else ""
                    basis = (f"Built from {esc(used[0])} to {esc(used[-1])}{match_text}. "
                             f"Nothing from {esc(season)} or later is used.")
                callout(
                    f"{basis} The app has no match date, so it cannot separate earlier and later games within the "
                    "selected season; the whole season is excluded to avoid future-data leakage. For a season that is "
                    "already in the dataset this can be lower than the history the model saw in training.",
                    warn=True,
                )

    # ---- Analyze -----------------------------------------------------------
    cta = st.container()
    with cta:
        render('<div class="cta-anchor"></div>')
        analyze = st.button("Analyze dismissal risk", type="primary", use_container_width=True, key="pred_analyze")

    if analyze:
        st.session_state.prediction_result = None
        errors = validate_scenario(batter, bowler, non_striker, is_super_over,
                                   previous_runs, previous_delivery_records, previous_innings_dismissals)
        if errors:
            for message in errors:
                st.error(message)
        elif historical_stats is None:
            st.error("Historical statistics could not be calculated for this season and batter.")
        else:
            try:
                with st.spinner("Running the Random Forest..."):
                    features = build_prediction_features(
                        season=season, innings=int(innings), batting_team=batting_team,
                        over=int(over), ball_number=int(ball_number), batter=batter, bowler=bowler,
                        non_striker=non_striker, is_super_over=is_super_over,
                        previous_runs=int(previous_runs),
                        previous_delivery_records=int(previous_delivery_records),
                        previous_innings_dismissals=int(previous_innings_dismissals),
                        historical_stats=historical_stats,
                    )
                    input_data = make_input_frame(features, dataset)
                    probability = predict_dismissal_probability(model, input_data)
                st.session_state.prediction_result = {
                    "probability": probability,
                    "features": features,
                    "format": match_format,
                    "ball": int(ball_number),
                    "matchup": get_matchup_history(history, batter, bowler, season),
                    "soft_warning": int(previous_delivery_records) > (int(over) - 1) * 6 + (int(ball_number) - 1),
                }
            except Exception as error:  # noqa: BLE001
                st.error(f"Prediction could not be generated: {error}")

    result = st.session_state.get("prediction_result")
    if result:
        render_prediction_result(result)


def render_prediction_result(result):
    probability = result["probability"]
    features = result["features"]
    label, color, interpretation = risk_band(probability)
    model_name = (
        model_artifact.get("model_type", "Random Forest") if isinstance(model_artifact, dict) else "Random Forest"
    )

    st.write("")
    section_header("Prediction result", "Estimate for the scenario submitted above.")

    base_rate = summary["rate"] if summary else None
    rail = ""
    if base_rate is not None:
        ratio = f" That is about {probability / base_rate:.1f} times the dataset's average." if base_rate > 0 else ""
        rail = (
            f'<div class="rail"><div class="rail-fill" style="width:{min(probability, 100):.2f}%;background:{color}"></div>'
            f'<div class="rail-mark" style="left:{min(base_rate, 100):.2f}%"></div></div>'
            f'<div class="rail-legend"><span>0%</span><span>White marker: dataset average {base_rate:.2f}%</span><span>100%</span></div>'
            f'<div class="card-copy" style="margin-top:10px">{esc(ratio.strip())}</div>' if ratio else
            f'<div class="rail"><div class="rail-fill" style="width:{min(probability, 100):.2f}%;background:{color}"></div>'
            f'<div class="rail-mark" style="left:{min(base_rate, 100):.2f}%"></div></div>'
        )

    left, right = st.columns([1, 1])
    with left:
        render(
            f'<div class="card result">{gauge_svg(probability, color)}'
            f'<div style="text-align:center;margin-top:6px"><span class="risk-chip" style="color:{color}">{label} risk</span></div>'
            f'<div class="card-copy" style="text-align:center;margin-top:10px">{esc(interpretation)}</div>'
            f'{rail}</div>'
        )
    with right:
        pos = (f"Super Over, ball {result['ball']}" if features["is_super_over"]
               else f"Over {features['over']}, ball {result['ball']}")
        rows = [
            ("Batter", features["batter"]), ("Bowler", features["bowler"]),
            ("Non-striker", features["non_striker"]), ("Batting team", features["batting_team"]),
            ("Season", features["season"]), ("Format", result["format"]),
            ("Innings", features["innings"]), ("Position", pos),
            ("Phase", features["innings_phase"]), ("Model", model_name),
        ]
        render(f'<div class="card result"><div class="card-title">Match situation</div>{html_table(["Item", "Value"], rows)}</div>')

    if result["soft_warning"]:
        callout("The delivery records entered are higher than the number of deliveries bowled before this ball. "
                "This can happen if the dataset counts extra records such as wides, but please double-check.", warn=True)

    m = result["matchup"]
    st.write("")
    section_header("Batter vs bowler", "Earlier seasons only. Shown for context and not used as a model input.",
                   "Display only", "select")
    cols = st.columns(4)
    for i, (col, (lab, val)) in enumerate(zip(cols, [
        ("Runs against bowler", f"{m['runs']:,}"), ("Delivery records", f"{m['deliveries']:,}"),
        ("Recorded dismissals", f"{m['dismissals']:,}"), ("Strike rate", f"{m['strike_rate']:.2f}"),
    ])):
        with col:
            render(metric_card(lab, val, "", i))
    if m["deliveries"] == 0:
        callout("No earlier-season records were found for this batter and bowler pairing.")

    with st.expander("View all 18 model inputs"):
        source_text = {
            "Selected": "Selected by you", "Entered by you": "Entered by you",
            "Derived": "Derived from your entries", "Calculated": "Calculated from earlier seasons",
        }
        rows = []
        for name in FEATURE_COLUMNS:
            value = features[name]
            shown = f"{value:.2f}" if isinstance(value, float) and name != "actual_delivery" else str(value)
            rows.append((name, shown, source_text[FEATURE_INFO[name][0]]))
        render(html_table(["Feature", "Value", "Source"], rows))

    callout(
        "<b>This is a model-based estimate, not a guarantee.</b> Current-innings figures are entered by you and "
        "cannot be verified, historical features use earlier seasons only, and the app is not connected to live "
        "match data. Risk labels are presentation bands, not calibrated thresholds.",
        warn=True,
    )


# =========================================================
# PAGE: MODEL INFORMATION
# =========================================================

def render_model_page():
    hero(
        "Machine learning engine",
        "Model information",
        "What the saved Random Forest contains, which inputs it uses, and where its estimates "
        "should be treated with care.",
    )
    for message in load_errors:
        st.error(message)
    if not model_loaded:
        st.error("The model is not loaded, so model details are unavailable.")
        return

    rows = model_parameter_rows()
    estimator = final_estimator(model)
    stored = lambda key, default="Not stored": (  # noqa: E731
        model_artifact.get(key, default) if isinstance(model_artifact, dict) else default
    )
    training_records = stored("training_records")
    if isinstance(training_records, (int, float)):
        training_records = f"{int(training_records):,}"
    cards = [
        ("Algorithm", str(rows[0][1]), "Ensemble of decision trees"),
        ("Trees", str(rows[1][1]), "Estimators in the forest"),
        ("Input features", str(stored("number_of_features", len(FEATURE_COLUMNS))), "Fixed set and order"),
        ("Training records", str(training_records), "From the saved model file"),
    ]
    cols = st.columns(4)
    for i, (col, (lab, val, note)) in enumerate(zip(cols, cards)):
        with col:
            render(metric_card(lab, val, note, i))
    st.write("")

    a, b = st.columns(2)
    with a:
        render(info_card(
            "Random Forest",
            "A Random Forest trains many decision trees on different random samples of the data and "
            "combines their votes. For each scenario, <b>predict_proba</b> averages the trees' class "
            "probabilities. This app reads the <b>class 1</b> value, the estimated chance of a dismissal.",
        ))
    with b:
        render(info_card(
            "Training and testing",
            "The app never retrains the model. It loads the saved file and only calls predict_proba. "
            "The split and training procedure live in the project notebooks; any details stored in the "
            "model file are listed further down this page.",
        ))

    st.write("")
    with panel():
        section_header("Model settings", "Read from the saved model file (or the fitted estimator when the file does not store a value).")
        render(html_table(["Parameter", "Value"], [(k, str(v)) for k, v in rows]))
        _ = estimator

    with panel():
        section_header("Model input features", "All 18 inputs, in the exact order the model expects.")
        render(html_table(
            ["#", "Feature", "Source in this app", "Meaning"],
            [(i + 1, name, FEATURE_INFO[name][0], FEATURE_INFO[name][1]) for i, name in enumerate(FEATURE_COLUMNS)],
        ))
        checks = verify_feature_order()
        if checks:
            for name, ok in checks:
                callout(f"{name}: {'matches the app feature order.' if ok else 'does NOT match the app feature order - review before use.'}", warn=not ok)
        else:
            callout("The saved model file does not store its own feature list, so the order could not be cross-checked here. The app builds the 18 columns in the order shown above.")

    with panel():
        section_header("Evaluation metrics", "Only values that exist in the saved model file are shown.")
        metrics = extract_artifact_metrics(model_artifact)
        if metrics:
            render(html_table(["Metric", "Value"], [(k, f"{v:.4f}") for k, v in metrics.items()]))
        else:
            callout("No evaluation metrics are stored in the model file, so none are shown here. "
                    "The results are in the training notebook; they are not reproduced or estimated by this app.")
        extra = artifact_detail_rows({r_key for r_key in ("model_type", "number_of_estimators", "number_of_features",
                                                          "training_records", "max_depth", "min_samples_split",
                                                          "min_samples_leaf", "class_weight", "random_state")}
                                     | set(metrics.keys()))
        if extra:
            st.write("")
            st.markdown("**Other details stored in the model file**")
            render(html_table(["Entry", "Value"], extra))

    with panel():
        section_header("Class imbalance", "Dismissals are rare compared with ordinary deliveries.")
        if summary:
            ratio = summary["non_dismissals"] / summary["dismissals"] if summary["dismissals"] else 0
            cols = st.columns(3)
            for i, (col, (lab, val, note)) in enumerate(zip(cols, [
                ("No dismissal (class 0)", f"{summary['non_dismissals']:,}", "Delivery records"),
                ("Dismissal (class 1)", f"{summary['dismissals']:,}", f"{summary['rate']:.2f}% of records"),
                ("Imbalance", f"{ratio:,.1f} : 1", "Class 0 to class 1"),
            ])):
                with col:
                    render(metric_card(lab, val, note, i))
        class_weight = rows[5][1]
        callout(
            f"Class weight in the saved model: <b>{esc(class_weight)}</b>. With imbalanced data a model can "
            "look accurate by always predicting 'no dismissal', so accuracy alone is misleading. Class weighting "
            "or similar techniques can also shift predicted probabilities away from raw frequencies, so "
            "treat the percentages as relative risk estimates."
        )

    with panel():
        section_header("Limitations", "Where the estimate should be used with care.")
        render(
            '<div class="card-copy"><ul>'
            "<li>The output is a statistical estimate from past PSL data, not a guarantee or a live prediction.</li>"
            "<li>Current-innings figures are typed in by the user and cannot be verified.</li>"
            "<li>Historical features use whole earlier seasons because the app takes no match date, so they can be lower than the history the model saw in training.</li>"
            "<li>A season, player or team the model never saw during training is handled by the saved pipeline's category encoding, and may be scored less reliably.</li>"
            "<li>The 18 inputs do not include pitch, weather, field placement, bowling plans or injuries.</li>"
            "<li>Probabilities are not guaranteed to be calibrated, and the model finds patterns, not causes.</li>"
            "</ul></div>"
        )


# =========================================================
# PAGE: ABOUT PROJECT
# =========================================================

def render_about_project():
    hero(
        "Academic AI project",
        "About the project",
        "Batter Dismissal-Risk Analysis System for PSL: machine learning applied to ball-by-ball "
        "Pakistan Super League data.",
    )
    seasons_text = (
        f"{summary['seasons'][0]} to {summary['seasons'][-1]}" if summary and summary["seasons"] else "the loaded seasons"
    )
    dataset_text = (
        f"The processed dataset holds <b>{summary['records']:,}</b> delivery records from "
        f"<b>{summary['matches']:,}</b> matches ({seasons_text}), with <b>{summary['batters']:,}</b> batters and "
        f"<b>{summary['bowlers']:,}</b> bowlers. Each row is one delivery record with match context, the players "
        "involved and whether the batter was dismissed."
        if summary and summary["matches"] is not None else
        "The project uses a processed ball-by-ball PSL dataset. Dataset statistics are unavailable right now."
    )

    blocks = [
        ("Problem statement",
         "A dismissal is a rare but decisive event in T20 cricket. Its likelihood depends on the batter, the bowler, "
         "the phase of the innings and the batter's recent and long-term form. The project asks whether these "
         "factors can be turned into a usable estimate of dismissal risk."),
        ("Objectives",
         "<ul><li>Prepare delivery-level PSL data for supervised learning.</li>"
         "<li>Engineer match-context and form features without target or future-data leakage.</li>"
         "<li>Train and evaluate a Random Forest classifier on an imbalanced target.</li>"
         "<li>Deliver the model through an interactive analytics application.</li></ul>"),
        ("Dataset overview", dataset_text),
        ("Feature engineering",
         "The model uses 18 features in four groups: <b>match context</b> (season, innings, team, over, delivery "
         "position, phase, Super Over flag), <b>players</b> (batter, bowler, non-striker), <b>current innings</b> "
         "(runs, delivery records, strike rate and dismissals so far) and <b>historical form</b> (the batter's "
         "earlier runs, delivery records, dismissals and strike rate). In this app, historical form uses only "
         "seasons before the one being predicted."),
        ("Machine learning approach",
         "A Random Forest classifier estimates the probability of class 1 (dismissal) for each scenario. "
         "Because dismissals are rare, the project treats class imbalance explicitly and reads the output as a "
         "probability rather than a hard yes or no."),
        ("Application purpose",
         "The application lets a user describe a future match scenario and see the model's risk estimate with "
         "supporting context. It is an academic decision-support prototype, not a live scoring or betting tool."),
    ]
    for i in range(0, len(blocks), 2):
        cols = st.columns(2)
        for j, col in enumerate(cols):
            if i + j < len(blocks):
                title, body = blocks[i + j]
                with col:
                    body_html = body if body.startswith("<") or "<b>" in body else esc(body)
                    render(info_card(title, body_html, i + j))
        st.write("")

    render(info_card(
        "Technology",
        "Python, pandas and NumPy for data handling, scikit-learn for the Random Forest, "
        "joblib for the saved model and Streamlit with Altair for the interface.",
    ))


# =========================================================
# PAGE: ABOUT AUTHOR
# =========================================================

def render_about_author():
    hero("The developer", "About the author",
         "The person behind this university Artificial Intelligence project.")
    details = [
        ("Author", "Danish Zamurd"),
        ("Project", "Batter Dismissal-Risk Analysis System for PSL"),
        ("Institution", "Pir Mehr Ali Shah Arid Agriculture University Rawalpindi, Sub Campus Attock"),
        ("Program", "BS Computer Science"),
        ("Project type", "University Artificial Intelligence Project"),
        ("Development year", "2026"),
    ]
    rows = "".join(f'<div class="k">{esc(k)}</div><div class="v">{esc(v)}</div>' for k, v in details)
    render(
        f'<div class="card"><div style="display:flex;gap:20px;align-items:center;flex-wrap:wrap">'
        f'<div class="avatar">DZ</div><div><div class="card-title" style="font-size:30px;margin:0">Danish Zamurd</div>'
        f'<div class="card-copy">BS Computer Science</div></div></div>'
        f'<div class="kv" style="margin-top:22px">{rows}</div></div>'
    )


# =========================================================
# ROUTER & FOOTER
# =========================================================

PAGE_RENDERERS = {
    "Dashboard": render_dashboard,
    "Batter Analysis": render_prediction_page,
    "Model Information": render_model_page,
    "About Project": render_about_project,
    "About Author": render_about_author,
}

PAGE_RENDERERS.get(page, render_dashboard)()

render(f'<div class="site-footer"><b>{esc(AUTHOR_CREDIT)}</b></div>')
