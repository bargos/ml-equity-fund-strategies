"""
Configuration file for:
ML-based Equity Fund Investment Strategies

This file centralizes all paths, parameters, and experimental settings
to ensure reproducibility and transparency.
"""

import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ============================================================
# Paths
# ============================================================
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")

# ============================================================
# Time settings
# ============================================================
START_DATE = "2023-01-01"
END_DATE = "2025-09-30"

TRADING_DAYS_PER_MONTH = 21
TRADING_DAYS_PER_YEAR = 252


# ============================================================
# Return horizons (targets)
# ============================================================
TARGET_HORIZONS = [1, 3]   # months ahead: R_{t+1}^{1M}, R_{t+1}^{3M}


# ============================================================
# Feature windows (months)
# ============================================================
FEATURE_WINDOWS = [1, 3, 6, 12, 24]


# ============================================================
# Performance indicators used as features
# ============================================================
FEATURES = [
    "Return",
    "Volatility",
    "Sharpe",
    "Beta",
    "TrackingError",
    "InformationRatio"
]


# ============================================================
# Classification settings
# ============================================================
N_CLASSES = 3

CLASS_LABELS = {
    0: "Low performance",
    1: "Average performance",
    2: "High performance"
}


# ============================================================
# Model training and rolling-expanding setup
# ============================================================
INITIAL_TRAIN_END = "2024-09-30"
EXPAND_STEP_MONTHS = 3
N_MODEL_RETRAININGS = 4   # total RF models per horizon (1M and 3M)
TOTAL_RF_MODELS = 8


# ============================================================
# Random Forest hyperparameters
# ============================================================
RF_PARAMS = {
    "n_estimators": 500,
    "max_depth": None,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "max_features": "sqrt",
    "bootstrap": True,
    "random_state": 42,
    "n_jobs": -1
}


# ============================================================
# Portfolio construction parameters
# ============================================================
N_SELECTED_FUNDS = 6
PORTFOLIO_COMBINATION_SIZE = 4
WEIGHTING_SCHEME = "equal"   # equal-weighted portfolios
REBALANCE_FREQUENCY_MONTHS = 3


# ============================================================
# Strategy labels
# ============================================================
STRATEGIES = {
    "S1": "ML strategy based on 1-month horizon",
    "S2": "ML strategy based on 3-month horizon",
    "S3": "Naive benchmark (top past 1M returns)"
}


# ============================================================
# Benchmarks
# ============================================================
BENCHMARKS = {
    "CDI": "Risk-free benchmark (Brazil)",
    "IBOV": "Broad equity market benchmark (Brazil)"
}


# ============================================================
# Reproducibility
# ============================================================
RANDOM_SEED = 42

