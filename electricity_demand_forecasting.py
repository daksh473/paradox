# %% [markdown]
# # 🔌 Electricity Demand Forecasting Pipeline
# **Objective:** Predict next hour's electricity demand (MW) for Bangladesh's power grid using classical ML (LightGBM).
#
# **Datasets:**
# - `PGCB_date_power_demand (1).xlsx` — Hourly demand data (target)
# - `weather_data.xlsx` — Hourly weather observations (Dhaka)
# - `economic_full_1 (1).csv` — Annual macroeconomic indicators (World Bank)
#
# **Model:** LightGBM Regressor with TimeSeriesSplit cross-validation

# %% [markdown]
# ---
# ## Step 1: Data Loading & Inspection
# Load all three datasets and examine their structure before any processing.

# %%
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# ── Load PGCB demand data ──
pgcb = pd.read_excel('PGCB_date_power_demand (1).xlsx')
print("=" * 60)
print("PGCB DEMAND DATA")
print("=" * 60)
print(f"Shape: {pgcb.shape}")
print(f"\nColumns: {list(pgcb.columns)}")
print(f"\nDtypes:\n{pgcb.dtypes}")
print(f"\nFirst 5 rows:")
pgcb.head()

# %%
print(f"Last 5 rows:")
pgcb.tail()

# %%
# ── Load Weather data ──
# The weather file has metadata in first 3 rows; real data starts at row 4
weather_raw = pd.read_excel('weather_data.xlsx', header=None)
print("=" * 60)
print("WEATHER DATA (raw first 5 rows)")
print("=" * 60)
print(weather_raw.head(5).to_string())

# Extract real header from row index 2 and data from row 3 onwards
weather_cols = weather_raw.iloc[2].values.tolist()
weather = weather_raw.iloc[3:].copy()
weather.columns = weather_cols
weather = weather.reset_index(drop=True)

# Clean column names
weather.columns = [
    'datetime', 'temperature_c', 'relative_humidity_pct',
    'apparent_temperature_c', 'precipitation_mm', 'dew_point_c',
    'soil_temperature_c', 'wind_direction_deg', 'cloud_cover_pct',
    'sunshine_duration_s'
]

# Convert types
weather['datetime'] = pd.to_datetime(weather['datetime'])
for col in weather.columns[1:]:
    weather[col] = pd.to_numeric(weather[col], errors='coerce')

print(f"\nCleaned shape: {weather.shape}")
print(f"Columns: {list(weather.columns)}")
print(f"Date range: {weather['datetime'].min()} → {weather['datetime'].max()}")
weather.head()

# %%
# ── Load Economic data ──
econ = pd.read_csv('economic_full_1 (1).csv')
print("=" * 60)
print("ECONOMIC DATA")
print("=" * 60)
print(f"Shape: {econ.shape}")
print(f"Columns (first 10): {list(econ.columns[:10])}")
print(f"Number of indicators: {econ.shape[0]}")
print(f"\nSample indicators:")
print(econ[['Indicator Name', 'Indicator Code']].head(10).to_string())
econ.head()

# %% [markdown]
# ---
# ## Step 2: Timestamp Cleaning
# **Critical step.** The PGCB data has:
# 1. **Descending order** — needs sorting ascending
# 2. **Half-hourly (:30) rows** — merge with preceding :00 row using weighted average
# 3. **Missing timestamps** — reindex to complete hourly grid and forward-fill gaps

# %%
# ── 2a. Sort by datetime ascending ──
pgcb['datetime'] = pd.to_datetime(pgcb['datetime'])
pgcb = pgcb.sort_values('datetime').reset_index(drop=True)
print(f"Sorted. Date range: {pgcb['datetime'].min()} → {pgcb['datetime'].max()}")
print(f"Total rows: {len(pgcb)}")

# Check half-hourly rows
minutes = pgcb['datetime'].dt.minute
print(f"\nHalf-hourly (:30) rows: {(minutes == 30).sum()}")
print(f"Hourly (:00) rows: {(minutes == 0).sum()}")

# %%
# ── 2b. Handle half-hourly (:30) rows ──
# Strategy: for each :30 row, find the preceding :00 row and average them

numeric_cols = pgcb.select_dtypes(include=[np.number]).columns.tolist()
print(f"Numeric columns to average: {numeric_cols}")

# Floor :30 timestamps to the :00 hour
pgcb['hour_floor'] = pgcb['datetime'].dt.floor('h')
pgcb['is_half_hour'] = pgcb['datetime'].dt.minute == 30

# Separate :00 and :30 rows
hourly_rows = pgcb[~pgcb['is_half_hour']].copy()
half_hourly_rows = pgcb[pgcb['is_half_hour']].copy()

print(f"Hourly rows: {len(hourly_rows)}")
print(f"Half-hourly rows: {len(half_hourly_rows)}")

# For :30 rows, set their hour_floor as the merge key
# Merge :30 data onto :00 data by hour_floor
hourly_rows = hourly_rows.set_index('hour_floor')
half_hourly_rows = half_hourly_rows.set_index('hour_floor')

# Find matching pairs
matched_hours = hourly_rows.index.intersection(half_hourly_rows.index)
print(f"Matched pairs (both :00 and :30 exist): {len(matched_hours)}")

# Average numeric columns for matched pairs
for col in numeric_cols:
    hourly_rows.loc[matched_hours, col] = (
        0.5 * hourly_rows.loc[matched_hours, col].values +
        0.5 * half_hourly_rows.loc[matched_hours, col].values
    )

# For unmatched :30 rows (no :00 counterpart), snap to :00 and add
unmatched_mask = ~half_hourly_rows.index.isin(matched_hours)
unmatched_half = half_hourly_rows[unmatched_mask].copy()
if len(unmatched_half) > 0:
    unmatched_half['datetime'] = unmatched_half.index  # use floored time
    hourly_rows = pd.concat([hourly_rows, unmatched_half])
    print(f"Unmatched :30 rows snapped to :00: {len(unmatched_half)}")

# Reset and use the floored datetime
hourly_rows = hourly_rows.reset_index()
hourly_rows['datetime'] = hourly_rows['hour_floor']
hourly_rows = hourly_rows.drop(columns=['hour_floor', 'is_half_hour'])
hourly_rows = hourly_rows.sort_values('datetime').reset_index(drop=True)

# Drop any remaining duplicates (keep first)
hourly_rows = hourly_rows.drop_duplicates(subset='datetime', keep='first')
print(f"\nAfter half-hourly merge: {len(hourly_rows)} rows")
print(f"Minute values remaining: {sorted(hourly_rows['datetime'].dt.minute.unique())}")

# %%
# ── 2c. Reindex to complete hourly DatetimeIndex ──
df = hourly_rows.set_index('datetime')

full_range = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq='h'
)
print(f"Expected hourly timestamps: {len(full_range)}")
print(f"Actual timestamps: {len(df)}")
print(f"Missing timestamps: {len(full_range) - len(df)}")

# Reindex and forward-fill gaps
df = df.reindex(full_range)
df.index.name = 'datetime'

# Forward fill (no future leakage)
missing_before = df['demand_mw'].isna().sum()
df = df.ffill()
missing_after = df['demand_mw'].isna().sum()
print(f"\nForward-filled {missing_before - missing_after} missing demand values")
print(f"Remaining NaN in demand_mw: {missing_after}")
print(f"Final shape: {df.shape}")

# Drop 'remarks' column (text, not useful for model)
if 'remarks' in df.columns:
    df = df.drop(columns=['remarks'])

df.head(10)

# %% [markdown]
# ---
# ## Step 3: Outlier Handling
# Detect demand spikes using a **rolling z-score** (window=24h, threshold=3σ).
# Replace outliers with the **rolling median** of the surrounding 24-hour window.

# %%
# ── Rolling z-score outlier detection ──
rolling_mean = df['demand_mw'].rolling(window=24, center=True, min_periods=1).mean()
rolling_std = df['demand_mw'].rolling(window=24, center=True, min_periods=1).std()

z_scores = (df['demand_mw'] - rolling_mean) / rolling_std
outlier_mask = z_scores.abs() > 3

n_outliers = outlier_mask.sum()
print(f"Outliers detected (|z| > 3): {n_outliers}")
print(f"Percentage: {n_outliers / len(df) * 100:.2f}%")

# Replace outliers with rolling median
rolling_median = df['demand_mw'].rolling(window=24, center=True, min_periods=1).median()
df.loc[outlier_mask, 'demand_mw'] = rolling_median[outlier_mask]
print(f"Replaced {n_outliers} outlier values with rolling median")

# Quick sanity check
print(f"\nDemand stats after cleaning:")
print(df['demand_mw'].describe())

# %% [markdown]
# ---
# ## Step 4: Feature Engineering
# Build a rich feature set from multiple sources:
# - **Calendar**: hour, day_of_week, month, is_weekend
# - **Lag features**: demand at t-1, t-2, t-3, t-24, t-48, t-168
# - **Rolling statistics**: 3h, 6h, 24h mean & std
# - **Weather**: temperature, humidity, precipitation, etc.
# - **Economic**: annual GDP growth, inflation, population, etc.

# %%
# ── 4a. Calendar features ──
df['hour'] = df.index.hour
df['day_of_week'] = df.index.dayofweek
df['month'] = df.index.month
df['is_weekend'] = (df.index.dayofweek >= 5).astype(int)
df['day_of_year'] = df.index.dayofyear

# Cyclical encoding for hour and month (helps tree models understand periodicity)
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

print("Calendar features added:")
print(df[['hour', 'day_of_week', 'month', 'is_weekend', 'day_of_year']].head())

# %%
# ── 4b. Lag features ──
lag_periods = [1, 2, 3, 24, 48, 168]
for lag in lag_periods:
    df[f'demand_lag_{lag}'] = df['demand_mw'].shift(lag)

print(f"Lag features added: {[f'demand_lag_{l}' for l in lag_periods]}")
print(f"NaN introduced by max lag (168h): {df['demand_lag_168'].isna().sum()}")

# %%
# ── 4c. Rolling statistics ──
# .shift(1) to avoid including current value (prevents leakage)
for window in [3, 6, 24]:
    df[f'rolling_mean_{window}h'] = (
        df['demand_mw'].shift(1).rolling(window=window, min_periods=1).mean()
    )
    df[f'rolling_std_{window}h'] = (
        df['demand_mw'].shift(1).rolling(window=window, min_periods=1).std()
    )

print("Rolling features added:")
print(df[[c for c in df.columns if 'rolling' in c]].head(30))

# %%
# ── 4d. Weather merge ──
# Set weather datetime as index for merge
weather_indexed = weather.set_index('datetime')

# Remove duplicate timestamps in weather (keep first)
weather_indexed = weather_indexed[~weather_indexed.index.duplicated(keep='first')]

# Select useful weather features
weather_features = [
    'temperature_c', 'relative_humidity_pct', 'precipitation_mm',
    'dew_point_c', 'cloud_cover_pct', 'sunshine_duration_s'
]

# Merge on datetime index (left join to keep all demand rows)
before_cols = len(df.columns)
df = df.join(weather_indexed[weather_features], how='left')

print(f"Weather features merged: {weather_features}")
print(f"Columns added: {len(df.columns) - before_cols}")
print(f"Weather NaN coverage:")
for col in weather_features:
    pct = df[col].isna().sum() / len(df) * 100
    print(f"  {col}: {pct:.1f}% missing")

# Forward-fill weather gaps (reasonable for hourly weather)
df[weather_features] = df[weather_features].ffill()

# %%
# ── 4e. Economic merge ──
# Select key economic indicators for energy demand
key_indicators = [
    'NY.GDP.MKTP.KD.ZG',    # GDP growth (annual %)
    'FP.CPI.TOTL.ZG',       # Inflation, consumer prices (annual %)
    'SP.POP.TOTL',           # Population, total
    'EG.USE.ELEC.KH.PC',    # Electric power consumption (kWh per capita)
    'NV.IND.TOTL.ZS',       # Industry (including construction), value added (% of GDP)
    'SP.URB.TOTL.IN.ZS',    # Urban population (% of total population)
    'EG.ELC.LOSS.ZS',       # Electric power transmission and distribution losses (%)
    'NY.GDP.PCAP.KD',       # GDP per capita (constant 2015 US$)
]

# Filter and check which indicators exist
available_indicators = econ[econ['Indicator Code'].isin(key_indicators)]
print(f"Requested indicators: {len(key_indicators)}")
print(f"Available in dataset: {len(available_indicators)}")
print(f"\nAvailable indicators:")
for _, row in available_indicators[['Indicator Name', 'Indicator Code']].iterrows():
    print(f"  {row['Indicator Code']}: {row['Indicator Name']}")

# Pivot: rows=years, columns=indicator codes
year_cols = [str(y) for y in range(2014, 2026)]  # relevant years only
econ_pivot = available_indicators.set_index('Indicator Code')[year_cols].T
econ_pivot.index = econ_pivot.index.astype(int)
econ_pivot.index.name = 'year'

# Forward-fill recent missing years
econ_pivot = econ_pivot.ffill()
print(f"\nEconomic data pivoted: {econ_pivot.shape}")
print(econ_pivot)

# %%
# Merge economic data by year
df['year'] = df.index.year
df = df.merge(econ_pivot, left_on='year', right_index=True, how='left')
df.index = df.index  # preserve datetime index after merge fix

# Re-set datetime index if lost
if 'datetime' in df.columns:
    df = df.set_index('datetime')

print(f"\nEconomic features merged. Final column count: {len(df.columns)}")
print(f"Shape: {df.shape}")

# %% [markdown]
# ---
# ## Step 5: Target Definition
# The target variable `y` is the **next hour's demand**, created by shifting `demand_mw` by -1.
# We drop the last row (no target) and initial rows with NaN from lag features.

# %%
# ── Create target: next hour's demand ──
df['target'] = df['demand_mw'].shift(-1)

# Drop last row (no target)
df = df.iloc[:-1]

# Drop initial rows with NaN from lag features (first 168 rows)
initial_nans = df[['demand_lag_168', 'target']].isna().any(axis=1).sum()
print(f"Rows with NaN (mostly from lag features): {initial_nans}")

df = df.dropna(subset=['target'])  # ensure target exists
# Also drop rows where critical lag features are NaN
df = df.dropna(subset=[f'demand_lag_{l}' for l in lag_periods])

print(f"Final dataset shape: {df.shape}")
print(f"Date range: {df.index.min()} → {df.index.max()}")
print(f"Target stats:\n{df['target'].describe()}")

# %% [markdown]
# ---
# ## Step 6: Train/Test Split
# - **Train:** All timestamps where year ≤ 2023
# - **Test:** All timestamps where year == 2024
#
# Strictly temporal — no shuffling, no future leakage. All lag and rolling features were computed using only past data via `.shift()`.

# %%
# ── Temporal train/test split ──
train_mask = df['year'] <= 2023
test_mask = df['year'] == 2024

# Define features (exclude target, demand_mw, year, and non-numeric)
exclude_cols = ['target', 'demand_mw', 'year']
feature_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in ['float64', 'int64', 'int32', 'float32']]

X_train = df.loc[train_mask, feature_cols]
y_train = df.loc[train_mask, 'target']
X_test = df.loc[test_mask, feature_cols]
y_test = df.loc[test_mask, 'target']

# Handle any remaining NaN in features (fill with column median from train)
train_medians = X_train.median()
X_train = X_train.fillna(train_medians)
X_test = X_test.fillna(train_medians)

print(f"Feature columns ({len(feature_cols)}):")
for i, col in enumerate(feature_cols):
    print(f"  {i+1}. {col}")

print(f"\nTrain set: {X_train.shape} ({y_train.index.min()} → {y_train.index.max()})")
print(f"Test set:  {X_test.shape} ({y_test.index.min()} → {y_test.index.max()})")

# Verify no leakage: train ends before test starts
assert y_train.index.max() < y_test.index.min(), "DATA LEAKAGE: train overlaps test!"
print("\n✅ No temporal leakage: train ends before test starts")

# %% [markdown]
# ---
# ## Step 7: LightGBM Model Training
# Train a LightGBM regressor with hyperparameter tuning via `TimeSeriesSplit(n_splits=5)` cross-validation.
# Use `RandomizedSearchCV` for efficient search, then fit the final model on the full training set.

# %%
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV
from sklearn.metrics import make_scorer, mean_absolute_percentage_error
import time

# Define MAPE scorer (lower is better)
mape_scorer = make_scorer(
    mean_absolute_percentage_error,
    greater_is_better=False
)

# Hyperparameter search space
param_distributions = {
    'n_estimators': [500, 1000, 1500, 2000],
    'learning_rate': [0.01, 0.03, 0.05, 0.1],
    'max_depth': [5, 7, 10, -1],
    'num_leaves': [31, 63, 127, 255],
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
    'min_child_samples': [10, 20, 50],
    'reg_alpha': [0, 0.1, 1.0],
    'reg_lambda': [0, 0.1, 1.0],
}

# TimeSeriesSplit CV
tscv = TimeSeriesSplit(n_splits=5)

# Base model
lgb_model = lgb.LGBMRegressor(
    random_state=42,
    verbose=-1,
    n_jobs=-1
)

# Randomized search
print("Starting hyperparameter search with TimeSeriesSplit CV...")
start_time = time.time()

search = RandomizedSearchCV(
    estimator=lgb_model,
    param_distributions=param_distributions,
    n_iter=30,
    cv=tscv,
    scoring=mape_scorer,
    random_state=42,
    verbose=1,
    n_jobs=-1,
    refit=True
)

search.fit(X_train, y_train)

elapsed = time.time() - start_time
print(f"\n✅ Search completed in {elapsed:.1f}s")
print(f"Best CV MAPE: {-search.best_score_:.4f}")
print(f"\nBest parameters:")
for k, v in search.best_params_.items():
    print(f"  {k}: {v}")

# %%
# ── Fit final model with best params on full training data ──
best_params = search.best_params_
final_model = lgb.LGBMRegressor(
    **best_params,
    random_state=42,
    verbose=-1,
    n_jobs=-1
)

print("Fitting final model on full training set...")
final_model.fit(X_train, y_train)
print(f"✅ Final model trained with {final_model.n_estimators} estimators")

# %% [markdown]
# ---
# ## Step 8: Evaluation
# Evaluate the model on the **2024 test set** using:
# - **MAPE** (Mean Absolute Percentage Error)
# - **MAE** (Mean Absolute Error)
# - **RMSE** (Root Mean Squared Error)
#
# Then generate:
# - **Plot 1:** Actual vs Predicted demand for the first 7 days of 2024
# - **Plot 2:** Top 20 feature importances

# %%
from sklearn.metrics import mean_absolute_error, mean_squared_error
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ── Predictions ──
y_pred = final_model.predict(X_test)

# ── Metrics ──
mape = mean_absolute_percentage_error(y_test, y_pred) * 100
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("=" * 50)
print("MODEL EVALUATION — 2024 Test Set")
print("=" * 50)
print(f"  MAPE:  {mape:.2f}%")
print(f"  MAE:   {mae:.2f} MW")
print(f"  RMSE:  {rmse:.2f} MW")
print("=" * 50)

# %%
# ── Plot 1: Actual vs Predicted (first 7 days of 2024) ──
fig, ax = plt.subplots(figsize=(16, 6))

# First 168 hours (7 days)
n_hours = 168
plot_idx = y_test.index[:n_hours]
actual = y_test.values[:n_hours]
predicted = y_pred[:n_hours]

ax.plot(plot_idx, actual, label='Actual Demand', color='#2196F3', linewidth=1.5, alpha=0.9)
ax.plot(plot_idx, predicted, label='Predicted Demand', color='#FF5722', linewidth=1.5, alpha=0.8, linestyle='--')
ax.fill_between(plot_idx, actual, predicted, alpha=0.15, color='#FF5722')

ax.set_title('Electricity Demand: Actual vs Predicted (First 7 Days of 2024)', fontsize=14, fontweight='bold')
ax.set_xlabel('Date', fontsize=12)
ax.set_ylabel('Demand (MW)', fontsize=12)
ax.legend(fontsize=11, loc='upper right')
ax.grid(True, alpha=0.3)
ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
ax.xaxis.set_major_locator(mdates.DayLocator())
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('actual_vs_predicted_7days.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Plot saved: actual_vs_predicted_7days.png")

# %%
# ── Plot 2: Feature Importance (Top 20) ──
importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': final_model.feature_importances_
}).sort_values('importance', ascending=True).tail(20)

fig, ax = plt.subplots(figsize=(10, 8))
colors = plt.cm.viridis(np.linspace(0.3, 0.9, 20))
ax.barh(importance['feature'], importance['importance'], color=colors)
ax.set_title('Top 20 Feature Importances (LightGBM)', fontsize=14, fontweight='bold')
ax.set_xlabel('Importance (split count)', fontsize=12)
ax.grid(True, axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig('feature_importances.png', dpi=150, bbox_inches='tight')
plt.show()
print("✅ Plot saved: feature_importances.png")

# %% [markdown]
# ---
# ## Step 9: Save Model
# Export the trained LightGBM model as `model.pkl` using joblib for later inference.

# %%
import joblib

# Save model
joblib.dump(final_model, 'model.pkl')
print(f"✅ Model saved as model.pkl")
print(f"   Model size: {pd.io.common.file_exists('model.pkl')}")

# Also save feature names for inference
joblib.dump(feature_cols, 'feature_columns.pkl')
print(f"✅ Feature columns saved as feature_columns.pkl")

# ── Summary ──
print("\n" + "=" * 60)
print("PIPELINE COMPLETE")
print("=" * 60)
print(f"  Training period: {y_train.index.min()} → {y_train.index.max()}")
print(f"  Test period:     {y_test.index.min()} → {y_test.index.max()}")
print(f"  Features used:   {len(feature_cols)}")
print(f"  Test MAPE:       {mape:.2f}%")
print(f"  Test MAE:        {mae:.2f} MW")
print(f"  Test RMSE:       {rmse:.2f} MW")
print("=" * 60)
