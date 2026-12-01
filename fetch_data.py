import os
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from garminconnect import Garmin

# 1. Connexion à Garmin Connect
email = os.environ.get("GARMIN_EMAIL")
password = os.environ.get("GARMIN_PASSWORD")
api = Garmin(email, password)
api.login()

# 2. Récupération des activités (jusqu'à 500 activités)
activities = api.get_activities(0, 500)
running_types = {"running", "trail_running", "treadmill_running", "track_running"}

rows = []
for act in activities:
    act_type = act.get("activityType", {}).get("typeKey", "")
    if act_type in running_types:
        dist_km = round((act.get("distance") or 0) / 1000, 2)
        dur_sec = act.get("duration") or 0
        dur_min = round(dur_sec / 60, 1)
        pace_min_km = (dur_sec / 60) / dist_km if dist_km > 0 else np.nan
        rows.append({
            "date": act.get("startTimeLocal", "")[:10],
            "name": act.get("activityName", "Course"),
            "distance_km": dist_km,
            "duration_min": dur_min,
            "duration_sec": dur_sec,
            "pace_min_km": round(pace_min_km, 2) if pd.notna(pace_min_km) else np.nan,
            "avg_hr": act.get("averageHR"),
            "max_hr": act.get("maxHR"),
            "elevation_gain_m": round(act.get("elevationGain") or 0, 1),
            "vo2max": act.get("vO2MaxValue"),
        })

df = pd.DataFrame(rows)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)
df.to_csv("activities.csv", index=False)

today = datetime.now().date()
start_1y = today - timedelta(days=365)

# 3. Statut d'entraînement Garmin et VO2 Max
training_status_label = "Non disponible"
try:
    ts_data = api.get_training_status(today.isoformat())
    latest_ts = ts_data.get("mostRecentTrainingStatus", {}).get("latestTrainingStatusData", {})
    for _, info in latest_ts.items():
        phrase = info.get("trainingStatusFeedbackPhrase")
        if phrase:
            training_status_label = phrase.replace("_", " ").title()
            break
except Exception as e:
    print("Erreur statut d'entraînement :", e)

vo2_records = []
if "vo2max" in df.columns and df["vo2max"].notna().any():
    for _, r in df.dropna(subset=["vo2max"]).iterrows():
        vo2_records.append({"date": r["date"], "vo2max": float(r["vo2max"])})

try:
    mm_data = api.get_max_metrics_range(start_1y.isoformat(), today.isoformat(), sport="RUNNING")
    if isinstance(mm_data, list):
        for entry in mm_data:
            generic = entry.get("generic", {})
            val = generic.get("vo2MaxPreciseValue") or generic.get("vo2MaxValue")
            cal_date = generic.get("calendarDate")
            if val and cal_date:
                vo2_records.append({"date": pd.to_datetime(cal_date), "vo2max": float(val)})
except Exception as e:
    print("Erreur VO2 max range :", e)

df_vo2 = pd.DataFrame(vo2_records)
if not df_vo2.empty:
    df_vo2 = df_vo2.drop_duplicates(subset=["date"]).sort_values("date")
    df_vo2 = df_vo2[df_vo2["date"] >= pd.to_datetime(start_1y)]
    current_vo2 = df_vo2["vo2max"].iloc[-1]
    delta_vo2 = round(current_vo2 - df_vo2["vo2max"].iloc[0], 1)
    vo2_summary = f"{current_vo2:.1f} ({'+' if delta_vo2 >= 0 else ''}{delta_vo2} sur 1 an)"
else:
    vo2_summary = "Non disponible"

# 4. Records personnels et estimations (5 km, 10 km, Semi-marathon)
def format_duration_hms(seconds):
    if seconds is None or np.isnan(seconds) or seconds <= 0:
        return "N/A"
    total_sec = int(round(seconds))
    h = total_sec // 3600
    m = (total_sec % 3600) // 60
    s = total_sec % 60
    return f"{h}h{m:02d}m{s:02d}s" if h > 0 else f"{m}m{s:02d}s"

def best_or_estimated_time(dataframe, target_km):
    if dataframe.empty:
        return "N/A"
    # Meilleur temps moyen sur une sortie >= distance cible
    qualifying = dataframe[dataframe["distance_km"] >= target_km]
    if not qualifying.empty:
        best_pace_sec_km = (qualifying["duration_sec"] / qualifying["distance_km"]).min()
        return f"{format_duration_hms(best_pace_sec_km * target_km)} (réel)"
    # Sinon estimation Riegel à partir de la sortie la plus longue / plus rapide
    valid = dataframe[(dataframe["distance_km"] >= 2.0) & (dataframe["duration_sec"] > 0)]
    if valid.empty:
        return "N/A"
    estimates = []
    for _, r in valid.iterrows():
        est = r["duration_sec"] * ((target_km / r["distance_km"]) ** 1.06)
        estimates.append(est)
    return f"~{format_duration_hms(min(estimates))} (est.)"

pr_5k = best_or_estimated_time(df, 5.0)
pr_10k = best_or_estimated_time(df, 10.0)
pr_semi = best_or_estimated_time(df, 21.0975)

# 5. Agrégation quotidienne pour ACWR (charge aiguë 7j vs chronique 28j)
daily_start = min(df["date"].min(), pd.to_datetime(start_1y))
all_days = pd.date_range(start=daily_start, end=pd.to_datetime(today), freq="D")
daily_dist = df.groupby("date")["distance_km"].sum().reindex(all_days, fill_value=0.0)

acute_7d = daily_dist.rolling(window=7, min_periods=1).sum()
# Charge chronique : moyenne des fenêtres hebdomadaires sur 28 jours
chronic_28d = acute_7d.rolling(window=28, min_periods=1).mean()
acwr_ratio = np.where(chronic_28d > 0, acute_7d / chronic_28d, np.nan)

df_acwr = pd.DataFrame({
    "date": all_days,
    "acute_7d": acute_7d.values,
    "chronic_28d": chronic_28d.values,
    "acwr": acwr_ratio
})
df_acwr_1y = df_acwr[df_acwr["date"] >= pd.to_datetime(start_1y)].copy()

# 6. Agrégation hebdomadaire (distance, moyenne 1 an, FC moyenne + moyenne 1 an, dénivelé, zones FC)
df["week"] = df["date"].dt.to_period("W-SUN").apply(lambda r: r.start_time)

max_hr_ref = df["max_hr"].max() if "max_hr" in df.columns and df["max_hr"].notna().any() else 190.0
if pd.isna(max_hr_ref) or max_hr_ref < 140:
    max_hr_ref = 190.0

def classify_zone(hr):
    if pd.isna(hr) or hr <= 0:
        return None
    ratio = hr / max_hr_ref
    if ratio < 0.60:
        return "Z1"
    elif ratio < 0.70:
        return "Z2"
    elif ratio < 0.80:
        return "Z3"
    elif ratio < 0.90:
        return "Z4"
    else:
        return "Z5"

df["hr_zone"] = df["avg_hr"].apply(classify_zone)

weekly = df.groupby("week").agg(
    distance_km=("distance_km", "sum"),
    avg_hr=("avg_hr", "mean"),
    elevation_gain_m=("elevation_gain_m", "sum")
).reset_index()

all_weeks = pd.date_range(start=weekly["week"].min(), end=weekly["week"].max(), freq="W-MON")
weekly = pd.DataFrame({"week": all_weeks}).merge(weekly, on="week", how="left")
weekly["distance_km"] = weekly["distance_km"].fillna(0)
weekly["elevation_gain_m"] = weekly["elevation_gain_m"].fillna(0)

weekly["dist_1y_avg"] = weekly["distance_km"].rolling(window=52, min_periods=1).mean()
weekly["hr_1y_avg"] = weekly["avg_hr"].rolling(window=52, min_periods=1).mean()

# Pourcentages hebdomadaires par zone FC (basés sur la durée des sorties de la semaine)
zones_order = ["Z1", "Z2", "Z3", "Z4", "Z5"]
zone_pct = pd.DataFrame({"week": all_weeks})
for z in zones_order:
    z_dur = df[df["hr_zone"] == z].groupby("week")["duration_min"].sum()
    tot_dur = df.dropna(subset=["hr_zone"]).groupby("week")["duration_min"].sum()
    pct = ((z_dur / tot_dur) * 100).reindex(all_weeks).fillna(0.0)
    zone_pct[z] = pct.values

weekly = weekly.merge(zone_pct, on="week", how="left")
weekly_1y = weekly[weekly["week"] >= pd.to_datetime(start_1y)].copy()

# 7. Distribution des distances de sorties (Histogramme par catégories)
def dist_category(d):
    if d < 8:
        return "< 8 km"
    elif d <= 15:
        return "8 – 15 km"
    else:
        return "> 15 km (Sortie longue)"

df_1y = df[df["date"] >= pd.to_datetime(start_1y)].copy()
cat_order = ["< 8 km", "8 – 15 km", "> 15 km (Sortie longue)"]
df_1y["cat_distance"] = df_1y["distance_km"].apply(dist_category)
cat_counts = df_1y["cat_distance"].value_counts().reindex(cat_order, fill_value=0)

# 8. Construction du Dashboard complet (6 graphiques)
fig = make_subplots(
    rows=6,
    cols=1,
    shared_xaxes=False,
    vertical_spacing=0.055,
    subplot_titles=(
        "Distance hebdomadaire (km) vs Moyenne annuelle (52 sem.)",
        "Fréquence cardiaque moyenne par semaine (bpm) vs Moyenne annuelle",
        "Charge d'entraînement : Volume 7j vs Moyenne chronique 28j (Ratio ACWR)",
        "Répartition du temps dans les zones cardiaques par semaine (%)",
        "Dénivelé positif cumulé par semaine (m)",
        "Distribution des distances de sorties (12 derniers mois)"
    )
)

# 1. Volume hebdomadaire + Moyenne 1 an
fig.add_trace(
    go.Bar(
        x=weekly_1y["week"], y=weekly_1y["distance_km"],
        name="Distance semaine (km)", marker_color="#3b82f6", opacity=0.85
    ),
    row=1, col=1
)
fig.add_trace(
    go.Scatter(
        x=weekly_1y["week"], y=weekly_1y["dist_1y_avg"],
        name="Moyenne 1 an - Distance (km)", mode="lines",
        line=dict(color="#ef4444", width=3)
    ),
    row=1, col=1
)

# 2. FC moyenne par semaine + Moyenne 1 an
fig.add_trace(
    go.Scatter(
        x=weekly_1y["week"], y=weekly_1y["avg_hr"],
        name="FC moyenne semaine (bpm)", mode="lines+markers",
        line=dict(color="#f97316", width=2), connectgaps=True
    ),
    row=2, col=1
)
fig.add_trace(
    go.Scatter(
        x=weekly_1y["week"], y=weekly_1y["hr_1y_avg"],
        name="Moyenne 1 an - FC (bpm)", mode="lines",
        line=dict(color="#10b981", width=3, dash="dash"), connectgaps=True
    ),
    row=2, col=1
)

# 3. Charge aiguë (7j) vs chronique (28j) + Ratio ACWR
fig.add_trace(
    go.Scatter(
        x=df_acwr_1y["date"], y=df_acwr_1y["acute_7d"],
        name="Charge aiguë 7j (km)", mode="lines",
        line=dict(color="#2563eb", width=2.5)
    ),
    row=3, col=1
)
fig.add_trace(
    go.Scatter(
        x=df_acwr_1y["date"], y=df_acwr_1y["chronic_28d"],
        name="Charge chronique 28j (km)", mode="lines",
        line=dict(color="#0ea5e9", width=2.5, dash="dot")
    ),
    row=3, col=1
)
fig.add_trace(
    go.Scatter(
        x=df_acwr_1y["date"], y=df_acwr_1y["acwr"],
        name="Ratio ACWR (7j / 28j)", mode="lines",
        line=dict(color="#dc2626", width=2),
        hovertemplate="%{y:.2f}"
    ),
    row=3, col=1
)

# 4. Zones cardiaques Z1 à Z5 (barres empilées %)
zone_colors = {
    "Z1": "#94a3b8",
    "Z2": "#22c55e",
    "Z3": "#eab308",
    "Z4": "#f97316",
    "Z5": "#ef4444"
}
for z in zones_order:
    fig.add_trace(
        go.Bar(
            x=weekly_1y["week"], y=weekly_1y[z],
            name=f"Zone {z}", marker_color=zone_colors[z]
        ),
        row=4, col=1
    )

# 5. Dénivelé positif par semaine
fig.add_trace(
    go.Bar(
        x=weekly_1y["week"], y=weekly_1y["elevation_gain_m"],
        name="Dénivelé positif (m)", marker_color="#14b8a6", opacity=0.85
    ),
    row=5, col=1
)

# 6. Histogramme des distances de sorties
fig.add_trace(
    go.Bar(
        x=cat_order, y=cat_counts.values,
        name="Nombre de sorties",
        marker_color=["#60a5fa", "#818cf8", "#a855f7"],
        text=cat_counts.values, textposition="auto"
    ),
    row=6, col=1
)

fig.update_layout(
    barmode="stack",
    height=1950,
    template="plotly_white",
    hovermode="closest",
    title_text=(
        f"<b>Dashboard Course à Pied Garmin</b><br>"
        f"<span style='font-size:13px; color:#1f2937;'>"
        f"Statut : <b>{training_status_label}</b> &nbsp;|&nbsp; "
        f"VO2 Max : <b>{vo2_summary}</b> &nbsp;|&nbsp; "
        f"Maj : {today.strftime('%d/%m/%Y')}"
        f"</span><br>"
        f"<span style='font-size:13px; color:#374151;'>"
        f"Records / Estimations — <b>5 km :</b> {pr_5k} &nbsp;|&nbsp; "
        f"<b>10 km :</b> {pr_10k} &nbsp;|&nbsp; "
        f"<b>Semi-marathon :</b> {pr_semi}"
        f"</span>"
    ),
    margin=dict(t=140, b=50, l=60, r=40)
)

fig.update_yaxes(title_text="km", row=1, col=1)
fig.update_yaxes(title_text="bpm", row=2, col=1)
fig.update_yaxes(title_text="km / ratio", row=3, col=1)
fig.update_yaxes(title_text="% temps", row=4, col=1)
fig.update_yaxes(title_text="m D+", row=5, col=1)
fig.update_yaxes(title_text="Sorties", row=6, col=1)

fig.write_html("index.html", include_plotlyjs="cdn")
print("Dashboard complet généré avec succès !")

