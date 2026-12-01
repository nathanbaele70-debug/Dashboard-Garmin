import os
from datetime import datetime, timedelta
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from garminconnect import Garmin

# 1. Connexion à Garmin Connect
email = os.environ.get("GARMIN_EMAIL")
password = os.environ.get("GARMIN_PASSWORD")
api = Garmin(email, password)
api.login()

# 2. Récupération des activités (jusqu'à 500 activités pour couvrir plus d'un an)
activities = api.get_activities(0, 500)
running_types = {"running", "trail_running", "treadmill_running", "track_running"}

rows = []
for act in activities:
    act_type = act.get("activityType", {}).get("typeKey", "")
    if act_type in running_types:
        rows.append({
            "date": act.get("startTimeLocal", "")[:10],
            "name": act.get("activityName", "Course"),
            "distance_km": round(act.get("distance", 0) / 1000, 2),
            "duration_min": round(act.get("duration", 0) / 60, 1),
            "avg_hr": act.get("averageHR"),
            "vo2max": act.get("vO2MaxValue"),
        })

df = pd.DataFrame(rows)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date")
df.to_csv("activities.csv", index=False)

# 3. Récupération du statut d'entraînement et de l'historique VO2 Max
today = datetime.now().date()
start_1y = today - timedelta(days=365)

training_status_label = "Non disponible"
try:
    ts_data = api.get_training_status(today.isoformat())
    latest_ts = ts_data.get("mostRecentTrainingStatus", {}).get("latestTrainingStatusData", {})
    for device_id, info in latest_ts.items():
        phrase = info.get("trainingStatusFeedbackPhrase")
        if phrase:
            training_status_label = phrase.replace("_", " ").title()
            break
except Exception as e:
    print("Erreur récupération statut d'entraînement :", e)

vo2_records = []
# D'abord depuis les activités si présent
if "vo2max" in df.columns and df["vo2max"].notna().any():
    for _, r in df.dropna(subset=["vo2max"]).iterrows():
        vo2_records.append({"date": r["date"], "vo2max": float(r["vo2max"])})

# Complément via l'endpoint max_metrics sur l'année écoulée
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
    print("Erreur récupération VO2 max range :", e)

df_vo2 = pd.DataFrame(vo2_records)
if not df_vo2.empty:
    df_vo2 = df_vo2.drop_duplicates(subset=["date"]).sort_values("date")
    df_vo2 = df_vo2[df_vo2["date"] >= pd.to_datetime(start_1y)]
    current_vo2 = df_vo2["vo2max"].iloc[-1]
    delta_vo2 = round(current_vo2 - df_vo2["vo2max"].iloc[0], 1)
    vo2_summary = f"{current_vo2:.1f} ({'+' if delta_vo2 >= 0 else ''}{delta_vo2} sur 1 an)"
else:
    vo2_summary = "Non disponible"

# 4. Agrégation hebdomadaire (semaine commençant le lundi)
df["week"] = df["date"].dt.to_period("W-SUN").apply(lambda r: r.start_time)

weekly = df.groupby("week").agg(
    distance_km=("distance_km", "sum"),
    avg_hr=("avg_hr", "mean")
).reset_index()

# Créer un calendrier hebdomadaire complet sans trous
all_weeks = pd.date_range(start=weekly["week"].min(), end=weekly["week"].max(), freq="W-MON")
weekly = pd.DataFrame({"week": all_weeks}).merge(weekly, on="week", how="left")
weekly["distance_km"] = weekly["distance_km"].fillna(0)

# Moyennes glissantes sur 1 an (52 semaines)
weekly["dist_1y_avg"] = weekly["distance_km"].rolling(window=52, min_periods=1).mean()
weekly["hr_1y_avg"] = weekly["avg_hr"].rolling(window=52, min_periods=1).mean()

# Filtrer l'affichage sur les 52 dernières semaines pour une lecture claire
weekly_1y = weekly[weekly["week"] >= pd.to_datetime(start_1y)].copy()

# 5. Construction du Dashboard Plotly
fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.08,
    subplot_titles=(
        "Volume hebdomadaire (km) vs Moyenne annuelle (52 sem.)",
        "Fréquence cardiaque moyenne par semaine (bpm) vs Moyenne annuelle",
        "Évolution de la VO2 Max (ml/kg/min)"
    )
)

# Graphique 1 : Distance hebdomadaire (Barres) + Moyenne 1 an (Courbe)
fig.add_trace(
    go.Bar(
        x=weekly_1y["week"],
        y=weekly_1y["distance_km"],
        name="Distance semaine (km)",
        marker_color="#3b82f6",
        opacity=0.8
    ),
    row=1, col=1
)
fig.add_trace(
    go.Scatter(
        x=weekly_1y["week"],
        y=weekly_1y["dist_1y_avg"],
        name="Moyenne 1 an - Distance (km)",
        mode="lines",
        line=dict(color="#ef4444", width=3)
    ),
    row=1, col=1
)

# Graphique 2 : FC moyenne hebdomadaire (Courbe) + Moyenne 1 an (Courbe)
fig.add_trace(
    go.Scatter(
        x=weekly_1y["week"],
        y=weekly_1y["avg_hr"],
        name="FC moyenne semaine (bpm)",
        mode="lines+markers",
        line=dict(color="#f97316", width=2),
        connectgaps=True
    ),
    row=2, col=1
)
fig.add_trace(
    go.Scatter(
        x=weekly_1y["week"],
        y=weekly_1y["hr_1y_avg"],
        name="Moyenne 1 an - FC (bpm)",
        mode="lines",
        line=dict(color="#10b981", width=3, dash="dash"),
        connectgaps=True
    ),
    row=2, col=1
)

# Graphique 3 : Variation de la VO2 Max
if not df_vo2.empty:
    fig.add_trace(
        go.Scatter(
            x=df_vo2["date"],
            y=df_vo2["vo2max"],
            name="VO2 Max",
            mode="lines+markers",
            line=dict(color="#8b5cf6", width=3)
        ),
        row=3, col=1
    )

fig.update_layout(
    height=950,
    template="plotly_white",
    hovermode="x unified",
    title_text=(
        f"<b>Dashboard Course à Pied Garmin</b><br>"
        f"<span style='font-size:14px; color:#374151;'>"
        f"Statut d'entraînement : <b>{training_status_label}</b> &nbsp;|&nbsp; "
        f"VO2 Max : <b>{vo2_summary}</b> &nbsp;|&nbsp; "
        f"Mis à jour le {today.strftime('%d/%m/%Y')}"
        f"</span>"
    ),
    margin=dict(t=110, b=40, l=50, r=30)
)

fig.update_yaxes(title_text="km", row=1, col=1)
fig.update_yaxes(title_text="bpm", row=2, col=1)
fig.update_yaxes(title_text="VO2 Max", row=3, col=1)

fig.write_html("index.html", include_plotlyjs="cdn")
print("Dashboard généré avec succès !")

