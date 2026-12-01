Python
import os
import pandas as pd
import plotly.express as px
from garminconnect import Garmin

EMAIL = os.getenv("GARMIN_EMAIL")
PASSWORD = os.getenv("GARMIN_PASSWORD")


def main():
    client = Garmin(EMAIL, PASSWORD)
    client.login()

    activities = client.get_activities(0, 100)

    runs = []
    for act in activities:
        if act.get("activityType", {}).get("typeKey") == "running":
            dist_km = (act.get("distance") or 0) / 1000
            duree_min = (act.get("duration") or 0) / 60
            allure = round(duree_min / dist_km, 2) if dist_km > 0 else 0

            runs.append(
                {
                    "date": str(act.get("startTimeLocal", ""))[:10],
                    "nom": act.get("activityName", "Course"),
                    "distance_km": round(dist_km, 2),
                    "duree_min": round(duree_min, 1),
                    "allure_min_km": allure,
                    "fc_moy": act.get("averageHR"),
                    "denivele_d_plus": act.get("elevationGain", 0),
                }
            )

    df = pd.DataFrame(runs)
    if df.empty:
        print("Aucune course trouvée.")
        return

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")
    df.to_csv("activities.csv", index=False)

    # Graphique du kilométrage hebdomadaire
    df_hebdo = df.resample("W-MON", on="date")["distance_km"].sum().reset_index()
    fig_vol = px.bar(
        df_hebdo,
        x="date",
        y="distance_km",
        title="Kilométrage hebdomadaire (km)",
        template="plotly_dark",
    )

    # Graphique de l'allure par sortie
    fig_allure = px.scatter(
        df,
        x="date",
        y="allure_min_km",
        size="distance_km",
        color="fc_moy",
        hover_name="nom",
        title="Évolution de l'allure (min/km) et de la FC moyenne",
        template="plotly_dark",
    )
    fig_allure.update_yaxes(autorange="reversed")

    html_content = f"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8" />
  <title>Mon Dashboard Running Garmin</title>
  <style>
    body {{ font-family: Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 24px; }}
    .kpis {{ display: flex; gap: 16px; margin-bottom: 24px; flex-wrap: wrap; }}
    .card {{ background: #1e293b; padding: 16px 24px; border-radius: 10px; min-width: 180px; }}
    .val {{ font-size: 24px; font-weight: bold; color: #38bdf8; }}
  </style>
</head>
<body>
  <h1>🏃‍♂️ Mon Suivi Course à Pied</h1>
  <div class="kpis">
    <div class="card"><div>Distance totale</div><div class="val">{df['distance_km'].sum():.1f} km</div></div>
    <div class="card"><div>Nombre de sorties</div><div class="val">{len(df)}</div></div>
    <div class="card"><div>Allure moyenne</div><div class="val">{df['allure_min_km'].mean():.2f} min/km</div></div>
  </div>
  {fig_vol.to_html(full_html=False, include_plotlyjs="cdn")}
  <br/>
  {fig_allure.to_html(full_html=False, include_plotlyjs=False)}
</body>
</html>"""

    with open("index.html", "w", encoding="utf-8") as f:
        f.write(html_content)

    print("Mise à jour terminée avec succès.")


if __name__ == "__main__":
    main()
