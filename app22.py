import json
import math

import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="VaR / ES – Marché US", page_icon="📉", layout="wide")

BASE = Path(__file__).parent

st.title("📉 Prévision de la VaR et de l'Expected Shortfall")
st.caption("Rendement journalier du marché américain (Mkt-RF, en %) · données Fama-French / FRED · "
           "4 générations de modèles de régression quantile")

onglet_prevision, onglet_comparaison = st.tabs(
    ["🔮 Prévision du lendemain (modèle en production)", "📊 Comparaison des 11 modèles (2008 – 2026)"])


# =============================================================================
# ONGLET 1 – Modèle en production : régression quantile linéaire + CQR glissante,
#            calculée EN DIRECT à partir des coefficients et des dernières données
# =============================================================================
def construire_variables(df, colonnes):
    # Mêmes étapes que la section 4 du notebook (variables du jour J calculées avec J-1)
    f = df.copy()
    f["Mkt_RF_lag1"] = f["Mkt-RF"].shift(1)
    f["Mkt_RF_lag2"] = f["Mkt-RF"].shift(2)
    f["Mkt_RF_lag5"] = f["Mkt-RF"].shift(5)
    f["SMB_lag1"] = f["SMB"].shift(1)
    f["HML_lag1"] = f["HML"].shift(1)
    f["slope_lag1"] = (f["DGS10"] - f["DGS3MO"]).shift(1)
    for w in [5, 10, 22]:
        f[f"vol_{w}d_lag1"] = f["Mkt-RF"].shift(1).rolling(w).std()
    f["target_ret"] = f["Mkt-RF"]
    return f[colonnes]


@st.cache_resource
def charger_params():
    for nom in ["params_qr.json", "params.json"]:      # le fichier peut porter l'un ou l'autre nom
        if (BASE / nom).exists():
            return json.load(open(BASE / nom))
    raise FileNotFoundError(2, "Fichier manquant", "params_qr.json")


@st.cache_resource
def charger_lightgbm():
    return joblib.load(BASE / "Model_final_lightgbm.pkl")


@st.cache_data
def charger_donnees():
    return pd.read_csv(BASE / "df_clean.csv", index_col=0, parse_dates=True).sort_index()


def afficher_prevision():
    try:
        params = charger_params()
        df = charger_donnees()
    except FileNotFoundError as e:
        st.error(f"Fichier manquant : {e.filename}. Exécute la cellule d'export du notebook "
                 "et envoie les fichiers sur GitHub à côté de app.py.")
        return

    # Deux formats possibles :
    #  - params_qr.json avec des coefficients      -> régression quantile linéaire + CQR glissante
    #  - params.json + Model_final_lightgbm.pkl     -> LightGBM + CQR (correction calculée sur la Validation)
    mode_qr = "coefficients" in params
    quantiles = params["quantiles"]
    quantiles_es = params["quantiles_es"]
    noms_x = params.get("variables", params["colonnes"][1:])

    if mode_qr:
        nom_modele = "régression quantile linéaire + correction CQR glissante (500 jours)"
        fenetre = params["fenetre_cqr"]
        coef = {q: np.array([params["coefficients"][str(q)][n] for n in ["const"] + noms_x]) for q in quantiles}
    else:
        nom_modele = "LightGBM (perte quantile) + correction CQR"
        try:
            modele_lgbm = charger_lightgbm()
        except FileNotFoundError:
            st.error("Fichier manquant : Model_final_lightgbm.pkl (à mettre à côté de app.py).")
            return

    st.caption(f"Modèle en production : **{nom_modele}**, recalculé en direct à partir des dernières données.")

    def prevision_brute(X):
        if mode_qr:
            # Quantiles du modèle linéaire : constante + variables x coefficients
            M = np.column_stack([np.ones(len(X)), X[noms_x].to_numpy(dtype=float)])
            return pd.DataFrame({q: M @ coef[q] for q in quantiles}, index=X.index)
        # Quantiles LightGBM, rangés dans l'ordre (pas de croisement)
        brut = np.column_stack([(modele_lgbm[q] if q in modele_lgbm else modele_lgbm[str(q)]).predict(X[noms_x])
                                for q in quantiles])
        return pd.DataFrame(np.sort(brut, axis=1), index=X.index, columns=quantiles)

    # ---- Correction CQR ----
    if mode_qr:
        # CQR glissante : écarts (prévision - réel) sur les 500 derniers jours observés
        hist = construire_variables(df, params["colonnes"]).dropna()
        if len(hist) < fenetre:
            st.error(f"Pas assez de données ({len(hist)} jours) pour la CQR glissante ({fenetre} jours nécessaires).")
            return
        base_hist = prevision_brute(hist[noms_x])
        y_hist = hist["target_ret"]
        c = {q: float(np.quantile((base_hist[q].iloc[-fenetre:] - y_hist.iloc[-fenetre:]).to_numpy(), 1 - q))
             for q in quantiles}
    else:
        # CQR statique : correction calculée sur la Validation dans le notebook
        c = {q: float(params["cqr"][str(q)]) for q in quantiles}

    # ---- Variables du lendemain ----
    lendemain = df.index[-1] + pd.offsets.BDay(1)
    df_etendu = pd.concat([df, pd.DataFrame(index=[lendemain])])
    x_auto = construire_variables(df_etendu, params["colonnes"]).drop(columns=["target_ret"]).iloc[[-1]]

    with st.sidebar:
        st.header("Paramètres de la prévision")
        montant = st.number_input("Valeur du portefeuille", value=1_000_000, step=100_000, min_value=0)
        nb_jours = st.slider("Jours affichés sur le graphique", 30, min(250, len(df)), 120)

    zone_resultats = st.container()

    st.subheader("Variables utilisées pour la prévision")
    manuel = st.toggle("Modifier les variables manuellement (simulation)", value=False)
    x = x_auto.copy()
    if manuel:
        st.caption("Les valeurs de départ sont celles calculées avec les vraies données. "
                   "Change-les pour simuler un scénario (rendements en %, volatilités >= 0).")
        colonnes_ui = st.columns(3)
        for i, nom in enumerate(x_auto.columns):
            val = round(float(x_auto[nom].iloc[0]), 4)
            est_vol = nom.startswith("vol_")
            x[nom] = colonnes_ui[i % 3].number_input(
                nom, value=val, step=0.1, format="%.4f",
                min_value=0.0 if est_vol else None, key=nom)
        if st.button("Réinitialiser les valeurs"):
            for nom in x_auto.columns:
                st.session_state.pop(nom, None)
            st.rerun()
    else:
        st.dataframe(x_auto.T.rename(columns={x_auto.index[0]: "valeur"}))

    # ---- Prévision : modèle linéaire - correction CQR ----
    brut = prevision_brute(x).iloc[0]
    prev = {q: float(brut[q]) - c[q] for q in quantiles}
    es = {q: prev[q] * params["ratio_es"][str(q)] for q in quantiles_es}

    with zone_resultats:
        st.subheader(f"Prévision pour le {lendemain.date()}" + ("  (scénario simulé)" if manuel else ""))
        cols = st.columns(5)
        cols[0].metric("VaR 1 %", f"{prev[0.01]:.2f} %", f"{montant * prev[0.01] / 100:,.0f}", delta_color="off")
        cols[1].metric("VaR 5 %", f"{prev[0.05]:.2f} %", f"{montant * prev[0.05] / 100:,.0f}", delta_color="off")
        cols[2].metric("ES 1 %", f"{es[0.01]:.2f} %", f"{montant * es[0.01] / 100:,.0f}", delta_color="off")
        cols[3].metric("ES 5 %", f"{es[0.05]:.2f} %", f"{montant * es[0.05] / 100:,.0f}", delta_color="off")
        cols[4].metric("Quantile 95 %", f"{prev[0.95]:.2f} %")
        st.info("Lecture : avec 99 % de confiance, la perte du lendemain ne devrait pas dépasser la VaR 1 %. "
                "L'ES est la perte moyenne les jours où la VaR est dépassée. "
                "Le quantile 95 % est le seuil de gain extrême (queue droite).")

    with st.expander("Paramètres du modèle et corrections CQR"):
        if mode_qr:
            st.write("Coefficients de la régression quantile linéaire (appris sur le Train)")
            st.dataframe(pd.DataFrame({q: params["coefficients"][str(q)] for q in quantiles}).round(4))
        else:
            st.write("Modèle LightGBM ré-entraîné sur toute la base (1981 – 2026), un modèle par quantile.")
        st.write("Correction CQR (soustraite à la prévision brute)")
        st.dataframe(pd.Series({f"Quantile {q}": round(c[q], 4) for q in quantiles}, name="correction"))

    st.subheader("Derniers rendements du marché (%)")
    st.line_chart(df["Mkt-RF"].tail(nb_jours))

    st.caption(f"Dernière donnée disponible : {df.index[-1].date()}. "
               "Outil pédagogique, ne constitue pas un conseil financier.")


# =============================================================================
# ONGLET 2 – Comparaison des 11 modèles sur le Test (prévisions déjà calculées par le notebook)
# =============================================================================
NIVEAUX = {"1 %": 0.01, "5 %": 0.05, "95 %": 0.95}
COLONNE_Q = {0.01: "q01", 0.05: "q05", 0.95: "q95"}
COLONNE_ES = {0.01: "es01", 0.05: "es05"}
PERIODES = {
    "Tout le Test": (None, None),
    "Crise 2008 (sept. 2008 – mars 2009)": ("2008-09-01", "2009-03-31"),
    "Covid (févr. – mai 2020)": ("2020-02-15", "2020-05-31"),
}


@st.cache_data
def charger_comparaison():
    pred = pd.read_csv(BASE / "predictions_test.csv", parse_dates=["date"])
    res = pd.read_csv(BASE / "resultats_test.csv")
    return pred, res


def kupiec_pvalue(n, x, p):
    # Test de Kupiec : x violations sur n jours, taux attendu p (khi-deux à 1 ddl)
    def xlogy(a, b):
        return 0.0 if a == 0 else a * math.log(b)
    lr = -2 * (xlogy(n - x, 1 - p) + xlogy(x, p) - xlogy(n - x, 1 - x / n) - xlogy(x, x / n))
    return math.erfc(math.sqrt(max(lr, 0) / 2))


def afficher_comparaison():
    try:
        pred, res = charger_comparaison()
    except FileNotFoundError as e:
        st.info(f"Fichier manquant : {e.filename}. Exécute la section 17 du notebook "
                "et ajoute predictions_test.csv et resultats_test.csv sur GitHub.")
        return

    st.caption("Les 11 modèles ont été entraînés et évalués dans le notebook. "
               "On affiche ici leurs prévisions sur la période de Test (2008 – 2026), jamais vue à l'entraînement.")

    c1, c2, c3, c4 = st.columns([3, 1.3, 2.5, 1.5])
    avec_cqr = c4.checkbox("Versions CQR", value=False, key="cqr")
    modeles = [m for m in pred["model"].unique() if avec_cqr or "CQR" not in m]
    modele = c1.selectbox("Modèle", modeles, key="modele",
                          index=modeles.index("2. GARCH-t") if "2. GARCH-t" in modeles else 0)
    niveau = c2.radio("Niveau", list(NIVEAUX), index=1, key="niveau")
    periode = c3.selectbox("Période", list(PERIODES), key="periode")
    tau = NIVEAUX[niveau]

    # ---- Graphique : rendements, quantile prévu et violations ----
    df = pred[pred["model"] == modele].copy()
    debut, fin = PERIODES[periode]
    if debut:
        df = df[(df["date"] >= debut) & (df["date"] <= fin)]
    q = df[COLONNE_Q[tau]]
    violation = (df["rendement"] < q) if tau < 0.5 else (df["rendement"] > q)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["date"], y=df["rendement"], mode="lines", name="Rendement",
                             line=dict(color="lightgray", width=1)))
    fig.add_trace(go.Scatter(x=df["date"], y=q, mode="lines", name=f"Quantile {niveau} prévu",
                             line=dict(color="royalblue", width=1.5)))
    if tau in COLONNE_ES:
        fig.add_trace(go.Scatter(x=df["date"], y=df[COLONNE_ES[tau]], mode="lines", name=f"ES {niveau}",
                                 line=dict(color="orange", width=1, dash="dot")))
    fig.add_trace(go.Scatter(x=df.loc[violation, "date"], y=df.loc[violation, "rendement"], mode="markers",
                             name="Violation", marker=dict(color="red", size=5)))
    if periode == "Tout le Test":
        for d0, d1 in [("2008-09-01", "2009-03-31"), ("2020-02-15", "2020-05-31")]:
            fig.add_vrect(x0=d0, x1=d1, fillcolor="red", opacity=0.08, line_width=0)
    fig.update_layout(title=f"{modele} – quantile {niveau} ({periode})", height=450,
                      yaxis_title="Rendement (%)", legend=dict(orientation="h", y=1.1),
                      margin=dict(l=10, r=10, t=60, b=10))
    st.plotly_chart(fig)

    # ---- Indicateurs du modèle choisi sur la période choisie ----
    n, x = len(df), int(violation.sum())
    attendu = tau if tau < 0.5 else 1 - tau
    p_kupiec = kupiec_pvalue(n, x, attendu) if n > 0 else float("nan")
    e = df["rendement"] - q
    pinball = (e.clip(lower=0) * tau + (-e).clip(lower=0) * (1 - tau)).mean()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jours", n)
    m2.metric("Violations", f"{x} ({100 * x / max(n, 1):.2f} %)", f"attendu : {100 * attendu:.0f} %",
              delta_color="off")
    m3.metric("p-value de Kupiec", f"{p_kupiec:.3f}", "OK (> 0,05)" if p_kupiec > 0.05 else "rejeté (< 0,05)",
              delta_color="normal" if p_kupiec > 0.05 else "inverse")
    m4.metric("Pinball loss moyenne", f"{pinball:.4f}")

    # ---- Tableau de comparaison de tous les modèles ----
    st.subheader(f"Comparaison des modèles sur tout le Test – quantile {niveau}")
    tableau = res[res["quantile"] == tau].copy()
    if not avec_cqr:
        tableau = tableau[~tableau["model"].str.contains("CQR")]
    colonnes = ["model", "Pinball", "Violations (%)", "Attendu (%)", "p Kupiec", "p Christoffersen"]
    if tau in COLONNE_ES:
        colonnes.append("FZ0")
    tableau = tableau[colonnes].sort_values("Pinball").set_index("model").round(4)
    st.dataframe(tableau.style.highlight_min(subset=["Pinball"], color="#c6efce"))
    st.caption("Pinball et FZ0 : plus petit = meilleur. Violations : proche de l'attendu. "
               "p-values de Kupiec et de Christoffersen : > 0,05 = le modèle passe le test.")

    with st.expander("Comment lire ces résultats ?"):
        st.markdown(
            "- **Quantile 1 % (VaR 1 %)** : seuil sous lequel le rendement tombe avec 1 % de chances.\n"
            "- **Expected Shortfall** : perte moyenne les jours où le rendement passe sous la VaR.\n"
            "- **Violation** : jour où le rendement réel passe sous la VaR (ou au-dessus du quantile 95 %).\n"
            "- **Test de Kupiec** : le nombre de violations est-il compatible avec le taux attendu ?\n"
            "- **Test de Christoffersen** : les violations sont-elles dispersées dans le temps ?\n"
            "- **CQR** : correction qui ramène le taux de violation au niveau attendu."
        )


with onglet_prevision:
    afficher_prevision()

with onglet_comparaison:
    afficher_comparaison()
