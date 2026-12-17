import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Configuration de la page web
st.set_page_config(page_title="Simulateur de Crédit Bancaire", page_icon="🏦", layout="centered")

# Chargement du modèle sauvegardé (mis en cache pour être instantané)
@st.cache_resource
def load_bundle():
    return joblib.load("modele_pd_bundle.pkl")

bundle = load_bundle()
modele_pd = bundle['model']
features_retenues = bundle['features']
woe_artifacts = bundle['woe_artifacts']

# En-tête de l'application
st.title("🏦 Simulateur d'Octroi de Crédit & Risque")
st.markdown(
    "Application interactive estimant la **Probabilité de Défaut (PD)**, le **Score bancaire (0–1000)** "
    "et l'**Expected Loss (EL)** selon les standards **Bâle III / IFRS 9**."
)
st.divider()

# Formulaire client en 2 colonnes
col1, col2 = st.columns(2)

with col1:
    age = st.slider("Âge du client (années)", min_value=18, max_value=75, value=35)
    anciennete = st.number_input("Ancienneté dans l'emploi (années)", min_value=0.0, max_value=50.0, value=5.0, step=0.5)
    statut = st.selectbox(
        "Statut professionnel",
        ["Salarié (CDI/CDD)", "Entrepreneur / Commercial", "Fonctionnaire", "Retraité"]
    )

with col2:
    revenu = st.number_input("Revenu annuel brut (€)", min_value=5000, max_value=500000, value=45000, step=1000)
    montant = st.number_input("Montant demandé (€)", min_value=1000, max_value=500000, value=25000, step=1000)
    etudes = st.selectbox("Niveau d'études", ["Études supérieures (Bac+2 à Bac+5)", "Bac / Lycée / Secondaire"])

historique = st.radio(
    "Historique de crédit (Bureau de crédit / Scores externes)",
    ["Bon historique (aucun incident)", "Incidents / Retards passés", "Aucun historique (nouveau client)"],
    horizontal=True
)

# Paramètres LGD / CCF issus du 2e modèle (Lending Club)
with st.expander("Paramètres avancés (LGD & CCF pour le calcul de l'Expected Loss)"):
    lgd_pct = st.slider("LGD estimée (%)", 10, 100, 91)
    ccf_pct = st.slider("CCF estimé (%)", 10, 100, 70)

st.divider()

# Bouton de simulation
if st.button("🔍 Évaluer le dossier client", type="primary", use_container_width=True):
    # Préparation des variables
    map_statut = {
        "Salarié (CDI/CDD)": "Working",
        "Entrepreneur / Commercial": "Commercial associate",
        "Fonctionnaire": "State servant",
        "Retraité": "Pensioner"
    }
    type_revenu = map_statut[statut]
    niveau_etudes = "Higher education" if "supérieures" in etudes else "Secondary / secondary special"

    if historique == "Bon historique (aucun incident)":
        ext2, ext3 = 0.68, 0.65
    elif historique == "Incidents / Retards passés":
        ext2, ext3 = 0.18, 0.20
    else:
        ext2, ext3 = np.nan, np.nan

    retraite_ou_sans_emploi = 1 if (anciennete == 0 or type_revenu == "Pensioner") else 0
    anciennete_val = np.nan if retraite_ou_sans_emploi == 1 else anciennete
    ratio_emploi_age = np.nan if retraite_ou_sans_emploi == 1 else (anciennete / age)

    dossier = pd.DataFrame([{
        'EXT_SOURCE_3': ext3,
        'EXT_SOURCE_1': np.nan,
        'EXT_SOURCE_2': ext2,
        'EMPLOYED_YEARS': anciennete_val,
        'AGE_YEARS': age,
        'EMPLOYED_TO_AGE_RATIO': ratio_emploi_age,
        'NAME_INCOME_TYPE': type_revenu,
        'NAME_EDUCATION_TYPE': niveau_etudes,
        'AMT_CREDIT': montant,
        'DAYS_EMPLOYED_ANOM': retraite_ou_sans_emploi
    }])

    # Encodage WoE via les tranches sauvegardées
    dossier_woe = pd.DataFrame(index=dossier.index)
    for col in features_retenues:
        art = woe_artifacts[col]
        if art['type'] == 'numeric':
            client_bin = pd.cut(dossier[col], bins=art['edges']).astype(str)
        else:
            client_bin = dossier[col].fillna('Manquant').astype(str)
        dossier_woe[col + '_WOE'] = client_bin.map(art['woe_map']).fillna(0.0)

    # Calculs PD, Score, EAD et EL
    pd_client = modele_pd.predict_proba(dossier_woe)[0, 1]
    score = int(np.round((1 - pd_client) * 1000))
    ead = montant * (ccf_pct / 100)
    el = pd_client * (lgd_pct / 100) * ead

    # Note et décision
    if pd_client <= 0.02:
        note, verdict, couleur = "AAA (Très Sûr)", "✅ ACCORD IMMÉDIAT (Taux préférentiel)", "success"
    elif pd_client <= 0.05:
        note, verdict, couleur = "AA (Sûr)", "✅ ACCORD AUTOMATIQUE (Taux standard)", "success"
    elif pd_client <= 0.08:
        note, verdict, couleur = "A (Bon)", "🟢 ACCORD SOUS RÉSERVE DE JUSTIFICATIFS", "info"
    elif pd_client <= 0.15:
        note, verdict, couleur = "BBB (Moyen)", "🟡 ÉTUDE MANUELLE PAR UN ANALYSTE", "warning"
    elif pd_client <= 0.25:
        note, verdict, couleur = "BB (Risqué)", "🟠 GARANTIE OU APPORT EXIGÉ", "warning"
    else:
        note, verdict, couleur = "CCC (Très Risqué)", "🔴 REFUS AUTOMATIQUE", "error"

    # Affichage du verdict
    st.subheader("📄 Verdict du Comité de Crédit")
    getattr(st, couleur)(f"**Décision :** {verdict} — **Note : {note}**")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("PD Calculée", f"{pd_client * 100:.2f} %")
    m2.metric("Score Bancaire", f"{score} / 1000")
    m3.metric("EAD Estimée", f"{ead:,.0f} €")
    m4.metric("Expected Loss (EL)", f"{el:,.0f} €")

    st.progress(min(max(score / 1000, 0.0), 1.0), text=f"Qualité du dossier : {score}/1000")
    st.caption(f"Ratio montant / revenu : {montant / revenu:.1f} années de salaire brut.")