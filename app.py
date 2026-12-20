
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from pathlib import Path

# ==================================================
# 01. CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Voix du Passager | Astan Diallo",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

NAVY = "#002157"
RED = "#E60027"
GREEN = "#2E9D72"
ORANGE = "#F0B44C"

# ==================================================
# 02. STYLE DE L'APPLICATION
# ==================================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stMetric"] {
    background-color: #F2F5FA;
    border: 1px solid #E1E6EF;
    border-radius: 12px;
    padding: 18px;
}

[data-testid="stSidebar"] {
    border-right: 1px solid #E1E6EF;
}

h1, h2, h3 {
    color: #051039;
}

.hero {
    background: linear-gradient(120deg, #051039, #174B89);
    padding: 32px;
    border-radius: 16px;
    color: white;
    margin-bottom: 24px;
}

.hero h1 {
    color: white;
    margin: 0;
}

.hero p {
    color: #DFE8F7;
}

</style>
""", unsafe_allow_html=True)

# ==================================================
# 03. CHARGEMENT DES DONNÉES
# ==================================================

@st.cache_data
def load_csv(filename):
    return pd.read_csv(DATA_DIR / filename)


try:
    df = load_csv("dashboard_data.csv")
    topics = load_csv("topic_dashboard_data.csv")
    models = load_csv("model_comparison.csv")
    topic_comparison = load_csv("topic_model_comparison.csv")

except FileNotFoundError as e:
    st.error(f"Fichier manquant : {e.filename}")
    st.stop()


df["review_date"] = pd.to_datetime(df["review_date"])

sentiment_map = {
    "Positive": "Positif",
    "Negative": "Négatif",
    "Neutral": "Neutre"
}

sentiment_colors = {
    "Positif": GREEN,
    "Négatif": RED,
    "Neutre": ORANGE
}

df["sentiment_fr"] = df["sentiment_label"].map(sentiment_map)

# ==================================================
# 04. NAVIGATION
# ==================================================

with st.sidebar:

    st.markdown("## ✈️ VOIX DU PASSAGER")
    st.caption("Étude de cas — Air France")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Vue d'ensemble",
            "Analyse des irritants",
            "Analyse temporelle",
            "Performances des modèles",
            "Analyser un avis",
            "Recommandations",
            "Méthodologie"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("**Astan Diallo**")
    st.caption("Data Science · NLP · Machine Learning")
    st.caption("Projet indépendant — données publiques")

# ==================================================
# PAGE 1 — VUE D'ENSEMBLE
# ==================================================

if page == "Vue d'ensemble":

    st.markdown("""
    <div class="hero">
        <h1>Voix du Passager</h1>
        <p>
         Analyse NLP des avis passagers · Sentiments,
    irritants & satisfaction client.
        </p>
    </div>
    """, unsafe_allow_html=True)

    years = sorted(df["year"].unique().tolist())

    selected_years = st.multiselect(
        "Sélectionner les années",
        years,
        default=years
    )

    filtered = df[df["year"].isin(selected_years)]

    if filtered.empty:
        st.warning("Sélectionnez au moins une année.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Avis analysés", len(filtered))

    c2.metric(
        "Note moyenne",
        f"{filtered['rating'].mean():.2f}/5"
    )

    c3.metric(
        "Avis positifs",
        f"{(filtered['rating'] >= 4).mean() * 100:.1f} %"
    )

    c4.metric(
        "Avis négatifs",
        f"{(filtered['rating'] <= 2).mean() * 100:.1f} %"
    )

    st.subheader("Satisfaction des passagers")

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            filtered,
            names="sentiment_fr",
            hole=0.60,
            color="sentiment_fr",
            color_discrete_map=sentiment_colors,
            title="Distribution des sentiments",
            template="plotly_white"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        ratings = (
            filtered["rating"]
            .value_counts()
            .sort_index()
            .reset_index()
        )

        ratings.columns = ["Note", "Nombre"]

        fig = px.bar(
            ratings,
            x="Note",
            y="Nombre",
            text_auto=True,
            title="Distribution des notes",
            color_discrete_sequence=[NAVY],
            template="plotly_white"
        )

        st.plotly_chart(fig, use_container_width=True)

    yearly = (
        filtered.groupby("year")["rating"]
        .mean()
        .reset_index()
    )

    fig = px.line(
        yearly,
        x="year",
        y="rating",
        markers=True,
        title="Évolution annuelle de la satisfaction",
        color_discrete_sequence=[NAVY],
        template="plotly_white",
        labels={
            "year": "Année",
            "rating": "Note moyenne (/5)"
        }
    )

    fig.update_yaxes(range=[1, 5])

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "Les sentiments de référence sont déduits des notes. "
        "Les résultats décrivent les avis collectés, "
        "et non l'ensemble des passagers d'Air France."
    )

# ==================================================
# PAGE 2 — ANALYSE DES IRRITANTS
# ==================================================

elif page == "Analyse des irritants":

    st.title("Analyse des irritants clients")

    selected_years = st.multiselect(
        "Années",
        sorted(topics["year"].unique()),
        default=sorted(topics["year"].unique())
    )

    filtered = topics[topics["year"].isin(selected_years)]

    if filtered.empty:
        st.warning("Sélectionnez au moins une année.")
        st.stop()

    classified = filtered[filtered["topic_v2"] != -1]

    c1, c2, c3 = st.columns(3)

    c1.metric("Avis négatifs", len(filtered))

    c2.metric(
        "Sujets représentés",
        classified["topic_v2"].nunique()
    )

    c3.metric(
        "Taux de regroupement",
        f"{len(classified) / len(filtered) * 100:.1f} %"
    )

    stats = (
        classified["topic_name"]
        .value_counts()
        .reset_index()
    )

    stats.columns = ["Thématique", "Nombre"]

    stats["Proportion"] = (
        stats["Nombre"] / len(filtered) * 100
    ).round(1)

    fig = px.bar(
        stats.sort_values("Nombre"),
        x="Nombre",
        y="Thématique",
        orientation="h",
        text="Proportion",
        color="Nombre",
        color_continuous_scale="Blues",
        title="Principaux motifs d'insatisfaction",
        template="plotly_white"
    )

    fig.update_traces(
        texttemplate="%{text:.1f} %",
        textposition="outside"
    )

    fig.update_layout(
        height=650,
        coloraxis_showscale=False
    )

    fig.update_xaxes(
        range=[0, max(1, stats["Nombre"].max() * 1.2)]
        if not stats.empty else [0, 1]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        stats,
        hide_index=True,
        width="stretch",
        column_config={
            "Nombre": "Nombre d'avis",
            "Proportion": st.column_config.NumberColumn(
                "Proportion (%)",
                format="%.1f %%"
            )
        }
    )
    st.caption(
        "Les pourcentages incluent les avis non classés "
        "dans leur dénominateur."
    )
    st.subheader("Principaux enseignements")

    st.info(
        "Sur la période 2016-2024, les pertes et retards "
        "de bagages ainsi que les difficultés en aéroport "
        "et lors des correspondances constituent les deux "
        "principaux irritants. Ensemble, ils représentent "
        "31,7 % des avis négatifs."
    )

# ==================================================
# PAGE 3 — ANALYSE TEMPORELLE
# ==================================================

elif page == "Analyse temporelle":

    st.title("Évolution des irritants")

    period_stats = pd.crosstab(
        topics["topic_name"],
        topics["period"],
        normalize="columns"
    ) * 100
    # Classement des thématiques par moyenne décroissante
    ordered_topics = (
        period_stats
        .drop(index="Avis non classés", errors="ignore")
        .mean(axis=1)
        .sort_values(ascending=False)
        .index.tolist()
    )

    # Placer les avis non classés en dernière position
    if "Avis non classés" in period_stats.index:
        ordered_topics.append("Avis non classés")

    period_stats = period_stats.loc[ordered_topics]
    fig = px.imshow(
        period_stats.round(2),
        text_auto=".1f",
        aspect="auto",
        color_continuous_scale="Blues",
        title="Évolution des irritants par période",
        labels={
            "x": "Période",
            "y": "Thématique",
            "color": "Proportion (%)"
        }
    )
    fig.update_traces(
        texttemplate="%{z:.1f} %"
    )
    fig.update_layout(height=650)

    st.plotly_chart(fig, use_container_width=True)

    quarterly = pd.crosstab(
        topics["quarter"],
        topics["topic_name"],
        normalize="index"
    ) * 100

    volumes = topics.groupby("quarter").size()

    quarterly = quarterly.where(
        volumes.reindex(quarterly.index) >= 20
    )

    quarterly.index = pd.PeriodIndex(
        quarterly.index,
        freq="Q"
    )

    complete_index = pd.period_range(
        quarterly.index.min(),
        quarterly.index.max(),
        freq="Q"
    )

    quarterly = quarterly.reindex(complete_index)

    quarterly.index = quarterly.index.to_timestamp()

    available = [
        c for c in quarterly.columns
        if c != "Avis non classés"
    ]

    favourites = (
        topics.loc[topics["topic_v2"] != -1, "topic_name"]
        .value_counts()
        .head(5)
        .index.tolist()
    )

    selected_topics = st.multiselect(
        "Thématiques à comparer",
        available,
        default=favourites
    )

    if selected_topics:

        fig = px.line(
            quarterly.reset_index(),
            x="index",
            y=selected_topics,
            markers=True,
            title="Évolution trimestrielle des irritants",
            template="plotly_white"
        )

        fig.update_traces(connectgaps=False)

        fig.update_layout(
            xaxis_title="Trimestre",
            yaxis_title="Part des avis négatifs (%)",
            legend_title="Thématique"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Les interruptions correspondent notamment aux "
        "trimestres comportant moins de 20 avis négatifs."
    )
    st.subheader("Principaux enseignements")

    st.markdown("""
    - **2016-2019 :** les difficultés en aéroport
      et lors des correspondances constituent le
      principal irritant identifié (18,74 %).

    - **2020-2021 :** les remboursements et
      annulations deviennent le principal
      irritant identifié (24,44 %).

    - **2022-2024 :** les pertes et retards
      de bagages représentent le principal
      irritant identifié (23,05 %).

    - **Service client :** la part des avis négatifs
      regroupés dans cette thématique passe de
      2,52 % à 10,04 % entre la première
      et la dernière période.
    """)

    st.info(
        "Ces résultats décrivent les avis collectés "
        "et ne permettent pas d'établir un lien de causalité."
    )
# ==================================================
# PAGE 4 — PERFORMANCES DES MODÈLES
# ==================================================

elif page == "Performances des modèles":

    st.title("Performances des modèles NLP")

    c1, c2, c3 = st.columns(3)

    c1.metric("DistilBERT — Exactitude", "90,62 %")
    c2.metric("DistilBERT — F1 macro", "78,31 %")
    c3.metric("Gain F1 macro", "+11,31 pts")

    st.subheader("Évaluation sur le test temporel")

    numeric_columns = models.select_dtypes(
        include="number"
    ).columns

    metric = st.selectbox(
        "Indicateur à comparer",
        list(numeric_columns)
    )

    model_column = models.columns[0]

    fig = px.bar(
        models,
        x=model_column,
        y=metric,
        color=model_column,
        text_auto=".2%",
        title=f"Comparaison — {metric}",
        template="plotly_white",
        color_discrete_map={
            "Dummy Classifier": "#B8C6D9",
            "TF-IDF + Régression logistique": "#5086B5",
            "DistilBERT": "#002157"
        }
    )

    fig.update_layout(showlegend=False)

    fig.update_yaxes(
        range=[0, 1],
        tickformat=".0%"
    )

    fig.update_traces(
        texttemplate="%{y:.2%}",
        textposition="outside",
        cliponaxis=False
    )

    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        models,
        hide_index=True,
        width="stretch",
        column_config={
            "Exactitude": st.column_config.NumberColumn(
                format="percent"
            ),
            "Précision macro": st.column_config.NumberColumn(
                format="percent"
            ),
            "Rappel macro": st.column_config.NumberColumn(
                format="percent"
            ),
            "Score F1 macro": st.column_config.NumberColumn(
                format="percent"
            )
        }
    )
    # Analyse des erreurs de classification

    st.subheader("Analyse des erreurs de classification")

    st.caption(
        "Évaluation sur le jeu de test temporel — 480 avis."
    )

    cm_baseline = pd.read_csv(
        DATA_DIR / "confusion_matrix_baseline.csv",
        index_col=0
    )

    cm_distilbert = pd.read_csv(
        DATA_DIR / "confusion_matrix_distilbert.csv",
        index_col=0
    )

    col1, col2 = st.columns(2)

    matrices = [
        (col1, cm_baseline, "TF-IDF + Régression logistique"),
        (col2, cm_distilbert, "DistilBERT")
    ]

    for col, matrix, model_name in matrices:

        with col:

            fig = px.imshow(
                matrix,
                text_auto=True,
                color_continuous_scale="Blues",
                zmin=0,
                zmax=329,
                aspect="equal",
                title=model_name,
                labels={
                    "x": "Sentiment prédit",
                    "y": "Sentiment de référence",
                    "color": "Nombre d'avis"
                }
            )

            fig.update_layout(
                height=420,
                template="plotly_white",
                coloraxis_showscale=False
            )

            st.plotly_chart(fig, width="stretch")
    st.subheader("Interprétation des performances")

    st.markdown("""
    - **DistilBERT** classe correctement 435 avis sur 480,
      contre 416 pour la régression logistique.

    - Le rappel des sentiments neutres passe de
      **30,77 % à 61,54 %**.

    - Le rappel des sentiments positifs progresse de
      **83,16 % à 96,84 %**.

    - Le rappel des sentiments négatifs diminue légèrement,
      passant de 91,64 % à 90,25 %.

    DistilBERT offre ainsi une meilleure performance
    globale et une reconnaissance plus équilibrée
    des trois classes de sentiments.
    """)

    st.info(
        "Le score F1 macro est privilégié pour comparer "
        "les modèles, car il accorde la même importance "
        "à chaque classe de sentiment, malgré le "
        "déséquilibre des données."
    )

    st.subheader("Optimisation de BERTopic")

    st.dataframe(topic_comparison,hide_index=True,
        width="stretch",
        column_config={
            "Nombre de sujets": "Nombre de thématiques",
            "Taux non classés (%)": st.column_config.NumberColumn(
                format="%.2f %%"
            ),
            "Part du sujet dominant (%)": st.column_config.NumberColumn(
                format="%.2f %%"
            )
        })
    st.subheader("Justification du choix de BERTopic V2")

    st.markdown("""
    La deuxième configuration de BERTopic a été retenue
    pour sa capacité à identifier des thématiques
    plus fines et exploitables.

    - Passage de **3 à 14 thématiques**.
    - Réduction de la part du sujet dominant :
      **70,24 % à 16,19 %**.
    - Meilleure granularité des motifs d'insatisfaction.

    En contrepartie, le taux d'avis non classés
    augmente de **10,07 % à 17,72 %**.

    Ce compromis privilégie la granularité et
    l'interprétabilité des thématiques.
    """)

    st.success(
        "DistilBERT obtient le meilleur score F1 macro "
        "sur les données de validation et de test."
    )

# ==================================================
# PAGE 5 — Analyser un avis
# ==================================================


elif page == "Analyser un avis":

    st.title("Analyser un avis passager")

    st.write(
        "Entrez un retour passager pour évaluer sa satisfaction grâce au NLP."
    )

    # Chargement du modèle DistilBERT
    @st.cache_resource
    def load_model():

        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification
        )

        local_path = MODELS_DIR / "distilbert"

        model_id = (
            "Astandiallodata/distilbert-voix-du-passager"
        )

        # Chargement local si le modèle est disponible

        if (local_path / "model.safetensors").exists():

            tokenizer = AutoTokenizer.from_pretrained(
                local_path,
                local_files_only=True
            )

            model = AutoModelForSequenceClassification.from_pretrained(
                local_path,
                local_files_only=True
            )

        # Téléchargement depuis Hugging Face

        else:

            import os

            token = os.environ.get("HF_TOKEN")

            tokenizer = AutoTokenizer.from_pretrained(
                model_id,
                token=token
            )

            model = AutoModelForSequenceClassification.from_pretrained(
                model_id,
                token=token
            )

        model.eval()

        return tokenizer, model

    # Chargement du modèle de traduction
    @st.cache_resource
    def load_translator():
        from transformers import (
            MarianTokenizer,
            MarianMTModel
        )

        model_name = "Helsinki-NLP/opus-mt-fr-en"

        cache_path = MODELS_DIR / "hf_cache"

        tokenizer = MarianTokenizer.from_pretrained(
            model_name,
            cache_dir=str(cache_path)
        )

        model = MarianMTModel.from_pretrained(
            model_name,
            cache_dir=str(cache_path)
        )

        model.eval()

        return tokenizer, model

    # Sélection de la langue
    language = st.radio(
        "Langue du commentaire",
        ["Français", "Anglais"],
        horizontal=True
    )

    placeholder = (
        "Le personnel était accueillant..."
        if language == "Français"
        else "The staff was very friendly..."
    )

        # Exemples de commentaires bilingues

    examples = {
        "Français": {
            "positive": (
                "Le vol était excellent, le personnel "
                "très accueillant et les sièges confortables. "
                "Je recommande vivement Air France."
            ),
            "negative": (
                "Mon vol a été annulé, mes bagages ont été "
                "perdus et le service client ne m'a apporté "
                "aucune solution."
            )
        },
        "Anglais": {
            "positive": (
                "The flight was excellent, the cabin crew "
                "was friendly and the seats were comfortable. "
                "I highly recommend Air France."
            ),
            "negative": (
                "My flight was cancelled, my luggage was lost "
                "and customer service offered no solution."
            )
        }
    }

    # Initialisation du champ de saisie

    if "passenger_review" not in st.session_state:
        st.session_state["passenger_review"] = ""

    # Boutons de démonstration

        st.caption("Essayez un avis prérempli")

    with st.container(horizontal=True, gap="small"):

        if st.button("👍 Exemple positif"):
            st.session_state["passenger_review"] = (
                examples[language]["positive"]
            )

        if st.button("👎 Exemple négatif"):
            st.session_state["passenger_review"] = (
                examples[language]["negative"]
            )

        if st.button("Effacer"):
            st.session_state["passenger_review"] = ""
    # Champ de saisie du commentaire

    review = st.text_area(
        "Commentaire du passager",
        height=180,
        placeholder=placeholder,
        key="passenger_review"
    )

    if st.button(
        "Analyser le commentaire",
        type="primary"
    ):

        if not review.strip():

            st.warning("Veuillez saisir un commentaire.")

        else:

            try:
                import torch

                with st.spinner("Analyse en cours..."):

                    text = review.strip()

                    # Traduction si nécessaire
                    if language == "Français":

                        translator_tokenizer, translator_model = (
                            load_translator()
                        )

                        translation_inputs = translator_tokenizer(
                            text,
                            return_tensors="pt"
                        )

                        if translation_inputs["input_ids"].shape[1] > 512:
                            st.warning(
                                "Commentaire trop long. "
                                "Veuillez le raccourcir."
                            )
                            st.stop()

                        with torch.no_grad():

                            translated = translator_model.generate(
                                **translation_inputs,
                                max_new_tokens=512
                            )

                        text = translator_tokenizer.decode(
                            translated[0],
                            skip_special_tokens=True
                        )

                        with st.expander("Traduction anglaise"):
                            st.write(text)

                    # Classification du sentiment
                    tokenizer, model = load_model()

                    inputs = tokenizer(
                        text,
                        return_tensors="pt"
                    )

                    if inputs["input_ids"].shape[1] > 512:
                        st.warning(
                            "Commentaire trop long pour DistilBERT."
                        )
                        st.stop()

                    with torch.no_grad():

                        output = model(**inputs)

                        probabilities = torch.softmax(
                            output.logits,
                            dim=1
                        )[0].cpu().numpy()

                    labels = [
                        "Négatif",
                        "Neutre",
                        "Positif"
                    ]

                    colors = {
                        "Négatif": "#E60027",
                        "Neutre": "#F0B44C",
                        "Positif": "#2E9D72"
                    }

                    index = int(np.argmax(probabilities))

                    sentiment = labels[index]

                    # Résultats
                    st.divider()

                    st.subheader("Résultat de l'analyse")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Sentiment prédit",
                        sentiment
                    )

                    col2.metric(
                        "Probabilité estimée",
                        f"{probabilities[index]:.1%}"
                    )
                    if probabilities[index] < 0.70:
                        st.warning(
                            "Prédiction à interpréter avec prudence. "
                            "Le commentaire peut contenir des "
                            "sentiments mixtes ou ambigus."
                        )
                    scores = pd.DataFrame({
                        "Sentiment": labels,
                        "Probabilité": probabilities * 100
                    })

                    fig = px.bar(
                        scores,
                        x="Probabilité",
                        y="Sentiment",
                        color="Sentiment",
                        orientation="h",
                        color_discrete_map=colors,
                        text_auto=".1f",
                        title="Distribution des probabilités"
                    )

                    fig.update_layout(
                        template="plotly_white",
                        showlegend=False,
                        height=320,
                        xaxis_range=[0, 100]
                    )
                    fig.update_traces(
                        texttemplate="%{x:.1f} %",
                        textposition="outside",
                        textangle=0,
                        cliponaxis=False
                    )

                    fig.update_xaxes(
                        title="Probabilité (%)",
                        ticksuffix=" %",
                        range=[0, 100]
                    )
                    st.plotly_chart(
                        fig,
                        width="stretch"
                    )

            except Exception as e:

                st.exception(e)

    st.divider()

    st.caption(
        "Les probabilités sont des estimations "
        "non calibrées du modèle. Les avis neutres, "
        "mitigés ou ambigus peuvent être "
        "incorrectement classés."
    )
    st.caption(
        "Modèle : DistilBERT fine-tuné sur des avis passagers en anglais. "
        "Les commentaires en français sont automatiquement traduits via Helsinki-NLP avant analyse. Les nuances de traduction peuvent influencer les prédictions."
    )
# ==================================================
# PAGE 6 — RECOMMANDATIONS
# ==================================================

elif page == "Recommandations":

    st.title("Recommandations stratégiques")

    st.caption(
        "Pistes d'amélioration issues de l'analyse "
        "des avis passagers collectés entre 2016 et 2024."
    )

    recommendations = [

        (
            "01 — Gestion des bagages 🛄",
            "Haute",
            "16,19 % des avis négatifs sur 2016-2024, "
            "et 23,05 % sur 2022-2024.",
            [
                "Renforcer la traçabilité des bagages.",
                "Informer automatiquement les passagers en cas d'incident.",
                "Faciliter le suivi des dossiers de bagages perdus."
            ],
            [
                "Délai moyen de restitution des bagages",
                "Nombre d'incidents bagages pour 1 000 passagers"
            ],
            "3 à 6 mois"
        ),

        (
            "02 — Aéroports et correspondances ✈️ ",
            "Haute",
            "15,54 % des avis négatifs, soit 142 avis associés "
            "à cette thématique.",
            [
                "Améliorer l'information lors des perturbations.",
                "Renforcer l'assistance aux passagers en correspondance.",
                "Faciliter les solutions de réacheminement."
            ],
            [
                "Taux de correspondances manquées",
                "Délai moyen de réacheminement"
            ],
            "3 à 6 mois"
        ),

        (
            "03 — Remboursements et annulations 🔄",
            "Haute",
            "24,44 % des avis négatifs en 2020-2021, "
            "contre 11,15 % en 2022-2024.",
            [
                "Simplifier les demandes de remboursement.",
                "Améliorer le suivi des dossiers.",
                "Communiquer sur les délais de traitement."
            ],
            [
                "Délai moyen de remboursement",
                "Taux de dossiers traités dans les délais cibles"
            ],
            "1 à 3 mois"
        ),

        (
            "04 — Relation client 🤝",
            "Haute",
            "La part des avis négatifs associés au service client "
            "passe de 2,52 % à 10,04 % entre les périodes "
            "2016-2019 et 2022-2024.",
            [
                "Expérimenter le NLP pour orienter les réclamations.",
                "Prioriser les dossiers selon leur urgence métier.",
                "Maintenir une validation humaine des cas complexes."
            ],
            [
                "Taux de résolution au premier contact",
                "Délai moyen de réponse",
                "Satisfaction après traitement"
            ],
            "1 à 3 mois pour un pilote"
        ),

        (
            "05 — Bagages cabine et frais 🧳",
            "Moyenne",
            "8,18 % des avis négatifs sur la période 2022-2024.",
            [
                "Clarifier les règles tarifaires dès la réservation.",
                "Afficher les dimensions et poids autorisés.",
                "Informer les voyageurs des frais avant leur départ."
            ],
            [
                "Taux de réclamations liées aux frais de bagages"
            ],
            "1 à 3 mois"
        ),

        (
            "06 — Expérience à bord 💺",
            "Moyenne",
            "7,44 % des avis négatifs sont associés à la "
            "restauration et aux prestations à bord sur 2016-2024.",
            [
                "Mesurer la satisfaction par prestation.",
                "Identifier les difficultés liées aux repas, "
                "au confort et au divertissement.",
                "Adapter les prestations selon la classe de voyage."
            ],
            [
                "Satisfaction par prestation",
                "Taux de réclamations par classe de voyage"
            ],
            "6 à 12 mois"
        )
    ]

       # Affichage des recommandations

    for title, priority, insight, actions, kpis, horizon in recommendations:

        with st.container(border=True):

            st.subheader(title)

            if priority == "Haute":
                st.markdown(":red[**Priorité haute**]")
            else:
                st.markdown(":orange[**Priorité moyenne**]")

            st.info(f"**Constat :** {insight}")

            col_actions, col_kpis = st.columns([1.2, 1])

            with col_actions:

                st.markdown("**Actions recommandées**")

                st.markdown(
                    "\n".join(f"- {action}" for action in actions)
                )

            with col_kpis:

                st.markdown("**KPI proposés**")

                st.markdown(
                    "\n".join(f"- {kpi}" for kpi in kpis)
                )

            st.caption(
                f"Horizon de mise en œuvre proposé : {horizon}"
            )

    # Feuille de route opérationnelle

    st.divider()

    st.header("Feuille de route opérationnelle")

    col1, col2, col3 = st.columns(3)

    with col1:

        with st.container(border=True):

            st.markdown("### Court terme")

            st.caption("0 à 3 mois")

            st.markdown("""
            - Clarification des frais de bagages.
            - Suivi des remboursements.
            - Pilote NLP pour les réclamations.
            """)

    with col2:

        with st.container(border=True):

            st.markdown("### Moyen terme")

            st.caption("3 à 6 mois")

            st.markdown("""
            - Traçabilité des bagages.
            - Assistance aux correspondances.
            - Suivi des principaux irritants.
            """)

    with col3:

        with st.container(border=True):

            st.markdown("### Long terme")

            st.caption("6 à 12 mois")

            st.markdown("""
            - Optimisation des prestations à bord.
            - Suivi des performances des modèles.
            - Enrichissement des données.
            - Réentraînement si nécessaire.
            """)

    st.divider()

    st.info(
        "Ces recommandations sont issues d'une étude indépendante "
        "fondée sur des avis publics. Les priorités, les délais "
        "et les KPI constituent des propositions à valider "
        "avec les équipes opérationnelles. Leur faisabilité "
        "et leur impact nécessitent des données internes."
    )
# ==================================================
# PAGE 7 — MÉTHODOLOGIE
# ==================================================

elif page == "Méthodologie":

    st.title("Méthodologie scientifique")

    st.subheader("1. Acquisition et préparation")

    st.write(
        "2 560 avis publics Air France, publiés entre "
        "février 2016 et novembre 2024. "
        "Acquisition automatisée via KaggleHub."
    )

    st.markdown(
        "[Consulter la source des données]"
        "(https://www.kaggle.com/datasets/"
        "saharnazyaghoobpoor/air-france-reviews-dataset)"
    )

    st.markdown("""
    - Structuration et préparation des avis passagers.
    - Création des variables temporelles.
    - Calcul de la longueur des commentaires.
    - Construction des classes de sentiment à partir des notes.
    - Analyse exploratoire des données.
    """)

    st.divider()

    # 2. Architecture du projet

    st.header("2. Architecture du projet NLP")

    with st.container(border=True):

        st.markdown("### Acquisition des données")
        st.caption("KaggleHub — 2 560 avis passagers")

    st.markdown(
        "<div style='text-align:center; font-size:26px; "
        "color:#002157;'>↓</div>",
        unsafe_allow_html=True
    )

    with st.container(border=True):

        st.markdown("### Préparation et analyse exploratoire")
        st.caption(
            "Nettoyage, labellisation, variables temporelles "
            "et analyse statistique."
        )

        st.markdown(
        "<div style='text-align:center; font-size:26px; "
        "color:#002157;'>↓</div>",
        unsafe_allow_html=True
    )

        col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("### Apprentissage supervisé")

            st.markdown("""
            - Dummy Classifier
            - TF-IDF
            - Régression logistique
            - Fine-tuning de DistilBERT
            """)

            st.success("Modèle retenu : DistilBERT")

    with col2:

        with st.container(border=True):

            st.markdown("### Apprentissage non supervisé")

            st.markdown("""
            - Sentence Transformers
            - UMAP
            - HDBSCAN
            - BERTopic
            """)

            st.success("Configuration retenue : BERTopic V2")

    st.markdown(
        "<div style='text-align:center; font-size:26px; "
        "color:#002157;'>↓</div>",
        unsafe_allow_html=True
    )

    with st.container(border=True):

        st.markdown("### Analyse métier")

        st.caption(
            "Identification des irritants, analyse temporelle "
            "et recommandations stratégiques."
        )

    st.markdown(
        "<div style='text-align:center; font-size:26px; "
        "color:#002157;'>↓</div>",
        unsafe_allow_html=True
    )

    with st.container(border=True):

        st.markdown("### Application Streamlit")

        st.caption(
            "Tableau de bord interactif et classification "
            "bilingue des sentiments."
        )

    st.divider()

    # 3. Protocole expérimental

    st.header("3. Protocole expérimental")

    col1, col2, col3 = st.columns(3)

    col1.metric("Entraînement", "1 664 avis")
    col2.metric("Validation", "416 avis")
    col3.metric("Test temporel", "480 avis")

    split_data = pd.DataFrame({
        "Jeu": [
            "Entraînement",
            "Validation",
            "Test temporel"
        ],
        "Nombre": [1664, 416, 480],
        "Proportion": [65, 16.25, 18.75]
    })

    fig = px.bar(
        split_data,
        x="Proportion",
        y=["Dataset"] * 3,
        color="Jeu",
        orientation="h",
        text="Proportion",
        color_discrete_map={
            "Entraînement": "#002157",
            "Validation": "#5086B5",
            "Test temporel": "#B8C6D9"
        },
        template="plotly_white"
    )

    fig.update_traces(
        texttemplate="%{x:.2f} %",
        textposition="inside",
        insidetextanchor="middle"
    )

    fig.update_layout(
        barmode="stack",
        height=180,
        legend_title_text="",
        legend_orientation="h",
        margin=dict(t=10, b=10, l=10, r=10)
    )

    fig.update_xaxes(
        range=[0, 100],
        visible=False,
        title=None
    )


    fig.update_yaxes(
        visible=False,
        title=None
    )

    st.plotly_chart(fig, width="stretch")

    st.markdown("""
    - **Entraînement :** avis de 2016 à 2019.
    - **Validation :** avis de 2016 à 2019.
    - **Test temporel :** avis de 2020 à 2024.
    - Vectorisation TF-IDF ajustée uniquement sur
      les données d'entraînement.
    - Sélection du meilleur checkpoint sur la validation.
    """)

    st.info(
        "La séparation temporelle permet d'évaluer "
        "la capacité du modèle à généraliser sur des avis "
        "plus récents, tout en limitant les risques "
        "de fuite de données temporelle."
    )

    st.divider()

    # 4. Apprentissage supervisé

    st.header("4. Apprentissage supervisé")

    with st.container(border=True):

        st.subheader("Dummy Classifier")

        st.markdown(
            "Modèle de référence permettant de mesurer "
            "la performance minimale à dépasser."
        )

    with st.container(border=True):

        st.subheader("TF-IDF + Régression logistique")

        st.markdown(
            "Transformation des commentaires en représentations "
            "numériques TF-IDF, puis classification des sentiments "
            "par régression logistique."
        )

        st.metric("F1 macro — Test", "67,00 %")

    with st.container(border=True):

        st.subheader("DistilBERT")

        st.markdown(
            "Fine-tuning d'un Transformer préentraîné "
            "pour une classification à trois classes : "
            "négatif, neutre et positif."
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Exactitude", "90,63 %")
        col2.metric("F1 macro", "78,31 %")
        col3.metric("Gain F1 macro", "+11,31 pts")

    st.markdown("""
    **Métriques d'évaluation**

    - Exactitude.
    - Précision macro.
    - Rappel macro.
    - Score F1 macro.
    - Matrices de confusion.
    """)

    st.caption(
        "Le F1 macro est privilégié en raison du "
        "déséquilibre des classes de sentiment."
    )

    st.divider()

    # 5. Apprentissage non supervisé

    st.header("5. Apprentissage non supervisé")

    st.markdown("""
    - **Sentence Transformers :** représentation
      sémantique des commentaires.
    - **UMAP :** réduction de dimension.
    - **HDBSCAN :** regroupement des commentaires similaires.
    - **BERTopic :** extraction des thématiques.
    - **Interprétation métier :** attribution de noms
      explicites aux sujets identifiés.
    """)

    col1, col2, col3 = st.columns(3)

    col1.metric("Avis négatifs", "914")
    col2.metric("Thématiques", "14")
    col3.metric("Taux de regroupement", "82,28 %")

    st.info(
        "La configuration BERTopic V2 a été retenue "
        "pour sa meilleure granularité, malgré une "
        "augmentation du taux d'avis non classés."
    )

    st.divider()

    # 6. Technologies utilisées

    st.header("6. Technologies utilisées")

    technologies = [
        ("Python", "Programmation"),
        ("Pandas & NumPy", "Préparation des données"),
        ("Scikit-learn", "Machine Learning"),
        ("PyTorch", "Deep Learning"),
        ("Hugging Face", "Modèles Transformers"),
        ("Sentence Transformers", "Embeddings sémantiques"),
        ("BERTopic", "Topic Modeling"),
        ("UMAP & HDBSCAN", "Réduction et clustering"),
        ("Plotly", "Data Visualisation"),
        ("Streamlit", "Application interactive"),
        ("Google Colab", "Entraînement GPU"),
        ("Helsinki-NLP", "Traduction automatique")
    ]

    tech_cols = st.columns(3)

    for i, (name, description) in enumerate(technologies):

        with tech_cols[i % 3]:

            with st.container(border=True):

                st.markdown(f"**{name}**")
                st.caption(description)

    st.divider()

    # 7. Limites de l'étude

    st.header("7. Limites de l'étude")

    st.markdown("""
    - Données publiques non nécessairement représentatives
      de l'ensemble des passagers.
    - Déséquilibre des classes et évolution temporelle
      des distributions.
    - Sentiments de référence dérivés des notes.
    - Validation humaine des labels à approfondir.
    - Difficulté de classification des avis neutres et mitigés.
    - Troncature des commentaires longs lors de la modélisation.
    - Probabilités du modèle non calibrées.
    - Performances en français non évaluées séparément.
    - Nuances potentiellement perdues lors de la traduction.
    - 17,72 % des avis négatifs non classés par BERTopic.
    - Absence de données opérationnelles internes.
    - Analyse exploratoire ne permettant pas de démontrer
      des relations causales.
    """)

    st.divider()

    # 8. Perspectives d'amélioration

    st.header("8. Perspectives d'amélioration")

    perspectives = pd.DataFrame({

        "Axe": [
            "Qualité des données",
            "Annotation des sentiments",
            "Classe neutre",
            "Multilinguisme",
            "Probabilités du modèle",
            "Topic Modeling",
            "Évolution temporelle",
            "Commentaires longs"
        ],

        "Amélioration proposée": [
            "Enrichir et diversifier le corpus.",
            "Constituer un jeu de données annoté manuellement.",
            "Améliorer la reconnaissance des sentiments neutres.",
            "Évaluer un modèle multilingue.",
            "Calibrer les probabilités sur un jeu dédié.",
            "Approfondir l'optimisation de BERTopic.",
            "Surveiller la dérive des données et des performances.",
            "Expérimenter des stratégies de segmentation."
        ]

    })

    st.dataframe(
        perspectives,
        hide_index=True,
        width="stretch"
    )

    st.info(
        "Projet de portfolio indépendant réalisé par "
        "Astan Diallo à partir de données publiques, "
        "sans affiliation avec Air France."
    )

# ==================================================
# PIED DE PAGE
# ==================================================

st.divider()

st.caption(
    "Voix du Passager © Astan Diallo — "
    "Projet Data Science, NLP & Deep Learning"
)

