import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from streamlit_autorefresh import st_autorefresh
from pathlib import Path

st.set_page_config(
    page_title="Monitoring ML - Tableau de bord",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("Tableau de bord MLOps : Suivi des performances du modèle")

st.markdown(
    "Ce tableau de bord affiche l'évolution des métriques d'un modèle "
    "de classification à partir de données simulées."
)

st.sidebar.header("Paramètres")

auto_refresh = st.sidebar.checkbox(
    "Actualisation automatique (toutes les 10s)",
    value=False
)

if auto_refresh:
    st.sidebar.info("Le dashboard se recharge toutes les 10 secondes.")
    st_autorefresh(interval=10000, key="refresh")


@st.cache_data(ttl=10)
def load_metrics():
    path = Path(__file__).resolve().parent.parent / "data" / "metrics_history.csv"

    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    return df.sort_values("timestamp").reset_index(drop=True)


try:
    df = load_metrics()

except Exception as e:
    st.error(f"Erreur lors du chargement des métriques : {e}")
    st.stop()

if df.empty:
    st.warning("Aucune métrique disponible.")
    st.stop()


st.subheader("Dernières métriques enregistrées")

last_row = df.iloc[-1]

col1, col2, col3, col4 = st.columns(4)

col1.metric("Exactitude (Accuracy)", f"{last_row['accuracy']:.3f}")
col2.metric("Précision", f"{last_row['precision']:.3f}")
col3.metric("Rappel (Recall)", f"{last_row['recall']:.3f}")
col4.metric("F1-score", f"{last_row['f1_score']:.3f}")


st.sidebar.subheader("Filtrage temporel")

min_date = df["timestamp"].min()
max_date = df["timestamp"].max()

if min_date < max_date:

    date_range = st.sidebar.slider(
        "Période d'affichage",
        min_value=min_date.to_pydatetime(),
        max_value=max_date.to_pydatetime(),
        value=(
            min_date.to_pydatetime(),
            max_date.to_pydatetime()
        ),
        format="YYYY-MM-DD HH:mm:ss"
    )

    mask = (
        (df["timestamp"] >= date_range[0]) &
        (df["timestamp"] <= date_range[1])
    )

    filtered_df = df[mask]

else:
    filtered_df = df

if filtered_df.empty:
    st.warning("Aucune donnée dans la plage sélectionnée.")
    st.stop()


window = st.sidebar.slider(
    "Fenêtre de détection (nb de mesures)",
    min_value=2,
    max_value=10,
    value=5
)


st.subheader("Évolution des métriques dans le temps")

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=filtered_df["timestamp"],
    y=filtered_df["accuracy"],
    mode="lines+markers",
    name="Accuracy",
    line=dict(color="blue", width=2),
    marker=dict(size=6)
))

fig.add_trace(go.Scatter(
    x=filtered_df["timestamp"],
    y=filtered_df["precision"],
    mode="lines+markers",
    name="Precision",
    line=dict(color="green", width=2),
    marker=dict(size=6)
))

fig.add_trace(go.Scatter(
    x=filtered_df["timestamp"],
    y=filtered_df["recall"],
    mode="lines+markers",
    name="Recall",
    line=dict(color="orange", width=2),
    marker=dict(size=6)
))

fig.add_trace(go.Scatter(
    x=filtered_df["timestamp"],
    y=filtered_df["f1_score"],
    mode="lines+markers",
    name="F1-score",
    line=dict(color="red", width=2),
    marker=dict(size=6)
))

fig.update_layout(
    title="Performance du modèle au fil des batches",
    xaxis_title="Date et heure",
    yaxis_title="Score",
    yaxis=dict(range=[0, 1], tickformat=".2f"),
    hovermode="x unified",
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1
    ),
    template="plotly_white"
)

st.plotly_chart(fig, use_container_width=True)


st.subheader("Matrice de confusion glissante")

columns = ["tp", "tn", "fp", "fn"]

if all(col in df.columns for col in columns):

    recent = df.dropna(subset=columns).tail(window)

    if len(recent) == window:

        tp = int(recent["tp"].sum())
        tn = int(recent["tn"].sum())
        fp = int(recent["fp"].sum())
        fn = int(recent["fn"].sum())

        matrix = [[tn, fp], [fn, tp]]

        fig_matrix = go.Figure(go.Heatmap(
            z=matrix,
            x=["Négatif", "Positif"],
            y=["Négatif", "Positif"],
            text=[
                [f"TN : {tn}", f"FP : {fp}"],
                [f"FN : {fn}", f"TP : {tp}"]
            ],
            texttemplate="%{text}",
            colorscale="Blues"
        ))

        fig_matrix.update_layout(
            title=f"Matrice de confusion des {window} dernières mesures",
            xaxis_title="Classe prédite",
            yaxis_title="Classe réelle",
            yaxis_autorange="reversed"
        )

        st.plotly_chart(fig_matrix, use_container_width=True)

    else:
        st.info(
            f"Pas assez de données (minimum {window} mesures)."
        )

else:
    st.info("En attente des données de la matrice de confusion.")


st.subheader("Alerte de dérive")

if len(df) >= 2 * window:

    recent_mean = df["accuracy"].iloc[-window:].mean()
    initial_mean = df["accuracy"].iloc[:window].mean()

    drop = initial_mean - recent_mean

    if drop > 0.1:

        st.error(
            f"Dérive critique détectée ! L'exactitude a baissé "
            f"de {drop * 100:.2f} points de pourcentage par rapport aux "
            f"{window} premières mesures."
        )

    elif drop > 0.05:

        st.warning(
            f"Attention : baisse de l'exactitude de "
            f"{drop * 100:.2f} points de pourcentage."
        )

    else:
        st.success("Pas de dérive significative.")

else:

    st.info(
        f"Pas assez de données pour détecter une dérive "
        f"(minimum {2 * window} mesures)."
    )


with st.expander("Voir les données historiques détaillées"):

    st.dataframe(df.style.format({
        "accuracy": "{:.3f}",
        "precision": "{:.3f}",
        "recall": "{:.3f}",
        "f1_score": "{:.3f}"
    }))

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Télécharger le CSV",
        data=csv,
        file_name="metrics_history.csv",
        mime="text/csv"
    )


st.markdown("---")

st.caption(
    "Tableau de bord réalisé avec Streamlit et Plotly. "
    "Données simulées pour le monitoring ML."
)