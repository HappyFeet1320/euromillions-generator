"""
app.py — Application Streamlit : Générateur de grilles Euromillions.
Lancement : streamlit run app.py
"""
import io
import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from utils import load_csv, find_number_columns, find_star_columns, validate_dataframe, get_history_sets
from analysis import build_full_stats
from generator import GenerationConfig, FilterConfig, generate_grids
from pdf_export import build_pdf_bytes

# ─────────────────────────────────────────────
# Configuration Streamlit
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Générateur Euromillions",
    page_icon="🍀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# CSS personnalisé
st.markdown("""
<style>
    .main-title { font-size: 2.2rem; font-weight: 800; color: #1a1a2e; margin-bottom: 0; }
    .subtitle   { font-size: 1rem; color: #666; margin-bottom: 1.5rem; }
    .ticket-card {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        margin: 0.5rem 0;
        border-left: 5px solid #2d6a4f;
    }
    .num-badge  {
        display:inline-block; background:#2d6a4f; color:white;
        border-radius:50%; width:38px; height:38px; line-height:38px;
        text-align:center; font-weight:700; margin:3px; font-size:0.95rem;
    }
    .star-badge {
        display:inline-block; background:#d4a017; color:white;
        border-radius:50%; width:38px; height:38px; line-height:38px;
        text-align:center; font-weight:700; margin:3px; font-size:0.95rem;
    }
    .metric-card {
        background: white; border-radius: 10px; padding: 1rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08); text-align: center;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { border-radius: 8px 8px 0 0; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# État de session
# ─────────────────────────────────────────────
def _init_state():
    defaults = {
        "df": None,
        "num_cols": [],
        "star_cols": [],
        "stats": None,
        "history": [],
        "validation_errors": [],
        "grids": [],
        "gen_error": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────
def _render_grid_html(nums: list[int], stars: list[int]) -> str:
    badges = "".join(f'<span class="num-badge">{n:02d}</span>' for n in nums)
    badges += "".join(f'<span class="star-badge">{s:02d}</span>' for s in stars)
    return badges


def _grids_to_settings_summary(gen_cfg: GenerationConfig) -> str:
    f = gen_cfg.filters
    parts = [
        f"Méthode={gen_cfg.method}",
        f"Grilles={gen_cfg.n_grids}",
        f"Somme=[{f.sum_min}-{f.sum_max}]",
        f"MaxConsec={f.max_consecutive}",
        f"DécadeMax={f.decade_max}",
    ]
    if gen_cfg.seed is not None:
        parts.append(f"Seed={gen_cfg.seed}")
    return " | ".join(parts)


# ─────────────────────────────────────────────
# PAGE ACCUEIL
# ─────────────────────────────────────────────
def page_accueil():
    st.markdown('<p class="main-title">🍀 Générateur de grilles Euromillions</p>', unsafe_allow_html=True)
    st.markdown('<p class="subtitle">Importez votre historique CSV, configurez vos filtres et générez vos tickets.</p>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("📂 **Importez** un CSV historique Euromillions")
    with col2:
        st.success("⚙️ **Configurez** vos filtres et règles")
    with col3:
        st.warning("🎟 **Générez** et **exportez** en PDF")

    st.markdown("---")
    uploaded = st.file_uploader(
        "Charger votre fichier CSV Euromillions",
        type=["csv"],
        help="Formats supportés : séparateur ; ou , — colonnes N1..N5 et E1/E2 requises.",
    )

    if uploaded:
        _process_upload(uploaded)

    # Chargement du CSV par défaut si présent dans le dossier
    if st.session_state["df"] is None:
        default_csv = "euromillions (3).csv"
        if os.path.exists(default_csv):
            st.info(f"📁 Fichier local détecté : `{default_csv}`")
            if st.button("Charger le fichier local"):
                try:
                    with open(default_csv, "rb") as f:
                        _process_upload(f)
                except Exception as e:
                    st.error(f"Erreur lors du chargement du fichier local : {e}")

    if st.session_state["df"] is not None:
        n = len(st.session_state["df"])
        st.success(f"✅ Historique chargé : **{n} tirages** valides.")
        if st.session_state["validation_errors"]:
            for e in st.session_state["validation_errors"]:
                st.warning(f"⚠️ {e}")


def _process_upload(file_obj):
    df_raw, err = load_csv(file_obj)
    if err:
        st.error(err)
        return

    num_cols = find_number_columns(df_raw)
    star_cols = find_star_columns(df_raw)

    if not num_cols:
        st.error("Colonnes de numéros introuvables (N1..N5 attendus).")
        return
    if not star_cols:
        st.error("Colonnes étoiles introuvables (E1, E2 attendus).")
        return

    # Détection préalable du stars_max depuis les données brutes pour validation
    try:
        for col in star_cols:
            df_raw[col] = pd.to_numeric(df_raw[col], errors="coerce")
        stars_max_prelim = int(df_raw[star_cols].max().max())
        stars_max_prelim = 12 if stars_max_prelim >= 12 else 11
    except Exception:
        stars_max_prelim = 12

    df, errors = validate_dataframe(df_raw, num_cols, star_cols, stars_max_prelim)

    # Guard : aucune ligne valide après validation
    if df.empty:
        st.error("Le fichier CSV ne contient aucune ligne valide après validation. Vérifiez le format.")
        for e in errors:
            st.warning(f"⚠️ {e}")
        return

    st.session_state["df"] = df
    st.session_state["num_cols"] = num_cols
    st.session_state["star_cols"] = star_cols
    st.session_state["validation_errors"] = errors
    st.session_state["stats"] = build_full_stats(df, num_cols, star_cols)
    st.session_state["history"] = get_history_sets(df, num_cols, star_cols)
    st.session_state["grids"] = []
    st.session_state["gen_error"] = ""


# ─────────────────────────────────────────────
# ONGLET HISTORIQUE
# ─────────────────────────────────────────────
def tab_historique():
    if st.session_state["df"] is None:
        st.info("👆 Importez un fichier CSV depuis la page d'accueil.")
        return

    df = st.session_state["df"]
    stats = st.session_state["stats"]
    num_cols = st.session_state["num_cols"]
    star_cols = st.session_state["star_cols"]

    # Métriques
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tirages", stats["total_draws"])
    c2.metric("Étoiles max", stats["stars_max"])
    c3.metric("Somme moy.", f"{stats['sums']['mean']:.1f}")
    c4.metric("Consécutifs moy.", stats["consecutive"]["mean_max_consec"])

    st.markdown("---")

    # Aperçu CSV
    with st.expander("📋 Aperçu du CSV", expanded=False):
        st.dataframe(df[[*(num_cols + star_cols)]].head(20), use_container_width=True)

    # Fréquences numéros
    st.subheader("📊 Fréquences des numéros (1–50)")
    fn = stats["freq_nums"]
    fig_nums = go.Figure(go.Bar(
        x=fn.index.tolist(),
        y=fn.values.tolist(),
        marker_color=[
            f"rgb({max(0, 45 - int(v * 0.5))}, {int(100 + v * 0.5)}, {max(0, 79 - int(v * 0.3))})"
            for v in fn.values
        ],
        hovertemplate="N°%{x} : %{y} fois<extra></extra>",
    ))
    fig_nums.update_layout(
        xaxis_title="Numéro", yaxis_title="Fréquence",
        height=300, margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig_nums, use_container_width=True)

    # Fréquences étoiles
    st.subheader(f"⭐ Fréquences des étoiles (1–{stats['stars_max']})")
    fs = stats["freq_stars"]
    fig_stars = go.Figure(go.Bar(
        x=fs.index.tolist(),
        y=fs.values.tolist(),
        marker_color="#d4a017",
        hovertemplate="Étoile %{x} : %{y} fois<extra></extra>",
    ))
    fig_stars.update_layout(
        xaxis_title="Étoile", yaxis_title="Fréquence",
        height=250, margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig_stars, use_container_width=True)

    # Distribution décades
    col_l, col_r = st.columns(2)
    with col_l:
        st.subheader("🔢 Distribution par décade")
        dec = stats["decades"]
        fig_dec = px.bar(dec, x="decennie", y="count",
                         text="pct", color_discrete_sequence=["#2d6a4f"])
        fig_dec.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_dec.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0),
                              xaxis_title="", yaxis_title="Nb occurrences")
        st.plotly_chart(fig_dec, use_container_width=True)

    with col_r:
        st.subheader("🔄 Pairs / Impairs")
        oe = stats["odd_even"]
        dist = oe["odd_dist"]
        labels = [f"{k} impair(s)" for k in dist.keys()]
        fig_oe = px.pie(names=labels, values=list(dist.values()),
                        color_discrete_sequence=px.colors.sequential.Greens_r)
        fig_oe.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_oe, use_container_width=True)

    # Stats sommes
    with st.expander("📈 Distribution des sommes des 5 numéros"):
        sums_series = stats["sums"]["series"]
        fig_sum = px.histogram(sums_series, nbins=40,
                               color_discrete_sequence=["#2d6a4f"],
                               labels={"value": "Somme", "count": "Fréquence"})
        fig_sum.update_layout(height=280, showlegend=False,
                              margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig_sum, use_container_width=True)
        sc1, sc2, sc3, sc4, sc5 = st.columns(5)
        sc1.metric("Min", stats["sums"]["min"])
        sc2.metric("P10", stats["sums"]["p10"])
        sc3.metric("Moy.", stats["sums"]["mean"])
        sc4.metric("P90", stats["sums"]["p90"])
        sc5.metric("Max", stats["sums"]["max"])


# ─────────────────────────────────────────────
# ONGLET GÉNÉRATION
# ─────────────────────────────────────────────
def tab_generation():
    if st.session_state["df"] is None:
        st.info("👆 Importez un fichier CSV depuis la page d'accueil.")
        return

    stats = st.session_state["stats"]
    sum_stats = stats["sums"]

    # ── Bandeau d'introduction ──────────────────────────────────────────────
    st.markdown("""
> **Comment ça marche ?**
> Choisissez le nombre de grilles, la méthode de tirage, puis activez les filtres que vous souhaitez.
> Le générateur re-tire automatiquement toute grille qui ne respecte pas vos règles.
> ⚠️ Des filtres trop stricts peuvent bloquer la génération — un message vous l'indiquera.
    """)
    st.markdown("---")

    col_cfg, col_filt = st.columns([1, 1], gap="large")

    # ── Colonne gauche : paramètres ─────────────────────────────────────────
    with col_cfg:
        st.subheader("⚙️ Paramètres de génération")

        n_grids = st.number_input(
            "Nombre de grilles à générer",
            1, 100, 5,
            help="Combien de tickets Euromillions voulez-vous obtenir ? (1 à 100)",
        )

        st.markdown("**Méthode de tirage**")
        method = st.selectbox(
            "Méthode",
            ["uniform", "weighted", "hybrid"],
            format_func=lambda x: {
                "uniform":  "🎲 Uniforme",
                "weighted": "📊 Pondérée (hot/cold)",
                "hybrid":   "🔀 Hybride",
            }[x],
            label_visibility="collapsed",
        )

        # Explication de la méthode choisie
        method_help = {
            "uniform": (
                "**🎲 Uniforme** — Tirage purement aléatoire. "
                "Chaque numéro (1–50) et chaque étoile (1–{}) a exactement la même probabilité d'être choisi. "
                "C'est la méthode de référence, sans biais."
            ).format(stats["stars_max"]),
            "weighted": (
                "**📊 Pondérée (hot/cold)** — Les numéros et étoiles sont tirés "
                "proportionnellement à leur fréquence historique. "
                "Les numéros qui sont sortis souvent (*hot*) ont plus de chances d'être sélectionnés, "
                "et les rares (*cold*) moins. Basé sur {} tirages.".format(stats["total_draws"])
            ),
            "hybrid": (
                "**🔀 Hybride** — Mélange des deux approches. "
                "Une partie des numéros est tirée de façon pondérée (fréquences), "
                "le reste de façon uniforme (aléatoire pur). "
                "Vous contrôlez combien de numéros sont pondérés avec le slider ci-dessous."
            ),
        }
        st.info(method_help[method])

        n_weighted = 2
        if method == "hybrid":
            n_weighted = st.slider(
                "Numéros pondérés dans le mix (sur 5)",
                1, 4, 2,
                help=(
                    "Ex. : valeur 2 → 2 numéros tirés selon les fréquences historiques "
                    "+ 3 numéros tirés aléatoirement. "
                    "Plus la valeur est haute, plus le résultat suit l'historique."
                ),
            )
            st.caption(f"→ {n_weighted} numéro(s) pondéré(s) + {5 - n_weighted} aléatoire(s)")

        st.markdown("---")
        st.markdown("**🔁 Reproductibilité (seed)**")
        st.caption(
            "Un seed permet de rejouer exactement la même génération. "
            "Utile pour partager ou comparer des résultats. "
            "Sans seed, les grilles changent à chaque clic."
        )
        use_seed = st.checkbox("Fixer un seed")
        seed = st.number_input("Valeur du seed", 0, 999999, 42, disabled=not use_seed) if use_seed else None

    # ── Colonne droite : filtres ────────────────────────────────────────────
    with col_filt:
        st.subheader("🔧 Filtres & règles")
        st.caption(
            "Tous les filtres sont **optionnels**. "
            "La valeur maximale d'un slider = filtre **désactivé**. "
            "Chaque grille générée est rejetée si elle ne respecte pas vos règles."
        )

        # ── Filtres historique ──────────────────────────────────────────────
        with st.expander("🕑 Filtres basés sur l'historique", expanded=True):
            st.markdown(
                "Ces filtres comparent chaque grille générée aux **{} tirages** de votre historique.".format(
                    stats["total_draws"]
                )
            )

            avoid_dup = st.checkbox(
                "Éviter les doublons exacts",
                value=True,
                help=(
                    "Si coché, aucune grille générée ne sera identique à un tirage "
                    "déjà sorti dans votre historique (même 5 numéros ET mêmes 2 étoiles)."
                ),
            )

            st.markdown("**Similarité maximale autorisée avec un tirage historique**")
            st.caption(
                "Permet d'éviter les grilles trop proches de tirages déjà sortis. "
                "Ex. : régler à 3 = rejeter toute grille ayant 4 ou 5 numéros en commun "
                "avec un tirage réel passé."
            )
            max_common_nums = st.slider(
                "Max numéros en commun",
                1, 5, 5,
                help="5 = filtre désactivé. Réduire pour plus d'originalité.",
            )
            max_common_stars = st.slider(
                "Max étoiles en commun",
                1, 2, 2,
                help="2 = filtre désactivé.",
            )
            if max_common_nums < 5 or max_common_stars < 2:
                st.caption(
                    f"→ Toute grille partageant plus de **{max_common_nums} numéro(s)** "
                    f"ou plus de **{max_common_stars} étoile(s)** avec un tirage passé sera rejetée."
                )

        # ── Filtres esthétiques ─────────────────────────────────────────────
        with st.expander("🎨 Filtres esthétiques & logiques", expanded=True):
            st.markdown("Ces filtres portent sur la **forme** de la grille, indépendamment de l'historique.")

            st.markdown("**Suites consécutives**")
            st.caption(
                "Limite le nombre de numéros qui se suivent (ex. 7-8-9). "
                "Une suite de 2 (ex. 12-13) est souvent acceptable ; "
                "une suite de 4 ou 5 est rare (~2% des tirages réels)."
            )
            max_consec = st.slider(
                "Max consécutifs dans une grille",
                1, 5, 5,
                help="5 = désactivé. Mettre 2 interdit les suites de 3 ou plus.",
            )

            st.markdown("**Concentration par décade**")
            st.caption(
                "Répartit les numéros sur les tranches 1–10, 11–20, 21–30, 31–40, 41–50. "
                "Mettre 3 interdit d'avoir 4 numéros ou plus dans la même tranche "
                "(évite ex. : 1-3-5-7-9)."
            )
            decade_max = st.slider(
                "Max numéros dans une même décade",
                1, 5, 5,
                help="5 = désactivé.",
            )

            st.markdown("**Plage de somme des 5 numéros**")
            st.caption(
                f"Dans votre historique, la somme oscille entre "
                f"**{sum_stats['min']}** et **{sum_stats['max']}** "
                f"(moy. {sum_stats['mean']}, P10={sum_stats['p10']}, P90={sum_stats['p90']}). "
                "Restreindre cette plage permet d'éviter les grilles très déséquilibrées "
                "(ex. que des petits ou que des grands numéros)."
            )
            default_min = max(15, sum_stats["p10"])
            default_max = min(230, sum_stats["p90"])
            sum_range = st.slider(
                "Plage de somme",
                15, 230,
                (default_min, default_max),
            )

            st.markdown("**Équilibre pairs / impairs**")
            st.caption(
                "Parmi les 5 numéros, vous pouvez imposer un minimum de pairs et/ou d'impairs. "
                "Ex. : min 1 pair + min 1 impair évite les grilles tout-pair (2-4-6-8-10) "
                "ou tout-impair (1-3-5-7-9). Laisser à 0 pour ne pas filtrer."
            )
            col_o, col_e = st.columns(2)
            with col_o:
                min_odd = st.slider("Min impairs", 0, 5, 0, help="0 = désactivé")
            with col_e:
                min_even = st.slider("Min pairs", 0, 5, 0, help="0 = désactivé")

            st.markdown("**Diversité entre les tickets du batch**")
            st.caption(
                "Évite que deux tickets générés ensemble soient trop semblables. "
                "La distance = nombre de numéros + étoiles différents entre deux grilles. "
                "Ex. : distance min 3 = deux tickets doivent différer d'au moins 3 éléments. "
                "0 = désactivé."
            )
            min_diversity = st.slider(
                "Distance minimale entre tickets",
                0, 7, 0,
                help="0 = désactivé. Max possible = 7 (5 numéros + 2 étoiles tous différents).",
            )

    st.markdown("---")
    if st.button("🎟 Générer les grilles", type="primary", use_container_width=True):
        filter_cfg = FilterConfig(
            avoid_exact_duplicates=avoid_dup,
            max_common_nums=max_common_nums,
            max_common_stars=max_common_stars,
            max_consecutive=max_consec,
            decade_max=decade_max,
            sum_min=sum_range[0],
            sum_max=sum_range[1],
            min_odd=min_odd,
            min_even=min_even,
            min_diversity=min_diversity,
        )
        gen_cfg = GenerationConfig(
            n_grids=n_grids,
            method=method,
            n_weighted_in_hybrid=n_weighted,
            seed=seed,
            filters=filter_cfg,
            stars_max=stats["stars_max"],
        )

        with st.spinner("Génération en cours…"):
            grids, error = generate_grids(
                gen_cfg,
                stats["freq_nums"],
                stats["freq_stars"],
                st.session_state["history"],
            )

        st.session_state["grids"] = grids
        st.session_state["gen_error"] = error
        st.session_state["gen_cfg"] = gen_cfg

        if error:
            st.error(error)
        else:
            st.success(f"✅ {len(grids)} grille(s) générée(s) !")
            st.rerun()


# ─────────────────────────────────────────────
# ONGLET RÉSULTATS
# ─────────────────────────────────────────────
def tab_resultats():
    grids = st.session_state.get("grids", [])
    if not grids:
        st.info("Aucune grille générée. Allez dans l'onglet **Génération**.")
        return

    gen_cfg = st.session_state.get("gen_cfg", None)

    st.subheader(f"🎟 {len(grids)} grille(s) générée(s)")

    # Affichage des tickets
    for idx, (nums, stars) in enumerate(grids, start=1):
        with st.container():
            badge_html = _render_grid_html(nums, stars)
            st.markdown(
                f'<div class="ticket-card">'
                f'<b>Ticket {idx}</b><br>{badge_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # Export CSV
    rows = []
    for idx, (nums, stars) in enumerate(grids, start=1):
        rows.append({
            "Ticket": idx,
            "N1": nums[0], "N2": nums[1], "N3": nums[2], "N4": nums[3], "N5": nums[4],
            "E1": stars[0], "E2": stars[1],
        })
    df_export = pd.DataFrame(rows)
    csv_bytes = df_export.to_csv(index=False, sep=";").encode("utf-8")
    st.download_button(
        "⬇️ Exporter en CSV",
        data=csv_bytes,
        file_name="grilles_euromillions.csv",
        mime="text/csv",
        use_container_width=True,
    )

    st.markdown("")

    # Export PDF
    one_per_page = st.checkbox("Un ticket par page (PDF)")
    if st.button("📄 Exporter en PDF", use_container_width=True):
        summary = _grids_to_settings_summary(gen_cfg) if gen_cfg else "—"
        try:
            with st.spinner("Génération du PDF…"):
                pdf_bytes = build_pdf_bytes(grids, summary, one_per_page=one_per_page)
            st.download_button(
                "⬇️ Télécharger le PDF",
                data=pdf_bytes,
                file_name="grilles_euromillions.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Erreur lors de la génération du PDF : {e}")

    # Tableau récapitulatif
    with st.expander("📋 Tableau récapitulatif"):
        st.dataframe(df_export, use_container_width=True)


# ─────────────────────────────────────────────
# NAVIGATION PRINCIPALE
# ─────────────────────────────────────────────
def main():
    tab_home, tab_hist, tab_gen, tab_res = st.tabs([
        "🏠 Accueil",
        "📊 Historique",
        "⚙️ Génération",
        "🎟 Résultats",
    ])

    with tab_home:
        page_accueil()
    with tab_hist:
        tab_historique()
    with tab_gen:
        tab_generation()
    with tab_res:
        tab_resultats()


if __name__ == "__main__":
    main()
