"""
analysis.py — Calcul des statistiques : fréquences, distributions, décades.
"""
import pandas as pd
import numpy as np


def detect_stars_range(df: pd.DataFrame, star_cols: list[str]) -> int:
    """Détecte si les étoiles vont jusqu'à 11 ou 12."""
    max_val = df[star_cols].max().max()
    return 12 if max_val >= 12 else 11


def compute_number_frequencies(df: pd.DataFrame, num_cols: list[str]) -> pd.Series:
    """
    Calcule la fréquence de sortie de chaque numéro (1-50).
    Retourne une Series indexée de 1 à 50.
    """
    all_nums = pd.concat([df[c] for c in num_cols])
    freq = all_nums.value_counts().reindex(range(1, 51), fill_value=0)
    return freq.sort_index()


def compute_star_frequencies(df: pd.DataFrame, star_cols: list[str], stars_max: int) -> pd.Series:
    """
    Calcule la fréquence de sortie de chaque étoile (1-stars_max).
    Retourne une Series indexée de 1 à stars_max.
    """
    all_stars = pd.concat([df[c] for c in star_cols])
    freq = all_stars.value_counts().reindex(range(1, stars_max + 1), fill_value=0)
    return freq.sort_index()


def compute_decades(df: pd.DataFrame, num_cols: list[str]) -> pd.DataFrame:
    """
    Calcule la distribution par décade (1-10, 11-20, 21-30, 31-40, 41-50).
    Retourne un DataFrame avec colonnes ['decennie', 'count', 'pct'].
    """
    all_nums = pd.concat([df[c] for c in num_cols])
    bins = [0, 10, 20, 30, 40, 50]
    labels = ["1-10", "11-20", "21-30", "31-40", "41-50"]
    cat = pd.cut(all_nums, bins=bins, labels=labels)
    counts = cat.value_counts().reindex(labels, fill_value=0)
    total = counts.sum()
    result = pd.DataFrame({
        "decennie": labels,
        "count": counts.values,
        "pct": (counts.values / total * 100).round(1) if total > 0 else [0.0] * 5,
    })
    return result


def compute_odd_even(df: pd.DataFrame, num_cols: list[str]) -> dict:
    """Distribution pairs/impairs par tirage. Retourne dict avec stats."""
    odd_counts = df[num_cols].apply(lambda row: sum(v % 2 != 0 for v in row), axis=1)
    even_counts = 5 - odd_counts
    return {
        "odd_mean": round(odd_counts.mean(), 2),
        "even_mean": round(even_counts.mean(), 2),
        "odd_dist": odd_counts.value_counts().sort_index().to_dict(),
    }


def compute_consecutive_stats(df: pd.DataFrame, num_cols: list[str]) -> dict:
    """Stats sur les suites consécutives."""
    def max_consecutive(row):
        vals = sorted(int(row[c]) for c in num_cols)
        max_run = 1
        cur_run = 1
        for i in range(1, len(vals)):
            if vals[i] == vals[i - 1] + 1:
                cur_run += 1
                max_run = max(max_run, cur_run)
            else:
                cur_run = 1
        return max_run

    consec = df.apply(max_consecutive, axis=1)
    return {
        "mean_max_consec": round(consec.mean(), 2),
        "dist": consec.value_counts().sort_index().to_dict(),
    }


def compute_sum_stats(df: pd.DataFrame, num_cols: list[str]) -> dict:
    """Stats sur la somme des 5 numéros."""
    sums = df[num_cols].sum(axis=1)
    return {
        "min": int(sums.min()),
        "max": int(sums.max()),
        "mean": round(sums.mean(), 1),
        "p10": int(sums.quantile(0.10)),
        "p90": int(sums.quantile(0.90)),
        "series": sums,
    }


def build_full_stats(df: pd.DataFrame, num_cols: list[str], star_cols: list[str]) -> dict:
    """Construit toutes les statistiques d'un coup. Retourne un dict complet."""
    # Guard : DataFrame vide → retourner des stats neutres plutôt que crasher
    if df.empty:
        return {
            "stars_max": 12,
            "freq_nums": pd.Series(0, index=range(1, 51), dtype=int),
            "freq_stars": pd.Series(0, index=range(1, 13), dtype=int),
            "decades": pd.DataFrame({"decennie": ["1-10","11-20","21-30","31-40","41-50"], "count": [0]*5, "pct": [0.0]*5}),
            "odd_even": {"odd_mean": 0.0, "even_mean": 0.0, "odd_dist": {}},
            "consecutive": {"mean_max_consec": 0.0, "dist": {}},
            "sums": {"min": 0, "max": 0, "mean": 0.0, "p10": 0, "p90": 0, "series": pd.Series([], dtype=int)},
            "total_draws": 0,
        }

    stars_max = detect_stars_range(df, star_cols)
    freq_nums = compute_number_frequencies(df, num_cols)
    freq_stars = compute_star_frequencies(df, star_cols, stars_max)
    decades = compute_decades(df, num_cols)
    odd_even = compute_odd_even(df, num_cols)
    consec = compute_consecutive_stats(df, num_cols)
    sums = compute_sum_stats(df, num_cols)

    return {
        "stars_max": stars_max,
        "freq_nums": freq_nums,
        "freq_stars": freq_stars,
        "decades": decades,
        "odd_even": odd_even,
        "consecutive": consec,
        "sums": sums,
        "total_draws": len(df),
    }
