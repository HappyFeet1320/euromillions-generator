"""
generator.py — Moteur de génération de grilles Euromillions + filtres configurables.
"""
import random
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
import pandas as pd


@dataclass
class FilterConfig:
    # Historique
    avoid_exact_duplicates: bool = True
    max_common_nums: int = 5       # max numéros en commun avec un tirage historique (5 = désactivé)
    max_common_stars: int = 2      # max étoiles en commun avec un tirage historique (2 = désactivé)

    # Esthétique/logique
    max_consecutive: int = 5       # max consécutifs dans une grille (5 = désactivé)
    decade_max: int = 5            # max numéros dans une même décade (5 = désactivé)
    sum_min: int = 15              # somme min des 5 numéros
    sum_max: int = 230             # somme max des 5 numéros
    min_odd: int = 0               # min nombres impairs (0 = désactivé)
    min_even: int = 0              # min nombres pairs (0 = désactivé)
    min_diversity: int = 0         # distance min entre grilles du batch (0 = désactivé)


@dataclass
class GenerationConfig:
    n_grids: int = 1
    method: str = "uniform"        # "uniform", "weighted", "hybrid"
    n_weighted_in_hybrid: int = 2  # nb de numéros pondérés en mode hybrid
    seed: Optional[int] = None
    filters: FilterConfig = field(default_factory=FilterConfig)
    stars_max: int = 12
    max_attempts: int = 10_000


Grid = tuple[list[int], list[int]]   # ([n1..n5], [e1, e2])


# ---------------------------------------------------------------------------
# Fonctions de tirage
# ---------------------------------------------------------------------------

def _draw_uniform(stars_max: int) -> Grid:
    nums = sorted(random.sample(range(1, 51), 5))
    stars = sorted(random.sample(range(1, stars_max + 1), 2))
    return nums, stars


def _draw_weighted(freq_nums: np.ndarray, freq_stars: np.ndarray, stars_max: int) -> Grid:
    """Tirage pondéré selon les fréquences (indices 0=num1, ..., 49=num50)."""
    num_indices = np.arange(1, 51)
    star_indices = np.arange(1, stars_max + 1)

    # CRITIQUE : si somme == 0, None ferait crasher np.random.choice → on repasse en uniforme
    w_nums = freq_nums / freq_nums.sum() if freq_nums.sum() > 0 else np.ones(50) / 50
    w_stars = freq_stars / freq_stars.sum() if freq_stars.sum() > 0 else np.ones(stars_max) / stars_max

    chosen_nums = sorted(np.random.choice(num_indices, size=5, replace=False, p=w_nums).tolist())
    chosen_stars = sorted(np.random.choice(star_indices, size=2, replace=False, p=w_stars).tolist())
    return chosen_nums, chosen_stars


def _draw_hybrid(freq_nums: np.ndarray, freq_stars: np.ndarray, stars_max: int, n_weighted: int) -> Grid:
    """
    Mélange : n_weighted numéros tirés de façon pondérée, le reste uniformément.
    """
    n_weighted = max(0, min(5, n_weighted))
    n_uniform = 5 - n_weighted

    num_indices = np.arange(1, 51)
    star_indices = np.arange(1, stars_max + 1)

    # CRITIQUE : même correctif que _draw_weighted — None crasherait np.random.choice
    w_nums = freq_nums / freq_nums.sum() if freq_nums.sum() > 0 else np.ones(50) / 50

    pool_weighted = np.random.choice(num_indices, size=n_weighted, replace=False, p=w_nums).tolist()
    remaining = [n for n in range(1, 51) if n not in pool_weighted]
    pool_uniform = random.sample(remaining, n_uniform)

    chosen_nums = sorted(pool_weighted + pool_uniform)
    chosen_stars = sorted(random.sample(range(1, stars_max + 1), 2))
    return chosen_nums, chosen_stars


# ---------------------------------------------------------------------------
# Filtres
# ---------------------------------------------------------------------------

def _count_consecutive(nums: list[int]) -> int:
    """Retourne la longueur de la plus longue suite consécutive."""
    s = sorted(nums)
    max_run = 1
    cur = 1
    for i in range(1, len(s)):
        if s[i] == s[i - 1] + 1:
            cur += 1
            max_run = max(max_run, cur)
        else:
            cur = 1
    return max_run


def _decade_max_count(nums: list[int]) -> int:
    """Retourne le max de numéros dans une même décade."""
    decades = [0] * 5
    for n in nums:
        decades[(n - 1) // 10] += 1
    return max(decades)


def _grid_distance(g1: Grid, g2: Grid) -> int:
    """Distance entre deux grilles = nb de numéros + étoiles différents."""
    common_nums = len(set(g1[0]) & set(g2[0]))
    common_stars = len(set(g1[1]) & set(g2[1]))
    return (5 - common_nums) + (2 - common_stars)


def _passes_filters(
    grid: Grid,
    cfg: FilterConfig,
    history: list[tuple],
    batch: list[Grid],
) -> tuple[bool, str]:
    nums, stars = grid
    nums_set = frozenset(nums)
    stars_set = frozenset(stars)

    # Doublons exacts
    if cfg.avoid_exact_duplicates:
        for h_nums, h_stars in history:
            if nums_set == h_nums and stars_set == h_stars:
                return False, "doublon exact historique"

    # Similarité historique
    if cfg.max_common_nums < 5 or cfg.max_common_stars < 2:
        for h_nums, h_stars in history:
            cn = len(nums_set & h_nums)
            cs = len(stars_set & h_stars)
            if cn > cfg.max_common_nums:
                return False, f"trop similaire à l'historique ({cn} numéros communs)"
            if cs > cfg.max_common_stars:
                return False, f"trop similaire à l'historique ({cs} étoiles communes)"

    # Consécutifs
    if cfg.max_consecutive < 5:
        if _count_consecutive(nums) > cfg.max_consecutive:
            return False, "trop de consécutifs"

    # Décade
    if cfg.decade_max < 5:
        if _decade_max_count(nums) > cfg.decade_max:
            return False, "trop dans une même décade"

    # Somme
    s = sum(nums)
    if s < cfg.sum_min or s > cfg.sum_max:
        return False, f"somme {s} hors plage [{cfg.sum_min}-{cfg.sum_max}]"

    # Pair/impair
    n_odd = sum(1 for n in nums if n % 2 != 0)
    n_even = 5 - n_odd
    if n_odd < cfg.min_odd:
        return False, f"pas assez d'impairs ({n_odd} < {cfg.min_odd})"
    if n_even < cfg.min_even:
        return False, f"pas assez de pairs ({n_even} < {cfg.min_even})"

    # Diversité dans le batch
    if cfg.min_diversity > 0:
        for prev in batch:
            if _grid_distance(grid, prev) < cfg.min_diversity:
                return False, "trop proche d'une grille du batch"

    return True, ""


# ---------------------------------------------------------------------------
# Générateur principal
# ---------------------------------------------------------------------------

def generate_grids(
    cfg: GenerationConfig,
    freq_nums: pd.Series,
    freq_stars: pd.Series,
    history: list[tuple],
) -> tuple[list[Grid], str]:
    """
    Génère cfg.n_grids grilles selon la méthode et les filtres.
    Retourne (grilles, message_erreur).
    """
    if cfg.seed is not None:
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)

    fn = np.array(freq_nums.values, dtype=float)
    fs = np.array(freq_stars.values, dtype=float)

    # Normalisation pour éviter division par 0
    if fn.sum() == 0:
        fn = np.ones(50)
    if fs.sum() == 0:
        fs = np.ones(cfg.stars_max)

    grids: list[Grid] = []
    attempts = 0

    while len(grids) < cfg.n_grids and attempts < cfg.max_attempts:
        attempts += 1

        if cfg.method == "uniform":
            grid = _draw_uniform(cfg.stars_max)
        elif cfg.method == "weighted":
            grid = _draw_weighted(fn, fs, cfg.stars_max)
        elif cfg.method == "hybrid":
            grid = _draw_hybrid(fn, fs, cfg.stars_max, cfg.n_weighted_in_hybrid)
        else:
            return grids, f"Méthode de génération inconnue : '{cfg.method}'. Utilisez 'uniform', 'weighted' ou 'hybrid'."

        ok, _ = _passes_filters(grid, cfg.filters, history, grids)
        if ok:
            grids.append(grid)

    if len(grids) < cfg.n_grids:
        msg = (
            f"Impossible de générer {cfg.n_grids} combinaison(s) avec ces contraintes "
            f"(obtenu {len(grids)} après {attempts} tentatives). "
            "Assouplissez les filtres."
        )
        return grids, msg

    return grids, ""
