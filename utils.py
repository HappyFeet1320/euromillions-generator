"""
utils.py — Fonctions utilitaires : parsing CSV, détection colonnes, validation.
"""
import io
import pandas as pd


NUM_COLS_CANDIDATES = [["N1", "N2", "N3", "N4", "N5"], ["n1", "n2", "n3", "n4", "n5"]]
STAR_COLS_CANDIDATES = [["E1", "E2"], ["e1", "e2"], ["S1", "S2"], ["s1", "s2"]]


def detect_separator(raw_bytes: bytes) -> str:
    """Détecte le séparateur ; ou , dans le fichier CSV."""
    sample = raw_bytes[:2048].decode("utf-8", errors="replace")
    if sample.count(";") > sample.count(","):
        return ";"
    return ","


def load_csv(file_obj) -> tuple[pd.DataFrame, str]:
    """
    Charge un CSV depuis un objet fichier (Streamlit UploadedFile ou path).
    Retourne (df, message_erreur). Si pas d'erreur, message_erreur est vide.
    """
    try:
        if hasattr(file_obj, "read"):
            raw = file_obj.read()
        else:
            with open(file_obj, "rb") as fh:
                raw = fh.read()
        sep = detect_separator(raw)
        df = pd.read_csv(io.BytesIO(raw), sep=sep, encoding="utf-8", on_bad_lines="skip")
        # Nettoyage noms de colonnes
        df.columns = [c.strip() for c in df.columns]
        return df, ""
    except Exception as e:
        return pd.DataFrame(), f"Erreur lecture CSV : {e}"


def find_number_columns(df: pd.DataFrame) -> list[str]:
    """Détecte les colonnes N1..N5."""
    for candidates in NUM_COLS_CANDIDATES:
        if all(c in df.columns for c in candidates):
            return candidates
    # Recherche par préfixe — guard len(c) > 1 pour éviter ValueError sur c[1:] vide
    cols = [c for c in df.columns if c.upper().startswith("N") and len(c) > 1 and c[1:].isdigit() and 1 <= int(c[1:]) <= 5]
    cols_sorted = sorted(cols, key=lambda c: int(c[1:]))
    if len(cols_sorted) >= 5:
        return cols_sorted[:5]
    return []


def find_star_columns(df: pd.DataFrame) -> list[str]:
    """Détecte les colonnes E1, E2."""
    for candidates in STAR_COLS_CANDIDATES:
        if all(c in df.columns for c in candidates):
            return candidates
    # Recherche par préfixe — dédupliqué en majuscule + guard len > 1
    for prefix in ["E", "S"]:
        cols = [c for c in df.columns if c.upper().startswith(prefix) and len(c) > 1 and c[1:].isdigit() and 1 <= int(c[1:]) <= 2]
        cols_sorted = sorted(cols, key=lambda c: int(c[1:]))
        if len(cols_sorted) >= 2:
            return cols_sorted[:2]
    return []


def validate_dataframe(df: pd.DataFrame, num_cols: list[str], star_cols: list[str], stars_max: int) -> tuple[pd.DataFrame, list[str]]:
    """
    Valide le DataFrame :
    - valeurs non nulles
    - numéros 1-50, étoiles 1-stars_max
    - unicité des numéros (5 distincts) et étoiles (2 distincts)
    Retourne (df_valide, liste_erreurs).
    """
    errors = []
    all_cols = num_cols + star_cols

    # Convertir en numérique
    for col in all_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Supprimer les lignes avec NaN
    before = len(df)
    df = df.dropna(subset=all_cols)
    dropped = before - len(df)
    if dropped > 0:
        errors.append(f"{dropped} ligne(s) ignorée(s) : valeurs manquantes.")

    df[all_cols] = df[all_cols].astype(int)

    # Plages valides
    mask_nums = df[num_cols].apply(lambda col: col.between(1, 50)).all(axis=1)
    mask_stars = df[star_cols].apply(lambda col: col.between(1, stars_max)).all(axis=1)
    invalid = (~mask_nums | ~mask_stars).sum()
    if invalid > 0:
        errors.append(f"{invalid} ligne(s) ignorée(s) : valeurs hors plage.")
    df = df[mask_nums & mask_stars]

    # Unicité des numéros
    def all_unique(row, cols):
        vals = [row[c] for c in cols]
        return len(vals) == len(set(vals))

    mask_unique_nums = df.apply(lambda r: all_unique(r, num_cols), axis=1)
    mask_unique_stars = df.apply(lambda r: all_unique(r, star_cols), axis=1)
    dup = (~mask_unique_nums | ~mask_unique_stars).sum()
    if dup > 0:
        errors.append(f"{dup} ligne(s) ignorée(s) : numéros/étoiles non uniques.")
    df = df[mask_unique_nums & mask_unique_stars]

    return df.reset_index(drop=True), errors


def get_history_sets(df: pd.DataFrame, num_cols: list[str], star_cols: list[str]) -> list[tuple]:
    """Retourne la liste des tirages sous forme de tuples (frozenset_nums, frozenset_stars)."""
    result = []
    for _, row in df.iterrows():
        nums = frozenset(int(row[c]) for c in num_cols)
        stars = frozenset(int(row[c]) for c in star_cols)
        result.append((nums, stars))
    return result
