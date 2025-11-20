from pathlib import Path
import numpy as np

# ==============================
# Localisation des dossiers
# ==============================

# Dossier racine du projet = dossier parent de src/
ROOT_DIR = Path(__file__).resolve().parents[1]

# On suppose que le dossier des données s'appelle "projet_data"
# et qu'il se trouve directement dans le dossier "projet"
DATA_DIR = ROOT_DIR / "data_projet"

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Le dossier 'projet_data' est introuvable.\n"
        f"Chemin attendu : {DATA_DIR}\n"
        f"Vérifie que le dossier 'projet_data' se trouve bien dans le dossier 'projet'."
    )

# ==============================
# Capteurs disponibles
# ==============================

SENSOR_NAMES = [
    "accm_x", "accm_y", "accm_z",
    "acce_x", "acce_y", "acce_z",
    "vit_x",  "vit_y",  "vit_z",
]


# ==============================
# Fonctions de chargement
# ==============================

def load_sensor_matrix(name: str) -> np.ndarray:
    """
    Charge une matrice pour un capteur donné.

    Paramètres
    ----------
    name : str
        Nom logique du capteur, par exemple 'acce_x', 'accm_y', etc.
        Le fichier correspondant dans DATA_DIR est supposé être 'name.txt'.

    Retour
    ------
    arr : np.ndarray
        Matrice 2D (n_fenêtres, n_points_temps).
    """
    path = DATA_DIR / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable pour le capteur '{name}' : {path}")

    arr = np.loadtxt(path)

    # On s'assure que c'est bien une matrice 2D
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)

    return arr


def load_labels(filename: str = "lab.txt") -> np.ndarray:
    """
    Charge le vecteur de labels (activités).

    Paramètres
    ----------
    filename : str
        Nom du fichier contenant les labels dans DATA_DIR (par défaut 'lab.txt').

    Retour
    ------
    lab : np.ndarray
        Tableau 1D d'entiers (n_fenêtres,).
    """
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Fichier labels introuvable : {path}")

    lab = np.loadtxt(path, dtype=int)
    lab = np.ravel(lab)
    return lab


def load_all_data():
    """
    Charge les 9 matrices capteurs + le vecteur de labels.

    Retour
    ------
    sensors : dict
        Dictionnaire {nom_capteur -> np.ndarray (n_fenêtres, n_points_temps)}.
    lab : np.ndarray
        Tableau 1D (n_fenêtres,) contenant les labels d'activité.
    """
    sensors = {name: load_sensor_matrix(name) for name in SENSOR_NAMES}
    lab = load_labels()
    return sensors, lab
