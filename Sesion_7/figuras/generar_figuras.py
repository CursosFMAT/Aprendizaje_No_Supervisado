"""Genera las figuras de la presentación de la Sesión 7 (análisis de componentes principales).

Uso: python3 generar_figuras.py   (requiere numpy, matplotlib y scikit-learn)
Las figuras se guardan en PDF junto a este script; los números que se citan en las
láminas se imprimen en la consola.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent

MARINO, AZUL, NARANJA, VERDE, ROJO, GRIS = "#1F3864", "#2E75B6", "#E07B22", "#5B9A3C", "#C0392B", "#7F7F7F"
COLOR_CULTIVAR = np.array([AZUL, NARANJA, VERDE])

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": MARINO,
    "savefig.bbox": "tight",
})

NOMBRES = ["alcohol", "ác. málico", "ceniza", "alcal. ceniza", "magnesio", "fenoles tot.", "flavonoides",
           "fenoles no flav.", "proantocianinas", "intens. color", "tono", "OD280/OD315", "prolina"]


def guardar(fig, nombre):
    fig.savefig(OUT / f"{nombre}.pdf")
    plt.close(fig)
    print("ok", nombre)


def pca_svd(X):
    """PCA por SVD con el signo fijado (componente con mayor |carga| positiva)."""
    mu = X.mean(0)
    _, s, Vt = np.linalg.svd(X - mu, full_matrices=False)
    signo = np.sign(Vt[np.arange(len(Vt)), np.abs(Vt).argmax(1)])
    Vt = Vt * signo[:, None]
    return Vt, s ** 2 / (len(X) - 1), mu


def datos_2d():
    """300 puntos de una gaussiana con covarianza [[3, 1], [1, 3]] (el ejemplo resuelto)."""
    rng = np.random.default_rng(0)
    return rng.multivariate_normal([0, 0], [[3, 1], [1, 3]], 300)


# ------------------------------------------------------------------
def detonador():
    w = load_wine()
    X = StandardScaler().fit_transform(w.data)
    Vt, lam, mu = pca_svd(X)
    Z = (X - mu) @ Vt[:2].T
    r = lam / lam.sum()
    print(f"detonador: PC1 {r[0]:.3f}, PC2 {r[1]:.3f}, juntas {r[:2].sum():.3f}")
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    for c in range(3):
        ax.scatter(*Z[w.target == c].T, s=14, color=COLOR_CULTIVAR[c], label=f"cultivar {c}")
    ax.set_xlabel(f"componente 1 ({100 * r[0]:.0f} % de la varianza)")
    ax.set_ylabel(f"componente 2 ({100 * r[1]:.0f} %)")
    ax.legend(frameon=False, fontsize=9); ax.set_title("Wine: 13 variables en 2 dimensiones")
    guardar(fig, "detonador")


def varianza_direccion():
    X = datos_2d()
    Xc = X - X.mean(0)
    S = np.cov(Xc, rowvar=False)
    lam, V = np.linalg.eigh(S)
    V = V * np.sign(V[0])                      # vectores propios con primera coordenada positiva
    print("datos 2D: covarianza muestral", S.round(2).tolist(), "eigenvalores", lam[::-1].round(2))
    ang = np.linspace(0, np.pi, 361)
    var = [np.array([np.cos(a), np.sin(a)]) @ S @ np.array([np.cos(a), np.sin(a)]) for a in ang]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    ax.scatter(Xc[:, 0], Xc[:, 1], s=6, color=GRIS, alpha=0.6)
    for a, c in [(np.radians(20), ROJO), (np.radians(110), VERDE)]:
        u = np.array([np.cos(a), np.sin(a)])
        ax.plot(*np.c_[-5 * u, 5 * u], color=c, lw=1.3, ls="--")
    for j, c in [(1, AZUL), (0, NARANJA)]:
        ax.annotate("", xy=2 * np.sqrt(lam[j]) * V[:, j], xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color=c, lw=2.5))
    ax.set_aspect("equal"); ax.set_xlim(-6, 6); ax.set_ylim(-6, 6)
    ax.set_title("Datos centrados y direcciones")
    ax = axes[1]
    ax.plot(np.degrees(ang), var, color=MARINO, lw=2)
    a1 = np.degrees(np.arctan2(V[1, 1], V[0, 1])) % 180
    a2 = np.degrees(np.arctan2(V[1, 0], V[0, 0])) % 180
    ax.plot(a1, lam[1], "o", color=AZUL, ms=9); ax.plot(a2, lam[0], "o", color=NARANJA, ms=9)
    ax.text(a1 + 5, lam[1], f"máximo: $\\lambda_1 = {lam[1]:.2f}$", color=AZUL, va="center")
    ax.text(a2 - 5, lam[0] + 0.05, f"mínimo: $\\lambda_2 = {lam[0]:.2f}$", color=NARANJA, va="bottom", ha="right")
    for a, c in [(20, ROJO), (110, VERDE)]:
        ax.axvline(a, color=c, ls="--", lw=1)
    ax.set_xlabel("ángulo de la dirección $\\mathbf{u}$ (grados)"); ax.set_ylabel("varianza proyectada")
    ax.set_title("$\\mathrm{Var}(\\mathbf{u}^\\top\\mathbf{x}) = \\mathbf{u}^\\top S\\,\\mathbf{u}$")
    print(f"ángulo de la 1.ª componente: {a1:.1f} grados")
    guardar(fig, "varianza_direccion")


def reconstruccion_2d():
    X = datos_2d()[:60]
    Xc = X - X.mean(0)
    lam, V = np.linalg.eigh(np.cov(Xc, rowvar=False))
    u = V[:, 1]
    P = np.outer(Xc @ u, u)
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot(*np.c_[-6 * u, 6 * u], color=AZUL, lw=2, label="1.ª componente")
    for p, q in zip(Xc, P):
        ax.plot(*np.c_[p, q], color=ROJO, lw=0.8)
    ax.scatter(*Xc.T, s=14, color=GRIS, zorder=3, label="datos")
    ax.scatter(*P.T, s=12, color=AZUL, zorder=3, label="proyecciones")
    ax.set_aspect("equal"); ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_xlim(-5, 5); ax.set_ylim(-5, 5)
    ax.set_title("Residuos de la proyección")
    guardar(fig, "reconstruccion_2d")


def escala():
    w = load_wine()
    Vt_c, lam_c, _ = pca_svd(w.data)
    Vt_e, lam_e, _ = pca_svd(StandardScaler().fit_transform(w.data))
    print(f"sin estandarizar: PC1 explica {lam_c[0] / lam_c.sum():.4f}; carga de prolina {Vt_c[0, 12]:.3f}")
    print(f"estandarizado: PC1 explica {lam_e[0] / lam_e.sum():.3f}")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    y = np.arange(len(NOMBRES))
    for ax, v, t in [(axes[0], Vt_c[0], f"Sin estandarizar (explica {100 * lam_c[0] / lam_c.sum():.1f} %)"),
                     (axes[1], Vt_e[0], f"Estandarizado (explica {100 * lam_e[0] / lam_e.sum():.1f} %)")]:
        ax.barh(y, v, color=[AZUL if x >= 0 else NARANJA for x in v])
        ax.axvline(0, color=GRIS, lw=0.8); ax.set_xlim(-1.05, 1.05)
        ax.set_title(t, fontsize=11); ax.set_xlabel("carga en la 1.ª componente")
    axes[0].set_yticks(y); axes[0].set_yticklabels(NOMBRES); axes[0].invert_yaxis()
    guardar(fig, "escala")


# ------------------------------------------------------------------
# Laboratorio
# ------------------------------------------------------------------
def lab_varianza():
    X = StandardScaler().fit_transform(load_wine().data)
    _, lam, _ = pca_svd(X)
    k = np.arange(1, len(lam) + 1)
    error = np.array([lam[j:].sum() for j in k])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2), gridspec_kw={"wspace": 0.45})
    axes[0].bar(k, lam, color=AZUL)
    ax2 = axes[0].twinx()
    ax2.plot(k, np.cumsum(lam) / lam.sum(), "o-", color=NARANJA, lw=2)
    ax2.set_ylim(0, 1.05); ax2.set_ylabel("varianza acumulada", color=NARANJA)
    ax2.spines["right"].set_visible(True)
    axes[0].set_xlabel("componente"); axes[0].set_ylabel("eigenvalor $\\lambda_j$")
    axes[0].set_title("Eigenvalores"); axes[0].set_xticks(k)
    axes[1].plot(k, error, "o-", color=ROJO, lw=2)
    axes[1].set_xlabel("componentes conservadas k"); axes[1].set_ylabel("error de reconstrucción")
    axes[1].set_title("$J_k = \\sum_{j>k} \\lambda_j$"); axes[1].set_xticks(k)
    guardar(fig, "lab_varianza")


def lab_cargas():
    X = StandardScaler().fit_transform(load_wine().data)
    Vt, _, _ = pca_svd(X)
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    y = np.arange(len(NOMBRES))
    ax.barh(y - 0.2, Vt[0], height=0.4, color=AZUL, label="componente 1")
    ax.barh(y + 0.2, Vt[1], height=0.4, color=NARANJA, label="componente 2")
    ax.axvline(0, color=GRIS, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels(NOMBRES); ax.invert_yaxis()
    ax.set_xlabel("carga"); ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    ax.set_title("Cargas de las dos primeras componentes")
    guardar(fig, "lab_cargas")


if __name__ == "__main__":
    detonador(); varianza_direccion(); reconstruccion_2d(); escala(); lab_varianza(); lab_cargas()
