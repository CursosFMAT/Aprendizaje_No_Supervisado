"""Genera las figuras de la presentación de la Sesión 6 (validación e interpretación de agrupamientos).

Uso: python3 generar_figuras.py   (requiere numpy, pandas, matplotlib y scikit-learn >= 1.3)
Las figuras se guardan en PDF junto a este script; los números que se citan en las
láminas se imprimen en la consola.
"""
import warnings
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_wine, make_blobs, make_moons
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score,
                             normalized_mutual_info_score, rand_score, silhouette_samples,
                             silhouette_score)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent

MARINO, AZUL, NARANJA, VERDE, ROJO, GRIS = "#1F3864", "#2E75B6", "#E07B22", "#5B9A3C", "#C0392B", "#7F7F7F"
PALETA = np.array([AZUL, NARANJA, VERDE, "#8E44AD", ROJO, "#16A085", "#B7950B", "#5D6D7E"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": MARINO,
    "savefig.bbox": "tight",
})


def guardar(fig, nombre):
    fig.savefig(OUT / f"{nombre}.pdf")
    plt.close(fig)
    print("ok", nombre)


def sin_ejes(ax):
    ax.set_xticks([]); ax.set_yticks([])


def datos_sinteticos():
    """Cuatro grupos de tamaño y dispersión distintos (los de la parte teórica)."""
    return make_blobs([150, 120, 100, 80], centers=[[0, 0], [5, 1], [1, 5], [5.5, 5.5]],
                      cluster_std=[0.9, 0.8, 1.0, 0.6], random_state=2)


# ------------------------------------------------------------------
# Problema detonador e índices internos
# ------------------------------------------------------------------
def detonador():
    X, _ = datos_sinteticos()
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, k in zip(axes, [2, 3, 4, 6]):
        z = KMeans(k, n_init=10, random_state=0).fit_predict(X)
        ax.scatter(X[:, 0], X[:, 1], c=list(PALETA[z]), s=6)
        ax.set_title(f"k-medias, k = {k}"); sin_ejes(ax); ax.set_aspect("equal")
    guardar(fig, "detonador")


def grafica_silueta():
    X, _ = datos_sinteticos()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
    for ax, k in zip(axes, [4, 6]):
        z = KMeans(k, n_init=10, random_state=0).fit_predict(X)
        s = silhouette_samples(X, z)
        y0 = 0
        for g in range(k):
            v = np.sort(s[z == g])
            ax.fill_betweenx(np.arange(y0, y0 + len(v)), 0, v, color=PALETA[g], lw=0)
            y0 += len(v) + 8
        media = s.mean()
        print(f"silueta k={k}: media {media:.2f}, negativos {(s < 0).sum()}")
        ax.axvline(media, ls="--", color=ROJO)
        ax.text(media, y0 + 4, f"media {media:.2f}", color=ROJO, ha="center", va="bottom", fontsize=9)
        ax.set_title(f"k = {k}"); ax.set_yticks([]); ax.set_xlabel("silueta $s(i)$")
    guardar(fig, "grafica_silueta")


def indices_k():
    X, _ = datos_sinteticos()
    ks = range(2, 9)
    filas = []
    for k in ks:
        z = KMeans(k, n_init=10, random_state=0).fit_predict(X)
        filas.append((silhouette_score(X, z), davies_bouldin_score(X, z), calinski_harabasz_score(X, z)))
    S, D, C = np.array(filas).T
    print("sintético: k* silueta", ks[S.argmax()], "| DB", ks[D.argmin()], "| CH", ks[C.argmax()])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0))
    for ax, v, t, mejor in [(axes[0], S, "Silueta (mayor es mejor)", S.argmax()),
                            (axes[1], D, "Davies-Bouldin (menor es mejor)", D.argmin()),
                            (axes[2], C, "Calinski-Harabasz (mayor es mejor)", C.argmax())]:
        ax.plot(ks, v, "o-", color=AZUL, lw=2)
        ax.plot(ks[mejor], v[mejor], "o", color=NARANJA, ms=11)
        ax.set_title(t, fontsize=11); ax.set_xlabel("k"); ax.set_xticks(list(ks))
    guardar(fig, "indices_k")


def silueta_lunas():
    """Los índices internos premian la convexidad: en lunas prefieren a k-medias."""
    X, y = make_moons(500, noise=0.07, random_state=0)
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
    for ax, (t, z) in zip(axes, [("k-medias", KMeans(2, n_init=10, random_state=0).fit_predict(X)),
                                 ("DBSCAN", DBSCAN(eps=0.2, min_samples=10).fit_predict(X))]):
        s, d, c = silhouette_score(X, z), davies_bouldin_score(X, z), calinski_harabasz_score(X, z)
        a = adjusted_rand_score(y, z)
        print(f"lunas {t}: silueta {s:.2f}, DB {d:.2f}, CH {c:.0f}, ARI {a:.2f}")
        ax.scatter(X[:, 0], X[:, 1], c=list(PALETA[z]), s=5)
        ax.set_title(f"{t}: silueta {s:.2f}, ARI {a:.2f}", fontsize=11); sin_ejes(ax); ax.set_aspect("equal")
    guardar(fig, "silueta_lunas")


# ------------------------------------------------------------------
# Índices externos
# ------------------------------------------------------------------
def ejemplo_externo():
    """Ejemplo resuelto: 6 puntos, dos particiones."""
    u = np.array([0, 0, 0, 1, 1, 1]); v = np.array([0, 0, 1, 1, 1, 1])
    n = len(u)
    pares = comb(n, 2)
    acuerdos = sum((u[i] == u[j]) == (v[i] == v[j]) for i in range(n) for j in range(i + 1, n))
    tabla = pd.crosstab(u, v)
    s_ij = sum(comb(int(x), 2) for x in tabla.values.ravel())
    s_a = sum(comb(int(x), 2) for x in tabla.sum(1)); s_b = sum(comb(int(x), 2) for x in tabla.sum(0))
    esperado = s_a * s_b / pares
    ari = (s_ij - esperado) / (0.5 * (s_a + s_b) - esperado)
    print(f"ejemplo externo: pares {pares}, acuerdos {acuerdos}, RI {acuerdos / pares:.3f} "
          f"(sklearn {rand_score(u, v):.3f}); sum_ij {s_ij}, sum_a {s_a}, sum_b {s_b}, esperado {esperado:.2f}, "
          f"ARI {ari:.3f} (sklearn {adjusted_rand_score(u, v):.3f}); NMI {normalized_mutual_info_score(u, v):.3f}")


def externos_azar():
    """Particiones al azar contra una verdad de 3 grupos: RI crece, ARI se queda en 0."""
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 100)
    ks = [2, 3, 5, 10, 20, 50]
    ri, ar, nm = [], [], []
    for k in ks:
        r = [(rand_score(y, z), adjusted_rand_score(y, z), normalized_mutual_info_score(y, z))
             for z in (rng.integers(0, k, len(y)) for _ in range(30))]
        r = np.mean(r, 0); ri.append(r[0]); ar.append(r[1]); nm.append(r[2])
    print("azar k:", ks, "RI", np.round(ri, 2), "ARI", np.round(ar, 3), "NMI", np.round(nm, 2))
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.plot(ks, ri, "o-", color=AZUL, lw=2, label="Rand (RI)")
    ax.plot(ks, nm, "s-", color=NARANJA, lw=2, label="NMI")
    ax.plot(ks, ar, "^-", color=VERDE, lw=2, label="ARI")
    ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks)
    ax.set_xlabel("grupos de la partición al azar"); ax.set_ylabel("índice"); ax.set_ylim(-0.05, 1)
    ax.legend(frameon=False); ax.set_title("Particiones al azar (verdad: 3 grupos)")
    guardar(fig, "externos_azar")


# ------------------------------------------------------------------
# Laboratorio con Wine
# ------------------------------------------------------------------
def wine():
    w = load_wine()
    return w, StandardScaler().fit_transform(w.data), w.target


def estabilidad(X, k, B=50, f=0.8, semilla=0):
    """ARI entre las particiones de dos submuestras (80 %), evaluadas en todos los puntos."""
    rng = np.random.default_rng(semilla)
    n, r = len(X), []
    for b in range(B):
        i = rng.choice(n, int(f * n), replace=False)
        j = rng.choice(n, int(f * n), replace=False)
        m1 = KMeans(k, n_init=10, random_state=b).fit(X[i])
        m2 = KMeans(k, n_init=10, random_state=1000 + b).fit(X[j])
        r.append(adjusted_rand_score(m1.predict(X), m2.predict(X)))
    return np.array(r)


def lab_indices():
    _, X, y = wine()
    ks = range(2, 9)
    S, D, C = [], [], []
    for k in ks:
        z = KMeans(k, n_init=10, random_state=0).fit_predict(X)
        S.append(silhouette_score(X, z)); D.append(davies_bouldin_score(X, z)); C.append(calinski_harabasz_score(X, z))
    print("wine índices:", pd.DataFrame({"sil": S, "DB": D, "CH": C}, index=ks).round(2).to_dict("index"))
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.8))
    for ax, v, t, m in [(axes[0], S, "Silueta", np.argmax(S)), (axes[1], D, "Davies-Bouldin", np.argmin(D)),
                        (axes[2], C, "Calinski-Harabasz", np.argmax(C))]:
        ax.plot(ks, v, "o-", color=AZUL, lw=2); ax.plot(ks[m], v[m], "o", color=NARANJA, ms=11)
        ax.set_title(t, fontsize=11); ax.set_xlabel("k"); ax.set_xticks(list(ks))
    guardar(fig, "lab_indices")


def lab_estabilidad():
    _, X, _ = wine()
    ks = range(2, 7)
    res = [estabilidad(X, k) for k in ks]
    for k, r in zip(ks, res):
        print(f"wine estabilidad k={k}: media {r.mean():.2f}, mínimo {r.min():.2f}")
    fig, ax = plt.subplots(figsize=(5.4, 3.2))
    bp = ax.boxplot(res, positions=list(ks), widths=0.5, patch_artist=True)
    for b in bp["boxes"]:
        b.set_facecolor(AZUL + "55"); b.set_edgecolor(AZUL)
    for m in bp["medians"]:
        m.set_color(NARANJA); m.set_linewidth(2)
    ax.set_xlabel("k"); ax.set_ylabel("ARI entre submuestras"); ax.set_ylim(0, 1.02)
    ax.set_title("Estabilidad de k-medias (50 pares)")
    guardar(fig, "lab_estabilidad")


def lab_perfil():
    w, X, _ = wine()
    z = KMeans(3, n_init=10, random_state=0).fit_predict(X)
    nombres = ["alcohol", "ác. málico", "ceniza", "alcal. ceniza", "magnesio", "fenoles tot.", "flavonoides",
               "fenoles no flav.", "proantocianinas", "intens. color", "tono", "OD280/OD315", "prolina"]
    perfil = pd.DataFrame(X, columns=nombres).groupby(z).mean().T
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    im = ax.imshow(perfil.values, cmap="RdBu_r", vmin=-1.4, vmax=1.4, aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels([f"grupo {g}\n({(z == g).sum()} vinos)" for g in range(3)])
    ax.set_yticks(range(len(nombres))); ax.set_yticklabels(nombres)
    for i in range(perfil.shape[0]):
        for j in range(3):
            ax.text(j, i, f"{perfil.values[i, j]:+.1f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(perfil.values[i, j]) > 0.8 else "black")
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.7, label="media estandarizada")
    ax.set_title("Perfil de los grupos (k-medias, k = 3)")
    guardar(fig, "lab_perfil")


if __name__ == "__main__":
    detonador(); grafica_silueta(); indices_k(); silueta_lunas(); ejemplo_externo(); externos_azar()
    lab_indices(); lab_estabilidad(); lab_perfil()
