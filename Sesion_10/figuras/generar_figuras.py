"""Genera las figuras de la presentación de la Sesión 10 (modelos de variables latentes).

Uso: python3 generar_figuras.py   (requiere numpy, scipy, matplotlib y scikit-learn)
Las figuras se guardan en PDF junto a este script; los números que se citan en las
láminas se imprimen en la consola. Los tiempos dependen de la máquina.
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from scipy import signal
from scipy.stats import kurtosis
from sklearn.datasets import load_digits, load_wine
from sklearn.decomposition import PCA, FactorAnalysis, FastICA, KernelPCA
from sklearn.manifold import TSNE, Isomap, trustworthiness
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent

MARINO, AZUL, NARANJA, VERDE, ROJO, GRIS = "#1F3864", "#2E75B6", "#E07B22", "#5B9A3C", "#C0392B", "#7F7F7F"
COLOR_FUENTE = [AZUL, NARANJA, VERDE]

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


def sin_ejes(ax):
    ax.set_xticks([]); ax.set_yticks([])


def fijar_signo(M):
    """Cada fila (componente o factor) con su entrada de mayor valor absoluto positiva."""
    return M * np.sign(M[np.arange(len(M)), np.abs(M).argmax(1)])[:, None]


def coctel():
    """Tres fuentes (seno, cuadrada, diente de sierra) con un poco de ruido, y tres mezclas."""
    t = np.linspace(0, 8, 2000)
    S = np.c_[np.sin(2 * t), np.sign(np.sin(3 * t)), signal.sawtooth(2 * np.pi * t)]
    S += 0.2 * np.random.default_rng(0).standard_normal(S.shape)
    S /= S.std(axis=0)
    A = np.array([[1, 1, 1], [0.5, 2, 1], [1.5, 1, 2]])       # matriz de mezcla
    return t, S, S @ A.T


def series(axes, t, M, color, titulo=None):
    for j, ax in enumerate(axes):
        ax.plot(t, M[:, j], color=color if isinstance(color, str) else color[j], lw=0.8)
        sin_ejes(ax)
        for s in ["left", "bottom"]:
            ax.spines[s].set_visible(False)
    if titulo:
        axes[0].set_title(titulo, fontsize=11)


# ------------------------------------------------------------------
# Teoría
# ------------------------------------------------------------------
def detonador():
    t, S, X = coctel()
    print("cóctel: curtosis en exceso de las fuentes", kurtosis(S).round(2), "| de las mezclas", kurtosis(X).round(2))
    fig, axes = plt.subplots(3, 2, figsize=(9, 3.6), sharex=True)
    series(axes[:, 0], t, S, COLOR_FUENTE, "Fuentes (no observadas)")
    series(axes[:, 1], t, X, GRIS, "Micrófonos: mezclas observadas")
    guardar(fig, "detonador")


def generativo():
    rng = np.random.default_rng(1)
    n = 120
    z = rng.standard_normal(n)
    w = np.array([2.0, 1.0])
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    axes[0].scatter(z, np.zeros(n), s=8, color=MARINO)
    axes[0].set_yticks([]); axes[0].set_xlabel("$z$"); axes[0].set_title("Variable latente $z \\sim N(0, 1)$")
    axes[0].spines["left"].set_visible(False); axes[0].set_ylim(-1, 1)
    for ax, ruido, tit in [(axes[1], np.array([0.5, 0.5]), "PCA probabilístico: $\\sigma^2 I$"),
                           (axes[2], np.array([0.9, 0.2]), "Análisis factorial: $\\Psi$ diagonal")]:
        X = np.outer(z, w) + rng.standard_normal((n, 2)) * ruido
        ax.plot([-6, 6], [-3, 3], color=AZUL, lw=1.5, label="$\\mathbf{w}z$")
        ax.scatter(*X.T, s=8, color=GRIS)
        for i in range(0, n, 12):
            c = np.outer(z[i], w)[0]
            ax.add_patch(Ellipse(c, 4 * ruido[0], 4 * ruido[1], fill=False, color=NARANJA, lw=1))
        ax.set_aspect("equal"); ax.set_xlim(-6, 6); ax.set_ylim(-4.5, 4.5)
        ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.set_title(tit)
        ax.legend(frameon=False, loc="upper left", fontsize=9)
    guardar(fig, "generativo")


def ica_geometria():
    rng = np.random.default_rng(0)
    n = 1500
    A = np.array([[1.0, 0.6], [0.3, 1.0]])
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.4))
    for fila, (S, nombre) in enumerate([(rng.uniform(-np.sqrt(3), np.sqrt(3), (n, 2)), "uniformes"),
                                        (rng.standard_normal((n, 2)), "gaussianas")]):
        X = S @ A.T
        Zb = PCA(2, whiten=True).fit_transform(X)
        paneles = [(S, f"Fuentes {nombre}"), (X, "Mezcla $\\mathbf{x} = A\\mathbf{s}$"), (Zb, "Blanqueo (PCA)")]
        if fila == 0:
            Zi = FastICA(2, whiten="unit-variance", random_state=0).fit_transform(X)
            paneles.append((Zi, "ICA: fuentes recuperadas"))
        for ax, (M, tit) in zip(axes[fila], paneles):
            ax.scatter(*M.T, s=2, color=AZUL if fila == 0 else NARANJA, alpha=0.5)
            ax.set_aspect("equal"); sin_ejes(ax); ax.set_title(tit, fontsize=10.5)
        if fila == 1:
            ax = axes[1, 3]
            ax.axis("off")
            ax.text(0.5, 0.5, "Con fuentes gaussianas\nel blanqueo da un círculo:\ncualquier rotación\nes igual de buena.\nICA no puede\nidentificar las fuentes.",
                    ha="center", va="center", fontsize=10.5, color=MARINO, transform=ax.transAxes)
    guardar(fig, "ica_geometria")


# ------------------------------------------------------------------
# Laboratorio
# ------------------------------------------------------------------
def lab_coctel():
    t, S, X = coctel()
    Zp = PCA(3, whiten=True).fit_transform(X)
    ica = FastICA(3, whiten="unit-variance", random_state=0)
    Zi = ica.fit_transform(X)
    for nom, Z in [("PCA", Zp), ("ICA", Zi)]:
        C = np.abs(np.corrcoef(S.T, Z.T)[:3, 3:])
        print(f"cóctel: {nom}: |correlación| de cada fuente con su mejor componente", C.max(1).round(3))
    print("cóctel: ICA converge en", ica.n_iter_, "iteraciones; curtosis de lo recuperado", kurtosis(Zi).round(2))
    # ordenar y fijar signo de las componentes de ICA para dibujarlas junto a su fuente
    C = np.corrcoef(S.T, Zi.T)[:3, 3:]
    orden = np.abs(C).argmax(1)
    Zi = Zi[:, orden] * np.sign(C[np.arange(3), orden])
    fig, axes = plt.subplots(3, 4, figsize=(11, 3.6), sharex=True)
    series(axes[:, 0], t, S, COLOR_FUENTE, "Fuentes")
    series(axes[:, 1], t, X, GRIS, "Mezclas (entrada)")
    series(axes[:, 2], t, Zp, GRIS, "PCA (blanqueado)")
    series(axes[:, 3], t, Zi, COLOR_FUENTE, "FastICA")
    guardar(fig, "lab_coctel")


def lab_ppca_fa():
    rng = np.random.default_rng(0)
    n, d, r = 500, 30, 5
    W = rng.standard_normal((d, r))
    Xs = rng.standard_normal((n, r)) @ W.T
    sigmas = {"homo": np.ones(d), "hetero": rng.uniform(0.3, 3, d)}
    ks = np.arange(0, 16)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), gridspec_kw={"width_ratios": [1, 1, 0.8], "wspace": 0.35})
    for ax, (nom, sig), tit in zip(axes, sigmas.items(), ["Ruido igual en todas las variables",
                                                          "Ruido distinto en cada variable"]):
        X = Xs + rng.standard_normal((n, d)) * sig
        a = [cross_val_score(PCA(k, svd_solver="full"), X, cv=5).mean() for k in ks]
        b = [cross_val_score(FactorAnalysis(k, random_state=0), X, cv=5).mean() for k in ks]
        ka, kb = ks[int(np.argmax(a))], ks[int(np.argmax(b))]
        print(f"ppca-fa ({nom}): k con mayor log-verosimilitud CV: PCA probabilístico {ka}, análisis factorial {kb}")
        ax.plot(ks, a, "o-", color=AZUL, ms=4, label=f"PCA probabilístico (máx. en {ka})")
        ax.plot(ks, b, "s-", color=NARANJA, ms=4, label=f"análisis factorial (máx. en {kb})")
        ax.axvline(r, color=GRIS, ls=":", lw=1)
        ax.set_xlabel("número de componentes o factores k"); ax.set_title(tit, fontsize=11)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right")
        if nom == "hetero":
            fa = FactorAnalysis(r, random_state=0).fit(X)
            ppca = PCA(r).fit(X)
            print(f"ppca-fa: correlación entre psi_j estimadas y varianzas reales del ruido: "
                  f"{np.corrcoef(fa.noise_variance_, sig ** 2)[0, 1]:.3f}; sigma^2 de PCA probabilístico "
                  f"{ppca.noise_variance_:.2f}; varianzas reales entre {(sig ** 2).min():.2f} y {(sig ** 2).max():.2f}")
            axes[2].scatter(sig ** 2, fa.noise_variance_, s=18, color=NARANJA, label="$\\psi_j$ (análisis factorial)")
            axes[2].axhline(ppca.noise_variance_, color=AZUL, lw=1.5, label="$\\sigma^2$ (PCA prob.)")
            lim = (sig ** 2).max() * 1.05
            axes[2].plot([0, lim], [0, lim], color=GRIS, ls=":", lw=1)
            axes[2].set_xlabel("varianza real del ruido"); axes[2].set_ylabel("varianza estimada")
            axes[2].set_title("Ruido estimado", fontsize=11); axes[2].legend(frameon=False, fontsize=8.5)
    axes[0].set_ylabel("log-verosimilitud media (CV)")
    guardar(fig, "lab_ppca_fa")


def lab_fa_wine():
    W = StandardScaler().fit_transform(load_wine().data)
    pca = PCA(3).fit(W)
    Lp = fijar_signo(pca.components_ * np.sqrt(pca.explained_variance_)[:, None]).T
    fa = FactorAnalysis(3, rotation="varimax", random_state=0).fit(W)
    Lf = fijar_signo(fa.components_).T
    psi = fa.noise_variance_
    print("wine FA (varimax): cargas, unicidad psi y comunalidad h2")
    for j in range(13):
        print(f"   {NOMBRES[j]:<17} {Lf[j].round(2)}  psi {psi[j]:.2f}  h2 {(Lf[j] ** 2).sum():.2f}")
    n = len(W)       # StandardScaler divide entre n: la varianza total es 13 en esas unidades
    print("wine: suma de comunalidades FA", (Lf ** 2).sum().round(2), "de 13; PCA 3 comp. retiene",
          (pca.explained_variance_.sum() * (n - 1) / n).round(2))
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.6), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, L, tit in [(axes[0], Lp, "PCA: cargas (3 comp.)"), (axes[1], Lf, "Análisis factorial con varimax")]:
        im = ax.imshow(L, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        for (i, j), v in np.ndenumerate(L):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 0.6 else "black")
        ax.set_xticks(range(3)); ax.set_xticklabels(["1", "2", "3"]); ax.set_title(tit, fontsize=11)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_yticks(range(13)); axes[0].set_yticklabels(NOMBRES)
    fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    guardar(fig, "lab_fa_wine")


def lab_comparacion():
    X, y = load_digits(return_X_y=True)
    metodos = {"PCA": PCA(2), "Análisis factorial": FactorAnalysis(2, random_state=0),
               "ICA": FastICA(2, whiten="unit-variance", random_state=0),
               "PCA con kernel (RBF)": KernelPCA(2, kernel="rbf", gamma=1e-3),
               "Isomap": Isomap(n_neighbors=10, n_components=2), "t-SNE": TSNE(2, random_state=0)}
    paleta = plt.get_cmap("tab10")
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for ax, (nom, m) in zip(axes.ravel(), metodos.items()):
        t = time.perf_counter(); Z = m.fit_transform(X); tt = time.perf_counter() - t
        T = trustworthiness(X, Z, n_neighbors=10)
        acc = cross_val_score(KNeighborsClassifier(5), Z, y, cv=5).mean()
        print(f"dígitos 2D: {nom:<22} tiempo {tt:5.2f} s, confiabilidad {T:.3f}, 5-NN {acc:.3f}")
        for c in range(10):
            ax.scatter(*Z[y == c].T, s=3, color=paleta(c), alpha=0.7)
        sin_ejes(ax); ax.set_title(f"{nom}\nconfiab. {T:.3f}, 5-NN {acc:.2f}", fontsize=10.5)
    guardar(fig, "lab_comparacion")


if __name__ == "__main__":
    detonador(); generativo(); ica_geometria()
    lab_coctel(); lab_ppca_fa(); lab_fa_wine(); lab_comparacion()
