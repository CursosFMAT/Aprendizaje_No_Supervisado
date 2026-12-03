"""Genera las figuras de la presentación de la Sesión 9 (aprendizaje de variedades).

Uso: python3 generar_figuras.py   (requiere numpy, scipy, matplotlib y scikit-learn)
Las figuras se guardan en PDF junto a este script; los números que se citan en las
láminas se imprimen en la consola. Fashion-MNIST se descarga la primera vez (unos 30 MB)
a la carpeta de datos de scikit-learn (~/scikit_learn_data/fashion_mnist).
Los tiempos dependen de la máquina; las láminas citan los de una ejecución.
"""
import gzip
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.csgraph import connected_components, shortest_path
from scipy.stats import spearmanr
from sklearn.datasets import get_data_home, load_digits, load_wine, make_swiss_roll
from sklearn.decomposition import PCA
from sklearn.manifold import MDS, TSNE, Isomap, trustworthiness
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier, kneighbors_graph
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parent

MARINO, AZUL, NARANJA, VERDE, ROJO, GRIS = "#1F3864", "#2E75B6", "#E07B22", "#5B9A3C", "#C0392B", "#7F7F7F"
COLOR_CULTIVAR = np.array([AZUL, NARANJA, VERDE])
PRENDAS = ["camiseta", "pantalón", "suéter", "vestido", "abrigo", "sandalia", "camisa", "tenis", "bolso", "botín"]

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


def cargar_fashion():
    """Fashion-MNIST (70 000 x 784, valores en [0, 1]) desde el repositorio de Zalando Research."""
    carpeta = Path(get_data_home()) / "fashion_mnist"
    carpeta.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
    X, y = [], []
    for pre in ["train", "t10k"]:
        for tipo, desp, lista in [("images-idx3", 16, X), ("labels-idx1", 8, y)]:
            f = carpeta / f"{pre}-{tipo}-ubyte.gz"
            if not f.exists():
                urllib.request.urlretrieve(url + f.name, f)
            with gzip.open(f) as g:
                lista.append(np.frombuffer(g.read(), np.uint8, offset=desp))
    return np.concatenate(X).reshape(-1, 784).astype(np.float64) / 255, np.concatenate(y)


def rollo():
    X, t = make_swiss_roll(1500, noise=0.05, random_state=0)
    return X, t


def rho_t(Z, t):
    """Mayor |correlación de Spearman| entre una coordenada del embebido y la posición t a lo largo del rollo."""
    return max(abs(spearmanr(Z[:, j], t)[0]) for j in range(Z.shape[1]))


def mds_clasico(D, k=2):
    """MDS clásico (Torgerson): doble centrado de -D^2/2 y eigendescomposición."""
    n = len(D)
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (D ** 2) @ J
    lam, V = np.linalg.eigh(B)
    lam, V = lam[::-1], V[:, ::-1]
    return V[:, :k] * np.sqrt(np.maximum(lam[:k], 0)), lam


def stress1(D, Z):
    """Stress-1 de Kruskal: sqrt(sum (d_ij - delta_ij)^2 / sum delta_ij^2)."""
    iu = np.triu_indices(len(D), 1)
    Dz = pairwise_distances(Z)[iu]
    return np.sqrt(((D[iu] - Dz) ** 2).sum() / (D[iu] ** 2).sum())


# ------------------------------------------------------------------
# Variedades, MDS e Isomap
# ------------------------------------------------------------------
def detonador():
    X, t = rollo()
    Zp = PCA(2).fit_transform(X)
    Zi = Isomap(n_neighbors=10, n_components=2).fit_transform(X)
    print(f"rollo: |rho| con t: PCA {rho_t(Zp, t):.2f}, Isomap k=10 {rho_t(Zi, t):.2f}")
    fig = plt.figure(figsize=(11, 3.4))
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=t, cmap="viridis", s=4)
    ax.view_init(10, -70); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.set_title("Rollo suizo en 3D (color = posición t)")
    for j, (Z, tit) in enumerate([(Zp, "PCA: las capas se enciman"), (Zi, "Isomap: el rollo se desenrolla")]):
        ax = fig.add_subplot(1, 3, j + 2)
        ax.scatter(*Z.T, c=t, cmap="viridis", s=4); sin_ejes(ax); ax.set_title(tit)
    guardar(fig, "detonador")


def geodesica():
    X, t = rollo()
    # dos puntos en capas vecinas del rollo: misma altura y ángulo, t difiere en ~2*pi
    i = int(np.argmin(np.abs(t - 6.0) + np.abs(X[:, 1] - 10.5)))
    cand = np.flatnonzero(np.abs(t - (t[i] + 2 * np.pi)) < 0.4)
    j = int(cand[np.argmin(np.abs(X[cand, 1] - X[i, 1]))])
    G = kneighbors_graph(X, 10, mode="distance")
    Dg, pred = shortest_path(G, directed=False, return_predecessors=True, indices=[i])
    camino = [j]
    while camino[-1] != i:
        camino.append(pred[0, camino[-1]])
    de, dg = np.linalg.norm(X[i] - X[j]), Dg[0, j]
    print(f"geodésica: t = {t[i]:.2f} y {t[j]:.2f}; euclidiana {de:.1f}, geodésica (grafo k=10) {dg:.1f}, "
          f"cociente {dg / de:.1f}; {len(camino) - 1} aristas")
    for k in [3, 5, 10]:
        nc = connected_components(kneighbors_graph(X, k), directed=False)[0]
        print(f"rollo: grafo de {k} vecinos: {nc} componente(s) conexa(s)")
    fig = plt.figure(figsize=(5.2, 4.2))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=t, cmap="viridis", s=3, alpha=0.25)
    P = X[camino]
    ax.plot(P[:, 0], P[:, 1], P[:, 2], color=ROJO, lw=2.5, label=f"geodésica: {dg:.0f}")
    ax.plot(*np.c_[X[i], X[j]], color=MARINO, lw=2.5, ls="--", label=f"euclidiana: {de:.1f}")
    ax.scatter(*np.c_[X[i], X[j]], color="black", s=30)
    ax.view_init(12, -80); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("Dos puntos en capas vecinas")
    guardar(fig, "geodesica")


def shepard_wine():
    W = StandardScaler().fit_transform(load_wine().data)
    D = pairwise_distances(W)
    Zc, lam = mds_clasico(D)
    Zp = PCA(2).fit_transform(W)
    print(f"wine: MDS clásico vs PCA, máx. diferencia (salvo signo) {np.abs(np.abs(Zc) - np.abs(Zp)).max():.1e}; "
          f"eigenvalores de B / (n-1): {(lam[:3] / (len(W) - 1)).round(2)}")
    Zm = MDS(2, n_init=4, max_iter=300, random_state=0, normalized_stress="auto").fit_transform(W)
    s_p, s_m = stress1(D, Zp), stress1(D, Zm)
    print(f"wine: stress-1 PCA/MDS clásico {s_p:.3f}, MDS métrico (SMACOF) {s_m:.3f}")
    iu = np.triu_indices(len(W), 1)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharex=True, sharey=True)
    for ax, Z, tit in [(axes[0], Zp, f"PCA = MDS clásico (stress-1 = {s_p:.2f})"),
                       (axes[1], Zm, f"MDS métrico (stress-1 = {s_m:.2f})")]:
        ax.scatter(D[iu], pairwise_distances(Z)[iu], s=1, alpha=0.15, color=AZUL, rasterized=True)
        lim = D.max()
        ax.plot([0, lim], [0, lim], color=NARANJA, lw=1.5)
        ax.set_xlabel("distancia original (13 dim.)"); ax.set_title(tit, fontsize=11)
    axes[0].set_ylabel("distancia en 2D")
    guardar(fig, "shepard_wine")


def isomap_vecinos():
    X, t = rollo()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, k in zip(axes, [10, 30, 60]):
        Z = Isomap(n_neighbors=k, n_components=2).fit_transform(X)
        r = rho_t(Z, t)
        print(f"rollo: Isomap k = {k}: |rho| con t = {r:.2f}")
        ax.scatter(*Z.T, c=t, cmap="viridis", s=4); sin_ejes(ax)
        ax.set_title(f"k = {k} vecinos  (|ρ| = {r:.2f})")
    for k in [5, 15]:
        print(f"rollo: Isomap k = {k}: |rho| con t = {rho_t(Isomap(n_neighbors=k, n_components=2).fit_transform(X), t):.2f}")
    guardar(fig, "isomap_vecinos")


# ------------------------------------------------------------------
# t-SNE
# ------------------------------------------------------------------
def colas():
    d = np.linspace(0, 5, 300)
    g = np.exp(-d ** 2 / 2); s = 1 / (1 + d ** 2)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(d, g, color=AZUL, lw=2, label="gaussiana $e^{-d^2/2}$ (espacio original)")
    ax.plot(d, s, color=NARANJA, lw=2, label="t de Student $1/(1+d^2)$ (mapa)")
    for d0 in [2, 3]:
        print(f"colas: d = {d0}: gaussiana {np.exp(-d0 ** 2 / 2):.4f}, t de Student {1 / (1 + d0 ** 2):.4f}")
    ax.set_xlabel("distancia d"); ax.set_ylabel("similitud (sin normalizar)")
    ax.legend(frameon=False, fontsize=9); ax.set_title("Colas ligeras contra colas pesadas")
    guardar(fig, "colas")


def tsne_perplejidad():
    X, y = load_digits(return_X_y=True)
    paleta = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for ax, p in zip(axes, [2, 30, 300]):
        Z = TSNE(2, perplexity=p, random_state=0).fit_transform(X)
        T = trustworthiness(X, Z, n_neighbors=10)
        print(f"dígitos: t-SNE perplejidad {p}: confiabilidad (k=10) {T:.3f}")
        for c in range(10):
            ax.scatter(*Z[y == c].T, s=3, color=paleta(c))
        sin_ejes(ax); ax.set_title(f"perplejidad = {p}")
    guardar(fig, "tsne_perplejidad")


def riesgos():
    rng = np.random.default_rng(0)
    d = 10
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), gridspec_kw={"height_ratios": [1, 1.25]})
    # 1. tamaños: dos gaussianas, una 10 veces más dispersa
    A = rng.standard_normal((200, d)); B = 0.1 * rng.standard_normal((200, d)) + 10
    X1 = np.vstack([A, B]); y1 = np.r_[np.zeros(200), np.ones(200)]
    Z1 = TSNE(2, perplexity=30, random_state=0).fit_transform(X1)
    disp = lambda Z: np.sqrt(((Z - Z.mean(0)) ** 2).sum(1).mean())
    print(f"riesgo tamaños: dispersión original 10 : 1; en t-SNE {disp(Z1[:200]) / disp(Z1[200:]):.2f} : 1")
    # 2. distancias: tres grupos con centros a 0, 10 y 50
    C = np.zeros((3, d)); C[1, 0] = 10; C[2, 0] = 50
    X2 = np.vstack([c + rng.standard_normal((150, d)) for c in C]); y2 = np.repeat([0, 1, 2], 150)
    Z2 = TSNE(2, perplexity=30, random_state=0).fit_transform(X2)
    m = [Z2[y2 == g].mean(0) for g in range(3)]
    r2 = np.linalg.norm(m[1] - m[2]) / np.linalg.norm(m[0] - m[1])
    print(f"riesgo distancias: cociente d(B,C)/d(A,B) original 4.0; en t-SNE {r2:.2f}")
    for p in [5, 100]:
        Zp = TSNE(2, perplexity=p, random_state=0).fit_transform(X2)
        mp = [Zp[y2 == g].mean(0) for g in range(3)]
        print(f"   perplejidad {p}: {np.linalg.norm(mp[1] - mp[2]) / np.linalg.norm(mp[0] - mp[1]):.2f}")
    # 3. ruido puro
    N = rng.standard_normal((500, 50))
    Z3 = TSNE(2, perplexity=2, random_state=0).fit_transform(N)
    Z3b = TSNE(2, perplexity=30, random_state=0).fit_transform(N)
    # fila superior: datos originales (dos primeras coordenadas o PCA)
    col1 = np.where(y1 == 0, AZUL, NARANJA); col2 = COLOR_CULTIVAR[y2]
    axes[0, 0].scatter(*X1[:, :2].T, s=4, c=col1); axes[0, 0].set_title("Original: dispersión 10 : 1", fontsize=10.5)
    axes[0, 1].scatter(*X2[:, :2].T, s=4, c=col2); axes[0, 1].set_title("Original: distancias 10 y 40", fontsize=10.5)
    axes[0, 2].scatter(*N[:, :2].T, s=4, color=GRIS); axes[0, 2].set_title("Original: ruido gaussiano (50 dim.)", fontsize=10.5)
    axes[1, 0].scatter(*Z1.T, s=4, c=col1); axes[1, 0].set_title("t-SNE: mismo tamaño", fontsize=10.5)
    axes[1, 1].scatter(*Z2.T, s=4, c=col2); axes[1, 1].set_title(f"t-SNE: cociente {r2:.1f} en vez de 4", fontsize=10.5)
    axes[1, 2].scatter(*Z3.T, s=4, color=GRIS); axes[1, 2].set_title("t-SNE, perplejidad 2: ¿grupos?", fontsize=10.5)
    for ax in axes.ravel():
        sin_ejes(ax); ax.set_aspect("equal", adjustable="datalim")
    guardar(fig, "riesgos")


# ------------------------------------------------------------------
# Laboratorio: Fashion-MNIST
# ------------------------------------------------------------------
def muestra_fashion(n=2000):
    X, y = cargar_fashion()
    m = np.random.default_rng(0).choice(len(X), n, replace=False)
    return X[m], y[m]


def lab_fashion():
    Xs, ys = muestra_fashion()
    pca50 = PCA(50, random_state=0).fit(Xs)
    X50 = pca50.transform(Xs)
    print(f"fashion: muestra {Xs.shape}, clases {np.bincount(ys).min()}-{np.bincount(ys).max()}; "
          f"PCA a 50 retiene {pca50.explained_variance_ratio_.sum():.3f}")
    metodos = {
        "PCA": lambda: PCA(2).fit_transform(Xs),
        "MDS": lambda: MDS(2, n_init=1, max_iter=300, random_state=0, normalized_stress="auto").fit_transform(X50),
        "Isomap": lambda: Isomap(n_neighbors=10, n_components=2).fit_transform(X50),
        "t-SNE": lambda: TSNE(2, perplexity=30, random_state=0).fit_transform(X50),
    }
    D = pairwise_distances(Xs)
    iu = np.triu_indices(len(Xs), 1)
    res, Zs = {}, {}
    for nom, f in metodos.items():
        t = time.perf_counter(); Z = f(); tt = time.perf_counter() - t
        T = trustworthiness(Xs, Z, n_neighbors=10)
        rho = spearmanr(D[iu], pairwise_distances(Z)[iu])[0]
        acc = cross_val_score(KNeighborsClassifier(5), Z, ys, cv=5).mean()
        res[nom], Zs[nom] = (tt, T, rho, acc), Z
        print(f"fashion: {nom:<7} tiempo {tt:5.1f} s, confiabilidad {T:.3f}, Spearman distancias {rho:.3f}, "
              f"5-NN en 2D {acc:.3f}")
    print(f"fashion: 5-NN en las 784 variables: {cross_val_score(KNeighborsClassifier(5), Xs, ys, cv=5).mean():.3f}")
    paleta = plt.get_cmap("tab10")
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.4))
    for ax, (nom, Z) in zip(axes.ravel(), Zs.items()):
        for c in range(10):
            ax.scatter(*Z[ys == c].T, s=3, color=paleta(c), alpha=0.7)
        if nom == "t-SNE":
            for c in range(10):
                ax.text(*np.median(Z[ys == c], 0), PRENDAS[c], fontsize=8, fontweight="bold", ha="center",
                        va="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec=paleta(c), alpha=0.8))
        sin_ejes(ax); ax.set_title(nom)
    h = [plt.Line2D([], [], marker="o", ls="", color=paleta(c), label=PRENDAS[c]) for c in range(10)]
    fig.legend(handles=h, loc="lower center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    guardar(fig, "lab_cuatro")
    # perplejidad
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, p in zip(axes, [5, 30, 200]):
        Z = Zs["t-SNE"] if p == 30 else TSNE(2, perplexity=p, random_state=0).fit_transform(X50)
        T = trustworthiness(Xs, Z, n_neighbors=10)
        rho = spearmanr(D[iu], pairwise_distances(Z)[iu])[0]
        print(f"fashion: t-SNE perplejidad {p:>3}: confiabilidad {T:.3f}, Spearman distancias {rho:.3f}")
        for c in range(10):
            ax.scatter(*Z[ys == c].T, s=3, color=paleta(c), alpha=0.7)
        sin_ejes(ax); ax.set_title(f"perplejidad = {p}")
    guardar(fig, "lab_perplejidad")
    # semillas
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6))
    for ax, s in zip(axes, [1, 2]):
        Z = TSNE(2, perplexity=30, init="random", random_state=s).fit_transform(X50)
        T = trustworthiness(Xs, Z, n_neighbors=10)
        acc = cross_val_score(KNeighborsClassifier(5), Z, ys, cv=5).mean()
        print(f"fashion: t-SNE con inicio aleatorio, semilla {s}: confiabilidad {T:.3f}, 5-NN {acc:.3f}")
        for c in range(10):
            ax.scatter(*Z[ys == c].T, s=3, color=paleta(c), alpha=0.7)
        sin_ejes(ax); ax.set_title(f"inicio aleatorio, semilla {s}")
    guardar(fig, "lab_semillas")


if __name__ == "__main__":
    detonador(); geodesica(); shepard_wine(); isomap_vecinos(); colas(); tsne_perplejidad(); riesgos()
    lab_fashion()
