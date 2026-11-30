"""Genera las figuras de la presentación de la Sesión 8 (PCA en la práctica y PCA con kernel).

Uso: python3 generar_figuras.py   (requiere numpy, matplotlib y scikit-learn)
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
from sklearn.datasets import get_data_home, load_digits, load_wine, make_circles
from sklearn.decomposition import PCA, IncrementalPCA, KernelPCA
from sklearn.linear_model import LogisticRegression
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
PRENDAS = ["camiseta", "pantalón", "suéter", "vestido", "abrigo", "sandalia", "camisa", "tenis", "bolso", "botín"]


def guardar(fig, nombre):
    fig.savefig(OUT / f"{nombre}.pdf")
    plt.close(fig)
    print("ok", nombre)


def fijar_signo(pca):
    """Convención de la Sesión 7: en cada componente, la carga de mayor valor absoluto es positiva."""
    V = pca.components_
    signo = np.sign(V[np.arange(len(V)), np.abs(V).argmax(1)])
    pca.components_ = V * signo[:, None]
    return pca


def cargar_fashion():
    """Fashion-MNIST (70 000 x 784, valores en [0, 1]) desde el repositorio de Zalando Research."""
    carpeta = Path(get_data_home()) / "fashion_mnist"
    carpeta.mkdir(parents=True, exist_ok=True)
    url = "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/"
    partes = []
    for pre in ["train", "t10k"]:
        arch = {}
        for tipo, desp in [("images-idx3", 16), ("labels-idx1", 8)]:
            f = carpeta / f"{pre}-{tipo}-ubyte.gz"
            if not f.exists():
                urllib.request.urlretrieve(url + f.name, f)
            with gzip.open(f) as g:
                arch[tipo] = np.frombuffer(g.read(), np.uint8, offset=desp)
        partes.append((arch["images-idx3"].reshape(-1, 784), arch["labels-idx1"]))
    X = np.vstack([p[0] for p in partes]).astype(np.float64) / 255
    y = np.concatenate([p[1] for p in partes])
    return X, y


def imagenes(ax_fila, imgs, lado, titulos=None, cmap="gray_r"):
    for j, (ax, im) in enumerate(zip(ax_fila, imgs)):
        ax.imshow(im.reshape(lado, lado), cmap=cmap)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if titulos is not None:
            ax.set_title(titulos[j], fontsize=10)


# ------------------------------------------------------------------
# Varianza explicada y elección de componentes
# ------------------------------------------------------------------
def detonador():
    d = load_digits()
    X = d.data
    idx = [0, 4, 7]                             # un 0, un 4 y un 7
    ks = [2, 5, 10, 20, 29]
    fig, axes = plt.subplots(len(idx), len(ks) + 1, figsize=(7.2, 3.9))
    for f, i in enumerate(idx):
        fila = [X[i]]
        for k in ks:
            p = PCA(k).fit(X)
            fila.append(p.inverse_transform(p.transform(X[i:i + 1]))[0])
        imagenes(axes[f], fila, 8, ["original"] + [f"k = {k}" for k in ks] if f == 0 else None)
    fig.suptitle("Dígitos de 8 x 8 = 64 píxeles reconstruidos con k componentes",
                 color=MARINO, fontweight="bold", fontsize=12)
    guardar(fig, "detonador")
    c = np.cumsum(PCA().fit(X).explained_variance_ratio_)
    print("dígitos: varianza acumulada con k =", ks, ":", c[np.array(ks) - 1].round(3))


def analisis_paralelo(X, B=200, q=95, semilla=0):
    """Percentil q de los eigenvalores de datos aleatorios del mismo tamaño (estandarizados)."""
    rng = np.random.default_rng(semilla)
    n, d = X.shape
    sim = [PCA().fit(StandardScaler().fit_transform(rng.standard_normal((n, d)))).explained_variance_
           for _ in range(B)]
    return np.percentile(sim, q, axis=0)


def sedimentacion_wine():
    X = StandardScaler().fit_transform(load_wine().data)
    p = PCA().fit(X)
    lam = p.explained_variance_
    c = np.cumsum(p.explained_variance_ratio_)
    q95 = analisis_paralelo(X)
    k_par = int(np.argmax(lam < q95))
    print("wine: eigenvalores", lam.round(2))
    print("wine: Kaiser (lambda > 1):", (lam > 1).sum(), "| análisis paralelo:", k_par,
          "| percentil 95 aleatorio", q95[:5].round(2))
    for t in [0.8, 0.9, 0.95]:
        print(f"wine: {t:.0%} de varianza con k =", np.searchsorted(c, t) + 1)
    k = np.arange(1, len(lam) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"wspace": 0.3})
    ax = axes[0]
    ax.plot(k, lam, "o-", color=AZUL, lw=2, label="eigenvalores de Wine")
    ax.plot(k, q95, "s--", color=NARANJA, lw=1.5, ms=5, label="datos aleatorios (percentil 95)")
    ax.axhline(1, color=GRIS, ls=":", lw=1.2)
    ax.text(13, 1.05, "Kaiser: $\\lambda = 1$", color=GRIS, ha="right", va="bottom", fontsize=9)
    ax.set_xticks(k); ax.set_xlabel("componente"); ax.set_ylabel("eigenvalor $\\lambda_j$")
    ax.set_title("Gráfico de sedimentación"); ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    ax.bar(k, p.explained_variance_ratio_, color=AZUL, alpha=0.5, label="por componente")
    ax.plot(k, c, "o-", color=MARINO, lw=2, label="acumulada")
    for t, col in [(0.8, VERDE), (0.9, NARANJA)]:
        kt = np.searchsorted(c, t) + 1
        ax.axhline(t, color=col, ls="--", lw=1)
        ax.text(0.6, t + 0.01, f"{t:.0%}: k = {kt}".replace("%", " %"), color=col, fontsize=9, va="bottom")
    ax.set_xticks(k); ax.set_ylim(0, 1.05); ax.set_xlabel("componente")
    ax.set_ylabel("proporción de varianza"); ax.set_title("Varianza explicada")
    ax.legend(frameon=False, fontsize=9, loc="center right")
    guardar(fig, "sedimentacion_wine")


# ------------------------------------------------------------------
# Cargas y biplots
# ------------------------------------------------------------------
def cargas_wine():
    w = load_wine()
    X = StandardScaler().fit_transform(w.data)
    p = fijar_signo(PCA().fit(X))
    L = p.components_.T * np.sqrt(p.explained_variance_)       # correlaciones variable-componente
    # comprobar que la carga es la correlación
    Z = p.transform(X)
    r = np.array([np.corrcoef(X[:, j], Z[:, 0])[0, 1] for j in range(13)])
    n = len(X)
    print("wine: máx |carga - correlación| en la PC1 =", np.abs(L[:, 0] * np.sqrt((n - 1) / n) - r).max().round(4),
          "(la diferencia es el factor (n-1)/n de StandardScaler)")
    h2 = (L[:, :2] ** 2).sum(1)
    print("wine: cargas (correlaciones) en PC1, PC2 y comunalidad con 2 componentes")
    for j in np.argsort(-np.abs(L[:, 0])):
        print(f"   {NOMBRES[j]:<18} {L[j, 0]:6.2f} {L[j, 1]:6.2f}   h2 = {h2[j]:.2f}")
    return p, L


def biplot_wine():
    w = load_wine()
    X = StandardScaler().fit_transform(w.data)
    p = fijar_signo(PCA().fit(X))
    Z = p.transform(X)[:, :2]
    L = (p.components_.T * np.sqrt(p.explained_variance_))[:, :2]
    r = p.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(6.6, 4.9))
    esc = np.abs(Z).max() / 1.1                  # escala común de las flechas (cargas <= 1)
    for c in range(3):
        ax.scatter(*(Z[w.target == c] / esc).T, s=10, color=COLOR_CULTIVAR[c], alpha=0.55,
                   label=f"cultivar {c}")
    # posición de cada rótulo (manual donde las flechas están juntas) y alineación horizontal
    pos = {"flavonoides": (0.97, -0.06, "left"), "fenoles tot.": (0.92, 0.17, "left"),
           "proantocianinas": (0.73, 0.05, "left"), "OD280/OD315": (0.86, -0.28, "left"),
           "tono": (0.69, -0.47, "left"), "fenoles no flav.": (-0.69, 0.08, "right"),
           "alcal. ceniza": (-0.56, -0.08, "right"), "ác. málico": (-0.57, 0.39, "right")}
    for j, nombre in enumerate(NOMBRES):
        ax.annotate("", xy=L[j], xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=MARINO, lw=1.3))
        x, y_, ha = pos.get(nombre, (L[j, 0] * 1.12, L[j, 1] * 1.12, "center"))
        ax.text(x, y_, nombre, color=MARINO, fontsize=8.5, ha=ha, va="center",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.75))
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color=GRIS, lw=0.8, ls=":")
    ax.axhline(0, color=GRIS, lw=0.5); ax.axvline(0, color=GRIS, lw=0.5)
    ax.set_aspect("equal"); ax.set_xlim(-1.5, 1.6); ax.set_ylim(-1.15, 1.15)
    ax.set_xlabel(f"componente 1 ({100 * r[0]:.0f} %)"); ax.set_ylabel(f"componente 2 ({100 * r[1]:.0f} %)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title("Biplot de Wine: vinos (puntos) y variables (flechas)")
    guardar(fig, "biplot_wine")


# ------------------------------------------------------------------
# PCA con kernel
# ------------------------------------------------------------------
def kpca_circulos():
    X, y = make_circles(400, factor=0.3, noise=0.05, random_state=0)
    col = np.where(y == 1, NARANJA, AZUL)
    paneles = [("Datos originales", X)]
    Zl = PCA(2).fit_transform(X)
    paneles.append(("PCA lineal", Zl))

    def exactitud(Z):           # ¿un umbral sobre la 1.a componente separa los círculos?
        return LogisticRegression().fit(Z[:, :1], y).score(Z[:, :1], y)

    print(f"círculos: PCA lineal, separación con la 1.ª componente {exactitud(Zl):.2f}")
    for g in [0.1, 1, 2, 5, 10, 50]:
        Z = KernelPCA(2, kernel="rbf", gamma=g).fit_transform(X)
        print(f"círculos: kernel RBF gamma = {g:>4}: separación con la 1.ª componente {exactitud(Z):.2f}")
        if g in (5, 50):
            paneles.append((f"PCA con kernel RBF, $\\gamma = {g}$", Z))
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.1))
    for ax, (t, Z) in zip(axes, paneles):
        ax.scatter(*Z.T, s=7, c=col)
        ax.set_title(t, fontsize=10.5); ax.set_xticks([]); ax.set_yticks([])
    for ax in axes[1:]:
        ax.set_xlabel("componente 1")
    axes[1].set_ylabel("componente 2")
    axes[0].set_aspect("equal")
    guardar(fig, "kpca_circulos")


# ------------------------------------------------------------------
# PCA para datos grandes
# ------------------------------------------------------------------
def tiempos():
    rng = np.random.default_rng(0)
    n, ds, k = 20000, [250, 500, 1000, 2000, 4000], 30
    tf, tr = [], []
    for d in ds:
        X = rng.standard_normal((n, k)) @ rng.standard_normal((k, d)) + 0.5 * rng.standard_normal((n, d))
        t = time.perf_counter(); PCA(svd_solver="full").fit(X); tf.append(time.perf_counter() - t)
        t = time.perf_counter(); PCA(k, svd_solver="randomized", random_state=0).fit(X)
        tr.append(time.perf_counter() - t)
        print(f"tiempos: n = {n}, d = {d:>4}: SVD completa {tf[-1]:6.2f} s, aleatorizada (k = {k}) "
              f"{tr[-1]:5.2f} s, cociente {tf[-1] / tr[-1]:4.1f}")
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(ds, tf, "o-", color=ROJO, lw=2, label="SVD completa")
    ax.plot(ds, tr, "s-", color=AZUL, lw=2, label=f"SVD aleatorizada (k = {k})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(ds); ax.set_xticklabels(ds); ax.minorticks_off()
    ax.set_xlabel("número de variables d  (n = 20 000)"); ax.set_ylabel("tiempo (s)")
    ax.legend(frameon=False, fontsize=9); ax.set_title("Tiempo de ajuste de PCA")
    guardar(fig, "tiempos")


# ------------------------------------------------------------------
# Laboratorio
# ------------------------------------------------------------------
def lab_digitos():
    d = load_digits()
    X, y = d.data, d.target
    p = PCA().fit(X)
    c = np.cumsum(p.explained_variance_ratio_)
    k90, k95 = np.searchsorted(c, 0.9) + 1, np.searchsorted(c, 0.95) + 1
    print(f"dígitos: {X.shape}, varianza de las 2 primeras {c[1]:.3f}, 90 % con k = {k90}, 95 % con k = {k95}, "
          f"PCA(0.95) -> {PCA(0.95).fit(X).n_components_}")
    print("dígitos: píxeles con varianza cero:", int((X.var(0) == 0).sum()))
    # varianza acumulada
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    k = np.arange(1, 65)
    ax.plot(k, c, color=MARINO, lw=2)
    for t, kt, col in [(0.9, k90, VERDE), (0.95, k95, NARANJA)]:
        ax.plot([0, kt, kt], [t, t, 0], color=col, ls="--", lw=1)
        ax.text(62, 0.45 - 0.1 * (t == 0.95), f"{t:.0%} de la varianza: k = {kt}".replace("%", " %"),
                color=col, fontsize=10, ha="right", bbox=dict(fc="white", ec="none", pad=1))
    ax.set_xlim(0, 64); ax.set_ylim(0, 1.02)
    ax.set_xlabel("componentes k"); ax.set_ylabel("varianza acumulada")
    ax.set_title("Dígitos: varianza explicada")
    guardar(fig, "lab_digitos_varianza")
    # media, eigendígitos y proyección
    fig = plt.figure(figsize=(11, 3.6))
    gs = fig.add_gridspec(2, 7, width_ratios=[1, 1, 1, 1, 1, 0.6, 4.2], wspace=0.15, hspace=0.35)
    ims = [p.mean_] + list(p.components_[:9])
    tit = ["media"] + [f"comp. {j + 1}" for j in range(9)]
    for j in range(10):
        ax = fig.add_subplot(gs[j // 5, j % 5])
        lim = None if j == 0 else np.abs(ims[j]).max()
        ax.imshow(ims[j].reshape(8, 8), cmap="gray_r" if j == 0 else "RdBu_r",
                  vmin=None if j == 0 else -lim, vmax=lim)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(tit[j], fontsize=9)
    ax = fig.add_subplot(gs[:, 6])
    Z = p.transform(X)[:, :2]
    paleta = plt.get_cmap("tab10")
    for dig in range(10):
        ax.scatter(*Z[y == dig].T, s=5, color=paleta(dig), alpha=0.6)
        ax.text(*np.median(Z[y == dig], 0), str(dig), fontsize=13, fontweight="bold", ha="center",
                va="center", color="black",
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=paleta(dig), alpha=0.85))
    ax.set_xlabel("componente 1"); ax.set_ylabel("componente 2")
    ax.set_title(f"Proyección en 2D ({100 * c[1]:.0f} % de la varianza)")
    guardar(fig, "lab_digitos_componentes")


def lab_fashion():
    X, y = cargar_fashion()
    print(f"fashion: {X.shape}, {X.nbytes / 1e6:.0f} MB en float64, {np.bincount(y).min()} imágenes por clase")
    t = time.perf_counter(); pf = PCA(svd_solver="full").fit(X); tf = time.perf_counter() - t
    c = np.cumsum(pf.explained_variance_ratio_)
    ks = {q: np.searchsorted(c, q) + 1 for q in [0.5, 0.8, 0.9, 0.95, 0.99]}
    print(f"fashion: SVD completa {tf:.1f} s; varianza PC1 {pf.explained_variance_ratio_[0]:.3f}, "
          f"PC1+PC2 {c[1]:.3f}; k por umbral {ks}")
    k = 50
    t = time.perf_counter(); pr = PCA(k, svd_solver="randomized", random_state=0).fit(X)
    tr = time.perf_counter() - t
    cos_r = np.abs((pr.components_ * pf.components_[:k]).sum(1))
    err_r = np.abs(pr.explained_variance_ - pf.explained_variance_[:k]) / pf.explained_variance_[:k]
    print(f"fashion: aleatorizada k = {k}: {tr:.2f} s, varianza {pr.explained_variance_ratio_.sum():.4f} "
          f"(exacta {c[k - 1]:.4f}), error relativo máx. de eigenvalores {err_r.max():.4f}, "
          f"min |cos| {cos_r.min():.4f}, |cos| comps 1-40 >= {cos_r[:40].min():.4f}")
    t = time.perf_counter()
    ip = IncrementalPCA(k)
    for ini in range(0, len(X), 5000):
        ip.partial_fit(X[ini:ini + 5000])
    ti = time.perf_counter() - t
    cos_i = np.abs((ip.components_ * pf.components_[:k]).sum(1))
    print(f"fashion: incremental k = {k}, lotes de 5000: {ti:.1f} s, varianza {ip.explained_variance_ratio_.sum():.4f}, "
          f"|cos| comps 1-30 >= {cos_i[:30].min():.4f}, comp 50 {cos_i[-1]:.4f}")
    # subespacio: ángulos principales entre los subespacios de 50 dimensiones
    s_r = np.linalg.svd(pr.components_ @ pf.components_[:k].T, compute_uv=False)
    s_i = np.linalg.svd(ip.components_ @ pf.components_[:k].T, compute_uv=False)
    print(f"fashion: coseno mínimo entre subespacios de 50 dim.: aleatorizada {s_r.min():.4f}, incremental {s_i.min():.4f}")
    lam = pf.explained_variance_
    print("fashion: eigenvalores 48-51", lam[47:51].round(3))
    # varianza acumulada
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    kk = np.arange(1, 785)
    ax.plot(kk, c, color=MARINO, lw=2)
    for q, col in [(0.8, AZUL), (0.9, VERDE), (0.95, NARANJA)]:
        ax.plot([1, ks[q], ks[q]], [q, q, 0], color=col, ls="--", lw=1)
        ax.text(700, {0.8: 0.45, 0.9: 0.35, 0.95: 0.25}[q], f"{q:.0%} de la varianza: k = {ks[q]}".replace("%", " %"),
                color=col, fontsize=10, ha="right", bbox=dict(fc="white", ec="none", pad=1))
    ax.set_xscale("log"); ax.set_xlim(1, 784); ax.set_ylim(0, 1.02)
    ax.set_xlabel("componentes k (escala log)"); ax.set_ylabel("varianza acumulada")
    ax.set_title("Fashion-MNIST: varianza explicada")
    guardar(fig, "lab_fashion_varianza")
    # media y componentes
    fig, axes = plt.subplots(1, 7, figsize=(10, 1.9))
    ims = [pf.mean_] + list(pf.components_[:6])
    for j, ax in enumerate(axes):
        lim = np.abs(ims[j]).max()
        ax.imshow(ims[j].reshape(28, 28), cmap="gray_r" if j == 0 else "RdBu_r",
                  vmin=None if j == 0 else -lim, vmax=None if j == 0 else lim)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title("media" if j == 0 else f"comp. {j}", fontsize=10)
    guardar(fig, "lab_fashion_componentes")
    # reconstrucciones
    ejemplos = [int(np.flatnonzero(y == c_)[0]) for c_ in [0, 1, 5, 8, 9]]
    lista_k = [10, 50, ks[0.9], ks[0.95]]
    fig, axes = plt.subplots(len(ejemplos), len(lista_k) + 1, figsize=(6.2, 6.0))
    Xc = X[ejemplos] - pf.mean_
    for f, i in enumerate(ejemplos):
        fila = [X[i]]
        for kk_ in lista_k:
            V = pf.components_[:kk_]
            fila.append(pf.mean_ + Xc[f] @ V.T @ V)
        imagenes(axes[f], fila, 28, ["original"] + [f"k = {q}" for q in lista_k] if f == 0 else None)
        axes[f, 0].set_ylabel(PRENDAS[y[i]], fontsize=9, rotation=0, ha="right", va="center")
    guardar(fig, "lab_fashion_reconstruccion")
    for kk_ in lista_k:
        V = pf.components_[:kk_]
        R = (X - pf.mean_) @ V.T @ V
        err = (((X - pf.mean_) - R) ** 2).sum() / ((X - pf.mean_) ** 2).sum()
        almac = (len(X) * kk_ + kk_ * 784 + 784) / X.size
        print(f"fashion: k = {kk_:>3}: error relativo {err:.3f}, almacenamiento {almac:.3f} del original")
    # proyección en 2D de una muestra
    rng = np.random.default_rng(0)
    m = rng.choice(len(X), 5000, replace=False)
    Z = pf.transform(X[m])[:, :2]
    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    paleta = plt.get_cmap("tab10")
    for c_ in range(10):
        ax.scatter(*Z[y[m] == c_].T, s=4, color=paleta(c_), alpha=0.5)
        cx, cy = np.median(Z[y[m] == c_], 0) + {2: (0, 0.9), 4: (0, -0.9)}.get(c_, (0, 0))
        ax.text(cx, cy, PRENDAS[c_], fontsize=9, fontweight="bold", ha="center",
                va="center", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=paleta(c_), alpha=0.85))
    ax.set_xlabel("componente 1"); ax.set_ylabel("componente 2")
    ax.set_title(f"Fashion-MNIST en 2D ({100 * c[1]:.0f} % de la varianza)")
    guardar(fig, "lab_fashion_2d")


if __name__ == "__main__":
    detonador(); sedimentacion_wine(); cargas_wine(); biplot_wine(); kpca_circulos(); tiempos()
    lab_digitos(); lab_fashion()
