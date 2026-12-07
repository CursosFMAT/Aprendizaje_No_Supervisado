"""Genera las figuras de la presentación de la Sesión 11 (anomalías: enfoques estadísticos y de densidad).

Uso: python3 generar_figuras.py   (requiere numpy, scipy, matplotlib y scikit-learn)
Las figuras se guardan en PDF junto a este script; los números que se citan en las
láminas se imprimen en la consola.

Los conjuntos Thyroid y Cardio de ODDS (http://odds.cs.stonybrook.edu) se descargan de la copia
que publica ADBench en GitHub y se guardan en ~/scikit_learn_data/odds.
"""
import urllib.request
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from scipy.stats import chi2
from sklearn.covariance import EmpiricalCovariance, MinCovDet
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KernelDensity, LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent
CACHE = Path.home() / "scikit_learn_data" / "odds"
URL = "https://github.com/Minqi824/ADBench/raw/main/adbench/datasets/Classical/{}.npz"

MARINO, AZUL, NARANJA, VERDE, ROJO, GRIS = "#1F3864", "#2E75B6", "#E07B22", "#5B9A3C", "#C0392B", "#7F7F7F"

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


def cargar_odds(nombre):
    """nombre: '38_thyroid' o '6_cardio'. Devuelve X (n x d) y y (1 = anomalía)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    archivo = CACHE / f"{nombre}.npz"
    if not archivo.exists():
        urllib.request.urlretrieve(URL.format(nombre), archivo)
    datos = np.load(archivo, allow_pickle=False)
    return datos["X"], datos["y"].astype(int)


def precision_n(y, s):
    """Fracción de anomalías reales entre las n observaciones con mayor puntuación (n = número de anomalías)."""
    n = int(y.sum())
    return y[np.argsort(-s)[:n]].mean()


def elipse(ax, centro, cov, q, **kw):
    """Contorno {x : (x - c)^T cov^{-1} (x - c) = q}."""
    val, vec = np.linalg.eigh(cov)
    ang = np.degrees(np.arctan2(vec[1, 1], vec[0, 1]))
    ax.add_patch(Ellipse(centro, 2 * np.sqrt(q * val[1]), 2 * np.sqrt(q * val[0]), angle=ang, fill=False, **kw))


# ------------------------------------------------------------------
# Teoría
# ------------------------------------------------------------------
def detonador():
    """Estatura y peso simulados: un individuo normal en cada variable y anómalo en conjunto."""
    rng = np.random.default_rng(3)
    n = 300
    cov = np.array([[7.0 ** 2, 0.8 * 7 * 10], [0.8 * 7 * 10, 10.0 ** 2]])
    X = rng.multivariate_normal([170, 70], cov, n)
    o = np.array([184.0, 52.0])                       # alto y ligero
    z = (o - X.mean(0)) / X.std(0)
    d2 = (o - X.mean(0)) @ np.linalg.inv(np.cov(X.T)) @ (o - X.mean(0))
    print(f"detonador: z del punto = {z.round(2)}; Mahalanobis = {np.sqrt(d2):.2f}; "
          f"P(chi2_2 > d^2) = {chi2.sf(d2, 2):.1e}; rango estatura {X[:, 0].min():.0f}-{X[:, 0].max():.0f}, "
          f"peso {X[:, 1].min():.0f}-{X[:, 1].max():.0f}")
    fig = plt.figure(figsize=(6.2, 5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=(4, 1), height_ratios=(1, 4), hspace=0.05, wspace=0.05)
    ax = fig.add_subplot(gs[1, 0])
    axx = fig.add_subplot(gs[0, 0], sharex=ax)
    axy = fig.add_subplot(gs[1, 1], sharey=ax)
    ax.scatter(*X.T, s=10, color=AZUL, alpha=0.6)
    ax.scatter(*o, s=90, color=NARANJA, edgecolor="k", zorder=3)
    ax.annotate("184 cm, 52 kg", o, xytext=(o[0] - 22, o[1] - 12), fontsize=10, color=NARANJA,
                arrowprops=dict(arrowstyle="->", color=NARANJA))
    ax.set_xlabel("Estatura (cm)"); ax.set_ylabel("Peso (kg)")
    axx.hist(X[:, 0], bins=25, color=AZUL, alpha=0.6); axx.axvline(o[0], color=NARANJA, lw=2)
    axy.hist(X[:, 1], bins=25, color=AZUL, alpha=0.6, orientation="horizontal"); axy.axhline(o[1], color=NARANJA, lw=2)
    for a in (axx, axy):
        a.axis("off")
    guardar(fig, "detonador")


def tipos():
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    # puntual
    X = np.r_[rng.normal(0, 1, (150, 2)), [[4.5, 4]]]
    axes[0].scatter(*X[:-1].T, s=10, color=AZUL, alpha=0.6)
    axes[0].scatter(*X[-1], s=70, color=NARANJA, edgecolor="k")
    axes[0].set_title("Puntual"); axes[0].set_xticks([]); axes[0].set_yticks([])
    # contextual: temperatura con estacionalidad
    t = np.arange(365 * 2)
    temp = 26 + 6 * np.sin(2 * np.pi * (t - 100) / 365) + rng.normal(0, 1, t.size)
    i = 365 + 10                                      # enero del segundo año
    temp[i] = 31
    axes[1].plot(t, temp, color=AZUL, lw=0.7)
    axes[1].scatter(t[i], temp[i], s=60, color=NARANJA, edgecolor="k", zorder=3)
    axes[1].axhline(31, color=GRIS, ls=":", lw=1)
    axes[1].set_title("Contextual"); axes[1].set_xlabel("día"); axes[1].set_ylabel("°C")
    # colectiva: señal periódica con un tramo plano
    t2 = np.linspace(0, 20, 1000)
    s = np.sin(2 * np.pi * t2) + 0.08 * rng.standard_normal(t2.size)
    tramo = (t2 > 11) & (t2 < 13)
    s[tramo] = -0.4 + 0.05 * rng.standard_normal(tramo.sum())
    axes[2].plot(t2, s, color=AZUL, lw=0.8)
    axes[2].plot(t2[tramo], s[tramo], color=NARANJA, lw=1.5)
    axes[2].set_title("Colectiva"); axes[2].set_xlabel("tiempo"); axes[2].set_yticks([])
    guardar(fig, "tipos")


def univariado():
    """Enmascaramiento: 20 valores extremos inflan la desviación estándar."""
    rng = np.random.default_rng(1)
    x = np.r_[rng.normal(50, 5, 200), rng.normal(75, 2, 20)]
    out = np.r_[np.zeros(200), np.ones(20)].astype(bool)
    m, s = x.mean(), x.std(ddof=1)
    med = np.median(x); mad = 1.4826 * np.median(np.abs(x - med))
    q1, q3 = np.percentile(x, [25, 75]); iqr = q3 - q1
    z = (x - m) / s
    zr = (x - med) / mad
    reglas = {"|z| > 3": np.abs(z) > 3, "|z robusta| > 3.5": np.abs(zr) > 3.5,
              "fuera de Q1 - 1.5 IQR, Q3 + 1.5 IQR": (x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)}
    print(f"univariado: media {m:.1f} (sin extremos {x[~out].mean():.1f}), desv. {s:.1f} (sin extremos {x[~out].std(ddof=1):.1f}); "
          f"mediana {med:.1f}, MAD escalada {mad:.1f}; Q1 {q1:.1f}, Q3 {q3:.1f}")
    print(f"  z de los extremos: {z[out].min():.2f} a {z[out].max():.2f}")
    for r, f in reglas.items():
        print(f"  {r}: detecta {f[out].sum()} de 20 extremos y marca {f[~out].sum()} normales")
    fig, ax = plt.subplots(figsize=(9, 3.4))
    bins = np.arange(30, 85, 1.5)
    ax.hist([x[~out], x[out]], bins=bins, stacked=True, color=[AZUL, NARANJA], alpha=0.8, label=["normales", "extremos"])
    ax.axvline(m + 3 * s, color=ROJO, lw=2, label=f"media + 3 desv. = {m + 3 * s:.1f}")
    ax.axvline(med + 3.5 * mad, color=VERDE, lw=2, label=f"mediana + 3.5 MAD = {med + 3.5 * mad:.1f}")
    ax.axvline(q3 + 1.5 * iqr, color=MARINO, lw=2, ls="--", label=f"Q3 + 1.5 IQR = {q3 + 1.5 * iqr:.1f}")
    ax.set_xlabel("x"); ax.set_ylabel("frecuencia")
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    guardar(fig, "univariado")


def mahalanobis():
    """Covarianza clásica contra MCD con 10 % de contaminación agrupada."""
    rng = np.random.default_rng(4)
    Xn = rng.multivariate_normal([0, 0], [[1, 0.8], [0.8, 1]], 270)
    Xa = rng.multivariate_normal([2.0, -2.0], 0.05 * np.eye(2), 30)
    X = np.r_[Xn, Xa]
    es = np.r_[np.zeros(270), np.ones(30)].astype(bool)
    q = chi2.ppf(0.975, 2)
    clas = EmpiricalCovariance().fit(X)
    rob = MinCovDet(random_state=0).fit(X)
    for nombre, mod in [("clásica", clas), ("MCD", rob)]:
        d2 = mod.mahalanobis(X)
        print(f"mahalanobis {nombre}: corr. estimada {mod.covariance_[0, 1] / np.sqrt(np.prod(np.diag(mod.covariance_))):.2f}; "
              f"detecta {(d2[es] > q).sum()} de 30 contaminantes; marca {(d2[~es] > q).sum()} de 270 normales")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharex=True, sharey=True)
    for ax, mod, tit, col in [(axes[0], clas, "Media y covarianza clásicas", ROJO),
                              (axes[1], rob, "Determinante de covarianza mínimo (MCD)", VERDE)]:
        d2 = mod.mahalanobis(X)
        marc = d2 > q
        ax.scatter(*X[~marc].T, s=10, color=AZUL, alpha=0.6)
        ax.scatter(*X[marc].T, s=26, color=NARANJA, edgecolor="k", lw=0.5, label="$d^2 > \\chi^2_{2;\\,0.975}$")
        elipse(ax, mod.location_, mod.covariance_, q, color=col, lw=2)
        ax.set_aspect("equal"); ax.set_title(tit); ax.set_xlabel("$x_1$")
        ax.legend(frameon=False, fontsize=9, loc="upper left")
    axes[0].set_ylabel("$x_2$")
    guardar(fig, "mahalanobis")


def densidad():
    rng = np.random.default_rng(2)
    x = np.r_[rng.normal(-2, 0.6, 150), rng.normal(2, 0.9, 150)]
    g = np.linspace(-6, 6, 600)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(x, np.full_like(x, -0.012), "|", color=GRIS, alpha=0.5)
    for h, c in [(0.1, NARANJA), (0.4, AZUL), (2.0, VERDE)]:
        kde = KernelDensity(bandwidth=h).fit(x[:, None])
        ax.plot(g, np.exp(kde.score_samples(g[:, None])), color=c, lw=2, label=f"$h = {h}$")
    cv = GridSearchCV(KernelDensity(), {"bandwidth": np.logspace(-1.5, 0.5, 30)}, cv=5).fit(x[:, None])
    print(f"densidad: ancho de banda elegido por verosimilitud en validación cruzada = {cv.best_params_['bandwidth']:.2f}")
    ax.set_title("Kernel gaussiano con tres anchos de banda"); ax.set_xlabel("x"); ax.set_ylabel("$\\hat p(x)$")
    ax.legend(frameon=False)
    guardar(fig, "kde")
    # GMM en 2D
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    X = np.r_[rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], 250),
              rng.multivariate_normal([4, 3], [[0.5, 0], [0, 0.5]], 150)]
    A = np.array([[-2.5, 3.5], [2.0, 1.5], [6.5, 0.0]])
    gmm = GaussianMixture(2, random_state=0).fit(X)
    u = np.linspace(-4.5, 7.5, 200); v = np.linspace(-3.5, 6, 200)
    U, V = np.meshgrid(u, v)
    L = gmm.score_samples(np.c_[U.ravel(), V.ravel()]).reshape(U.shape)
    umbral = np.percentile(gmm.score_samples(X), 2)
    ax.contourf(U, V, L, levels=np.linspace(-14, L.max(), 12), cmap="Blues")
    ax.contour(U, V, L, levels=[umbral], colors=ROJO, linewidths=2)
    ax.scatter(*X.T, s=6, color=MARINO, alpha=0.5)
    ax.scatter(*A.T, s=70, color=NARANJA, edgecolor="k", zorder=3)
    print(f"densidad: log p de los tres puntos {gmm.score_samples(A).round(1)}; umbral (percentil 2) {umbral:.1f}")
    ax.set_title("GMM: $\\log \\hat p(\\mathbf{x})$ y umbral (percentil 2)")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect("equal")
    guardar(fig, "gmm")


def lof():
    """Un grupo denso y uno disperso; o1 está cerca del denso pero fuera de él."""
    rng = np.random.default_rng(5)
    densa = rng.normal([0, 0], 0.3, (150, 2))
    dispersa = rng.normal([7, 6], 1.8, (100, 2))
    o1 = np.array([[1.6, 1.4]])
    X = np.r_[densa, dispersa, o1]
    s_kde = -KernelDensity(bandwidth=0.8).fit(X).score_samples(X)
    s_maha = MinCovDet(random_state=0).fit(X).mahalanobis(X)
    m = LocalOutlierFactor(n_neighbors=20).fit(X)
    s_lof = -m.negative_outlier_factor_
    rango = {n: int((s > s[-1]).sum()) + 1 for n, s in [("KDE", s_kde), ("Mahalanobis MCD", s_maha), ("LOF", s_lof)]}
    print(f"lof: lugar de o1 en el orden de cada puntuación (1 = más anómalo, n = {len(X)}): {rango}; LOF(o1) = {s_lof[-1]:.2f}")
    print(f"lof: mediana del LOF en el grupo disperso = {np.median(s_lof[150:250]):.2f}, en el denso = {np.median(s_lof[:150]):.2f}")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True, sharey=True)
    for ax, s, tit in [(axes[0], s_kde, f"Densidad (KDE): $o_1$ queda en el lugar {rango['KDE']}"),
                       (axes[1], s_lof, f"LOF ($k = 20$): $o_1$ queda en el lugar {rango['LOF']}")]:
        r = s.argsort().argsort() / (len(s) - 1)                # rango normalizado para colorear
        sc = ax.scatter(*X.T, c=r, cmap="YlOrRd", s=16, edgecolor="k", lw=0.2)
        ax.annotate("$o_1$", X[-1], xytext=(X[-1, 0] - 2.5, X[-1, 1] + 2.5), fontsize=12,
                    arrowprops=dict(arrowstyle="->", color="k"))
        ax.set_title(tit, fontsize=11); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(sc, ax=axes, shrink=0.8)
    cb.set_label("puntuación como percentil (1 = más anómalo)")
    guardar(fig, "lof")


# ------------------------------------------------------------------
# Laboratorio
# ------------------------------------------------------------------
def puntuaciones(X):
    """Puntuaciones de anomalía (mayor = más anómalo) de los detectores del laboratorio."""
    Xs = StandardScaler().fit_transform(X)
    med = np.median(X, axis=0)
    mad = 1.4826 * np.median(np.abs(X - med), axis=0)
    q1, q3 = np.percentile(X, [25, 75], axis=0)
    iqr = q3 - q1
    # si más de la mitad de los valores son iguales, MAD = IQR = 0: se usa la desviación absoluta media
    respaldo = 1.2533 * np.mean(np.abs(X - med), axis=0)
    mad = np.where(mad > 0, mad, respaldo)
    iqr = np.where(iqr > 0, iqr, respaldo)
    bw = GridSearchCV(KernelDensity(), {"bandwidth": np.logspace(-1.5, 0.5, 15)}, cv=5).fit(Xs).best_params_["bandwidth"]
    bics = [GaussianMixture(k, random_state=0, n_init=3).fit(Xs).bic(Xs) for k in range(1, 9)]
    k_gmm = int(np.argmin(bics)) + 1
    S = {
        "z máxima": np.abs(Xs).max(axis=1),
        "z robusta máxima": np.abs((X - med) / mad).max(axis=1),
        "IQR": np.maximum((q1 - X) / iqr, (X - q3) / iqr).max(axis=1),
        "Mahalanobis clásica": EmpiricalCovariance().fit(Xs).mahalanobis(Xs),
        "Mahalanobis MCD": MinCovDet(random_state=0).fit(Xs).mahalanobis(Xs),
        "KDE": -KernelDensity(bandwidth=bw).fit(Xs).score_samples(Xs),
        "GMM": -GaussianMixture(k_gmm, random_state=0, n_init=3).fit(Xs).score_samples(Xs),
        "LOF (k = 20)": -LocalOutlierFactor(n_neighbors=20).fit(Xs).negative_outlier_factor_,
    }
    return S, bw, k_gmm


def lab_tabla():
    for nombre in ["38_thyroid", "6_cardio"]:
        X, y = cargar_odds(nombre)
        S, bw, k_gmm = puntuaciones(X)
        print(f"lab {nombre}: {X.shape}, anomalías {y.sum()} ({100 * y.mean():.1f} %), "
              f"duplicados {len(X) - len(np.unique(X, axis=0))}; ancho de banda KDE {bw:.3f}; k GMM (BIC) {k_gmm}")
        for m, s in S.items():
            print(f"  {m:20s} ROC-AUC {roc_auc_score(y, s):.3f}  AP {average_precision_score(y, s):.3f}  "
                  f"P@n {precision_n(y, s):.3f}")


def lab_univariado():
    X, y = cargar_odds("38_thyroid")
    x = X[:, 1]
    an = y == 1
    m, s = x.mean(), x.std()
    med = np.median(x); mad = 1.4826 * np.median(np.abs(x - med))
    q1, q3 = np.percentile(x, [25, 75]); iqr = q3 - q1
    reglas = {"z": m + 3 * s, "z robusta": med + 3.5 * mad, "IQR": q3 + 1.5 * iqr}
    print(f"lab univariado (Thyroid, variable 2): media {m:.4f}, desv. {s:.4f}, mediana {med:.4f}, MAD {mad:.4f}, "
          f"Q1 {q1:.4f}, Q3 {q3:.4f}")
    for r, c in reglas.items():
        f = x > c
        print(f"  {r}: corte {c:.4f}; marca {f.sum()} ({f[an].sum()} anomalías de {an.sum()}, {f[~an].sum()} normales)")
    fig, ax = plt.subplots(figsize=(9, 3.4))
    bins = np.linspace(0, 0.12, 61)
    ax.hist([np.clip(x[~an], 0, 0.12), np.clip(x[an], 0, 0.12)], bins=bins, stacked=True, color=[AZUL, NARANJA],
            label=["normales", "anomalías (etiqueta)"])
    ax.set_yscale("log")
    for (r, c), col, ls in zip(reglas.items(), [ROJO, VERDE, MARINO], ["-", "-", "--"]):
        ax.axvline(c, color=col, lw=2, ls=ls, label=f"corte {r}: {c:.3f}")
    ax.set_xlabel("variable 2 (escalada a [0, 1]; valores > 0.12 en la última barra)")
    ax.set_ylabel("frecuencia (escala log)")
    ax.legend(frameon=False, fontsize=9)
    guardar(fig, "lab_univariado")


def lab_ddplot():
    X, y = cargar_odds("38_thyroid")
    Xs = StandardScaler().fit_transform(X)
    dc = np.sqrt(EmpiricalCovariance().fit(Xs).mahalanobis(Xs))
    dr = np.sqrt(MinCovDet(random_state=0).fit(Xs).mahalanobis(Xs))
    c = np.sqrt(chi2.ppf(0.975, X.shape[1]))
    an = y == 1
    for nombre, d in [("clásica", dc), ("MCD", dr)]:
        f = d > c
        print(f"lab DD (Thyroid): distancia {nombre} > {c:.2f}: {f.sum()} marcados ({f[an].sum()} anomalías, {f[~an].sum()} normales)")
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.scatter(dc[~an], dr[~an], s=8, color=AZUL, alpha=0.4, label="normales")
    ax.scatter(dc[an], dr[an], s=16, color=NARANJA, edgecolor="k", lw=0.3, label="anomalías (etiqueta)")
    ax.axvline(c, color=GRIS, ls="--"); ax.axhline(c, color=GRIS, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("distancia de Mahalanobis clásica"); ax.set_ylabel("distancia robusta (MCD)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    guardar(fig, "lab_ddplot")


def lab_sensibilidad():
    datos = {n: cargar_odds(n) for n in ["38_thyroid", "6_cardio"]}
    ks = [5, 10, 20, 35, 50, 75, 100, 150, 200]
    hs = np.logspace(-1.3, 0.5, 10)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for (nombre, (X, y)), col, etiqueta in zip(datos.items(), [AZUL, NARANJA], ["Thyroid", "Cardio"]):
        Xs = StandardScaler().fit_transform(X)
        ap_k = [average_precision_score(y, -LocalOutlierFactor(n_neighbors=k).fit(Xs).negative_outlier_factor_) for k in ks]
        ap_h = [average_precision_score(y, -KernelDensity(bandwidth=h).fit(Xs).score_samples(Xs)) for h in hs]
        print(f"lab sensibilidad {etiqueta}: AP de LOF por k {dict(zip(ks, np.round(ap_k, 3)))}")
        print(f"  AP de KDE por h {dict(zip(hs.round(2), np.round(ap_h, 3)))}; prevalencia {y.mean():.3f}")
        axes[0].plot(ks, ap_k, "o-", color=col, label=etiqueta)
        axes[1].plot(hs, ap_h, "o-", color=col, label=etiqueta)
        for ax in axes:
            ax.axhline(y.mean(), color=col, ls=":", lw=1)
    axes[0].set_xlabel("número de vecinos $k$"); axes[0].set_ylabel("precisión promedio (AP)")
    axes[0].set_title("LOF")
    axes[1].set_xscale("log"); axes[1].set_xlabel("ancho de banda $h$ (datos estandarizados)")
    axes[1].set_title("KDE")
    axes[0].legend(frameon=False)
    guardar(fig, "lab_sensibilidad")


if __name__ == "__main__":
    detonador()
    tipos()
    univariado()
    mahalanobis()
    densidad()
    lof()
    lab_tabla()
    lab_univariado()
    lab_ddplot()
    lab_sensibilidad()
