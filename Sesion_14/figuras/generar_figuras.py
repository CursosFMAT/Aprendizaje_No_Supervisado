"""Genera las figuras de la presentación de la Sesión 14 (flujo integrador y cierre del curso).

Uso: python3 generar_figuras.py [nombre ...]   (requiere numpy, pandas, matplotlib y scikit-learn)
Sin argumentos genera todas las figuras. Se guardan en PDF junto a este script; los números
que se citan en las láminas se imprimen en la consola.

Datos:
  * Cardio (ODDS, http://odds.cs.stonybrook.edu), de la copia que publica ADBench en GitHub;
    se guarda en ~/scikit_learn_data/odds (el mismo archivo que en la Sesión 11).
  * Adult (censo de EE. UU. de 1994), de OpenML con fetch_openml("adult", version=2).
"""
import sys
import urllib.request
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.covariance import EmpiricalCovariance
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KernelDensity, LocalOutlierFactor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
    CACHE.mkdir(parents=True, exist_ok=True)
    archivo = CACHE / f"{nombre}.npz"
    if not archivo.exists():
        urllib.request.urlretrieve(URL.format(nombre), archivo)
    datos = np.load(archivo, allow_pickle=False)
    return datos["X"], datos["y"].astype(int)


def precision_n(y, s):
    n = int(y.sum())
    return y[np.argsort(-s)[:n]].mean()


def metricas(y, s):
    return roc_auc_score(y, s), average_precision_score(y, s), precision_n(y, s)


# ------------------------------------------------------------------
# Teoría
# ------------------------------------------------------------------
def escala():
    """k-medias con y sin estandarizar: edad (años) e ingreso mensual (pesos)."""
    rng = np.random.default_rng(1)
    n = 200
    edad = np.r_[rng.normal(28, 4, n), rng.normal(55, 5, n)]
    ingreso = rng.normal(18000, 6000, 2 * n)
    grupo = np.r_[np.zeros(n), np.ones(n)]
    X = np.c_[edad, ingreso]
    sin = KMeans(2, n_init=10, random_state=0).fit_predict(X)
    con = KMeans(2, n_init=10, random_state=0).fit_predict(StandardScaler().fit_transform(X))
    ari_sin, ari_con = adjusted_rand_score(grupo, sin), adjusted_rand_score(grupo, con)
    print(f"escala: ARI sin estandarizar {ari_sin:.2f}, estandarizando {ari_con:.2f}")
    fig, ejes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, et, tit in zip(ejes, [sin, con], [f"Sin estandarizar (ARI = {ari_sin:.2f})",
                                              f"Estandarizando (ARI = {ari_con:.2f})"]):
        ax.scatter(edad, ingreso / 1000, c=np.where(et == et[0], AZUL, NARANJA), s=12, alpha=0.75)
        ax.set_title(tit)
        ax.set_xlabel("edad (años)")
    ejes[0].set_ylabel("ingreso mensual (miles de pesos)")
    fig.tight_layout()
    guardar(fig, "escala")


def pca_anomalia():
    """Una anomalía que rompe la correlación queda oculta en la primera componente."""
    rng = np.random.default_rng(3)
    X = rng.multivariate_normal([0, 0], [[1, 0.95], [0.95, 1]], 300)
    a = np.array([[1.2, -1.2]])
    Xa = np.r_[X, a]
    pca = PCA(2).fit(Xa)
    Z = pca.transform(Xa)
    rango = lambda v: int((np.abs(v) >= np.abs(v[-1])).sum())
    print(f"pca_anomalia: varianza explicada {pca.explained_variance_ratio_.round(3)}; "
          f"lugar de la anomalía por |CP1| {rango(Z[:, 0])} y por |CP2| {rango(Z[:, 1])} de {len(Z)}")
    fig, ejes = plt.subplots(1, 3, figsize=(11, 3.4), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    ax = ejes[0]
    ax.scatter(X[:, 0], X[:, 1], s=9, color=AZUL, alpha=0.6)
    ax.scatter(*a.T, s=70, color=ROJO, marker="*", zorder=3)
    for v, nom in zip(pca.components_, ["CP1", "CP2"]):
        v = v if v[1] > 0 else -v                     # ambas flechas hacia arriba
        ax.annotate("", xy=2.2 * v, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=MARINO, lw=1.8))
        ax.text(*(2.45 * v), nom, color=MARINO, ha="center", va="center", fontweight="bold")
    ax.set_aspect("equal")
    ax.set_title("Datos ($r = 0.95$)")
    for ax, j in zip(ejes[1:], [0, 1]):
        ax.hist(Z[:-1, j], bins=30, color=AZUL, alpha=0.7)
        ax.axvline(Z[-1, j], color=ROJO, lw=2)
        ax.set_title(f"Puntaje en CP{j + 1} ({100 * pca.explained_variance_ratio_[j]:.1f} % de var.)")
        ax.set_yticks([])
    fig.tight_layout()
    guardar(fig, "pca_anomalia")


def metricas_base():
    """El mismo detector con distinta proporción de anomalías: ROC igual, PR distinta."""
    rng = np.random.default_rng(0)
    n0 = 10000
    fig, ejes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    for frac, col in zip([0.20, 0.05, 0.01], [VERDE, AZUL, ROJO]):
        n1 = int(round(n0 * frac / (1 - frac)))
        s = np.r_[rng.normal(0, 1, n0), rng.normal(2.5, 1, n1)]
        y = np.r_[np.zeros(n0), np.ones(n1)]
        auc, ap = roc_auc_score(y, s), average_precision_score(y, s)
        print(f"metricas_base: {100 * frac:.0f} % anomalías ({n1}): ROC-AUC {auc:.3f}, AP {ap:.3f}")
        fpr, tpr, _ = roc_curve(y, s)
        p, r, _ = precision_recall_curve(y, s)
        ejes[0].plot(fpr, tpr, color=col, lw=1.8, label=f"{100 * frac:.0f} %: AUC = {auc:.2f}")
        ejes[1].plot(r, p, color=col, lw=1.8, label=f"{100 * frac:.0f} %: AP = {ap:.2f}")
        ejes[1].axhline(frac, color=col, ls=":", lw=1)
    ejes[0].plot([0, 1], [0, 1], color=GRIS, ls="--", lw=1)
    ejes[0].set(xlabel="tasa de falsas alarmas", ylabel="exhaustividad (recall)", title="Curva ROC")
    ejes[1].set(xlabel="exhaustividad (recall)", ylabel="precisión", title="Curva precisión–exhaustividad",
                ylim=(0, 1.02))
    for ax in ejes:
        ax.legend(fontsize=9, frameon=False, title="anomalías", title_fontsize=9)
    fig.tight_layout()
    guardar(fig, "metricas_base")


def sesgo():
    """Un grupo minoritario sin anomalías recibe más alarmas de un detector de densidad global."""
    rng = np.random.default_rng(0)
    A = rng.multivariate_normal([0, 0], [[1, 0.3], [0.3, 1]], 950)
    B = rng.multivariate_normal([2.2, 1.5], [[0.6, 0], [0, 0.6]], 50)
    X = np.r_[A, B]
    g = np.r_[np.zeros(950), np.ones(50)].astype(bool)
    s = -KernelDensity(bandwidth=0.4).fit(X).score_samples(X)
    marca = s > np.quantile(s, 0.95)
    print(f"sesgo: alarmas en el grupo mayoritario {100 * marca[~g].mean():.1f} %, "
          f"en el minoritario {100 * marca[g].mean():.1f} % ({marca[g].sum()} de 50); total {marca.sum()}")
    fig, ax = plt.subplots(figsize=(5.2, 4))
    ax.scatter(*A[~marca[~g]].T, s=10, color=AZUL, alpha=0.5, label="grupo A (95 %)")
    ax.scatter(*B[~marca[g]].T, s=22, color=NARANJA, marker="s", alpha=0.85, label="grupo B (5 %)")
    ax.scatter(*X[marca].T, s=70, facecolors="none", edgecolors=ROJO, lw=1.4, label="alarma (5 % más raro)")
    ax.scatter(*B[marca[g]].T, s=22, color=NARANJA, marker="s", alpha=0.85)
    ax.scatter(*A[marca[~g]].T, s=10, color=AZUL, alpha=0.5)
    ax.legend(fontsize=9, frameon=False, loc="upper left")
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title("Nadie es anómalo, pero B recibe las alarmas")
    fig.tight_layout()
    guardar(fig, "sesgo")


# ------------------------------------------------------------------
# Laboratorio, parte A: Cardio
# ------------------------------------------------------------------
def cardio():
    """Devuelve X estandarizada, y, la PCA ajustada y los puntajes Z."""
    X, y = cargar_odds("6_cardio")
    Xs = StandardScaler().fit_transform(X)
    pca = PCA().fit(Xs)
    return X, Xs, y, pca, pca.transform(Xs)


def maha_q(Z, pca, q):
    """Distancia de Mahalanobis en las primeras q componentes (Z ya está centrada y descorrelacionada)."""
    return (Z[:, :q] ** 2 / pca.explained_variance_[:q]).sum(axis=1)


def z_robusta(X):
    med = np.median(X, axis=0)
    mad = 1.4826 * np.median(np.abs(X - med), axis=0)
    mad = np.where(mad > 0, mad, 1.2533 * np.mean(np.abs(X - med), axis=0))
    return np.abs((X - med) / mad).max(axis=1)


def gmm_cardio(Z6):
    bic = [GaussianMixture(k, n_init=3, random_state=0).fit(Z6).bic(Z6) for k in range(1, 11)]
    K = int(np.argmin(bic)) + 1
    return K, bic, GaussianMixture(K, n_init=3, random_state=0).fit(Z6)


def lab_preparacion():
    X, Xs, y, pca, Z = cardio()
    from scipy.stats import skew
    sk = skew(X)
    print(f"Cardio: {X.shape}, anomalías {y.sum()} ({100 * y.mean():.1f} %), filas repetidas "
          f"{len(X) - len(np.unique(X, axis=0))}; medias en [{X.mean(0).min():.2f}, {X.mean(0).max():.2f}], "
          f"desv. est. en [{X.std(0).min():.2f}, {X.std(0).max():.2f}]")
    print(f"  asimetría: {np.round(np.sort(sk)[::-1][:5], 1)} (las 5 mayores); |asimetría| > 1 en {(np.abs(sk) > 1).sum()} variables")
    ev = pca.explained_variance_
    print(f"  rango de la covarianza {np.linalg.matrix_rank(np.cov(Xs.T))}; menores eigenvalores {ev[-2:]}")
    acum = np.cumsum(pca.explained_variance_ratio_)
    print(f"  PCA: Kaiser (lambda > 1) q = {(ev > 1).sum()} ({100 * acum[(ev > 1).sum() - 1]:.1f} %); "
          f"90 % con q = {np.searchsorted(acum, 0.9) + 1}")


def lab_pca():
    X, Xs, y, pca, Z = cardio()
    qs = np.arange(1, 21)          # la covarianza tiene rango 20: la componente 21 tiene varianza 0
    ap = np.array([average_precision_score(y, maha_q(Z, pca, q)) for q in qs])
    acum = np.cumsum(pca.explained_variance_ratio_)[:20]
    for q in [3, 6, 12, 20]:
        print(f"lab_pca: q = {q:2d}  var {100 * acum[q - 1]:.1f} %  AP {ap[q - 1]:.3f}  "
              f"AUC {roc_auc_score(y, maha_q(Z, pca, q)):.3f}")
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.plot(qs, ap, "o-", color=AZUL, lw=1.8, ms=4, label="AP de Mahalanobis en $q$ componentes")
    ax.axhline(y.mean(), color=GRIS, ls=":", lw=1)
    ax.text(20, y.mean() + 0.01, "azar", color=GRIS, ha="right", fontsize=9)
    ax2 = ax.twinx()
    ax2.plot(qs, acum, "s--", color=GRIS, ms=3, lw=1, label="varianza explicada acumulada")
    ax2.set_ylim(0, 1.05)
    ax2.spines["right"].set_visible(True)
    ax2.set_ylabel("varianza explicada", color=GRIS)
    for q, txt in [(6, "Kaiser\n$q = 6$"), (12, "90 %\n$q = 12$")]:
        ax.axvline(q, color=NARANJA, lw=1)
        ax.text(q + 0.2, 0.15, txt, color=NARANJA, fontsize=9)
    ax.set(xlabel="número de componentes $q$", ylabel="precisión promedio (AP)", ylim=(0, 0.75), xticks=[1, 3, 6, 12, 16, 20])
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=9, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout()
    guardar(fig, "lab_pca")


def lab_grupos():
    X, Xs, y, pca, Z = cardio()
    Z6 = Z[:, :6]
    K, bic, g = gmm_cardio(Z6)
    print(f"lab_grupos: K por BIC = {K}; BIC = {np.round(bic).astype(int)}")
    et = g.predict(Z6)
    orden = np.argsort([-(et == k).sum() for k in range(K)])
    tam = np.array([(et == k).sum() for k in orden])
    anom = np.array([y[et == k].sum() for k in orden])
    for k, n, a in zip(orden, tam, anom):
        print(f"  grupo {k}: {n} observaciones, {a} anomalías ({100 * a / n:.0f} %)")
    pequenos = tam < 0.1 * len(y)
    print(f"  grupos con menos del 10 % de los datos: {pequenos.sum()}, con {tam[pequenos].sum()} observaciones "
          f"y {anom[pequenos].sum()} de {y.sum()} anomalías")
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    x = np.arange(K)
    ax.bar(x, tam - anom, color=AZUL, label="normales")
    ax.bar(x, anom, bottom=tam - anom, color=ROJO, label="anomalías (sólo para interpretar)")
    for xi, n, a in zip(x, tam, anom):
        ax.text(xi, n + 8, f"{100 * a / n:.0f} %", ha="center", fontsize=9, color=ROJO if a / n > 0.3 else GRIS)
    ax.set_xticks(x, [f"G{i + 1}" for i in x])
    ax.set(xlabel="grupo de la GMM (de mayor a menor)", ylabel="observaciones")
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    guardar(fig, "lab_grupos")
    # sensibilidad a K de la puntuación por tamaño del grupo
    for k in [5, 7, 9, 10]:
        gk = GaussianMixture(k, n_init=3, random_state=0).fit(Z6)
        print(f"  K = {k:2d}: AP de -log(peso del grupo) {average_precision_score(y, -np.log(gk.weights_[gk.predict(Z6)])):.3f}"
              f", AP de -log p {average_precision_score(y, -gk.score_samples(Z6)):.3f}")


def puntuaciones_cardio():
    X, Xs, y, pca, Z = cardio()
    Z6 = Z[:, :6]
    K, _, g = gmm_cardio(Z6)
    et = g.predict(Z6)
    dentro = np.zeros(len(y))
    for k in range(K):
        d = Z6 - g.means_[k]
        dentro[et == k] = np.einsum("ij,jk,ik->i", d, np.linalg.inv(g.covariances_[k]), d)[et == k]
    S = {
        "z robusta máxima (21 variables)": z_robusta(X),
        "Mahalanobis, 21 variables": EmpiricalCovariance().fit(Xs).mahalanobis(Xs),
        "Mahalanobis, 6 componentes": maha_q(Z, pca, 6),
        "Mahalanobis, 12 componentes": maha_q(Z, pca, 12),
        "GMM: -log p": -g.score_samples(Z6),
        "Mahalanobis dentro de su grupo": dentro,
        "Tamaño del grupo: -log pi_k": -np.log(g.weights_[et]),
        "LOF (k = 20), 6 componentes": -LocalOutlierFactor(n_neighbors=20).fit(Z6).negative_outlier_factor_,
    }
    rangos = lambda s: np.argsort(np.argsort(s)) / (len(s) - 1)
    todos = [rangos(s) for s in S.values()]
    S["Promedio de rangos (1, 3 y 7)"] = (rangos(S["z robusta máxima (21 variables)"])
                                         + rangos(S["Mahalanobis, 6 componentes"])
                                         + rangos(S["Tamaño del grupo: -log pi_k"])) / 3
    S["Promedio de rangos (los 8)"] = np.mean(todos, axis=0)
    return y, S


def lab_tabla():
    y, S = puntuaciones_cardio()
    print(f"lab_tabla (Cardio, {y.sum()} anomalías, AP del azar {y.mean():.3f}):")
    for nom, s in S.items():
        auc, ap, pn = metricas(y, s)
        print(f"  {nom:34s} ROC-AUC {auc:.3f}  AP {ap:.3f}  P@n {pn:.3f}")


def lab_decision():
    y, S = puntuaciones_cardio()
    s = S["Mahalanobis, 6 componentes"]
    orden = np.argsort(-s)
    vp = np.cumsum(y[orden])
    k = np.arange(1, len(y) + 1)
    prec, rec = vp / k, vp / y.sum()
    for kk in [50, 100, 176, 300, 500]:
        print(f"lab_decision: revisar {kk:3d}: precisión {prec[kk - 1]:.2f}, exhaustividad {rec[kk - 1]:.2f} "
              f"({vp[kk - 1]} de {y.sum()})")
    fig, ejes = plt.subplots(1, 2, figsize=(10, 3.7))
    ax = ejes[0]
    ax.plot(k, prec, color=AZUL, lw=1.8, label="precisión@$k$")
    ax.plot(k, rec, color=NARANJA, lw=1.8, label="exhaustividad@$k$")
    ax.axvline(y.sum(), color=GRIS, ls=":", lw=1)
    ax.text(y.sum() + 10, 0.05, f"$k = n = {y.sum()}$", color=GRIS, fontsize=9)
    ax.set(xlabel="casos revisados $k$ (los de mayor puntuación)", xlim=(0, 800), ylim=(0, 1.02),
           title="¿Cuántos casos revisar?")
    ax.legend(fontsize=9, frameon=False, loc="center right")
    ax = ejes[1]
    for r, col in zip([1, 5, 20], [VERDE, AZUL, ROJO]):
        costo = (k - vp) + r * (y.sum() - vp)      # FP + r FN
        kopt = int(np.argmin(costo)) + 1
        print(f"lab_decision: C_FN / C_FP = {r:2d}: k óptimo = {kopt}, precisión {prec[kopt - 1]:.2f}, "
              f"exhaustividad {rec[kopt - 1]:.2f}")
        ax.plot(k, costo / costo.max(), color=col, lw=1.8, label=f"$C_{{FN}}/C_{{FP}} = {r}$: $k^* = {kopt}$")
        ax.plot(kopt, costo[kopt - 1] / costo.max(), "o", color=col)
    ax.set(xlabel="casos revisados $k$", ylabel="costo total (relativo)", xlim=(0, 1831), title="Costo de cada umbral")
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    guardar(fig, "lab_decision")


# ------------------------------------------------------------------
# Laboratorio, parte B: Adult
# ------------------------------------------------------------------
NUM = ["age", "education-num", "hours-per-week", "capital-gain", "capital-loss"]
CAT = ["workclass", "marital-status", "occupation", "relationship"]
SENS = ["race", "sex", "native-country"]


def adult():
    df = fetch_openml("adult", version=2, as_frame=True).frame
    return df.dropna().reset_index(drop=True)


def codificar(df, cat):
    N = df[NUM].astype(float)
    N[["capital-gain", "capital-loss"]] = np.log1p(N[["capital-gain", "capital-loss"]])
    C = OneHotEncoder(sparse_output=False).fit_transform(df[cat])
    return np.hstack([StandardScaler().fit_transform(N), C])


def alarmas_adult(df, cat, semilla=0):
    """GMM (K = 10) en 10 componentes principales; alarma = 5 % con mayor -log p."""
    Z = PCA(10, random_state=0).fit_transform(codificar(df, cat))
    s = -GaussianMixture(10, n_init=2, random_state=semilla).fit(Z).score_samples(Z)
    return s > np.quantile(s, 0.95)


def lab_sesgo():
    df = adult()
    print(f"Adult: {len(df)} personas sin datos faltantes")
    print("  sexo:", df.sex.value_counts(normalize=True).round(3).to_dict())
    print("  raza:", df.race.value_counts(normalize=True).round(3).to_dict())
    conf = {"con raza, sexo y país": alarmas_adult(df, CAT + SENS),
            "sin raza, sexo ni país": alarmas_adult(df, CAT)}
    for sem in [1, 2, 3]:
        a = alarmas_adult(df, CAT, sem)
        print(f"  semilla {sem}, sin atributos: mujeres {100 * a[df.sex == 'Female'].mean():.1f} %, "
              f"hombres {100 * a[df.sex == 'Male'].mean():.1f} %")
    grupos = [("sex", "Female", "Mujeres"), ("sex", "Male", "Hombres"),
              ("race", "White", "Blanca"), ("race", "Black", "Negra"),
              ("race", "Asian-Pac-Islander", "Asiática/isl. Pacífico"),
              ("race", "Amer-Indian-Eskimo", "Amerindia/esquimal"), ("race", "Other", "Otra")]
    tasas = {}
    for nom, a in conf.items():
        tasas[nom] = [100 * a[df[c] == v].mean() for c, v, _ in grupos]
        print(f"  {nom}: " + ", ".join(f"{e} {t:.1f} %" for (_, _, e), t in zip(grupos, tasas[nom])))
        rel = pd.Series(a).groupby(df.relationship.astype(str)).mean() * 100
        print(f"    por parentesco: " + ", ".join(f"{k} {v:.1f} %" for k, v in rel.sort_values(ascending=False).items()))
    print(f"  esposas (Wife) en los datos: {(df.relationship == 'Wife').mean() * 100:.1f} %; "
          f"esposos (Husband): {(df.relationship == 'Husband').mean() * 100:.1f} %")
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    x = np.arange(len(grupos))
    for i, (nom, col) in enumerate(zip(conf, [NARANJA, AZUL])):
        ax.bar(x + (i - 0.5) * 0.38, tasas[nom], 0.38, color=col, label=nom)
    ax.axhline(5, color=GRIS, ls="--", lw=1, label="promedio (5 %)")
    ax.axvline(1.5, color=GRIS, lw=0.8)
    ax.set_xticks(x, [e for _, _, e in grupos], fontsize=9, rotation=20, ha="right")
    ax.set_ylabel("% marcado como anómalo")
    ax.legend(fontsize=9, frameon=False, loc="upper left", title="Variables del detector", title_fontsize=9)
    fig.tight_layout()
    guardar(fig, "lab_sesgo")


FIGURAS = [escala, pca_anomalia, metricas_base, sesgo,
           lab_preparacion, lab_pca, lab_grupos, lab_tabla, lab_decision, lab_sesgo]

if __name__ == "__main__":
    pedidas = sys.argv[1:]
    for f in FIGURAS:
        if not pedidas or f.__name__ in pedidas:
            f()
