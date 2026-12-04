"""Camada comum: estado do ENSO e cadeias de Markov bayesianas das fases.

Modelo: X_t em {La Niña, Neutro, El Niño}, definido pelo índice (ONI ou RONI)
com limiar +-0,5 C nas quatro estações não sobrepostas DJF, MAM, JJA, SON.
Cada linha da matriz de transição tem priori Dirichlet(alpha) e verossimilhança
multinomial, logo a posteriori é Dirichlet(alpha + contagens) em forma fechada.
A evidência marginal (Dirichlet-multinomial) também é fechada, o que permite
comparar ordem 0, ordem 1 homogênea, ordem 1 periódica e ordem 2 por fator de Bayes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

ESTACOES = ["DJF", "MAM", "JJA", "SON"]
FASES = ["La Niña", "Neutro", "El Niño"]
TODAS = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]


def carregar_indice(caminho: str | Path) -> pd.DataFrame:
    """Lê a tabela ano x 12 trimestres móveis e devolve formato longo ordenado."""
    largo = pd.read_csv(caminho)
    longo = largo.melt(id_vars="Year", var_name="trimestre", value_name="valor").dropna()
    longo["ordem"] = longo["trimestre"].map({s: i for i, s in enumerate(TODAS)})
    longo = longo.sort_values(["Year", "ordem"]).reset_index(drop=True)
    return longo.rename(columns={"Year": "ano"})


def serie_sazonal(longo: pd.DataFrame, limiar: float = 0.5) -> pd.DataFrame:
    """Mantém DJF, MAM, JJA, SON (sem sobreposição) e classifica a fase."""
    s = longo[longo["trimestre"].isin(ESTACOES)].copy()
    s["est"] = s["trimestre"].map({e: i for i, e in enumerate(ESTACOES)})
    s["fase"] = np.select([s["valor"] <= -limiar, s["valor"] >= limiar], [0, 2], default=1)
    return s.sort_values(["ano", "est"]).reset_index(drop=True)


def contagens(fase: np.ndarray, est: np.ndarray, k: int = 3):
    """Contagens de transição: homogênea (k x k) e periódica (4 x k x k, pela estação de origem)."""
    hom = np.zeros((k, k))
    per = np.zeros((4, k, k))
    for a, b, e in zip(fase[:-1], fase[1:], est[:-1]):
        hom[a, b] += 1
        per[e, a, b] += 1
    return hom, per


def log_evidencia(cont: np.ndarray, alpha: float = 1.0) -> float:
    """log p(dados | modelo) para linhas Dirichlet-multinomial independentes.
    `cont` tem forma (..., k): cada vetor ao longo do último eixo é uma linha."""
    c = cont.reshape(-1, cont.shape[-1])
    k = c.shape[1]
    return float(np.sum(gammaln(k * alpha) - gammaln(k * alpha + c.sum(1))
                        + np.sum(gammaln(alpha + c) - gammaln(alpha), axis=1)))


def comparar_modelos(fase: np.ndarray, est: np.ndarray, alpha: float = 1.0, k: int = 3) -> pd.DataFrame:
    """Evidência marginal de quatro estruturas, todas avaliadas nas mesmas transições (t >= 2)."""
    f0, f1, f2, e1 = fase[:-2], fase[1:-1], fase[2:], est[1:-1]
    ordem0 = np.bincount(f2, minlength=k).astype(float)[None, :]
    hom = np.zeros((k, k)); per = np.zeros((4, k, k)); ord2 = np.zeros((k, k, k))
    for a, b, c, e in zip(f0, f1, f2, e1):
        hom[b, c] += 1; per[e, b, c] += 1; ord2[a, b, c] += 1
    linhas = [("Ordem 0 (independente)", ordem0, k - 1),
              ("Ordem 1 homogênea", hom, k * (k - 1)),
              ("Ordem 1 periódica (por estação)", per, 4 * k * (k - 1)),
              ("Ordem 2 homogênea", ord2, k * k * (k - 1))]
    out = pd.DataFrame([(n, log_evidencia(c, alpha), p) for n, c, p in linhas],
                       columns=["modelo", "log_evidencia", "n_parametros"])
    out["log_BF_vs_melhor"] = out["log_evidencia"] - out["log_evidencia"].max()
    return out


def amostrar_posteriori(cont: np.ndarray, alpha: float = 1.0, n: int = 4000, seed: int = 0) -> np.ndarray:
    """Amostras da matriz de transição; forma (n, ..., k, k)."""
    rng = np.random.default_rng(seed)
    g = rng.gamma(shape=cont + alpha, size=(n,) + cont.shape)
    return g / g.sum(-1, keepdims=True)


def resumo_matriz(amostras: np.ndarray) -> pd.DataFrame:
    """Média e IC 95% a posteriori de cada probabilidade de transição (matriz homogênea)."""
    med = amostras.mean(0); lo, hi = np.quantile(amostras, [0.025, 0.975], axis=0)
    reg = [(FASES[i], FASES[j], med[i, j], lo[i, j], hi[i, j]) for i in range(3) for j in range(3)]
    return pd.DataFrame(reg, columns=["de", "para", "media", "ic2.5", "ic97.5"])


def estacionaria(P: np.ndarray) -> np.ndarray:
    """Distribuição estacionária de cada matriz em um lote (n, k, k)."""
    w, v = np.linalg.eig(np.swapaxes(P, -1, -2))
    idx = np.argmax(w.real, axis=-1)
    pi = np.take_along_axis(v.real, idx[:, None, None], axis=2)[..., 0]
    return pi / pi.sum(-1, keepdims=True)


def prever(P_per: np.ndarray, fase0: int, est0: int, passos: int) -> np.ndarray:
    """Propaga a distribuição de fases `passos` estações à frente com a cadeia periódica.
    P_per: (n, 4, k, k). Devolve (n, passos, k)."""
    n, _, k, _ = P_per.shape
    p = np.zeros((n, k)); p[:, fase0] = 1.0
    out = np.empty((n, passos, k))
    for h in range(passos):
        p = np.einsum("ni,nij->nj", p, P_per[:, (est0 + h) % 4])
        out[:, h] = p
    return out


def rps(prob: np.ndarray, obs: int) -> float:
    """Ranked probability score de uma previsão categórica ordenada."""
    o = np.zeros_like(prob); o[obs] = 1.0
    return float(np.sum((np.cumsum(prob) - np.cumsum(o)) ** 2))


def validacao_expansiva(saz: pd.DataFrame, inicio: int = 1980, horizontes=(1, 2, 3, 4), alpha: float = 1.0) -> pd.DataFrame:
    """Previsão fora da amostra com janela expansiva: a cada estação a partir de `inicio`
    ajusta com o passado e prevê h estações à frente. Compara com a climatologia sazonal
    (frequência das fases naquela estação do ano, também estimada só com o passado)."""
    fase, est, ano = saz["fase"].to_numpy(), saz["est"].to_numpy(), saz["ano"].to_numpy()
    reg = []
    hom, per, clim = np.zeros((3, 3)), np.zeros((4, 3, 3)), np.zeros((4, 3))
    for t in range(len(saz)):
        # contagens acumuladas até t (atualização incremental: uma transição nova por passo)
        if t > 0:
            hom[fase[t - 1], fase[t]] += 1
            per[est[t - 1], fase[t - 1], fase[t]] += 1
        clim[est[t], fase[t]] += 1
        if ano[t] < inicio:
            continue
        Pp = (per + alpha) / (per + alpha).sum(-1, keepdims=True)
        Ph = (hom + alpha) / (hom + alpha).sum(-1, keepdims=True)
        pc = (clim + alpha) / (clim + alpha).sum(-1, keepdims=True)
        pp = np.zeros(3); pp[fase[t]] = 1.0; ph = pp.copy()
        for h in range(1, max(horizontes) + 1):
            if t + h >= len(saz):
                break
            pp = pp @ Pp[(est[t] + h - 1) % 4]; ph = ph @ Ph
            if h in horizontes:
                c = pc[(est[t] + h) % 4]
                o = fase[t + h]
                reg.append((ano[t], est[t], h, rps(pp, o), rps(ph, o), rps(c, o),
                            -np.log(pp[o]), -np.log(ph[o]), -np.log(c[o])))
    cols = ["ano", "est", "h", "rps_per", "rps_hom", "rps_clim", "ls_per", "ls_hom", "ls_clim"]
    return pd.DataFrame(reg, columns=cols)


def resumo_validacao(val: pd.DataFrame, n_boot: int = 2000, seed: int = 3) -> pd.DataFrame:
    """Escores médios por horizonte, RPSS contra a climatologia e IC 95% do RPSS por bootstrap
    em blocos anuais. O bootstrap é vetorizado: somam-se os escores por (ano, horizonte) uma
    vez, e cada réplica é uma combinação inteira dessas somas."""
    g = val.groupby("h")[["rps_per", "rps_hom", "rps_clim", "ls_per", "ls_hom", "ls_clim"]].mean()
    g["RPSS_per"] = 1 - g["rps_per"] / g["rps_clim"]
    g["RPSS_hom"] = 1 - g["rps_hom"] / g["rps_clim"]
    g["n"] = val.groupby("h").size()
    anos = np.sort(val["ano"].unique())
    soma = val.pivot_table(index="ano", columns="h", values=["rps_per", "rps_clim"], aggfunc="sum").reindex(anos).fillna(0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(anos), (n_boot, len(anos)))
    num = soma["rps_per"].to_numpy()[idx].sum(1)          # (n_boot, n_horizontes)
    den = soma["rps_clim"].to_numpy()[idx].sum(1)
    lo, hi = np.quantile(1 - num / den, [0.025, 0.975], axis=0)
    g["RPSS_per_ic2.5"], g["RPSS_per_ic97.5"] = lo, hi
    return g


def apos_el_nino_forte(saz: pd.DataFrame, limiar_forte: float = 1.5) -> pd.DataFrame:
    """Para cada DJF com índice >= limiar_forte, a fase observada nas quatro estações seguintes."""
    reg = []
    s = saz.reset_index(drop=True)
    for i in s.index[(s["est"] == 0) & (s["valor"] >= limiar_forte)]:
        seg = s.iloc[i + 1: i + 5]
        if len(seg) < 4:
            continue
        linha = {"DJF": int(s.loc[i, "ano"]), "indice_DJF": s.loc[i, "valor"]}
        for _, r in seg.iterrows():
            linha[ESTACOES[int(r["est"])] + "+"] = FASES[int(r["fase"])]
        reg.append(linha)
    return pd.DataFrame(reg)
