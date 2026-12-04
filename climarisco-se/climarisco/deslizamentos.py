"""Artigo 2, camada estatística: previsão de deslizamentos por célula e evento de chuva.

Compara cinco preditores sob cinco esquemas de validação:
  limiar I-D (só chuva) | físico regional (FS com parâmetros genéricos) | regressão logística |
  gradient boosting | híbrido (gradient boosting + variáveis do modelo físico)
  aleatória (otimista) | blocos espaciais | corte temporal | extrapolação para eventos fortes | dados escassos
"""
from __future__ import annotations

import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ESTATICAS = ["declividade", "espessura_obs", "curvatura", "litologia", "urbano"]
CHUVA = ["intensidade", "duracao", "total", "antecedente"]
FISICAS = ["fs_fisico", "m_sat_fisico"]


def preparar(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Acrescenta o que um estudo real teria: espessura de solo medida com erro e as
    saídas de um modelo físico regional com parâmetros genéricos por litologia.

    O modelo físico aqui é deliberadamente mais simples que o processo gerador (sem limite
    de infiltração por Ks, sem convergência topográfica, sem drenagem) e usa resistência
    com viés. No artigo, este papel é da PINN de Richards calibrada com dados de campo."""
    rng = np.random.default_rng(seed)
    d = df.copy()
    d["espessura_obs"] = np.clip(d["espessura"] * np.exp(rng.normal(0, 0.25, len(d))), 0.3, None)
    coes = np.array([8.0, 11.5, 15.0])[d["litologia"]]          # kPa, tabelado (com viés)
    phi = np.radians(np.array([31.0, 33.0, 35.0])[d["litologia"]])
    b = np.radians(d["declividade"])
    m = np.clip((0.0035 * d["antecedente"] + d["total"] / 1000 / 0.30) / d["espessura_obs"], 0, 1)
    gs, gw = 18.0, 9.81
    d["m_sat_fisico"] = m
    d["fs_fisico"] = (coes + (gs - m * gw) * d["espessura_obs"] * np.cos(b) ** 2 * np.tan(phi)) / (
        gs * d["espessura_obs"] * np.sin(b) * np.cos(b))
    return d


def limiar_id(treino: pd.DataFrame, quantil: float = 0.05):
    """Limiar intensidade-duração I = a D^b (método frequentista): reta log-log ajustada às
    condições deflagradoras e deslocada até o quantil inferior dos resíduos."""
    pos = treino[treino["desliza"] == 1]
    x, y = np.log(pos["duracao"]), np.log(pos["intensidade"])
    b, a = np.polyfit(x, y, 1)
    desloc = np.quantile(y - (a + b * x), quantil)
    return a + desloc, b


def escore_id(df: pd.DataFrame, par) -> np.ndarray:
    a, b = par
    return np.log(df["intensidade"]) - (a + b * np.log(df["duracao"]))


N_JOBS = int(os.environ.get("CLIMARISCO_N_JOBS", os.cpu_count() or 1))


def _gbm():
    # n_jobs = núcleos disponíveis. Não rode outro processo pesado ao mesmo tempo: com mais
    # threads que núcleos livres o LightGBM fica ordens de grandeza mais lento.
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=100,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=N_JOBS)


def _metricas(y, p, base, probabilidade: bool):
    out = dict(auc=roc_auc_score(y, p), ap=average_precision_score(y, p), bss=np.nan)
    if probabilidade:                      # Brier skill score só faz sentido para saídas em [0, 1]
        out["bss"] = 1 - brier_score_loss(y, p) / (base * (1 - base))
    return out


def avaliar_dobra(tr: pd.DataFrame, te: pd.DataFrame) -> list[dict]:
    """Ajusta os cinco preditores no treino e mede no teste."""
    y_tr, y_te = tr["desliza"].to_numpy(), te["desliza"].to_numpy()
    base = y_te.mean()
    cols = ESTATICAS + CHUVA
    Xl = lambda d: np.column_stack([d[cols].to_numpy(), np.log(d[["intensidade", "duracao", "total"]].to_numpy())])  # noqa: E731
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0)).fit(Xl(tr), y_tr)
    g = _gbm().fit(tr[cols], y_tr)
    h = _gbm().fit(tr[cols + FISICAS], y_tr)
    escores = [("Limiar I-D", escore_id(te, limiar_id(tr)).to_numpy(), False),
               ("Físico regional (FS)", -te["fs_fisico"].to_numpy(), False),
               ("Regressão logística", lr.predict_proba(Xl(te))[:, 1], True),
               ("Gradient boosting", g.predict_proba(te[cols])[:, 1], True),
               ("Híbrido (GBM + físico)", h.predict_proba(te[cols + FISICAS])[:, 1], True)]
    return [dict(modelo=m, n_treino=len(tr), n_teste=len(te), **_metricas(y_te, p, base, prob)) for m, p, prob in escores]


# ---------------------------------------------------------------- esquemas de validação
# Cada função devolve a lista de dobras (índices posicionais de treino e de teste), de modo que
# cada esquema pode ser rodado, guardado em cache e refeito separadamente.
def dobras_aleatorias(d, seed=0):
    return list(KFold(5, shuffle=True, random_state=seed).split(d))


def dobras_blocos(d, seed=0):
    """O bloco inteiro sai do treino, com todos os seus eventos."""
    return list(GroupKFold(5).split(d, groups=d["bloco"]))


def dobras_temporal(d, seed=0, ano_corte=2018):
    antes = (d["ano"] < ano_corte).to_numpy()
    return [(np.flatnonzero(antes), np.flatnonzero(~antes))]


def dobras_extrapolacao(d, seed=0, quantil=0.70):
    """Treina nos eventos mais fracos e testa nos 30% mais intensos (chuva total média do evento)."""
    tot = d.groupby("evento")["total"].mean()
    forte = d["evento"].isin(tot[tot >= tot.quantile(quantil)].index).to_numpy()
    return [(np.flatnonzero(~forte), np.flatnonzero(forte))]


def dobras_escassos(d, seed=0, ano_corte=2018, n_eventos=8, repeticoes=3):
    """Treina com poucos eventos anteriores ao corte e testa no período posterior."""
    antes = (d["ano"] < ano_corte).to_numpy()
    eventos_tr = d.loc[antes, "evento"].unique()
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(repeticoes):
        poucos = rng.choice(eventos_tr, n_eventos, replace=False)
        out.append((np.flatnonzero(antes & d["evento"].isin(poucos).to_numpy()), np.flatnonzero(~antes)))
    return out


ESQUEMAS = {"Aleatória": dobras_aleatorias, "Blocos espaciais": dobras_blocos, "Corte temporal": dobras_temporal,
            "Extrapolação (eventos fortes)": dobras_extrapolacao, "Dados escassos (8 eventos)": dobras_escassos}


def validar_esquema(d: pd.DataFrame, esquema: str, seed: int = 0) -> pd.DataFrame:
    reg = []
    for i, (a, b) in enumerate(ESQUEMAS[esquema](d, seed)):
        reg += [dict(esquema=esquema, dobra=i, **m) for m in avaliar_dobra(d.iloc[a], d.iloc[b])]
    return pd.DataFrame(reg)


def validar(d: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    return pd.concat([validar_esquema(d, e, seed) for e in ESQUEMAS], ignore_index=True)


def importancia_shap(d: pd.DataFrame, n_amostra: int = 10000, seed: int = 0) -> pd.Series:
    """Média de |SHAP| (TreeSHAP nativo do LightGBM) no modelo híbrido."""
    cols = ESTATICAS + CHUVA + FISICAS
    g = _gbm().fit(d[cols], d["desliza"])
    am = d.sample(min(n_amostra, len(d)), random_state=seed)
    contrib = g.predict(am[cols], pred_contrib=True)[:, :-1]
    return pd.Series(np.abs(contrib).mean(0), index=cols).sort_values(ascending=False)
