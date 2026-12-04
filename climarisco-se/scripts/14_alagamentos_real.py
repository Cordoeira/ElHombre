"""Artigo 2, protocolo de validação com DADOS REAIS: dias com desastre hidrológico registrado na RMSP.

Dado: 12.755 dias (1991-2025) com chuva CHIRPS agregada nos 39 municípios da RMSP e o rótulo "houve ao
menos um registro de enxurrada, inundação ou alagamento no Atlas de Desastres". Não é deslizamento nem
é por encosta: é o teste do protocolo (validação por blocos, métricas para evento raro) em dado real,
no mesmo desenho do repositório de origem (igorfmoraes/rainfall-and-flood-analisys-in-sao-paulo).
O rótulo é evento REGISTRADO; o regime de notificação muda em 2013.

Etapas: dados -> val_aleatoria -> val_por_ano -> val_temporal -> figuras -> resumo
Uso:    python scripts/14_alagamentos_real.py [--listar | --etapas a,b | --a-partir-de a | --forcar]
Requer: python scripts/10_dados_reais.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
import lightgbm as lgb  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score  # noqa: E402
from sklearn.model_selection import KFold, LeaveOneGroupOut  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from climarisco import dados_reais as dr, deslizamentos as dz, enso, estilo  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

b = Bloco("alagamentos_rmsp", "real", __doc__)
CHUVA = ["chuva_media", "chuva_max", "media_2d", "max_2d", "media_3d", "max_3d", "media_7d", "max_7d",
         "media_15d", "max_15d", "media_30d", "max_30d"]
SAZONAL = ["mes_sen", "mes_cos"]
MODELOS = ["Limiar (chuva máxima do dia)", "Regressão logística", "Gradient boosting", "Gradient boosting + ENSO"]


def _gbm():
    return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=40, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=dz.N_JOBS)


def _prever(tr, te):
    """Escores dos quatro modelos no teste."""
    cols = CHUVA + SAZONAL
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=0.5)).fit(np.log1p(tr[CHUVA]).join(tr[SAZONAL]), tr["evento"])
    g = _gbm().fit(tr[cols], tr["evento"])
    ge = _gbm().fit(tr[cols + ["oni"]], tr["evento"])
    return {MODELOS[0]: te["chuva_max"].to_numpy(),
            MODELOS[1]: lr.predict_proba(np.log1p(te[CHUVA]).join(te[SAZONAL]))[:, 1],
            MODELOS[2]: g.predict_proba(te[cols])[:, 1], MODELOS[3]: ge.predict_proba(te[cols + ["oni"]])[:, 1]}


def _fora_da_amostra(d, dobras) -> pd.DataFrame:
    """Previsões fora da amostra empilhadas, uma coluna por modelo."""
    out = pd.DataFrame({"data": d["data"], "ano": d["ano"], "evento": d["evento"]})
    for m in MODELOS:
        out[m] = np.nan
    for a, t in dobras:
        for m, p in _prever(d.iloc[a], d.iloc[t]).items():
            out.iloc[t, out.columns.get_loc(m)] = p
    return out.dropna()


def _metricas(o: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """AP, AUC e Brier skill score, com IC 90% da AP por bootstrap em blocos de ano."""
    rng = np.random.default_rng(seed)
    por_ano = {a: g for a, g in o.groupby("ano")}
    anos = np.array(list(por_ano))
    base = o["evento"].mean()
    res = {}
    for i, m in enumerate(MODELOS):
        aps = []
        for _ in range(n_boot):
            am = pd.concat([por_ano[a] for a in rng.choice(anos, len(anos))])
            if am["evento"].sum() > 0:
                aps.append(average_precision_score(am["evento"], am[m]))
        r = {"ap": float(average_precision_score(o["evento"], o[m])), "ap_ic90": np.quantile(aps, [0.05, 0.95]).round(3).tolist(),
             "auc": float(roc_auc_score(o["evento"], o[m]))}
        if i > 0:
            r["bss"] = float(1 - brier_score_loss(o["evento"], o[m]) / (base * (1 - base)))
        res[m] = r
    return {"n_dias": int(len(o)), "n_eventos": int(o["evento"].sum()), "prevalencia": float(base), "modelos": res}


@b.etapa
def dados(b):
    """Junta a chuva diária, o rótulo, a sazonalidade e o ONI do trimestre centrado no mês."""
    d = dr.ler("rmsp_chuva_diaria", parse_dates=["data"])
    d["ano"], d["mes"] = d["data"].dt.year, d["data"].dt.month
    oni = enso.carregar_indice(RAIZ / "dados/enso/oni_v6_cpc.csv").assign(mes=lambda t: t["ordem"] + 1)
    d = d.merge(oni[["ano", "mes", "valor"]].rename(columns={"valor": "oni"}), on=["ano", "mes"], how="left")
    d["mes_sen"], d["mes_cos"] = np.sin(2 * np.pi * d["mes"] / 12), np.cos(2 * np.pi * d["mes"] / 12)
    d = d.dropna(subset=["oni"]).reset_index(drop=True)
    d.to_pickle(b.arq("dias.pkl"))
    b.parte("dados", {"periodo": [str(d["data"].min().date()), str(d["data"].max().date())], "n_dias": int(len(d)),
                      "n_eventos": int(d["evento"].sum()), "prevalencia": float(d["evento"].mean()),
                      "eventos_por_ano": {"1991-2012": float(d[d["ano"] < 2013].groupby("ano")["evento"].sum().mean()),
                                          "2013-2025": float(d[d["ano"] >= 2013].groupby("ano")["evento"].sum().mean())}})


@b.etapa
def val_aleatoria(b):
    """Validação cruzada aleatória por dia (otimista: dias do mesmo episódio caem em treino e teste)."""
    d = pd.read_pickle(b.arq("dias.pkl"))
    o = _fora_da_amostra(d, KFold(5, shuffle=True, random_state=0).split(d))
    o.to_pickle(b.arq("oof_aleatoria.pkl")); b.parte("val_aleatoria", _metricas(o))


@b.etapa
def val_por_ano(b):
    """Deixa um ano inteiro de fora por vez (35 dobras)."""
    d = pd.read_pickle(b.arq("dias.pkl"))
    o = _fora_da_amostra(d, LeaveOneGroupOut().split(d, groups=d["ano"]))
    o.to_pickle(b.arq("oof_por_ano.pkl")); b.parte("val_por_ano", _metricas(o))


@b.etapa
def val_temporal(b):
    """Treina até 2012 e testa de 2013 em diante, atravessando a mudança de regime de notificação."""
    d = pd.read_pickle(b.arq("dias.pkl"))
    antes = (d["ano"] < 2013).to_numpy()
    o = _fora_da_amostra(d, [(np.flatnonzero(antes), np.flatnonzero(~antes))])
    o.to_pickle(b.arq("oof_temporal.pkl")); b.parte("val_temporal", _metricas(o))


@b.etapa
def figuras(b):
    """Precisão média por modelo e esquema, com IC 90% por bootstrap de anos."""
    import matplotlib.pyplot as plt
    estilo.aplicar()
    p = b.partes()
    esquemas = [("val_aleatoria", "Aleatória por dia"), ("val_por_ano", "Um ano de fora"), ("val_temporal", "Treino até 2012, teste depois")]
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    larg = 0.26
    for j, (e, rot) in enumerate(esquemas):
        x = np.arange(len(MODELOS)) + (j - 1) * (larg + 0.02)
        ap = np.array([p[e]["modelos"][m]["ap"] for m in MODELOS])
        lo = np.array([p[e]["modelos"][m]["ap_ic90"][0] for m in MODELOS]); hi = np.array([p[e]["modelos"][m]["ap_ic90"][1] for m in MODELOS])
        ax.bar(x, ap, larg, color=estilo.SERIES[j], label=rot)
        ax.errorbar(x, ap, yerr=[np.maximum(ap - lo, 0), np.maximum(hi - ap, 0)], fmt="none", ecolor=estilo.TINTA, elinewidth=0.8, capsize=2)
    ax.axhline(p["val_por_ano"]["prevalencia"], color=estilo.TINTA2, lw=0.8, ls=":")
    ax.set_xticks(np.arange(len(MODELOS))); ax.set_xticklabels([m.replace(" (", "\n(").replace(" + ", "\n+ ") for m in MODELOS], fontsize=8)
    ax.set_ylabel("Precisão média (área PR)")
    ax.set_title("RMSP, 1991-2025: dias com desastre hidrológico registrado\nprecisão média fora da amostra; barras de erro = IC 90% (bootstrap de anos)")
    ax.legend(fontsize=7)
    fig.savefig(b.saida / "validacao_ap.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados em saidas/real/alagamentos_rmsp/resumo.json."""
    p = b.partes()
    out = {"aviso": "DADOS REAIS de fonte derivada (ver dados/procedencia.json). Rótulo = desastre REGISTRADO na RMSP; "
                    "não é deslizamento e não é por encosta.",
           "dados": p["dados"], "aleatoria": p["val_aleatoria"], "um_ano_de_fora": p["val_por_ano"], "temporal": p["val_temporal"]}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    b.executar()
