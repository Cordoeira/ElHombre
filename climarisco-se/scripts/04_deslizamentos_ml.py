"""Artigo 2, camada estatística: ML para deslizamentos sob cinco esquemas de validação.

DADOS SINTÉTICOS (climarisco/sintetico.py::encostas). O objetivo é testar o protocolo de
validação e o código; o ganho do híbrido aqui NÃO é evidência de ganho em dados reais,
porque o processo gerador é ele próprio um modelo de talude infinito.

Etapas: painel -> fisica -> val_aleatoria -> val_blocos -> val_temporal -> val_extrapolacao
        -> val_escassos -> shap -> figuras -> resumo
Uso:    python scripts/04_deslizamentos_ml.py [--listar | --etapas a,b | --a-partir-de a | --forcar]
Cada esquema de validação tem cache próprio: dá para refazer um sem repetir os outros.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import deslizamentos as dz, estilo, sintetico  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

b = Bloco("deslizamentos", "simulacao", __doc__)
N_CELULAS, N_EVENTOS = 3600, 160
VALIDACOES = {"val_aleatoria": "Aleatória", "val_blocos": "Blocos espaciais", "val_temporal": "Corte temporal",
              "val_extrapolacao": "Extrapolação (eventos fortes)", "val_escassos": "Dados escassos (8 eventos)"}
MODELOS = ["Limiar I-D", "Físico regional (FS)", "Regressão logística", "Gradient boosting", "Híbrido (GBM + físico)"]


def _painel() -> pd.DataFrame:
    return pd.read_pickle(b.arq("painel_fisica.pkl"))


@b.etapa
def painel(b):
    """Gera o painel célula x evento com deslizamentos de um processo físico conhecido."""
    d = sintetico.encostas(N_CELULAS, N_EVENTOS, seed=3)
    d.to_pickle(b.arq("painel_bruto.pkl"))
    b.parte("painel", {"n_linhas": int(len(d)), "n_celulas": N_CELULAS, "n_eventos": N_EVENTOS,
                       "prevalencia": float(d["desliza"].mean())})


@b.etapa
def fisica(b):
    """Acrescenta espessura observada com erro e as saídas do modelo físico regional."""
    dz.preparar(pd.read_pickle(b.arq("painel_bruto.pkl")), seed=4).to_pickle(b.arq("painel_fisica.pkl"))


def _registrar_validacao(etapa: str, esquema: str):
    def f(b):
        dz.validar_esquema(_painel(), esquema).to_csv(b.arq(f"{etapa}.csv"), index=False)
    f.__name__ = etapa
    f.__doc__ = f"Validação no esquema: {esquema}."
    b.etapa(f)


for _etapa, _esquema in VALIDACOES.items():
    _registrar_validacao(_etapa, _esquema)


def _validacao() -> pd.DataFrame:
    return pd.concat([pd.read_csv(b.arq(f"{e}.csv")) for e in VALIDACOES], ignore_index=True)


@b.etapa
def shap(b):
    """Importância por |SHAP| médio no modelo híbrido ajustado em todo o painel."""
    imp = dz.importancia_shap(_painel())
    imp.to_csv(b.saida / "shap_hibrido.csv", header=["media_abs_shap"])
    b.parte("shap", imp.round(4).to_dict())


@b.etapa
def figuras(b):
    """Tabelas de validação e gráfico de precisão média por modelo e esquema."""
    import matplotlib.pyplot as plt
    estilo.aplicar()
    val = _validacao()
    val.to_csv(b.saida / "validacao_por_dobra.csv", index=False)
    val.groupby(["esquema", "modelo"])[["auc", "ap", "bss"]].agg(["mean", "std"]).round(3).to_csv(b.saida / "validacao_resumo.csv")
    med = val.groupby(["esquema", "modelo"])[["auc", "ap", "bss"]].mean()
    prev = b.carregar_json("parte_painel")["prevalencia"]
    esquemas = list(VALIDACOES.values())
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    larg = 0.16
    for j, e in enumerate(esquemas):
        x = np.arange(len(MODELOS)) + (j - 2) * (larg + 0.01)
        ax.bar(x, [med.loc[(e, m), "ap"] for m in MODELOS], larg, color=estilo.SERIES[j], label=e)
    ax.axhline(prev, color=estilo.TINTA2, lw=0.8, ls=":")
    ax.text(len(MODELOS) - 0.45, prev + 0.01, "prevalência", fontsize=7, color=estilo.TINTA2, ha="right")
    ax.set_xticks(np.arange(len(MODELOS))); ax.set_xticklabels([m.replace(" (", "\n(") for m in MODELOS], fontsize=8)
    ax.set_ylabel("Precisão média (área PR)"); ax.set_title("Desempenho por modelo e esquema de validação")
    ax.legend(fontsize=7, ncol=1, loc="upper left")
    estilo.marca_simulacao(fig); fig.savefig(b.saida / "validacao_ap.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados em saidas/simulacao/deslizamentos/resumo.json."""
    p = b.partes()
    med = _validacao().groupby(["esquema", "modelo"])[["auc", "ap", "bss"]].mean()
    out = {"aviso": "SIMULACAO: dados sinteticos; nao sao resultados empiricos", **p["painel"], "n_jobs": dz.N_JOBS,
           "metricas": {f"{e} | {m}": med.loc[(e, m)].round(3).to_dict() for e, m in med.index}, "shap": p["shap"]}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    b.executar()
