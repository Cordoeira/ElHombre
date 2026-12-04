"""Cadeia de Markov bayesiana das fases do ENSO com dados reais (ONI v6 e RONI, NOAA/CPC).

Etapas: dados -> ajuste -> validacao -> eventos_fortes -> previsao -> figuras -> resumo
Uso:    python scripts/01_enso_markov.py [--listar | --etapas a,b | --a-partir-de a | --forcar]
Saídas em saidas/real/enso/; intermediários em cache/enso/.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import enso, estilo  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

INDICES = {"ONI": RAIZ / "dados/enso/oni_v6_cpc.csv", "RONI": RAIZ / "dados/enso/roni_v5_cpc.csv"}
HORIZONTE = 6
b = Bloco("enso", "real", __doc__)


def _sazonal(nome):
    return pd.read_csv(b.arq(f"{nome}_sazonal.csv"))


def _rotulos(e0: int, a0: int, passos: int) -> list[str]:
    rot = []
    for h in range(passos):
        e, ano = (e0 + 1 + h) % 4, a0 + (e0 + 1 + h) // 4
        rot.append(f"{enso.ESTACOES[e]} {ano}" if e != 0 else f"DJF {ano - 1}/{str(ano)[2:]}")
    return rot


@b.etapa
def dados(b):
    """Lê as tabelas dos índices e classifica as fases nas quatro estações sem sobreposição."""
    parte = {}
    for nome, arq in INDICES.items():
        longo = enso.carregar_indice(arq)
        saz = enso.serie_sazonal(longo)
        longo.to_csv(b.arq(f"{nome}_longo.csv"), index=False)
        saz.to_csv(b.arq(f"{nome}_sazonal.csv"), index=False)
        fase, est = saz["fase"].to_numpy(), saz["est"].to_numpy()
        parte[nome] = {"n_estacoes": int(len(saz)), "n_transicoes": int(len(saz) - 1),
                       "periodo": f"{enso.ESTACOES[est[0]]} {saz['ano'].iloc[0]} a {enso.ESTACOES[est[-1]]} {saz['ano'].iloc[-1]}",
                       "freq_fases": dict(zip(enso.FASES, np.round(np.bincount(fase, minlength=3) / len(fase), 3).tolist()))}
    b.parte("dados", parte)


@b.etapa
def ajuste(b):
    """Contagens, posteriori Dirichlet (homogênea e periódica) e fatores de Bayes entre estruturas."""
    parte = {}
    for nome in INDICES:
        saz = _sazonal(nome)
        fase, est = saz["fase"].to_numpy(), saz["est"].to_numpy()
        hom, per = enso.contagens(fase, est)
        am_h, am_p = enso.amostrar_posteriori(hom, seed=1), enso.amostrar_posteriori(per, seed=2)
        b.salvar_npz(f"{nome}_posteriori", hom=hom, per=per, am_h=am_h, am_p=am_p)
        enso.resumo_matriz(am_h).to_csv(b.saida / f"{nome}_matriz_homogenea.csv", index=False)
        pd.DataFrame(hom, index=enso.FASES, columns=enso.FASES).to_csv(b.saida / f"{nome}_contagens.csv")
        reg = [(enso.ESTACOES[e], enso.ESTACOES[(e + 1) % 4], enso.FASES[i], enso.FASES[j], int(per[e, i, j]),
                am_p[:, e, i, j].mean(), *np.quantile(am_p[:, e, i, j], [0.025, 0.975]))
               for e in range(4) for i in range(3) for j in range(3)]
        pd.DataFrame(reg, columns=["origem", "destino", "de", "para", "n", "media", "ic2.5", "ic97.5"]).to_csv(
            b.saida / f"{nome}_matrizes_periodicas.csv", index=False)
        comp = enso.comparar_modelos(fase, est)
        comp.to_csv(b.saida / f"{nome}_comparacao_modelos.csv", index=False)
        pi = enso.estacionaria(am_h)
        perm = 1.0 / (1.0 - np.einsum("nii->ni", am_h))          # permanência esperada, em estações
        parte[nome] = {"matriz_media": np.round(am_h.mean(0), 3), "contagens": hom.astype(int),
                       "estacionaria_media": np.round(pi.mean(0), 3),
                       "estacionaria_ic95": np.round(np.quantile(pi, [0.025, 0.975], axis=0), 3),
                       "permanencia_estacoes_media": np.round(perm.mean(0), 2),
                       "permanencia_estacoes_ic95": np.round(np.quantile(perm, [0.025, 0.975], axis=0), 2),
                       "comparacao": comp.round(2).to_dict(orient="records")}
    b.parte("ajuste", parte)


@b.etapa
def validacao(b):
    """Previsão fora da amostra em janela expansiva (1980 em diante) e RPSS com bootstrap por ano."""
    parte = {}
    for nome in INDICES:
        val = enso.validacao_expansiva(_sazonal(nome), inicio=1980)
        val.to_csv(b.arq(f"{nome}_validacao_bruta.csv"), index=False)
        g = enso.resumo_validacao(val)
        g.to_csv(b.saida / f"{nome}_validacao.csv")
        parte[nome] = {"validacao": g.round(3).reset_index().to_dict(orient="records")}
    b.parte("validacao", parte)


@b.etapa
def eventos_fortes(b):
    """O que veio nas quatro estações seguintes a cada DJF com índice >= 1,5."""
    parte = {}
    for nome in INDICES:
        pos = enso.apos_el_nino_forte(_sazonal(nome), 1.5)
        pos.to_csv(b.saida / f"{nome}_apos_el_nino_forte.csv", index=False)
        parte[nome] = {"apos_el_nino_forte": pos.to_dict(orient="records")}
    b.parte("eventos_fortes", parte)


@b.etapa
def previsao(b):
    """Propaga a posteriori da cadeia periódica a partir da última estação observada."""
    parte = {}
    for nome in INDICES:
        saz = _sazonal(nome)
        am_p = b.carregar_npz(f"{nome}_posteriori")["am_p"]
        f0, e0, a0 = int(saz["fase"].iloc[-1]), int(saz["est"].iloc[-1]), int(saz["ano"].iloc[-1])
        prev = enso.prever(am_p, f0, e0, HORIZONTE)
        rot = _rotulos(e0, a0, HORIZONTE)
        reg = [(rot[h], enso.FASES[j], prev[:, h, j].mean(), *np.quantile(prev[:, h, j], [0.025, 0.975]))
               for h in range(HORIZONTE) for j in range(3)]
        tprev = pd.DataFrame(reg, columns=["estacao", "fase", "prob_media", "ic2.5", "ic97.5"])
        tprev.to_csv(b.saida / f"{nome}_previsao.csv", index=False)
        b.salvar_npz(f"{nome}_previsao", prev=prev)
        parte[nome] = {"estado_inicial": f"{enso.ESTACOES[e0]} {a0} = {enso.FASES[f0]} ({saz['valor'].iloc[-1]:+.1f})",
                       "rotulos": rot, "previsao": tprev.round(3).to_dict(orient="records")}
    b.parte("previsao", parte)


@b.etapa
def figuras(b):
    """Série com fases, persistência por estação, previsão e habilidade por horizonte."""
    import matplotlib.pyplot as plt
    estilo.aplicar()
    pp = b.carregar_json("parte_previsao")
    for nome in INDICES:
        longo = pd.read_csv(b.arq(f"{nome}_longo.csv"))
        am_p = b.carregar_npz(f"{nome}_posteriori")["am_p"]
        prev = b.carregar_npz(f"{nome}_previsao")["prev"]
        g = pd.read_csv(b.saida / f"{nome}_validacao.csv", index_col=0)

        fig, ax = plt.subplots(figsize=(9, 2.8))
        t = longo["ano"] + (longo["ordem"] + 0.5) / 12
        v = longo["valor"].to_numpy()
        ax.fill_between(t, 0, v, where=v >= 0.5, color=estilo.LARANJA, alpha=0.85, lw=0, label="El Niño (≥ +0,5)")
        ax.fill_between(t, 0, v, where=v <= -0.5, color=estilo.AZUL, alpha=0.85, lw=0, label="La Niña (≤ −0,5)")
        ax.plot(t, v, color=estilo.TINTA, lw=0.8)
        ax.axhline(0, color=estilo.EIXO, lw=0.8)
        for y in (0.5, -0.5):
            ax.axhline(y, color=estilo.TINTA2, lw=0.6, ls=":")
        ax.set_ylabel(f"{nome} (°C)"); ax.set_xlim(1950, 2027.5)
        ax.set_title(f"{nome}, trimestres móveis, 1950 a {longo['trimestre'].iloc[-1]} {longo['ano'].iloc[-1]}")
        ax.legend(loc="upper left", ncol=2, fontsize=8)
        fig.savefig(b.saida / f"{nome}_serie.png"); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.2, 3.2))
        larg = 0.26
        for i, f in enumerate(enso.FASES):
            x = np.arange(4) + (i - 1) * (larg + 0.02)
            m = am_p[:, :, i, i].mean(0); lo, hi = np.quantile(am_p[:, :, i, i], [0.025, 0.975], axis=0)
            ax.bar(x, m, larg, color=estilo.COR_FASE[f], label=f)
            ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt="none", ecolor=estilo.TINTA, elinewidth=0.8, capsize=2)
        ax.set_xticks(np.arange(4)); ax.set_xticklabels([f"{enso.ESTACOES[e]}→{enso.ESTACOES[(e + 1) % 4]}" for e in range(4)])
        ax.set_ylim(0, 1); ax.set_ylabel("P(permanecer na fase)")
        ax.set_title(f"Persistência das fases por estação de origem ({nome})\nmédia a posteriori e IC 95%")
        ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.32), fontsize=8)
        fig.savefig(b.saida / f"{nome}_persistencia_sazonal.png"); plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.2, 3.2))
        x = np.arange(HORIZONTE)
        for j, f in enumerate(enso.FASES):
            m = prev[:, :, j].mean(0); lo, hi = np.quantile(prev[:, :, j], [0.025, 0.975], axis=0)
            ax.fill_between(x, lo, hi, color=estilo.COR_FASE[f], alpha=0.18, lw=0)
            ax.plot(x, m, color=estilo.COR_FASE[f], marker="o", ms=5, label=f)
        ax.set_xticks(x); ax.set_xticklabels(pp[nome]["rotulos"], fontsize=8); ax.set_ylim(0, 1); ax.set_xlim(-0.2, 5.2)
        ax.legend(ncol=3, loc="upper right", fontsize=8); ax.set_ylabel("Probabilidade")
        ax.set_title(f"Probabilidade das fases dado {pp[nome]['estado_inicial']}\ncadeia periódica, {nome}; faixa = IC 95% a posteriori")
        fig.savefig(b.saida / f"{nome}_previsao.png"); plt.close(fig)

        fig, ax = plt.subplots(figsize=(4.6, 3.0))
        ax.axhline(0, color=estilo.EIXO, lw=1)
        ax.errorbar(g.index, g["RPSS_per"], yerr=[g["RPSS_per"] - g["RPSS_per_ic2.5"], g["RPSS_per_ic97.5"] - g["RPSS_per"]],
                    color=estilo.AZUL, marker="o", ms=6, capsize=3, label="Cadeia periódica")
        ax.plot(g.index, g["RPSS_hom"], color=estilo.LARANJA, marker="s", ms=5, label="Cadeia homogênea")
        ax.set_xticks(list(g.index)); ax.set_xlabel("Horizonte (estações)"); ax.set_ylabel("RPSS vs. climatologia sazonal")
        ax.set_title(f"Habilidade fora da amostra, 1980 em diante ({nome})"); ax.legend(fontsize=8)
        fig.savefig(b.saida / f"{nome}_habilidade.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/real/enso/resumo.json."""
    partes = b.partes()
    out = {nome: {} for nome in INDICES}
    for p in partes.values():
        for nome in INDICES:
            out[nome].update({k: v for k, v in p[nome].items() if k != "rotulos"})
    import json
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    b.executar()
