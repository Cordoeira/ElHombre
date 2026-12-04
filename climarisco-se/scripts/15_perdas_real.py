"""Artigo 3 com DADOS REAIS: desastres ligados a chuva no estado do RJ e rendimento agrícola no Sudeste.

Dados: registros do Atlas Digital de Desastres (1991-2025, derivado de terceiro) e PAM/IBGE (1974-2024,
derivado de terceiro, conferido contra o SIDRA), mais o ONI. Faltam exposição municipal e chuva por
município, então os modelos aqui são formas reduzidas: ENSO direto na frequência, na severidade e no
rendimento, com efeito de ano para os choques comuns.

Etapas: dados_desastres -> desastres_ajuste -> desastres_resultados -> dados_safras -> safras_ajuste
        -> safras_resultados -> calibracao -> figuras -> resumo
Uso:    python scripts/15_perdas_real.py [--listar | --etapas a,b | --a-partir-de a | --forcar]
Requer: python scripts/10_dados_reais.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import inferencia  # noqa: E402

inferencia.preparar_cpus()
from climarisco import dados_reais as dr, enso, estilo, perdas  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402
from climarisco.inferencia import ic  # noqa: E402

b = Bloco("perdas_rj", "real", __doc__)
UF_DESASTRES = "RJ"
ANOS = (1992, 2025)                 # anos hidrológicos completos (jul-jun, rotulados pelo ano de janeiro)
ANO_REGIME = 2013                   # entrada do S2iD: muda o regime de notificação
CULTURAS = ["Milho", "Feijão", "Soja"]
X_REF = [(-1.0, "La Niña (−1,0)"), (0.0, "Neutro (0)"), (1.5, "El Niño (+1,5)")]


def _djf():
    return dr.enso_por_ano(enso.carregar_indice(RAIZ / "dados/enso/oni_v6_cpc.csv"), "DJF")


# ============================================================ desastres
@b.etapa
def dados_desastres(b):
    """Painel município x ano hidrológico de registros ligados a chuva no RJ e registros com prejuízo informado."""
    ev = dr.ler("atlas_sudeste_eventos", parse_dates=["data_evento"])
    ev = ev[(ev["uf"] == UF_DESASTRES) & (ev["grupo"] != "outros") & ev["ano_hidro"].between(*ANOS)]
    mun = dr.ler("municipios_sudeste").query("uf == @UF_DESASTRES").reset_index(drop=True)
    mun["mun"] = np.arange(len(mun))
    anos = np.arange(ANOS[0], ANOS[1] + 1)
    ev = ev.merge(mun[["cod_ibge", "mun", "nome"]], on="cod_ibge").assign(ano_idx=lambda d: d["ano_hidro"] - ANOS[0])
    cont = ev.groupby(["mun", "ano_idx"]).size()
    painel = pd.MultiIndex.from_product([mun["mun"], np.arange(len(anos))], names=["mun", "ano_idx"]).to_frame(index=False)
    painel["n"] = cont.reindex(pd.MultiIndex.from_frame(painel[["mun", "ano_idx"]])).fillna(0).astype(int).to_numpy()
    painel.to_csv(b.arq("painel.csv"), index=False)
    ev.to_csv(b.arq("eventos.csv"), index=False)
    mun.to_csv(b.arq("municipios.csv"), index=False)
    djf = _djf().reindex(anos)
    pd.DataFrame({"ano": anos, "oni_djf": djf.to_numpy(), "pos": (anos >= ANO_REGIME).astype(int),
                  "tend_pre": np.minimum(anos - ANO_REGIME, 0) / 10.0,
                  "registros": ev.groupby("ano_hidro").size().reindex(anos).fillna(0).astype(int).to_numpy(),
                  "prejuizo": ev.groupby("ano_hidro")["prejuizo"].sum().reindex(anos).fillna(0).to_numpy()}).to_csv(b.arq("anos.csv"), index=False)
    com_valor = ev["prejuizo"] > 0
    b.parte("dados_desastres", {
        "uf": UF_DESASTRES, "anos_hidrologicos": list(ANOS), "n_municipios": int(len(mun)), "n_registros": int(len(ev)),
        "por_tipo": ev["tipo"].value_counts().to_dict(),
        "municipios_com_registro": int(ev["mun"].nunique()),
        "registros_com_prejuizo": int(com_valor.sum()),
        "fracao_com_prejuizo": {"antes_de_2013": float(com_valor[ev["ano_hidro"] < ANO_REGIME].mean()),
                                "de_2013_em_diante": float(com_valor[ev["ano_hidro"] >= ANO_REGIME].mean())},
        "registros_por_ano": {"antes_de_2013": float(len(ev[ev["ano_hidro"] < ANO_REGIME]) / (ANO_REGIME - ANOS[0])),
                              "de_2013_em_diante": float(len(ev[ev["ano_hidro"] >= ANO_REGIME]) / (ANOS[1] - ANO_REGIME + 1))},
        "prejuizo_informado_total_bi": float(ev["prejuizo"].sum() / 1e9),
        "maior_registro_bi": float(ev["prejuizo"].max() / 1e9)})


@b.etapa
def desastres_ajuste(b):
    """NUTS dos modelos de frequência (binomial negativa) e de severidade (lognormal), com efeitos de município e de ano."""
    painel, ev, anos = pd.read_csv(b.arq("painel.csv")), pd.read_csv(b.arq("eventos.csv")), pd.read_csv(b.arq("anos.csv"))
    x = anos["oni_djf"].to_numpy()
    mf = perdas.ajustar_frequencia_real(painel, x, anos["pos"].to_numpy(), anos["tend_pre"].to_numpy(),
                                        aquec=1000, amostras=1000, alvo_aceite=0.95)
    com = ev[ev["prejuizo"] > 0]
    ms = perdas.ajustar_severidade_real(com, x, int(painel["mun"].max()) + 1, aquec=800, amostras=800)
    af, as_ = inferencia.amostras(mf), inferencia.amostras(ms)
    b.salvar_npz("freq", **af)
    b.salvar_npz("sev", **as_)
    res = np.log(com["prejuizo"].to_numpy()) - (as_["m0"].mean() + as_["m_enso"].mean() * x[com["ano_idx"]]
                                                 + as_["v"].mean(0)[com["mun"]] + as_["q"].mean(0)[com["ano_idx"]])
    from scipy import stats
    b.parte("desastres_ajuste", {
        "frequencia": inferencia.diagnostico(mf, ["a0", "a_enso", "a_reg", "a_tend", "tau_mun", "tau_ano", "phi"]),
        "severidade": inferencia.diagnostico(ms, ["m0", "m_enso", "tau_mun", "tau_ano", "s"]),
        "residuos_severidade": {"curtose_excesso": float(stats.kurtosis(res)), "assimetria": float(stats.skew(res)),
                                "n": int(len(res))}})


@b.etapa
def desastres_resultados(b):
    """Efeito do ENSO, do regime de notificação e dos choques de ano; prejuízo informado esperado por fase."""
    af, as_ = b.carregar_npz("freq"), b.carregar_npz("sev")
    anos, mun, ev = pd.read_csv(b.arq("anos.csv")), pd.read_csv(b.arq("municipios.csv")), pd.read_csv(b.arq("eventos.csv"))
    rr = np.exp(af["a_enso"])
    sev = np.exp(as_["m_enso"])
    p_valor = float((ev.loc[ev["ano_hidro"] >= ANO_REGIME, "prejuizo"] > 0).mean())
    parte = {
        "frequencia": {"razao_de_taxa_por_grau_ONI": {"media": float(rr.mean()), "ic90": ic(rr)},
                       "prob_efeito_positivo": float((af["a_enso"] > 0).mean()),
                       "razao_pos_2013": {"media": float(np.exp(af["a_reg"]).mean()), "ic90": ic(np.exp(af["a_reg"]), casas=2)},
                       "dp_choque_de_ano": {"media": float(af["tau_ano"].mean()), "ic90": ic(af["tau_ano"])},
                       "dp_entre_municipios": {"media": float(af["tau_mun"].mean()), "ic90": ic(af["tau_mun"])},
                       "phi": {"media": float(af["phi"].mean()), "ic90": ic(af["phi"])}},
        "severidade": {"razao_do_prejuizo_por_grau_ONI": {"media": float(sev.mean()), "ic90": ic(sev)},
                       "prob_efeito_positivo": float((as_["m_enso"] > 0).mean()),
                       "mediana_por_registro_milhoes": {"media": float(np.exp(as_["m0"]).mean() / 1e6), "ic90": ic(np.exp(as_["m0"]) / 1e6, casas=2)},
                       "dp_log": {"media": float(as_["s"].mean()), "ic90": ic(as_["s"])},
                       "dp_choque_de_ano": {"media": float(as_["tau_ano"].mean()), "ic90": ic(as_["tau_ano"])}},
        "fracao_de_registros_com_valor_pos_2013": p_valor}
    # anos com maior choque comum estimado (frequência)
    w = af["w"].mean(0)
    ordem = np.argsort(w)[::-1][:5]
    parte["maiores_choques_de_ano"] = [{"ano_hidrologico": int(anos["ano"][i]), "w": float(w[i]), "registros": int(anos["registros"][i]),
                                        "oni_djf": float(anos["oni_djf"][i])} for i in ordem]
    u = af["u"].mean(0)
    top = np.argsort(u)[::-1][:8]
    parte["municipios_com_maior_taxa"] = [{"municipio": mun["nome"][i], "taxa_relativa": float(np.exp(u[i])),
                                           "registros": int((ev["mun"] == i).sum())} for i in top]
    parte["frequencia"]["crescimento_por_decada_antes_de_2013"] = {"media": float(np.exp(af["a_tend"]).mean()), "ic90": ic(np.exp(af["a_tend"]), casas=2)}
    # preditiva de um ano no regime atual, por fase do ENSO: mediana e intervalo de 90% dos registros e do
    # prejuízo informado no estado. Inclui o choque do ano; é verificação do modelo, não previsão.
    linhas = {}
    for k, (x, rot) in enumerate(X_REF):
        n_sim, perda_sim = perdas.simular_ano_real(af, as_, x, p_valor, seed=k)
        linhas[rot] = {"registros_no_ano": {"mediana": float(np.median(n_sim)), "ic90": ic(n_sim, casas=0)},
                       "prejuizo_informado_milhoes": {"mediana": float(np.median(perda_sim) / 1e6), "ic90": ic(perda_sim / 1e6, casas=0)}}
    parte["por_fase"] = linhas
    obs = anos[anos["ano"] >= ANO_REGIME]
    parte["observado_pos_2013"] = {"anos": int(len(obs)), "registros_mediana": float(obs["registros"].median()),
                                   "registros_min_max": [int(obs["registros"].min()), int(obs["registros"].max())],
                                   "prejuizo_informado_mediano_milhoes": float(obs["prejuizo"].median() / 1e6),
                                   "prejuizo_informado_min_max_milhoes": [float(obs["prejuizo"].min() / 1e6), float(obs["prejuizo"].max() / 1e6)]}
    b.parte("desastres_resultados", parte)


# ============================================================ safras
@b.etapa
def dados_safras(b):
    """Primeiro estágio: log-rendimento sem a média do município, agregado por UF e ano (1990-2024)."""
    pam = dr.ler("pam_sudeste")
    djf = _djf()
    quadros, info = [], {}
    for c in CULTURAS:
        g, n_mun = perdas.efeito_uf_ano(pam, c)
        g = g[g["n_mun"] >= 20]                              # UF-ano com pelo menos 20 municípios
        ufs_ok = g.groupby("uf")["ano"].count().loc[lambda s: s >= 30].index
        g = g[g["uf"].isin(ufs_ok)].assign(cultura=c, enso=lambda d: djf.reindex(d["ano"]).to_numpy())
        quadros.append(g)
        info[c] = {"municipios": n_mun, "ufs": sorted(ufs_ok), "anos": [int(g["ano"].min()), int(g["ano"].max())],
                   "pontos_uf_ano": int(len(g))}
    pd.concat(quadros).to_csv(b.arq("safras_uf_ano.csv"), index=False)
    b.parte("dados_safras", info)


@b.etapa
def safras_ajuste(b):
    """Segundo estágio: efeito UF-ano contra tendência quadrática e ONI de DJF, por cultura."""
    d = pd.read_csv(b.arq("safras_uf_ano.csv"))
    diag = {}
    for c in CULTURAS:
        t = d[d["cultura"] == c].copy()
        ufs = sorted(t["uf"].unique())
        t["uf_idx"] = t["uf"].map({u: i for i, u in enumerate(ufs)})
        t["t"] = (t["ano"] - 2007) / 10.0
        mc = perdas.ajustar_safra_uf(t, aquec=1000, amostras=1000, alvo_aceite=0.97)
        am = inferencia.amostras(mc)
        b.salvar_npz(f"safra_{c}", b=am["b"], b0=am["b0"], s=am["s"], tau_b=am["tau_b"])
        b.salvar_json(f"safra_{c}_ufs", ufs)
        diag[c] = inferencia.diagnostico(mc, ["b0", "tau_b", "g0", "g1", "g2", "s"])
    b.parte("safras_ajuste", diag)


@b.etapa
def safras_resultados(b):
    """Variação percentual do rendimento por grau de ONI de DJF, por cultura e UF."""
    parte = {}
    for c in CULTURAS:
        am, ufs = b.carregar_npz(f"safra_{c}"), b.carregar_json(f"safra_{c}_ufs")
        pct = 100 * (np.exp(am["b"]) - 1)
        parte[c] = {"media_do_sudeste_pct_por_grau": {"media": float((100 * (np.exp(am["b0"]) - 1)).mean()),
                                                       "ic90": ic(100 * (np.exp(am["b0"]) - 1), casas=1)},
                    "prob_efeito_negativo": float((am["b0"] < 0).mean()),
                    "por_uf": {u: {"pct_por_grau": float(pct[:, i].mean()), "ic90": ic(pct[:, i], casas=1),
                                   "prob_negativo": float((pct[:, i] < 0).mean()),
                                   "dp_residual_pct": float(100 * am["s"][:, i].mean())} for i, u in enumerate(ufs)}}
    b.parte("safras_resultados", parte)


# ============================================================ calibração, figuras e resumo
@b.etapa
def calibracao(b):
    """Grava os parâmetros estimados aqui para os geradores sintéticos (script 05 com --calibrado)."""
    af, as_ = b.carregar_npz("freq"), b.carregar_npz("sev")
    cal = {"origem": "RJ, Atlas de Desastres 1992-2025 (scripts/15_perdas_real.py), médias a posteriori",
           "n_mun": int(af["u"].shape[1]),
           "perdas": {"a0": float((af["a0"] + af["a_reg"]).mean()), "a_enso": float(af["a_enso"].mean()),
                      "tau_mun": float(af["tau_mun"].mean()), "phi": float(af["phi"].mean()),
                      "m0": float(as_["m0"].mean()), "s": float(as_["s"].mean())}}
    (dr.PROCESSADOS / "calibracao_perdas.json").write_text(json.dumps(cal, indent=1))


@b.etapa
def figuras(b):
    """Registros por ano hidrológico com a fase do ENSO, e efeito do ENSO no rendimento por cultura e UF."""
    import matplotlib.pyplot as plt
    estilo.aplicar()
    anos = pd.read_csv(b.arq("anos.csv"))
    fase = np.select([anos["oni_djf"] <= -0.5, anos["oni_djf"] >= 0.5], [0, 2], default=1)
    fig, ax = plt.subplots(figsize=(8.4, 3.2))
    for f, nome in enumerate(enso.FASES):
        m = fase == f
        ax.bar(anos["ano"][m], anos["registros"][m], color=estilo.COR_FASE[nome], label=nome, width=0.8)
    ax.axvline(ANO_REGIME - 0.5, color=estilo.TINTA2, lw=0.8, ls=":")
    ax.text(ANO_REGIME - 0.3, ax.get_ylim()[1] * 0.95, "S2iD (2013)", fontsize=7, color=estilo.TINTA2, va="top")
    ax.set_xlabel("Ano hidrológico (julho a junho)"); ax.set_ylabel("Registros")
    ax.set_title("Desastres ligados a chuva registrados no estado do RJ, por fase do ENSO em DJF")
    ax.legend(fontsize=7, ncol=3, loc="upper left")
    fig.savefig(b.saida / "registros_rj_por_ano.png"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    y, rot = 0, []
    for k, c in enumerate(CULTURAS):
        am, ufs = b.carregar_npz(f"safra_{c}"), b.carregar_json(f"safra_{c}_ufs")
        pct = 100 * (np.exp(am["b"]) - 1)
        for i, u in enumerate(ufs):
            lo, hi = np.quantile(pct[:, i], [0.05, 0.95])
            ax.plot([lo, hi], [y, y], color=estilo.SERIES[k], lw=2)
            ax.plot(pct[:, i].mean(), y, "o", color=estilo.SERIES[k], ms=5, label=c if i == 0 else None)
            rot.append(f"{c}, {u}"); y += 1
        y += 0.5
    ax.axvline(0, color=estilo.EIXO, lw=1)
    ax.set_yticks(_posicoes(CULTURAS, b)); ax.set_yticklabels(rot, fontsize=7); ax.invert_yaxis()
    ax.set_xlabel("Variação do rendimento por +1 °C de ONI em DJF (%)")
    ax.set_title("ENSO e rendimento agrícola no Sudeste, 1990-2024\nmédia a posteriori e IC 90%")
    ax.legend(fontsize=7, loc="lower right")
    fig.savefig(b.saida / "enso_rendimento.png"); plt.close(fig)


def _posicoes(culturas, b):
    pos, y = [], 0.0
    for c in culturas:
        for _ in b.carregar_json(f"safra_{c}_ufs"):
            pos.append(y); y += 1
        y += 0.5
    return pos


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/real/perdas_rj/resumo.json."""
    p = b.partes()
    out = {"aviso": "DADOS REAIS de fonte derivada (ver dados/procedencia.json). Prejuízo = prejuízos públicos e privados "
                    "INFORMADOS; conferir se os valores são correntes ou corrigidos antes de qualquer uso.",
           "desastres": {**p["dados_desastres"], "diagnostico": p["desastres_ajuste"], **p["desastres_resultados"]},
           "safras": {"dados": p["dados_safras"], "diagnostico": p["safras_ajuste"], **p["safras_resultados"]}}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    b.executar()
