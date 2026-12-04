"""Perdas por desastre ligado a chuva no RJ com exposição e dano material (DADOS REAIS).

Refaz o modelo de frequência e severidade do script 15 com o que faltava nele: a população do
município como covariável, a perda total (danos materiais + prejuízos) do arquivo oficial do Atlas
como resposta, e erro t de Student na severidade para os registros discrepantes. Pergunta: depois de
descontar população, regime de notificação e choques comuns de ano, o ENSO altera a frequência ou o
tamanho das perdas? E onde fica Nova Friburgo?

Os valores entram COMO INFORMADOS (a moeda do Atlas não está confirmada); a tendência temporal da
severidade absorve o nível de preços. Perda informada não é perda ocorrida.

Etapas: dados -> ajuste -> resultados -> verificacao -> figuras -> resumo
Uso:    python scripts/17_perdas_exposicao.py [--listar | --etapas a,b | --a-partir-de a | --forcar]
Requer: scripts 10 (com o arquivo oficial do Atlas) e 16 (exposição)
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

b = Bloco("perdas_exposicao", "real", __doc__)
ANOS = (1992, 2025)                 # anos hidrológicos completos
ANO_REGIME = 2013
MUNICIPIO = "Nova Friburgo"
X_REF = [(-1.0, "La Niña (−1,0)"), (0.0, "Neutro (0)"), (1.5, "El Niño (+1,5)"), (2.0, "El Niño forte (+2,0)")]


@b.etapa
def dados(b):
    """Painel município x ano hidrológico com população, e registros com perda total informada."""
    ev = dr.ler("atlas_sudeste_eventos", parse_dates=["data_evento"])
    if ev["danos_materiais"].isna().all():
        raise SystemExit("a tabela do Atlas veio do derivado, sem danos materiais: rode `python -m climarisco.download atlas` e o script 10")
    ev = ev[(ev["uf"] == "RJ") & (ev["grupo"] != "outros") & ev["ano_hidro"].between(*ANOS)]
    mun = dr.ler("municipios_sudeste").query("uf == 'RJ'").reset_index(drop=True)
    mun["mun"] = np.arange(len(mun))
    anos = np.arange(ANOS[0], ANOS[1] + 1)
    expo = dr.ler("rj_exposicao_municipio")
    # município instalado depois de 1991 não tem população antes do primeiro censo em que aparece:
    # repete-se a primeira disponível (aproximação declarada; afeta 22 municípios pequenos)
    pop = expo.pivot(index="cod_ibge", columns="ano", values="populacao").bfill(axis=1).reindex(columns=anos)
    pop_ref = float(np.exp(np.log(pop.to_numpy()).mean()))
    painel = pd.MultiIndex.from_product([mun["mun"], np.arange(len(anos))], names=["mun", "ano_idx"]).to_frame(index=False)
    painel["lpop"] = np.log(pop.loc[mun["cod_ibge"]].to_numpy().ravel() / pop_ref)
    ev = ev.merge(mun[["cod_ibge", "mun", "nome"]], on="cod_ibge").assign(ano_idx=lambda d: d["ano_hidro"] - ANOS[0])
    painel["n"] = ev.groupby(["mun", "ano_idx"]).size().reindex(pd.MultiIndex.from_frame(painel[["mun", "ano_idx"]])).fillna(0).astype(int).to_numpy()
    ev = ev.merge(painel[["mun", "ano_idx", "lpop"]], on=["mun", "ano_idx"]).rename(columns={"perda_total": "perda"})
    djf = dr.enso_por_ano(enso.carregar_indice(RAIZ / "dados/enso/oni_v6_cpc.csv"), "DJF").reindex(anos)
    pd.DataFrame({"ano": anos, "oni_djf": djf.to_numpy(), "pos": (anos >= ANO_REGIME).astype(int),
                  "tend_pre": np.minimum(anos - ANO_REGIME, 0) / 10.0, "t_dec": (anos - anos.mean()) / 10.0,
                  "registros": ev.groupby("ano_hidro").size().reindex(anos).fillna(0).astype(int).to_numpy(),
                  "perda": ev.groupby("ano_hidro")["perda"].sum().reindex(anos).fillna(0).to_numpy()}).to_csv(b.arq("anos.csv"), index=False)
    painel.to_csv(b.arq("painel.csv"), index=False); ev.to_csv(b.arq("eventos.csv"), index=False); mun.to_csv(b.arq("municipios.csv"), index=False)
    com = ev["perda"] > 0
    b.parte("dados", {"anos_hidrologicos": list(ANOS), "n_municipios": int(len(mun)), "n_registros": int(len(ev)),
                      "registros_com_perda_total": int(com.sum()), "populacao_de_referencia": round(pop_ref),
                      "fracao_com_valor": {"antes_de_2013": float(com[ev["ano_hidro"] < ANO_REGIME].mean()),
                                           "de_2013_em_diante": float(com[ev["ano_hidro"] >= ANO_REGIME].mean())},
                      "perda_total_informada_bi": float(ev["perda"].sum() / 1e9)})


@b.etapa
def ajuste(b):
    """NUTS da frequência (binomial negativa) e da severidade (t de Student no log da perda total), com população."""
    painel, ev, anos = pd.read_csv(b.arq("painel.csv")), pd.read_csv(b.arq("eventos.csv")), pd.read_csv(b.arq("anos.csv"))
    x = anos["oni_djf"].to_numpy()
    mf = perdas.ajustar_frequencia_expo(painel, x, anos["pos"].to_numpy(), anos["tend_pre"].to_numpy(),
                                        aquec=1000, amostras=1000, alvo_aceite=0.95)
    com = ev[ev["perda"] > 0]
    ms = perdas.ajustar_severidade_expo(com, x, anos["t_dec"].to_numpy(), int(painel["mun"].max()) + 1,
                                        aquec=1000, amostras=1000, alvo_aceite=0.95)
    b.salvar_npz("freq", **inferencia.amostras(mf)); b.salvar_npz("sev", **inferencia.amostras(ms))
    b.parte("ajuste", {"frequencia": inferencia.diagnostico(mf, ["a0", "a_pop", "a_enso", "a_reg", "a_tend", "tau_mun", "tau_ano", "phi"]),
                       "severidade": inferencia.diagnostico(ms, ["m0", "m_pop", "m_enso", "m_t", "tau_mun", "tau_ano", "s", "nu"])})


def _preditiva(af, sv, lpop, x, t_dec, p_valor, n_sim=4000, seed=0, mun=None):
    """Um ano no regime atual sob ENSO = x: registros e perda total informada, no estado ou em um município."""
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, len(af["a0"]), n_sim), rng.integers(0, len(sv["m0"]), n_sim)
    w, q = rng.normal(0, af["tau_ano"][i]), rng.normal(0, sv["tau_ano"][j])
    sel = slice(None) if mun is None else [mun]
    lam = np.exp(af["a0"][i, None] + af["a_reg"][i, None] + af["a_pop"][i, None] * lpop[None, sel] + af["u"][i][:, sel]
                 + af["a_enso"][i, None] * x + w[:, None])
    phi = af["phi"][i, None]
    n = rng.negative_binomial(phi, phi / (phi + lam))
    k = rng.binomial(n, p_valor)
    mu = (sv["m0"][j, None] + sv["m_pop"][j, None] * lpop[None, sel] + sv["m_enso"][j, None] * x + sv["m_t"][j, None] * t_dec
          + sv["v"][j][:, sel] + q[:, None])
    tot = np.zeros(mu.shape)
    for c in range(1, int(k.max()) + 1):
        m = k >= c
        esc = np.broadcast_to(sv["s"][j, None], mu.shape)[m]
        gl = np.broadcast_to(sv["nu"][j, None], mu.shape)[m]
        tot[m] += np.exp(mu[m] + esc * rng.standard_t(gl))
    return n.sum(1), tot.sum(1)


@b.etapa
def resultados(b):
    """Efeito do ENSO, elasticidade à população, posição de Nova Friburgo e preditiva de um ano por fase."""
    af, sv = b.carregar_npz("freq"), b.carregar_npz("sev")
    painel, ev, anos, mun = (pd.read_csv(b.arq(f"{n}.csv")) for n in ("painel", "eventos", "anos", "municipios"))
    ult = int(painel["ano_idx"].max())
    lpop = painel[painel["ano_idx"] == ult].sort_values("mun")["lpop"].to_numpy()
    t_dec = float(anos["t_dec"].iloc[-1])
    p_valor = float((ev.loc[ev["ano_hidro"] >= ANO_REGIME, "perda"] > 0).mean())
    nf = int(mun.loc[mun["nome"] == MUNICIPIO, "mun"].iloc[0])
    r = lambda a, casas=3: {"media": float(np.mean(a)), "ic90": ic(a, casas=casas)}  # noqa: E731
    u, v = af["u"].mean(0), sv["v"].mean(0)
    parte = {
        "frequencia": {"razao_de_taxa_por_grau_ONI": r(np.exp(af["a_enso"])), "prob_efeito_positivo": float((af["a_enso"] > 0).mean()),
                       "elasticidade_populacao": r(af["a_pop"]), "razao_pos_2013": r(np.exp(af["a_reg"]), 2),
                       "dp_choque_de_ano": r(af["tau_ano"]), "dp_entre_municipios": r(af["tau_mun"])},
        "severidade": {"razao_da_perda_por_grau_ONI": r(np.exp(sv["m_enso"])), "prob_efeito_positivo": float((sv["m_enso"] > 0).mean()),
                       "elasticidade_populacao": r(sv["m_pop"]), "crescimento_por_decada": r(np.exp(sv["m_t"]), 2),
                       "graus_de_liberdade_t": r(sv["nu"], 1), "dp_escala_log": r(sv["s"]), "dp_choque_de_ano": r(sv["tau_ano"]),
                       "dp_entre_municipios": r(sv["tau_mun"])},
        "fracao_de_registros_com_valor_pos_2013": p_valor,
        "nova_friburgo": {
            "taxa_relativa_descontada_a_populacao": r(np.exp(af["u"][:, nf]), 2), "posicao_na_taxa_entre_92": int((u > u[nf]).sum()) + 1,
            "perda_relativa_por_registro": r(np.exp(sv["v"][:, nf]), 2), "posicao_na_perda_por_registro_entre_92": int((v > v[nf]).sum()) + 1},
        "municipios_com_maior_taxa_descontada_a_populacao": [{"municipio": mun["nome"][i], "taxa_relativa": round(float(np.exp(u[i])), 2)}
                                                             for i in np.argsort(u)[::-1][:8]],
        "municipios_com_maior_perda_por_registro": [{"municipio": mun["nome"][i], "perda_relativa": round(float(np.exp(v[i])), 2)}
                                                    for i in np.argsort(v)[::-1][:8]]}
    por_fase = {}
    for k, (x, rot) in enumerate(X_REF):
        n_e, l_e = _preditiva(af, sv, lpop, x, t_dec, p_valor, seed=k)
        n_m, l_m = _preditiva(af, sv, lpop, x, t_dec, p_valor, seed=100 + k, mun=nf)
        por_fase[rot] = {"estado": {"registros": {"mediana": float(np.median(n_e)), "ic90": ic(n_e, casas=0)},
                                    "perda_informada_milhoes": {"mediana": float(np.median(l_e) / 1e6), "ic90": ic(l_e / 1e6, casas=0)}},
                         "nova_friburgo": {"prob_de_ao_menos_um_registro": float((n_m > 0).mean()),
                                           "registros_media": float(n_m.mean()),
                                           "perda_informada_milhoes": {"mediana": float(np.median(l_m) / 1e6), "p95": float(np.quantile(l_m, 0.95) / 1e6),
                                                                       "p99": float(np.quantile(l_m, 0.99) / 1e6)}}}
    parte["preditiva_de_um_ano_no_regime_atual"] = por_fase
    b.parte("resultados", parte)


@b.etapa
def verificacao(b):
    """Verificação preditiva: os registros anuais observados no estado caem no intervalo previsto para aquele ano?"""
    af = b.carregar_npz("freq")
    painel, anos = pd.read_csv(b.arq("painel.csv")), pd.read_csv(b.arq("anos.csv"))
    rng = np.random.default_rng(0)
    i = rng.integers(0, len(af["a0"]), 1000)
    T, M = len(anos), int(painel["mun"].max()) + 1
    lpop = painel.sort_values(["ano_idx", "mun"])["lpop"].to_numpy().reshape(T, M)
    lam = np.exp(af["a0"][i, None, None] + af["a_pop"][i, None, None] * lpop[None] + af["u"][i][:, None, :]
                 + (af["a_enso"][i, None] * anos["oni_djf"].to_numpy()[None] + af["a_reg"][i, None] * anos["pos"].to_numpy()[None]
                    + af["a_tend"][i, None] * anos["tend_pre"].to_numpy()[None] + af["w"][i])[:, :, None])
    phi = af["phi"][i, None, None]
    sim = rng.negative_binomial(phi, phi / (phi + lam)).sum(2)                  # (amostras, anos)
    lo, hi = np.quantile(sim, [0.05, 0.95], axis=0)
    obs = anos["registros"].to_numpy()
    pd.DataFrame({"ano": anos["ano"], "observado": obs, "previsto_mediana": np.median(sim, 0), "p05": lo, "p95": hi}).to_csv(
        b.saida / "verificacao_registros_por_ano.csv", index=False)
    zeros_obs = float((painel["n"] == 0).mean())
    b.parte("verificacao", {"cobertura_do_intervalo_de_90pct": float(((obs >= lo) & (obs <= hi)).mean()), "anos": int(T),
                            "fracao_de_celulas_sem_registro": {"observada": zeros_obs},
                            "nota": "Usa o choque de ano estimado: confere o ajuste, não a previsão de um ano novo."})


@b.etapa
def figuras(b):
    """Efeitos estimados (razões com IC 90%) e verificação preditiva dos registros anuais do estado."""
    import matplotlib.pyplot as plt
    estilo.aplicar()
    af, sv = b.carregar_npz("freq"), b.carregar_npz("sev")
    ver = pd.read_csv(b.saida / "verificacao_registros_por_ano.csv")
    itens = [("Frequência: +1 °C de ONI", np.exp(af["a_enso"]), estilo.AZUL), ("Frequência: dobrar a população", 2 ** af["a_pop"], estilo.AZUL),
             ("Frequência: regime pós-2013", np.exp(af["a_reg"]), estilo.AZUL),
             ("Perda por registro: +1 °C de ONI", np.exp(sv["m_enso"]), estilo.LARANJA),
             ("Perda por registro: dobrar a população", 2 ** sv["m_pop"], estilo.LARANJA)]
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 3.4), layout="constrained", gridspec_kw={"width_ratios": [1, 1.25]})
    for y, (rot, a, cor) in enumerate(itens):
        lo, hi = np.quantile(a, [0.05, 0.95])
        axs[0].plot([lo, hi], [y, y], color=cor, lw=2.2); axs[0].plot(np.mean(a), y, "o", color=cor, ms=5)
    axs[0].axvline(1, color=estilo.EIXO, lw=1); axs[0].set_xscale("log")
    axs[0].set_yticks(range(len(itens)), [i[0] for i in itens], fontsize=7.5); axs[0].invert_yaxis(); axs[0].grid(axis="y", visible=False)
    axs[0].set_xlabel("Razão (1 = sem efeito), média e IC 90%"); axs[0].set_title("Efeitos estimados, RJ, 1992-2025")
    axs[1].fill_between(ver["ano"], ver["p05"], ver["p95"], color=estilo.AZUL, alpha=0.2, lw=0, label="Previsto pelo modelo (IC 90%)")
    axs[1].plot(ver["ano"], ver["previsto_mediana"], color=estilo.AZUL, lw=1.4)
    axs[1].plot(ver["ano"], ver["observado"], "o", color=estilo.TINTA, ms=3.5, label="Observado")
    axs[1].axvline(ANO_REGIME - 0.5, color=estilo.TINTA2, lw=0.8, ls=":")
    axs[1].set_xlabel("Ano hidrológico"); axs[1].set_ylabel("Registros no estado")
    axs[1].set_title("Verificação: registros ligados a chuva por ano"); axs[1].legend(fontsize=7, loc="upper left")
    fig.savefig(b.saida / "perdas_exposicao.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/real/perdas_exposicao/resumo.json."""
    out = {"aviso": "DADOS REAIS (Atlas oficial e IBGE). Perda total = danos materiais + prejuízos, COMO INFORMADOS; a moeda do "
                    "Atlas não está confirmada e só parte dos registros informa valor.", **b.partes()}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    b.executar()
