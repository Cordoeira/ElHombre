"""Cauda das perdas por desastre ligado a chuva no RJ (DADOS REAIS): distribuição generalizada de Pareto.

O modelo do script 17 descreve bem o registro comum e mal o extremo: para Nova Friburgo, o percentil
99 da perda anual prevista fica uma ordem de grandeza abaixo do registro de janeiro de 2011. Aqui a
cauda é modelada à parte, pelo método dos excedentes acima de um limiar (POT): acima do limiar u, o
excedente relativo (L - u)/u segue uma GPD, com a escala dependente da população do município.

A perda anual de um município combina três peças: o número de registros (posteriori do script 17),
a chance de um registro informar valor e de esse valor passar do limiar, e o tamanho da perda (corpo
empírico abaixo do limiar, GPD acima). Daí saem a curva de excedência anual e o período de retorno
de uma perda como a de 2011.

MOEDA. As duas leituras são ajustadas: `deflacionado` (valores originais, a preços do ano do registro,
levados a reais do ano-base pelo IPCA) e `como_informado` (os originais, sem correção). A simulação anual
usa a deflacionada, porque precisa de uma moeda única.

TETO PELA EXPOSIÇÃO. Com forma perto de 1 a cauda não tem limite e os níveis de retorno longos passam
do que existe para perder. A etapa `teto` limita a perda de um município a kappa vezes o seu PIB
anual (kappa = 3 por padrão, ordem de grandeza da relação capital/produto; 2 e 5 como sensibilidade):
a GPD é reajustada com verossimilhança truncada à direita no teto de cada registro, e a simulação
anual sorteia da GPD truncada e limita também a soma do ano no município.

Etapas: dados -> limiar -> ajuste -> verificacao -> anual -> teto -> figuras -> resumo
Uso:    python scripts/18_perdas_cauda.py [--quantil 0.90] [--kappa 3] [--listar | --etapas a,b | --a-partir-de a | --forcar]
Requer: scripts 16 (exposição e IPCA) e 17 (frequência)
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
from climarisco import dados_reais as dr, estilo, perdas  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402
from climarisco.inferencia import ic  # noqa: E402

b = Bloco("perdas_cauda", "real", __doc__)
b.argumento("--quantil", type=float, default=0.90, help="quantil das perdas informadas usado como limiar")
b.argumento("--kappa", type=float, default=3.0, help="teto da perda de um município, em múltiplos do PIB anual")
KAPPAS_SENSIBILIDADE = (2.0, 5.0)
PROBS = np.array([0.5, 0.2, 0.1, 0.04, 0.02, 0.01, 0.005, 0.002, 0.001])
ORIGEM = RAIZ / "cache" / "perdas_exposicao"
MUNICIPIO = "Nova Friburgo"
LEITURAS = ["deflacionado", "como_informado"]
QUANTIS = [0.70, 0.80, 0.85, 0.90, 0.95]
ANO_REGIME = 2013
N_SIM = 200_000


def _eventos(b):
    return pd.read_csv(b.arq("eventos.csv"))


@b.etapa
def dados(b):
    """Registros com perda total informada, nas duas leituras de moeda, com a população do município."""
    if not (ORIGEM / "freq.npz").exists():
        raise SystemExit("rode antes `python scripts/17_perdas_exposicao.py`")
    ev = pd.read_csv(ORIGEM / "eventos.csv")
    fator = dr.ler("ipca_anual").set_index("ano")["fator_para_base"]
    ev = ev[ev["perda"] > 0].assign(fator=lambda d: d["ano"].map(fator)).dropna(subset=["fator"])
    ev["como_informado"], ev["deflacionado"] = ev["perda"], ev["perda"] * ev["fator"]
    ev[["protocolo", "nome", "mun", "ano", "ano_hidro", "ano_idx", "tipo", "lpop", "mortes", "como_informado", "deflacionado"]].to_csv(b.arq("eventos.csv"), index=False)
    maiores = ev.nlargest(8, "deflacionado")
    b.parte("dados", {"registros_com_valor": int(len(ev)), "ano_base": int(dr.ler("ipca_anual")["ano_base"].iloc[0]),
                      "maiores_registros": [{"municipio": r["nome"], "ano": int(r["ano"]), "tipo": r["tipo"],
                                             "deflacionado_bi": round(r["deflacionado"] / 1e9, 2), "como_informado_bi": round(r["como_informado"] / 1e9, 2)}
                                            for _, r in maiores.iterrows()],
                      "concentracao": {f"fracao_da_perda_nos_{k}_maiores": float(ev["deflacionado"].nlargest(k).sum() / ev["deflacionado"].sum()) for k in (1, 5, 10)}})


@b.etapa
def limiar(b):
    """Estabilidade da forma xi com o limiar (máxima verossimilhança) e excesso médio: sustenta a escolha do limiar."""
    from scipy import stats
    ev = _eventos(b)
    linhas = []
    for leitura in LEITURAS:
        y = ev[leitura].to_numpy()
        for q in QUANTIS:
            u = np.quantile(y, q)
            exc = (y[y > u] - u) / u
            xi, _, esc = stats.genpareto.fit(exc, floc=0)
            # erro-padrão assintótico de xi na máxima verossimilhança: (1 + xi) / sqrt(n)
            linhas.append({"leitura": leitura, "quantil": q, "limiar_milhoes": u / 1e6, "excedentes": int(len(exc)), "xi": xi,
                           "xi_ep": (1 + xi) / np.sqrt(len(exc)), "escala_relativa": esc, "excesso_medio_relativo": float(exc.mean())})
    t = pd.DataFrame(linhas)
    t.round(4).to_csv(b.saida / "limiar_estabilidade.csv", index=False)
    # estimador de Hill do índice de cauda, com os k maiores (independente do ajuste da GPD)
    hill = {}
    for leitura in LEITURAS:
        ordenado = np.sort(ev[leitura].to_numpy())[::-1]
        hill[leitura] = {int(k): float(np.mean(np.log(ordenado[:k] / ordenado[k]))) for k in (25, 50, 75, 100)}
    b.parte("limiar", {"quantil_adotado": b.opcoes.quantil, "estabilidade": t.round(3).to_dict(orient="records"), "hill_xi_por_k": hill})


@b.etapa
def ajuste(b):
    """NUTS da GPD dos excedentes relativos, nas duas leituras, com a escala dependente da população."""
    ev = _eventos(b)
    diag, lim = {}, {}
    for leitura in LEITURAS:
        y = ev[leitura].to_numpy()
        u = float(np.quantile(y, b.opcoes.quantil))
        ac = y > u
        mc = perdas.ajustar_cauda_gpd((y[ac] - u) / u, ev["lpop"].to_numpy()[ac], aquec=1500, amostras=1500, alvo_aceite=0.95)
        b.salvar_npz(f"gpd_{leitura}", **inferencia.amostras(mc))
        diag[leitura] = inferencia.diagnostico(mc)
        lim[leitura] = {"limiar": u, "excedentes": int(ac.sum()), "fracao_acima": float(ac.mean())}
    b.salvar_json("limiares", lim)
    r = lambda a: {"media": float(np.mean(a)), "ic90": ic(a)}  # noqa: E731
    am = {k: b.carregar_npz(f"gpd_{k}") for k in LEITURAS}
    b.parte("ajuste", {"diagnostico": diag, "limiares": {k: {"limiar_milhoes": v["limiar"] / 1e6, "excedentes": v["excedentes"]} for k, v in lim.items()},
                       "parametros": {k: {"xi": r(am[k]["xi"]), "prob_xi_maior_que_0_5": float((am[k]["xi"] > 0.5).mean()),
                                          "prob_xi_maior_que_1": float((am[k]["xi"] > 1).mean()),
                                          "escala_relativa_na_populacao_de_referencia": r(np.exp(am[k]["s0"])),
                                          "efeito_da_populacao_na_escala": r(am[k]["s_pop"])} for k in LEITURAS},
                       "leitura": "xi > 0,5: variância infinita; xi > 1: média infinita (a perda esperada não existe e o risco só se descreve por quantis)."})


@b.etapa
def verificacao(b):
    """A GPD ajustada reproduz o maior registro observado e os quantis altos dos excedentes?"""
    ev, lim = _eventos(b), b.carregar_json("limiares")
    rng = np.random.default_rng(0)
    out = {}
    for leitura in LEITURAS:
        am, u = b.carregar_npz(f"gpd_{leitura}"), lim[leitura]["limiar"]
        y, lp = ev[leitura].to_numpy(), ev["lpop"].to_numpy()
        ac = y > u
        i = rng.integers(0, len(am["xi"]), 4000)
        esc = np.exp(am["s0"][i, None] + am["s_pop"][i, None] * lp[ac][None, :])
        sim = u * (1 + perdas.gpd_sortear(rng, esc, am["xi"][i, None]))                 # (amostras, excedentes)
        mx = sim.max(1)
        obs_max = float(y.max())
        qs = {}
        for p in (0.5, 0.9):
            sq = np.quantile(sim, p, axis=1)
            qs[f"p{int(100 * p)}"] = {"observado_milhoes": float(np.quantile(y[ac], p) / 1e6), "previsto_ic90_milhoes": ic(sq / 1e6, casas=1)}
        out[leitura] = {"maior_registro_observado_bi": obs_max / 1e9, "maior_previsto_bi": {"mediana": float(np.median(mx) / 1e9), "ic90": ic(mx / 1e9, casas=2)},
                        "prob_de_maximo_previsto_superar_o_observado": float((mx >= obs_max).mean()), "quantis_dos_excedentes": qs}
    b.parte("verificacao", out)


def _simular(rng, af, am, lpop, sel, n_sim, u, zeta, corpo, p_valor, teto=None):
    """Perda anual somada nos municípios `sel` (índices), em reais do ano-base, e número de registros acima
    do limiar. `teto` (um valor por município): limita cada perda e a soma do ano em cada município."""
    i, j = rng.integers(0, len(af["a0"]), n_sim), rng.integers(0, len(am["xi"]), n_sim)
    w = rng.normal(0, af["tau_ano"][i])
    lam = np.exp(af["a0"][i, None] + af["a_reg"][i, None] + af["a_pop"][i, None] * lpop[None, sel] + af["u"][i][:, sel] + w[:, None])
    phi = af["phi"][i, None]
    k = rng.binomial(rng.negative_binomial(phi, phi / (phi + lam)), p_valor)          # registros com valor
    ke = rng.binomial(k, zeta)                                                        # dos quais, acima do limiar
    tot = np.zeros(k.shape)
    nb = k - ke
    for c in range(1, int(nb.max()) + 1):                                             # corpo: reamostra os registros abaixo do limiar
        m = nb >= c
        tot[m] += rng.choice(corpo, int(m.sum()))
    esc = np.exp(am["s0"][j, None] + am["s_pop"][j, None] * lpop[None, sel])
    xi = np.broadcast_to(am["xi"][j, None], k.shape)
    zt = None if teto is None else np.broadcast_to(np.maximum((teto[sel] - u) / u, 1e-6)[None, :], k.shape)
    for c in range(1, int(ke.max()) + 1):                                             # cauda: limiar + excedente da GPD
        m = ke >= c
        tot[m] += u * (1 + perdas.gpd_sortear(rng, esc[m], xi[m], z_teto=None if zt is None else zt[m]))
    if teto is not None:
        tot = np.minimum(tot, teto[sel][None, :])
    return tot.sum(1), ke.sum(1)


def _pib_base(mun):
    """PIB municipal em reais do ano-base, por código IBGE e ano; antes de 2002 e depois do último ano
    publicado repete-se o valor mais próximo."""
    ex = dr.ler("rj_exposicao_municipio")
    pib = ex.pivot(index="cod_ibge", columns="ano", values="pib_mil_base") * 1000
    return pib.dropna(axis=1, how="all").reindex(columns=range(1991, 2027)).bfill(axis=1).ffill(axis=1).loc[mun["cod_ibge"]]


@b.etapa
def anual(b):
    """Perda anual de Nova Friburgo e do estado no regime atual: curva de excedência e período de retorno de 2011."""
    ev, lim = _eventos(b), b.carregar_json("limiares")["deflacionado"]
    af, am = dict(np.load(ORIGEM / "freq.npz")), b.carregar_npz("gpd_deflacionado")
    painel, mun = pd.read_csv(ORIGEM / "painel.csv"), pd.read_csv(ORIGEM / "municipios.csv")
    todos = pd.read_csv(ORIGEM / "eventos.csv")
    p_valor = float((todos.loc[todos["ano_hidro"] >= ANO_REGIME, "perda"] > 0).mean())
    lpop = painel[painel["ano_idx"] == painel["ano_idx"].max()].sort_values("mun")["lpop"].to_numpy()
    nf = int(mun.loc[mun["nome"] == MUNICIPIO, "mun"].iloc[0])
    u, zeta = lim["limiar"], lim["fracao_acima"]
    corpo = ev.loc[ev["deflacionado"] <= u, "deflacionado"].to_numpy()
    rng = np.random.default_rng(1)

    def simular(sel, n_sim):
        return _simular(rng, af, am, lpop, sel, n_sim, u, zeta, corpo, p_valor)

    probs = PROBS
    out, curvas = {}, {}
    obs_nf = ev[ev["mun"] == nf].groupby("ano")["deflacionado"].sum()
    alvo = float(obs_nf.max())
    for nome, sel, n in ((MUNICIPIO, [nf], N_SIM), ("estado", list(range(len(lpop))), 20_000)):
        tot, ke = simular(sel, n)
        niveis = np.quantile(tot, 1 - probs)
        curvas[nome] = {"prob_anual": probs.tolist(), "perda": niveis.tolist()}
        out[nome] = {"prob_anual_de_alguma_perda_acima_do_limiar": float((ke > 0).mean()),
                     "perda_anual_bi_por_periodo_de_retorno": {f"{int(round(1 / p))} anos": round(float(v) / 1e9, 3) for p, v in zip(probs, niveis)}}
        if nome == MUNICIPIO:
            pex = float((tot >= alvo).mean())
            out[nome]["evento_de_2011"] = {"perda_do_ano_bi": alvo / 1e9, "prob_anual_de_igualar_ou_superar": pex,
                                           "periodo_de_retorno_anos": None if pex == 0 else round(1 / pex),
                                           "simulacoes": n, "anos_em_que_ocorreu_na_simulacao": int((tot >= alvo).sum()),
                                           "prob_em_34_anos": float(1 - (1 - pex) ** 34)}
    b.salvar_json("curvas", curvas)
    b.salvar_json("observado_nf", {"anos": obs_nf.index.tolist(), "perda": obs_nf.tolist()})
    ref = json.loads((ORIGEM / "parte_resultados.json").read_text())["preditiva_de_um_ano_no_regime_atual"]["Neutro (0)"]["nova_friburgo"]
    out["comparacao_com_o_modelo_sem_cauda"] = {"script_17_p99_nova_friburgo_milhoes_como_informado": ref["perda_informada_milhoes"]["p99"],
                                                 "nota": "O script 17 trabalha em valores como informados; a ordem de grandeza é o que se compara."}
    out["hipoteses"] = {"limiar_milhoes": u / 1e6, "fracao_dos_registros_com_valor_acima_do_limiar": zeta, "fracao_de_registros_com_valor": p_valor,
                        "moeda": "deflacionada pelo IPCA (hipótese de valores correntes)", "enso": "neutro (sem efeito detectado no script 17)"}
    b.parte("anual", out)


@b.etapa
def teto(b):
    """Teto pela exposição: GPD truncada em kappa x PIB do município, e a perda anual com o teto."""
    ev, lim = _eventos(b), b.carregar_json("limiares")["deflacionado"]
    af = dict(np.load(ORIGEM / "freq.npz"))
    painel, mun = pd.read_csv(ORIGEM / "painel.csv"), pd.read_csv(ORIGEM / "municipios.csv")
    todos = pd.read_csv(ORIGEM / "eventos.csv")
    p_valor = float((todos.loc[todos["ano_hidro"] >= ANO_REGIME, "perda"] > 0).mean())
    lpop = painel[painel["ano_idx"] == painel["ano_idx"].max()].sort_values("mun")["lpop"].to_numpy()
    nf = int(mun.loc[mun["nome"] == MUNICIPIO, "mun"].iloc[0])
    pib = _pib_base(mun)
    u, zeta = lim["limiar"], lim["fracao_acima"]
    corpo = ev.loc[ev["deflacionado"] <= u, "deflacionado"].to_numpy()
    pib_ev = np.array([pib.loc[mun["cod_ibge"][m], a] for m, a in zip(ev["mun"], ev["ano"])])
    razao = ev["deflacionado"].to_numpy() / pib_ev
    pib_atual = pib[int(pib.columns[pib.notna().all()].max())].to_numpy()        # um valor por município, na ordem de `mun`
    alvo = float(ev[ev["mun"] == nf].groupby("ano")["deflacionado"].sum().max())
    out, curvas = {}, {}
    acima = ev["deflacionado"].to_numpy() > u
    for kappa in (b.opcoes.kappa,) + KAPPAS_SENSIBILIDADE:
        fora = razao > kappa                                 # registros que o teto declara impossíveis
        usa = acima & ~fora
        z, zt = (ev["deflacionado"].to_numpy()[usa] - u) / u, (kappa * pib_ev[usa] - u) / u
        mc = perdas.ajustar_cauda_gpd(z, ev["lpop"].to_numpy()[usa], z_teto=zt, aquec=1500, amostras=1500, alvo_aceite=0.95)
        am = inferencia.amostras(mc)
        b.salvar_npz(f"gpd_teto_{kappa:g}", **am)
        rng = np.random.default_rng(int(10 * kappa))
        teto_mun = kappa * pib_atual
        res = {}
        for nome, sel, n in ((MUNICIPIO, [nf], N_SIM), ("estado", list(range(len(lpop))), 20_000)):
            tot, _ = _simular(rng, af, am, lpop, sel, n, u, zeta, corpo, p_valor, teto=teto_mun)
            niveis = np.quantile(tot, 1 - PROBS)
            curvas[f"{nome}|{kappa:g}"] = niveis.tolist()
            res[nome] = {"perda_anual_bi_por_periodo_de_retorno": {f"{int(round(1 / p))} anos": round(float(v) / 1e9, 3) for p, v in zip(PROBS, niveis)},
                         "perda_anual_media_bi": float(tot.mean() / 1e9)}
            if nome == MUNICIPIO:
                pex = float((tot >= alvo).mean())
                res[nome]["evento_de_2011"] = {"prob_anual_de_igualar_ou_superar": pex, "periodo_de_retorno_anos": None if pex == 0 else round(1 / pex),
                                               "prob_em_34_anos": float(1 - (1 - pex) ** 34), "anos_em_que_ocorreu_na_simulacao": int((tot >= alvo).sum())}
                res[nome]["teto_bi"] = float(teto_mun[nf] / 1e9)
        out[f"kappa_{kappa:g}"] = {
            "xi": {"media": float(am["xi"].mean()), "ic90": ic(am["xi"])}, "prob_xi_maior_que_1": float((am["xi"] > 1).mean()),
            "diagnostico": inferencia.diagnostico(mc), "excedentes_usados": int(usa.sum()),
            "registros_acima_do_teto_excluidos": [{"municipio": r["nome"], "ano": int(r["ano"]), "perda_sobre_pib": round(float(q), 2)}
                                                  for (_, r), q in zip(ev[fora].iterrows(), razao[fora])], **res}
    b.salvar_json("curvas_teto", curvas)
    b.parte("teto", {"kappa_adotado": b.opcoes.kappa, "definicao": "perda de um município em um ano <= kappa x PIB anual do município",
                     "perda_sobre_pib_nos_registros": {"mediana": float(np.median(razao)), "p99": float(np.quantile(razao, 0.99)), "max": float(razao.max())},
                     "teto_do_estado_bi": float(b.opcoes.kappa * pib_atual.sum() / 1e9), **out,
                     "nota": "kappa é hipótese (ordem de grandeza do estoque de capital sobre o produto); 2 e 5 mostram a sensibilidade. "
                             "A média anual passa a existir porque a perda é limitada."})


@b.etapa
def figuras(b):
    """Cauda dos registros (empírica e GPD), estabilidade de xi com o limiar e curva de excedência anual."""
    import matplotlib.pyplot as plt
    estilo.aplicar()
    ev, lim = _eventos(b), b.carregar_json("limiares")["deflacionado"]
    am, curvas, obs = b.carregar_npz("gpd_deflacionado"), b.carregar_json("curvas"), b.carregar_json("observado_nf")
    est = pd.read_csv(b.saida / "limiar_estabilidade.csv")
    u = lim["limiar"]
    fig, axs = plt.subplots(1, 3, figsize=(13.2, 3.6), layout="constrained")
    y = np.sort(ev["deflacionado"].to_numpy())[::-1]
    pe = (np.arange(1, len(y) + 1) - 0.5) / len(y)                       # P(L > y) empírica entre os registros com valor
    axs[0].loglog(y / 1e6, pe, "o", ms=3, color=estilo.TINTA, alpha=0.7, label="Registros (empírico)")
    xs = np.geomspace(u, y.max() * 5, 80)
    esc0 = np.exp(am["s0"])[:, None]
    sob = lim["fracao_acima"] * (1 + am["xi"][:, None] * (xs[None, :] - u) / (u * esc0)).clip(1e-12) ** (-1 / am["xi"][:, None])
    axs[0].fill_between(xs / 1e6, *np.quantile(sob, [0.05, 0.95], axis=0), color=estilo.AZUL, alpha=0.2, lw=0)
    axs[0].plot(xs / 1e6, np.median(sob, axis=0), color=estilo.AZUL, label="GPD acima do limiar (IC 90%)")
    axs[0].axvline(u / 1e6, color=estilo.TINTA2, lw=0.8, ls=":")
    axs[0].set_xlim(1e-2, None)                             # há registros de poucos reais, sem interesse para a cauda
    axs[0].set_xlabel("Perda total do registro (R$ milhões do ano-base)"); axs[0].set_ylabel("Fração dos registros com perda maior")
    axs[0].set_title("Cauda das perdas por registro"); axs[0].legend(fontsize=7, loc="lower left")
    for k, (leitura, rot) in enumerate((("deflacionado", "Deflacionado"), ("como_informado", "Como informado"))):
        d = est[est["leitura"] == leitura]
        axs[1].errorbar(100 * d["quantil"] + (k - 0.5) * 0.8, d["xi"], yerr=1.645 * d["xi_ep"], fmt="o", ms=4, color=estilo.SERIES[k], label=rot, capsize=2)
    for v in (0.5, 1.0):
        axs[1].axhline(v, color=estilo.TINTA2, lw=0.8, ls=":")
    axs[1].text(69, 1.02, "média infinita acima de 1", fontsize=7, color=estilo.TINTA2)
    axs[1].set_xlabel("Limiar (percentil das perdas informadas)"); axs[1].set_ylabel("Forma ξ da cauda (IC 90%)")
    axs[1].set_title("Estabilidade da forma com o limiar"); axs[1].legend(fontsize=7, loc="lower left")
    for k, nome in enumerate(curvas):
        c = curvas[nome]
        axs[2].loglog(1 / np.array(c["prob_anual"]), np.maximum(np.array(c["perda"]), 1e3) / 1e9, "o-", ms=3.5, color=estilo.SERIES[k], label=nome.capitalize() if nome == "estado" else nome)
    axs[2].axhline(max(obs["perda"]) / 1e9, color=estilo.VERMELHO, lw=0.9, ls="--")
    axs[2].text(2.1, max(obs["perda"]) / 1e9 * 1.15, f"{MUNICIPIO}, 2011", fontsize=7, color=estilo.VERMELHO)
    axs[2].set_ylim(1e-4, None)
    axs[2].set_xlabel("Período de retorno (anos)"); axs[2].set_ylabel("Perda anual (R$ bilhões do ano-base)")
    axs[2].set_title("Curva de excedência da perda anual"); axs[2].legend(fontsize=7, loc="lower right")
    fig.savefig(b.saida / "perdas_cauda.png"); plt.close(fig)

    # efeito do teto: curvas de excedência sem teto e com teto de 2, 3 e 5 vezes o PIB municipal
    ct = b.carregar_json("curvas_teto")
    T = 1 / PROBS
    kappas = sorted({float(k.split("|")[1]) for k in ct})
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.6), layout="constrained")
    for ax, nome in zip(axs, curvas):
        ax.loglog(T, np.maximum(np.array(curvas[nome]["perda"]), 1e3) / 1e9, "o-", ms=3.5, color=estilo.CINZA, label="Sem teto")
        for k, kappa in enumerate(kappas):
            ax.loglog(T, np.maximum(np.array(ct[f"{nome}|{kappa:g}"]), 1e3) / 1e9, "o-", ms=3.5, color=estilo.SERIES[k],
                      lw=2.4 if kappa == b.opcoes.kappa else 1.3, label=f"Teto de {kappa:g} vezes o PIB")
        if nome == MUNICIPIO:
            ax.axhline(max(obs["perda"]) / 1e9, color=estilo.VERMELHO, lw=0.9, ls="--")
            ax.text(2.1, max(obs["perda"]) / 1e9 * 1.15, "Perda de 2011", fontsize=7, color=estilo.VERMELHO)
            ax.set_ylim(1e-3, None)
        ax.set_xlabel("Período de retorno (anos)"); ax.set_ylabel("Perda anual (R$ bilhões do ano-base)")
        ax.set_title(f"{nome.capitalize() if nome == 'estado' else nome}: perda anual com teto pela exposição"); ax.legend(fontsize=7, loc="lower right")
    fig.savefig(b.saida / "perdas_teto.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/real/perdas_cauda/resumo.json."""
    out = {"aviso": "DADOS REAIS (Atlas oficial e IBGE). Perda total = danos materiais + prejuízos informados. A simulação anual usa valores "
                    "deflacionados sob a hipótese de que o Atlas informa valores correntes; a moeda não está confirmada.", **b.partes()}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    b.executar()
