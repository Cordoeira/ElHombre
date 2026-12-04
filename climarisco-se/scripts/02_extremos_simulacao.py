"""Artigo 1, estudo de simulação: os modelos recuperam parâmetros conhecidos?

DADOS SINTÉTICOS. A covariável é o ONI real (DJF, 1981-2025); os efeitos são impostos
em climarisco/sintetico.py. Nenhum número daqui descreve o clima do Sudeste.

Etapas: dados_gev -> gev_ajuste -> gev_avaliacao -> dados_nhmm -> nhmm_ajuste -> nhmm_avaliacao
        -> seca -> figuras -> resumo
Uso:    python scripts/02_extremos_simulacao.py [--calibrado] [--listar | --etapas a,b | --a-partir-de a | --forcar]
Para dados reais, troque só as etapas dados_*: elas gravam em cache/extremos/ os arrays que o
resto consome (ver dados/LEIAME_dados.md).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import inferencia  # noqa: E402

inferencia.preparar_cpus()          # antes de qualquer uso do JAX: cadeias em paralelo
from climarisco import enso, estilo, extremos, sintetico  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402
from climarisco.inferencia import cobertura, ic  # noqa: E402

# --calibrado: os geradores usam os parâmetros estimados no dado real da RMSP (script 12), e o estudo
# passa a responder "com efeitos do tamanho observado, este desenho amostral os detecta?".
CALIBRADO = "--calibrado" in sys.argv
b = Bloco("extremos_calibrado" if CALIBRADO else "extremos", "simulacao", __doc__)
b.argumento("--calibrado", action="store_true", help="usa parâmetros calibrados em dado real")


def _calibracao():
    if not CALIBRADO:
        return None
    from climarisco import dados_reais as dr
    arq = dr.PROCESSADOS / "calibracao_extremos.json"
    if not arq.exists():
        raise SystemExit("--calibrado precisa de dados/processados/calibracao_extremos.json: rode scripts/12_extremos_real.py")
    return json.loads(arq.read_text())


X_REF = (-1.0, 0.0, 1.5)            # La Niña, neutro, El Niño forte


def _oni_djf(ano_ini=1981, ano_fim=2025):
    longo = enso.carregar_indice(RAIZ / "dados/enso/oni_v6_cpc.csv")
    djf = longo[(longo["trimestre"] == "DJF") & longo["ano"].between(ano_ini, ano_fim)]
    return longo, djf["valor"].to_numpy()


# ============================================================ GEV hierárquica
@b.etapa
def dados_gev(b):
    """Gera os máximos sazonais sintéticos (30 estações x 45 anos) e guarda a verdade."""
    _, x = _oni_djf()
    cal = _calibracao()
    sim = sintetico.gev_maximos(x, n_est=30, seed=11, par=cal["gev"] if cal else None)
    v = sim["verdade"]
    b.salvar_npz("gev_dados", y=sim["y"], x=x, elev=sim["elev"], mu=v["mu"], beta=v["beta"], sig=v["sig"])
    b.salvar_json("gev_verdade", {k: v[k] for k in ["mu0", "g_mu", "tau_mu", "beta0", "tau_beta", "lsig0", "tau_sig", "xi"]})


@b.etapa
def gev_ajuste(b):
    """NUTS da GEV hierárquica (2 cadeias em paralelo); grava a posteriori e os diagnósticos."""
    d = b.carregar_npz("gev_dados")
    elev_p = (d["elev"] - d["elev"].mean()) / d["elev"].std()
    mc = extremos.ajustar_gev(d["y"], d["x"], elev_p)
    b.salvar_npz("gev_posteriori", **inferencia.amostras(mc))
    b.parte("gev_ajuste", inferencia.diagnostico(mc, ["mu0", "beta0", "xi", "tau_beta", "mu", "beta", "sigma"]))


@b.etapa
def gev_avaliacao(b):
    """Recuperação de parâmetros, cobertura, níveis de retorno e comparação com MV por estação."""
    d, am, v = b.carregar_npz("gev_dados"), b.carregar_npz("gev_posteriori"), b.carregar_json("gev_verdade")
    nr_v = {x: extremos.nivel_retorno(d["mu"] + d["beta"] * x, d["sig"], v["xi"], 50) for x in (-1.0, 1.5)}
    nr_a = {x: extremos.nivel_retorno(am["mu"] + am["beta"] * x, am["sigma"], am["xi"][:, None], 50) for x in (-1.0, 1.5)}
    beta_mv = extremos.beta_mv_por_estacao(d["y"], d["x"])
    b.salvar_npz("gev_avaliacao", beta_mv=beta_mv, dif_v=nr_v[1.5] - nr_v[-1.0], dif_a=nr_a[1.5] - nr_a[-1.0])
    rmse = lambda e: float(np.sqrt(np.mean((e - d["beta"]) ** 2)))  # noqa: E731
    b.parte("gev_avaliacao", {
        "n_estacoes": int(d["y"].shape[0]), "n_anos": int(d["y"].shape[1]),
        **{k: {"verdade": v[k], "media": float(am[k].mean()), "ic90": ic(am[k])} for k in ["xi", "beta0", "tau_beta"]},
        "cobertura90_beta_s": cobertura(am["beta"], d["beta"]), "cobertura90_mu_s": cobertura(am["mu"], d["mu"]),
        "cobertura90_sigma_s": cobertura(am["sigma"], d["sig"]),
        "cobertura90_nr50_el_nino": cobertura(nr_a[1.5], nr_v[1.5]),
        "cobertura90_dif_nr50": cobertura(nr_a[1.5] - nr_a[-1.0], nr_v[1.5] - nr_v[-1.0]),
        "rmse_beta_s": rmse(am["beta"].mean(0)), "rmse_beta_s_mle_sem_hierarquia": rmse(beta_mv)})


# ============================================================ NHMM
@b.etapa
def dados_nhmm(b):
    """Gera chuva diária multissítio sintética (30 temporadas x 120 dias x 8 estações)."""
    _, x = _oni_djf()
    cal = _calibracao()
    sim = sintetico.nhmm_diario(x[-30:], n_dias=120, n_est=8, seed=5, par=cal["nhmm"] if cal else None)
    v = sim["verdade"]
    b.salvar_npz("nhmm_dados", y=sim["y"], x=sim["x"], a=v["a"], b=v["b"], p=v["p"], media=v["media"], forma=v["forma"])


@b.etapa
def nhmm_ajuste(b):
    """NUTS do NHMM com verossimilhança marginal pelo algoritmo forward (2 cadeias em paralelo)."""
    d = b.carregar_npz("nhmm_dados")
    mc = extremos.ajustar_nhmm(d["y"], d["x"])
    b.salvar_npz("nhmm_posteriori", **inferencia.amostras(mc))
    b.parte("nhmm_ajuste", inferencia.diagnostico(mc, ["a", "b_livre", "logit_p", "forma", "media"]))


@b.etapa
def nhmm_avaliacao(b):
    """Recuperação dos efeitos do ENSO, das emissões e das matrizes de transição."""
    d, am = b.carregar_npz("nhmm_dados"), b.carregar_npz("nhmm_posteriori")
    P_v = {x: extremos.matriz_nhmm(d["a"], d["b"], x) for x in X_REF}
    P_a = {x: extremos.matriz_nhmm(am["a"], am["b"], x) for x in X_REF}
    p_est = 1 / (1 + np.exp(-am["logit_p"]))
    b.parte("nhmm_avaliacao", {
        "n_temporadas": int(d["y"].shape[0]), "n_dias": int(d["y"].shape[1]), "n_estacoes": int(d["y"].shape[2]),
        "b": {"verdade": d["b"], "media": am["b"].mean(0).round(3), "ic90": ic(am["b"])},
        "media_mm": {"verdade": d["media"], "media": am["media"].mean(0).round(2), "ic90": ic(am["media"], casas=2)},
        "cobertura90_prob_chuva": cobertura(p_est, d["p"]), "cobertura90_P_neutro": cobertura(P_a[0.0], P_v[0.0]),
        "P_estado_intenso_persistir": {f"x={x}": {"verdade": round(float(P_v[x][2, 2]), 3),
                                                  "media": round(float(P_a[x][:, 2, 2].mean()), 3), "ic90": ic(P_a[x][:, 2, 2])}
                                       for x in X_REF}})


# ============================================================ SPI e seca
@b.etapa
def seca(b):
    """SPI-3 de uma série mensal sintética e cadeia de classes de seca por fase do ENSO."""
    longo, _ = _oni_djf()
    mens = longo[longo["ano"].between(1981, 2025)]
    mes = mens["ordem"].to_numpy() + 1                    # trimestre centrado no mês `ordem + 1`
    chuva = sintetico.chuva_mensal(mens["valor"].to_numpy(), mes, efeito=-0.18, seed=7)
    cl = extremos.classe_seca(extremos.spi(chuva, mes, 3))
    fase = np.select([mens["valor"] <= -0.5, mens["valor"] >= 0.5], [0, 2], default=1)
    cont = extremos.contagens_seca_por_fase(cl, fase)
    tab = []
    for f in range(3):
        post = enso.amostrar_posteriori(cont[f], seed=f)
        entrar = post[:, 0, 1] + post[:, 0, 2]
        tab.append(dict(fase_enso=enso.FASES[f], meses=int(cont[f].sum()),
                        freq_seca=float(np.mean(cl[1:][fase[1:] == f] > 0)),
                        p_entrar_em_seca=float(entrar.mean()), p_entrar_ic90=ic(entrar)))
    pd.DataFrame(tab).to_csv(b.saida / "seca_markov_por_fase.csv", index=False)
    b.parte("seca", tab)


# ============================================================ figuras e resumo
@b.etapa
def figuras(b):
    """Recuperação do efeito do ENSO (GEV) e frequência dos regimes em função do ENSO (NHMM)."""
    import matplotlib.pyplot as plt
    estilo.aplicar()
    d, am, av = b.carregar_npz("gev_dados"), b.carregar_npz("gev_posteriori"), b.carregar_npz("gev_avaliacao")
    n = d["y"].shape[0]
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.4))
    ax = axs[0]
    lo, hi = np.quantile(am["beta"], [0.05, 0.95], axis=0); m = am["beta"].mean(0)
    ax.errorbar(d["beta"], m, yerr=[m - lo, hi - m], fmt="o", ms=4, color=estilo.AZUL, ecolor=estilo.AZUL,
                elinewidth=0.8, alpha=0.9, label="Hierárquico (IC 90%)")
    ax.scatter(d["beta"], av["beta_mv"], marker="x", s=22, color=estilo.LARANJA, label="MV por estação", zorder=3)
    lim = [min(d["beta"].min(), av["beta_mv"].min()) - 1, max(d["beta"].max(), av["beta_mv"].max()) + 1]
    ax.plot(lim, lim, color=estilo.EIXO, lw=1); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("β verdadeiro (mm por °C)"); ax.set_ylabel("β estimado"); ax.set_title("Efeito do ENSO na locação, por estação")
    ax.legend(fontsize=7, loc="upper left")
    ax = axs[1]
    lo, hi = np.quantile(av["dif_a"], [0.05, 0.95], axis=0); m = av["dif_a"].mean(0); o = np.argsort(av["dif_v"])
    ax.fill_between(np.arange(n), lo[o], hi[o], color=estilo.AZUL, alpha=0.2, lw=0, label="IC 90% a posteriori")
    ax.plot(np.arange(n), m[o], color=estilo.AZUL, label="Média a posteriori")
    ax.scatter(np.arange(n), av["dif_v"][o], s=14, color=estilo.TINTA, zorder=3, label="Verdade")
    ax.axhline(0, color=estilo.EIXO, lw=1); ax.set_xlabel("Estações (ordenadas)"); ax.set_ylabel("mm")
    ax.set_title("Diferença no nível de retorno de 50 anos\nONI = +1,5 menos ONI = −1,0"); ax.legend(fontsize=7)
    estilo.marca_simulacao(fig); fig.tight_layout(); fig.savefig(b.saida / "gev_recuperacao.png"); plt.close(fig)

    d, am = b.carregar_npz("nhmm_dados"), b.carregar_npz("nhmm_posteriori")
    xs = np.linspace(-2, 2.6, 40)
    post = extremos.frequencia_regimes(am["a"], am["b"], xs)       # (40, amostras, 3)
    ver = extremos.frequencia_regimes(d["a"], d["b"], xs)          # (40, 3)
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for j, (nome, cor) in enumerate(zip(["Seco", "Chuva moderada", "Chuva organizada"], [estilo.CINZA, estilo.AZUL, estilo.LARANJA])):
        ax.fill_between(xs, *np.quantile(post[:, :, j], [0.05, 0.95], axis=1), color=cor, alpha=0.2, lw=0)
        ax.plot(xs, post[:, :, j].mean(1), color=cor, label=nome)
        ax.plot(xs, ver[:, j], color=estilo.TINTA, lw=0.9, ls="--", label="Verdade" if j == 0 else None)
    ax.set_xlabel("ONI (°C)"); ax.set_ylabel("Frequência estacionária do regime"); ax.set_ylim(0, 1)
    ax.set_title("NHMM: frequência dos regimes de chuva em função do ENSO\nfaixa = IC 90% a posteriori; tracejado = verdade")
    ax.legend(fontsize=7, ncol=2)
    estilo.marca_simulacao(fig); fig.savefig(b.saida / "nhmm_regimes.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/simulacao/extremos/resumo.json."""
    p = b.partes()
    out = {"aviso": "SIMULACAO: dados sinteticos com verdade conhecida; nao sao resultados empiricos",
           "calibrado_em_dado_real": CALIBRADO,
           "gev": {**p["gev_avaliacao"], "diagnostico": p["gev_ajuste"]},
           "nhmm": {**p["nhmm_avaliacao"], "diagnostico": p["nhmm_ajuste"]}, "seca": p["seca"]}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    b.executar()
