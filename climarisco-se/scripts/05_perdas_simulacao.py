"""Artigo 3, estudo de simulação: modelos de perda por desastres e de quebra de safra.

DADOS SINTÉTICOS no formato do S2iD/Atlas (município x ano) e da PAM/IBGE. A covariável
ENSO é o ONI real (DJF, 1995-2024); os efeitos são impostos em climarisco/sintetico.py.
Nenhum valor em reais ou percentual daqui descreve o Rio de Janeiro ou o Sudeste.

Etapas: dados_desastres -> desastres_ajuste -> desastres_agregado -> dados_safras -> safras_ajuste
        -> safras_efeitos -> figuras -> resumo
Uso:    python scripts/05_perdas_simulacao.py [--calibrado] [--listar | --etapas a,b | --a-partir-de a | --forcar]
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
from climarisco import enso, estilo, perdas, sintetico  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402
from climarisco.inferencia import ic  # noqa: E402

# --calibrado: o gerador de desastres usa os parâmetros estimados no Atlas para o RJ (script 15).
CALIBRADO = "--calibrado" in sys.argv
b = Bloco("perdas_calibrado" if CALIBRADO else "perdas", "simulacao", __doc__)
b.argumento("--calibrado", action="store_true", help="usa parâmetros calibrados em dado real")
FASES_X = [(-1.0, "La Niña (−1,0)"), (0.0, "Neutro (0)"), (1.5, "El Niño (+1,5)")]
NOMES = perdas.PARAMETROS_PERDAS


def _oni_djf():
    longo = enso.carregar_indice(RAIZ / "dados/enso/oni_v6_cpc.csv")
    djf = longo[(longo["trimestre"] == "DJF") & longo["ano"].between(1995, 2024)]
    return djf["valor"].to_numpy(), djf["ano"].to_numpy()


# ============================================================ desastres
@b.etapa
def dados_desastres(b):
    """Gera o painel município x ano e os registros de perda por evento (92 municípios, 30 anos)."""
    x, anos = _oni_djf()
    par, n_mun = None, 92
    if CALIBRADO:
        from climarisco import dados_reais as dr
        arq = dr.PROCESSADOS / "calibracao_perdas.json"
        if not arq.exists():
            raise SystemExit("--calibrado precisa de dados/processados/calibracao_perdas.json: rode scripts/15_perdas_real.py")
        cal = json.loads(arq.read_text())
        par, n_mun = cal["perdas"], cal["n_mun"]
    sim = sintetico.perdas_municipais(x, anos, n_mun=n_mun, seed=21, par=par)
    sim["painel"].to_csv(b.arq("desastres_painel.csv"), index=False)
    sim["eventos"].to_csv(b.arq("desastres_eventos.csv"), index=False)
    v = sim["verdade"]
    b.salvar_npz("desastres_verdade", u=v["u"], **{k: v[k] for k in NOMES + ["tau_mun"]})


@b.etapa
def desastres_ajuste(b):
    """NUTS do modelo de frequência e severidade (2 cadeias em paralelo) e recuperação de parâmetros."""
    painel, eventos = pd.read_csv(b.arq("desastres_painel.csv")), pd.read_csv(b.arq("desastres_eventos.csv"))
    mc = perdas.ajustar_perdas(painel, eventos)
    am, v = inferencia.amostras(mc), b.carregar_npz("desastres_verdade")
    b.salvar_npz("desastres_posteriori", **am)
    b.parte("desastres_ajuste", {
        "n_municipios": int(painel["mun"].nunique()), "n_anos": int(painel["ano"].nunique()), "n_eventos": int(len(eventos)),
        "diagnostico": inferencia.diagnostico(mc, NOMES + ["tau_mun", "u"]),
        "parametros": {k: {"verdade": float(v[k]), "media": round(float(am[k].mean()), 3), "ic90": ic(am[k])}
                       for k in NOMES + ["tau_mun"]}})


@b.etapa
def desastres_agregado(b):
    """Perda anual esperada em forma fechada e curvas de excedência por simulação, por fase do ENSO."""
    am, v = b.carregar_npz("desastres_posteriori"), b.carregar_npz("desastres_verdade")
    expo = pd.read_csv(b.arq("desastres_painel.csv")).groupby("mun")["expo"].first().to_numpy()
    verd = {k: np.array([v[k]]) for k in NOMES}; verd["u"] = v["u"][None, :]
    parte, curvas = {}, {}
    q = np.linspace(0.5, 0.995, 200)
    for x, rot in FASES_X:
        eal_s = perdas.perda_esperada(am, expo, x) / 1e6                       # uma por amostra, sem ruído de MC
        eal_v = float(perdas.perda_esperada(verd, expo, x)[0] / 1e6)
        post = perdas.simular_agregado(am, expo, x, n_anos=40, seed=1) / 1e6    # preditiva: amostras x 40 anos
        ver = perdas.simular_agregado(verd, expo, x, n_anos=40000, seed=2) / 1e6
        curvas[rot] = np.stack([np.quantile(post, q), np.quantile(ver, q)])
        parte[rot] = {"EAL_verdade": round(eal_v, 1), "EAL_media": round(float(eal_s.mean()), 1),
                      "EAL_ic90": ic(eal_s, casas=1),
                      "EAL_verdade_por_simulacao": round(float(ver.mean()), 1),      # conferência do simulador
                      "EAL_preditiva_por_simulacao": round(float(post.mean()), 1),
                      "VaR99_verdade": round(float(np.quantile(ver, 0.99)), 1),
                      "VaR99_preditivo": round(float(np.quantile(post, 0.99)), 1)}
    b.salvar_npz("desastres_curvas", q=q, **{f"c{i}": curvas[rot] for i, (_, rot) in enumerate(FASES_X)})
    b.parte("desastres_agregado", parte)


# ============================================================ safras
@b.etapa
def dados_safras(b):
    """Gera o painel município x ano de produtividade (150 municípios, 4 UFs, 30 anos)."""
    x, anos = _oni_djf()
    sim = sintetico.safras(x, anos, n_mun=150, seed=31)
    sim["painel"].to_csv(b.arq("safras_painel.csv"), index=False)
    v = sim["verdade"]
    b.salvar_npz("safras_verdade", b1=v["b1"], g_enso=v["g_enso"], b2=v["b2"], tend=v["tend"], s=v["s"])


@b.etapa
def safras_ajuste(b):
    """NUTS do painel de produtividade e do modelo SPI ~ ENSO."""
    p = pd.read_csv(b.arq("safras_painel.csv"))
    mc1, mc2 = perdas.ajustar_safra(p), perdas.ajustar_spi_enso(p)
    a1, a2 = inferencia.amostras(mc1), inferencia.amostras(mc2)
    b.salvar_npz("safras_posteriori", b1=a1["b1"], b2=a1["b2"], tend=a1["tend"], g=a2["g"], s_spi=a2["s_spi"])
    b.parte("safras_ajuste", {"n_municipios": int(p["mun"].nunique()), "n_anos": int(p["ano"].nunique()),
                              "n_ufs": int(p["uf"].nunique()),
                              "diagnostico_produtividade": inferencia.diagnostico(mc1, ["b1", "b2", "tend", "s", "tau_a"]),
                              "diagnostico_spi": inferencia.diagnostico(mc2, ["g", "s_spi"])})


@b.etapa
def safras_efeitos(b):
    """Perda de produtividade em seca e efeito do ENSO mediado pelo SPI, por UF."""
    a, v = b.carregar_npz("safras_posteriori"), b.carregar_npz("safras_verdade")
    seca = 100 * (np.exp(a["b1"] * -1.5 + a["b2"][:, None] * 2.25) - 1)            # SPI = -1,5 contra SPI = 0
    seca_v = 100 * (np.exp(v["b1"] * -1.5 + v["b2"] * 2.25) - 1)
    ef = perdas.efeito_enso_na_safra(a["b1"], a["b2"][:, None], a["g"], a["s_spi"][:, None], 1.5)
    ef_v = perdas.efeito_enso_na_safra(v["b1"], float(v["b2"]), v["g_enso"], 0.95, 1.5)
    d = lambda ver, am, casas: {"verdade": round(float(ver), casas), "media": round(float(am.mean()), casas), "ic90": ic(am, casas=casas)}  # noqa: E731
    b.parte("safras_efeitos", {
        "b2": d(v["b2"], a["b2"], 4), "tendencia": d(v["tend"], a["tend"], 4),
        "por_uf": [{"uf": f"UF{k + 1}", "b1": d(v["b1"][k], a["b1"][:, k], 3), "g_enso": d(v["g_enso"][k], a["g"][:, k], 3),
                    "perda_pct_SPI_-1.5": d(seca_v[k], seca[:, k], 1), "efeito_pct_ONI_+1.5": d(ef_v[k], ef[:, k], 2)}
                   for k in range(len(v["b1"]))]})


# ============================================================ figuras e resumo
@b.etapa
def figuras(b):
    """Curvas de excedência por fase do ENSO e resposta da produtividade ao SPI."""
    import matplotlib.pyplot as plt
    estilo.aplicar()
    c = b.carregar_npz("desastres_curvas")
    fig, ax = plt.subplots(figsize=(5.8, 3.5))
    for i, ((_, rot), cor) in enumerate(zip(FASES_X, [estilo.AZUL, estilo.CINZA, estilo.LARANJA])):
        ax.plot(c[f"c{i}"][0], 1 - c["q"], color=cor, label=rot)
        ax.plot(c[f"c{i}"][1], 1 - c["q"], color=estilo.TINTA, lw=0.8, ls="--")
    ax.plot([], [], color=estilo.TINTA, lw=0.8, ls="--", label="Verdade")
    ax.set_yscale("log"); ax.set_xscale("log"); ax.set_xlabel("Perda agregada anual (milhões, unidade arbitrária)")
    ax.set_ylabel("Probabilidade anual de excedência")
    ax.set_title("Curvas de excedência de perdas por fase do ENSO\npreditiva a posteriori (cor) e verdade (tracejado)")
    ax.legend(fontsize=7)
    estilo.marca_simulacao(fig); fig.savefig(b.saida / "curvas_excedencia.png"); plt.close(fig)

    a, v = b.carregar_npz("safras_posteriori"), b.carregar_npz("safras_verdade")
    s = np.linspace(-2.5, 2.5, 60)
    fig, ax = plt.subplots(figsize=(5.4, 3.3))
    for k in range(len(v["b1"])):
        curva = 100 * (np.exp(a["b1"][:, k][:, None] * s + a["b2"][:, None] * s ** 2) - 1)
        ax.fill_between(s, *np.quantile(curva, [0.05, 0.95], axis=0), color=estilo.SERIES[k], alpha=0.18, lw=0)
        ax.plot(s, curva.mean(0), color=estilo.SERIES[k], label=f"UF{k + 1}")
        ax.plot(s, 100 * (np.exp(v["b1"][k] * s + v["b2"] * s ** 2) - 1), color=estilo.TINTA, lw=0.8, ls="--")
    ax.plot([], [], color=estilo.TINTA, lw=0.8, ls="--", label="Verdade")
    ax.axhline(0, color=estilo.EIXO, lw=1); ax.set_xlabel("SPI da fase crítica"); ax.set_ylabel("Variação da produtividade (%)")
    ax.set_title("Resposta da produtividade ao SPI, por UF"); ax.legend(fontsize=7, ncol=3)
    estilo.marca_simulacao(fig); fig.savefig(b.saida / "resposta_spi.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/simulacao/perdas/resumo.json."""
    p = b.partes()
    out = {"aviso": "SIMULACAO: dados sinteticos com verdade conhecida; nao sao resultados empiricos",
           "calibrado_em_dado_real": CALIBRADO,
           "desastres": {**p["desastres_ajuste"], **p["desastres_agregado"]},
           "safras": {**p["safras_ajuste"], **p["safras_efeitos"]}}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    b.executar()
