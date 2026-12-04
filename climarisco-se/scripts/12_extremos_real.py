"""Artigo 1 com DADOS REAIS: extremos e regimes de chuva na Região Metropolitana de São Paulo.

Dado: chuva diária CHIRPS agregada nos 39 municípios da RMSP, 1991-2025 (média regional e máximo
entre municípios), mais o ONI. É uma série regional, não uma rede de estações: a GEV hierárquica
espacial fica para quando houver chuva por ponto; aqui cada série é ajustada sozinha.

Etapas: dados -> gev_ajuste -> gev_avaliacao -> nhmm_ajuste -> nhmm_avaliacao -> seca -> calibracao
        -> figuras -> resumo
Uso:    python scripts/12_extremos_real.py [--listar | --etapas a,b | --a-partir-de a | --forcar]
Requer: python scripts/10_dados_reais.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import inferencia  # noqa: E402

inferencia.preparar_cpus()
from climarisco import dados_reais as dr, enso, estilo, extremos  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402
from climarisco.inferencia import ic  # noqa: E402

b = Bloco("extremos_rmsp", "real", __doc__)
SERIES = {"chuva_max": "máximo entre municípios", "chuva_media": "média regional"}
X_REF = (-1.0, 0.0, 1.5)
LIMIAR_CHUVA = 1.0                 # mm: abaixo disso o dia conta como seco


def _oni():
    return enso.carregar_indice(RAIZ / "dados/enso/oni_v6_cpc.csv")


@b.etapa
def dados(b):
    """Máximos por ano hidrológico, matriz diária da estação chuvosa (nov-mar) e totais mensais."""
    d = dr.ler("rmsp_chuva_diaria", parse_dates=["data"])
    djf = dr.enso_por_ano(_oni(), "DJF")
    mx = pd.DataFrame({c: dr.maximos_sazonais(d, c) for c in SERIES}).dropna()
    mx["oni_djf"] = djf.reindex(mx.index)
    mx.to_csv(b.arq("maximos.csv"))
    anos, mat = dr.temporadas_diarias(d, "chuva_media")
    mat = np.where(mat >= LIMIAR_CHUVA, mat, 0.0)
    b.salvar_npz("temporadas", anos=anos, y=mat[:, :, None], x=djf.reindex(anos).to_numpy())
    mens = d.assign(ano=d["data"].dt.year, mes=d["data"].dt.month).groupby(["ano", "mes"]).agg(
        chuva=("chuva_media", "sum"), dias=("chuva_media", "size")).reset_index()
    mens = mens[mens["dias"] >= 27]
    mens.to_csv(b.arq("mensal.csv"), index=False)
    b.parte("dados", {"fonte": "CHIRPS v2.0 agregado na RMSP (derivado de terceiro), 39 municípios",
                      "anos_maximos": [int(mx.index.min()), int(mx.index.max())], "n_anos": int(len(mx)),
                      "temporadas": [int(anos.min()), int(anos.max())], "n_temporadas": int(len(anos)),
                      "dias_por_temporada": int(mat.shape[1]), "fracao_dias_com_chuva": float((mat > 0).mean()),
                      "maior_maximo_mm": {c: float(mx[c].max()) for c in SERIES}})


@b.etapa
def gev_ajuste(b):
    """GEV com o ONI de DJF na locação, uma série por vez (NUTS, 2 cadeias)."""
    mx = pd.read_csv(b.arq("maximos.csv"), index_col=0)
    diag = {}
    for c in SERIES:
        mc = extremos.ajustar_gev_simples(mx[c].to_numpy(), mx["oni_djf"].to_numpy())
        b.salvar_npz(f"gev_{c}", **inferencia.amostras(mc))
        diag[c] = inferencia.diagnostico(mc)
    b.parte("gev_ajuste", diag)


@b.etapa
def gev_avaliacao(b):
    """Efeito do ENSO, níveis de retorno por fase e aderência (PIT) de cada série."""
    mx = pd.read_csv(b.arq("maximos.csv"), index_col=0)
    x = mx["oni_djf"].to_numpy()
    parte = {}
    for c, rot in SERIES.items():
        am, y = b.carregar_npz(f"gev_{c}"), mx[c].to_numpy()
        nr = {xx: extremos.nivel_retorno(am["mu0"] + am["beta"] * xx, am["sigma"], am["xi"], 50) for xx in X_REF}
        pit = extremos.gev_cdf(y, am["mu0"].mean() + am["beta"].mean() * x, am["sigma"].mean(), am["xi"].mean())
        parte[c] = {"serie": rot, "n": int(len(y)),
                    "beta_mm_por_grau": {"media": float(am["beta"].mean()), "ic90": ic(am["beta"], casas=1)},
                    "prob_beta_positivo": float((am["beta"] > 0).mean()),
                    "xi": {"media": float(am["xi"].mean()), "ic90": ic(am["xi"])},
                    "sigma": {"media": float(am["sigma"].mean()), "ic90": ic(am["sigma"], casas=1)},
                    "nr50_mm": {f"ONI={xx}": {"media": float(nr[xx].mean()), "ic90": ic(nr[xx], casas=0)} for xx in X_REF},
                    "dif_nr50_el_nino_menos_la_nina": {"media": float((nr[1.5] - nr[-1.0]).mean()), "ic90": ic(nr[1.5] - nr[-1.0], casas=0)},
                    "pit_ks_p": float(stats.kstest(pit, "uniform").pvalue)}
    b.parte("gev_avaliacao", parte)


@b.etapa
def nhmm_ajuste(b):
    """NHMM de 3 regimes na chuva diária média da RMSP, com o ONI de DJF nas transições."""
    t = b.carregar_npz("temporadas")
    mc = extremos.ajustar_nhmm(t["y"], t["x"], aquec=500, amostras=500)
    b.salvar_npz("nhmm", **inferencia.amostras(mc))
    b.parte("nhmm_ajuste", inferencia.diagnostico(mc, ["a", "b_livre", "logit_p", "forma", "media"]))


@b.etapa
def nhmm_avaliacao(b):
    """Efeito do ENSO nos regimes e verificação preditiva: o modelo reproduz estatísticas não usadas no ajuste?"""
    t, am = b.carregar_npz("temporadas"), b.carregar_npz("nhmm")
    y, x = t["y"][:, :, 0], t["x"]

    def estat(m):                                           # m: (temporadas, dias)
        chove = m > 0
        seco = np.concatenate([np.diff(np.flatnonzero(np.r_[1, c, 1])) - 1 for c in chove])
        seco = seco[seco > 0]
        cs = np.cumsum(m, axis=1)
        max5 = (cs[:, 5:] - cs[:, :-5]).max(1)
        tot = m.sum(1)
        return {"fracao_dias_com_chuva": chove.mean(), "chuva_media_em_dia_chuvoso_mm": m[chove].mean(),
                "total_da_temporada_mm": tot.mean(), "dp_do_total_mm": tot.std(), "max_5_dias_mm": max5.mean(),
                "duracao_media_de_veranico_dias": seco.mean(), "maior_dia_mm": m.max(1).mean(),
                "corr_total_com_oni": np.corrcoef(tot, x)[0, 1]}

    obs = estat(y)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(am["forma"]), 200, replace=False)
    sims = [estat(extremos.simular_nhmm(am["a"][i], am["b"][i], am["logit_p"][i], am["forma"][i], am["media"][i],
                                        am["pi0"][i], x, y.shape[1], rng)[:, :, 0]) for i in idx]
    ppc = {k: {"observado": float(obs[k]), "preditivo_ic90": np.quantile([s[k] for s in sims], [0.05, 0.95]).round(3).tolist()} for k in obs}
    for k in ppc:
        lo, hi = ppc[k]["preditivo_ic90"]
        ppc[k]["dentro"] = bool(lo <= ppc[k]["observado"] <= hi)
    freq = extremos.frequencia_regimes(am["a"], am["b"], X_REF)        # (3, amostras, K)
    b.parte("nhmm_avaliacao", {
        "b": {"media": am["b"].mean(0).round(3), "ic90": ic(am["b"])},
        "prob_b_positivo": (am["b"][:, 1:] > 0).mean(0).round(3),
        "chuva_media_por_regime_mm": am["media"].mean(0).round(1),
        "prob_chuva_por_regime": (1 / (1 + np.exp(-am["logit_p"][:, :, 0]))).mean(0).round(3),
        "frequencia_regimes": {f"ONI={xx}": {"media": freq[i].mean(0).round(3), "ic90": ic(freq[i])} for i, xx in enumerate(X_REF)},
        "verificacao_preditiva": ppc})


@b.etapa
def seca(b):
    """SPI-3 da chuva mensal da RMSP e cadeia de Markov das classes de seca por fase do ENSO."""
    mens = pd.read_csv(b.arq("mensal.csv"))
    oni = _oni().assign(mes=lambda d: d["ordem"] + 1)[["ano", "mes", "valor"]]
    mens = mens.merge(oni, on=["ano", "mes"], how="left").sort_values(["ano", "mes"])
    s = extremos.spi(mens["chuva"].to_numpy(), mens["mes"].to_numpy(), 3)
    cl = extremos.classe_seca(s)
    fase = np.select([mens["valor"] <= -0.5, mens["valor"] >= 0.5], [0, 2], default=1)
    cont = extremos.contagens_seca_por_fase(cl, fase)
    mens.assign(spi3=s, classe=cl).to_csv(b.saida / "spi3_rmsp.csv", index=False)
    tab = []
    for f in range(3):
        post = enso.amostrar_posteriori(cont[f], seed=f)
        entrar = post[:, 0, 1] + post[:, 0, 2]
        validos = (cl[1:] >= 0) & (fase[1:] == f)
        tab.append(dict(fase_enso=enso.FASES[f], meses=int(cont[f].sum()), freq_seca=float(np.mean(cl[1:][validos] > 0)),
                        p_entrar_em_seca=float(entrar.mean()), p_entrar_ic90=ic(entrar),
                        p_sair_da_seca=float(post[:, 1:, 0].mean()), spi_medio=float(np.nanmean(s[1:][fase[1:] == f]))))
    pd.DataFrame(tab).to_csv(b.saida / "seca_markov_por_fase.csv", index=False)
    b.parte("seca", {"periodo": [int(mens["ano"].min()), int(mens["ano"].max())], "por_fase": tab,
                     "corr_spi3_oni": float(np.corrcoef(s[~np.isnan(s)], mens["valor"].to_numpy()[~np.isnan(s)])[0, 1])})


@b.etapa
def calibracao(b):
    """Grava os parâmetros estimados aqui para os geradores sintéticos (scripts 02 com --calibrado)."""
    g, n = b.carregar_npz("gev_chuva_max"), b.carregar_npz("nhmm")
    cal = {"origem": "RMSP, CHIRPS 1991-2025 (scripts/12_extremos_real.py), médias a posteriori",
           "gev": {"mu0": float(g["mu0"].mean()), "beta0": float(g["beta"].mean()), "lsig0": float(np.log(g["sigma"]).mean()),
                   "xi": float(g["xi"].mean())},     # dispersão espacial (tau_*) não é identificável em uma série
           "nhmm": {"a": n["a"].mean(0).tolist(), "b": n["b"].mean(0).tolist(), "media": n["media"].mean(0).tolist(),
                    "forma": n["forma"].mean(0).tolist(),
                    "p": (1 / (1 + np.exp(-n["logit_p"][:, :, 0]))).mean(0).tolist()}}
    dr.PROCESSADOS.mkdir(parents=True, exist_ok=True)
    (dr.PROCESSADOS / "calibracao_extremos.json").write_text(json.dumps(cal, indent=1))


@b.etapa
def figuras(b):
    """Máximos anuais contra o ONI com níveis de retorno, e frequência dos regimes em função do ENSO."""
    import matplotlib.pyplot as plt
    estilo.aplicar()
    mx = pd.read_csv(b.arq("maximos.csv"), index_col=0)
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.4))
    xs = np.linspace(-2, 2.8, 40)
    for ax, (c, rot) in zip(axs, SERIES.items()):
        am = b.carregar_npz(f"gev_{c}")
        for T, cor in ((2, estilo.AZUL), (50, estilo.LARANJA)):
            q = np.array([extremos.nivel_retorno(am["mu0"] + am["beta"] * xx, am["sigma"], am["xi"], T) for xx in xs])
            ax.fill_between(xs, *np.quantile(q, [0.05, 0.95], axis=1), color=cor, alpha=0.18, lw=0)
            ax.plot(xs, q.mean(1), color=cor, label=f"Nível de retorno de {T} anos")
        ax.scatter(mx["oni_djf"], mx[c], s=16, color=estilo.TINTA, zorder=3, label="Máximo anual observado")
        ax.set_xlabel("ONI de DJF (°C)"); ax.set_ylabel("mm em 1 dia"); ax.set_title(f"RMSP, {rot}")
    axs[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("Máximos anuais de chuva diária e ENSO, 1992-2025 (faixa = IC 90%)", fontsize=9, x=0.02, ha="left")
    fig.tight_layout(); fig.savefig(b.saida / "gev_rmsp.png"); plt.close(fig)

    am = b.carregar_npz("nhmm")
    post = extremos.frequencia_regimes(am["a"], am["b"], xs)
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for j, (nome, cor) in enumerate(zip(["Seco", "Chuva fraca", "Chuva forte"], [estilo.CINZA, estilo.AZUL, estilo.LARANJA])):
        ax.fill_between(xs, *np.quantile(post[:, :, j], [0.05, 0.95], axis=1), color=cor, alpha=0.2, lw=0)
        ax.plot(xs, post[:, :, j].mean(1), color=cor, label=nome)
    ax.set_xlabel("ONI de DJF (°C)"); ax.set_ylabel("Frequência estacionária do regime"); ax.set_ylim(0, 1)
    ax.set_title("RMSP, nov-mar: regimes de chuva diária em função do ENSO\nfaixa = IC 90% a posteriori")
    ax.legend(fontsize=7, ncol=3)
    fig.savefig(b.saida / "nhmm_regimes_rmsp.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/real/extremos_rmsp/resumo.json."""
    p = b.partes()
    out = {"aviso": "DADOS REAIS de fonte derivada (ver dados/procedencia.json); série regional da RMSP, não rede de estações",
           "dados": p["dados"], "gev": {**p["gev_avaliacao"], "diagnostico": p["gev_ajuste"]},
           "nhmm": {**p["nhmm_avaliacao"], "diagnostico": p["nhmm_ajuste"]}, "seca": p["seca"]}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    b.executar()
