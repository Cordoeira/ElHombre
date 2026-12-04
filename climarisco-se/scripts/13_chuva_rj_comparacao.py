"""Comparação das fontes de chuva do RJ: resolução nominal, resolução efetiva e resultados.

Experimentos comparados:
  rnl  CHIRPS v3 diário com a chuva de cada pêntada repartida pelo ERA5 (grade de origem de 0,25 grau)
  sat  CHIRPS v3 diário com a mesma pêntada repartida pelo IMERG (grade de origem de 0,1 grau)
  postos  pluviômetros do CEMADEN (ponto), jan-ago 2026
Os dois produtos saem na mesma grade de 0,05 grau e somam o mesmo total em cada pêntada; o que muda
é em que dia e em que célula a chuva cai. A pergunta é quanto isso muda os resultados que os
modelos usam (extremos de um dia, dias de chuva, estrutura espacial) no estado e em Nova Friburgo.

Etapas: tabela_resolucao -> municipios -> resolucao_efetiva -> nova_friburgo -> figuras -> resumo
Uso:    python scripts/13_chuva_rj_comparacao.py [--listar | --etapas a,b | --a-partir-de a | --forcar]
Requer: python scripts/11_chuva_rj.py  e  python scripts/11_chuva_rj.py --produto sat
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import dados_reais as dr, mapas  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

b = Bloco("chuva_rj_comparacao", "real", __doc__)
PRODUTOS = {"rnl": "CHIRPS v3 rnl (dia pelo ERA5)", "sat": "CHIRPS v3 sat (dia pelo IMERG)"}
MUNICIPIO = "Nova Friburgo"
EVENTO_2011 = ("2011-01-09", "2011-01-16")
FAIXAS_KM = np.arange(0, 125, 10)                    # faixas de distância da correlação espacial
N_CELULAS = 700                                      # células sorteadas para os pares da grade
DIA_CHUVOSO = 1.0                                    # mm


def _ano_hidro(datas):
    return datas.year + (datas.month >= 7)


def _pentada(datas):
    return datas.year * 1000 + datas.month * 10 + np.minimum((datas.day - 1) // 5, 5)


def _comum(estatistica="media"):
    """As duas tabelas municipais no período em que ambas existem, com as mesmas datas."""
    t = {p: dr.ler_chuva_rj(p, estatistica) for p in PRODUTOS}
    datas = t["rnl"].index.intersection(t["sat"].index)
    return {p: t[p].loc[datas] for p in PRODUTOS}


def _cod_municipio():
    mun = dr.ler("municipios_sudeste").query("uf == 'RJ'")
    return int(mun.loc[mun["nome"] == MUNICIPIO, "cod_ibge"].iloc[0])


def _rx(tab, janela=1):
    """Mediana, entre anos hidrológicos completos, do maior total de `janela` dias, por município."""
    ah = _ano_hidro(tab.index)
    mx = tab.rolling(janela).sum().groupby(ah).max()
    return mx[tab.groupby(ah).size() >= 300]


@b.etapa
def tabela_resolucao(b):
    """Resolução nominal de cada fonte e de onde vem a informação espacial e temporal."""
    resumo = {p: json.loads((RAIZ / "saidas/real" / f"chuva_rj_{p}" / "resumo.json").read_text()) for p in PRODUTOS}
    ag = resumo["rnl"]["agregar"]["celulas_por_municipio"]
    cem = dr.ler("cemaden_rj_2026")
    per = lambda p: " a ".join(resumo[p]["obter"]["periodo"])  # noqa: E731
    linhas = [
        ("CHIRPS v3, pêntada", "0,05° (~5,3 km)", "satélite infravermelho + estações", "5 dias", "1981 em diante",
         "é o dado: os dois produtos diários somam este total"),
        ("CHIRPS v3 diário rnl", "0,05° nominal", "dia e célula repartidos pelo ERA5, de 0,25° (~27 km)", "1 dia (UTC)", per("rnl"),
         "série longa e homogênea"),
        ("CHIRPS v3 diário sat", "0,05° nominal", "dia e célula repartidos pelo IMERG, de 0,1° (~11 km)", "1 dia (UTC)", per("sat"),
         "mais detalhe na repartição; começa em 1998"),
        ("Pluviômetros do CEMADEN", "ponto", f"{cem['estacao'].nunique()} postos em {cem['municipio'].nunique()} municípios",
         "acumulado de 24 h", f"{cem['data'].min()} a {cem['data'].max()}", "medida direta; um único ano (derivado de terceiro)"),
        ("Agregação municipal", f"{ag['min']} a {ag['max']} células por município (mediana {ag['mediana']:.0f})",
         "média e máximo das células com centro no município", "1 dia", "igual ao produto", "entrada dos modelos de perdas"),
        ("Série da RMSP (scripts 12 e 14)", "uma série regional", "CHIRPS v2 agregado em 39 municípios (derivado de terceiro)",
         "1 dia", "1991 a 2025", "o v2 sai de operação em dez/2026"),
    ]
    t = pd.DataFrame(linhas, columns=["fonte", "resolucao_espacial", "origem_da_informacao", "resolucao_temporal", "periodo", "observacao"])
    t.to_csv(b.saida / "resolucao_das_fontes.csv", index=False)
    b.parte("tabela_resolucao", {"fontes": t.to_dict(orient="records"),
                                 "contra_postos": {p: {k: resumo[p]["conferir"][k] for k in ("diario", "pentada", "mensal",
                                                                                           "dias_mais_chuvosos_do_posto_1pct")}
                                                   for p in PRODUTOS}})


@b.etapa
def municipios(b):
    """Por município, no período comum: concordância diária e por pêntada, extremos e dias de chuva em cada produto."""
    t, tm = _comum("media"), _comum("max")
    r, s = t["rnl"], t["sat"]
    pent = _pentada(r.index)
    anos = len(r) / 365.25
    q = pd.DataFrame({
        "corr_diaria": r.corrwith(s), "corr_pentada": r.groupby(pent).sum().corrwith(s.groupby(pent).sum()),
        "razao_do_total_sat_rnl": s.sum() / r.sum(),
        "rx1_rnl": _rx(r).median(), "rx1_sat": _rx(s).median(),
        "rx1_celula_rnl": _rx(tm["rnl"]).median(), "rx1_celula_sat": _rx(tm["sat"]).median(),
        "rx5_rnl": _rx(r, 5).median(), "rx5_sat": _rx(s, 5).median(),
        "p99_rnl": r.quantile(0.99), "p99_sat": s.quantile(0.99),
        "dias_chuvosos_rnl": (r >= DIA_CHUVOSO).mean(), "dias_chuvosos_sat": (s >= DIA_CHUVOSO).mean(),
        "dias_50mm_por_ano_rnl": (r >= 50).sum() / anos, "dias_50mm_por_ano_sat": (s >= 50).sum() / anos})
    q["dif_rx1_pct"] = 100 * (q["rx1_sat"] / q["rx1_rnl"] - 1)
    q["dif_rx5_pct"] = 100 * (q["rx5_sat"] / q["rx5_rnl"] - 1)
    # o ano do maior dia coincide nos dois produtos?
    q["mesmo_dia_do_maximo_pct"] = 100 * (_rx_data(r) == _rx_data(s)).mean()
    q.rename_axis("cod_ibge").round(3).to_csv(b.saida / "comparacao_municipios.csv")
    med = lambda c: {"mediana": float(q[c].median()), "p10": float(q[c].quantile(0.1)), "p90": float(q[c].quantile(0.9))}  # noqa: E731
    b.parte("municipios", {"periodo_comum": [str(r.index.min().date()), str(r.index.max().date())], "dias": int(len(r)),
                           **{c: med(c) for c in ("corr_diaria", "corr_pentada", "razao_do_total_sat_rnl", "dif_rx1_pct", "dif_rx5_pct",
                                                  "dias_chuvosos_rnl", "dias_chuvosos_sat", "dias_50mm_por_ano_rnl",
                                                  "dias_50mm_por_ano_sat", "mesmo_dia_do_maximo_pct")}})


def _rx_data(tab):
    """Data do maior dia de cada ano hidrológico, por município (anos x municípios)."""
    return tab.groupby(_ano_hidro(tab.index)).idxmax()


@b.etapa
def resolucao_efetiva(b):
    """Correlação da chuva diária entre pares de pontos em função da distância: grade rnl, grade sat e postos.
    Mesmos dias (os do CEMADEN) e mesmas faixas de distância para os três. Se a grade de 0,05° trouxesse
    informação a 5 km, a correlação entre células vizinhas cairia como cai entre postos vizinhos."""
    cem = dr.ler("cemaden_rj_2026", parse_dates=["data"])
    cem = cem[~cem["suspeita"]]
    qc = dr.postos_cemaden_validos(cem)
    cem = cem[cem["estacao"].isin(qc.index[qc["valido"]])]
    larga = cem.pivot_table(index="data", columns="estacao", values="chuva")
    larga = larga.loc[:, larga.notna().mean() >= 0.8]
    pos = cem.drop_duplicates("estacao").set_index("estacao").loc[larga.columns, ["lat", "lon"]]

    def por_faixa(corr, lat, lon):
        i, j = np.triu_indices(len(lat), 1)
        d = mapas.distancia_km(lat[i], lon[i], lat[j], lon[j])
        c = corr[i, j]
        ok = ~np.isnan(c)
        faixa = np.digitize(d[ok], FAIXAS_KM) - 1
        return [float(c[ok][faixa == k].mean()) if (faixa == k).sum() >= 20 else None for k in range(len(FAIXAS_KM) - 1)], \
               [int((faixa == k).sum()) for k in range(len(FAIXAS_KM) - 1)]

    out = {"faixas_km": [[int(a), int(c)] for a, c in zip(FAIXAS_KM[:-1], FAIXAS_KM[1:])]}
    c, n = por_faixa(larga.corr(min_periods=120).to_numpy(), pos["lat"].to_numpy(), pos["lon"].to_numpy())
    out["postos"] = {"correlacao": c, "pares": n, "pontos": int(len(pos))}
    rng = np.random.default_rng(0)
    for p in PRODUTOS:
        g = dr.ler_chirps3(p)
        dias = g["datas"].isin(larga.index)
        campo = g["chuva"][dias].reshape(int(dias.sum()), -1)
        validas = np.flatnonzero(~np.isnan(campo).any(0))
        esc = rng.choice(validas, min(N_CELULAS, len(validas)), replace=False)
        LON, LAT = np.meshgrid(g["lon"], g["lat"])
        c, n = por_faixa(np.corrcoef(campo[:, esc].T), LAT.ravel()[esc], LON.ravel()[esc])
        out[p] = {"correlacao": c, "pares": n, "pontos": int(len(esc)), "dias": int(dias.sum())}
    b.parte("resolucao_efetiva", out)


@b.etapa
def nova_friburgo(b):
    """Nova Friburgo nos dois produtos: extremos anuais lado a lado e o evento de janeiro de 2011 dia a dia."""
    cod = _cod_municipio()
    t, tm = _comum("media"), _comum("max")
    d = pd.DataFrame({f"{est}_{p}": tab[p][cod] for est, tab in (("media", t), ("max_celula", tm)) for p in PRODUTOS})
    d.round(2).to_csv(b.saida / "nova_friburgo_rnl_vs_sat_diaria.csv")
    ah = _ano_hidro(d.index)
    anual = pd.concat({"rx1": d.groupby(ah).max(), "rx5": d.rolling(5).sum().groupby(ah).max()}, axis=1)
    anual.columns = [f"{a}_{c}" for a, c in anual.columns]
    anual = anual[d.groupby(ah).size() >= 300].rename_axis("ano_hidro")
    anual.round(1).to_csv(b.saida / "nova_friburgo_rnl_vs_sat_anual.csv")
    ev = d.loc[EVENTO_2011[0]:EVENTO_2011[1]]
    b.parte("nova_friburgo", {
        "cod_ibge": cod, "corr_diaria": float(d["media_rnl"].corr(d["media_sat"])),
        "rx1day_mediana_mm": {p: float(anual[f"rx1_media_{p}"].median()) for p in PRODUTOS},
        "rx1day_maximo_mm": {p: float(anual[f"rx1_media_{p}"].max()) for p in PRODUTOS},
        "rx5day_mediana_mm": {p: float(anual[f"rx5_media_{p}"].median()) for p in PRODUTOS},
        "corr_do_rx1day_anual": float(anual["rx1_media_rnl"].corr(anual["rx1_media_sat"])),
        "janeiro_2011": {"por_dia": [{"data": str(k.date()), **{c: round(float(v), 1) for c, v in r.items()}} for k, r in ev.iterrows()],
                         "total_de_11_a_15_mm": {p: round(float(d.loc["2011-01-11":"2011-01-15", f"media_{p}"].sum()), 1) for p in PRODUTOS},
                         "maior_dia_mm": {p: round(float(ev[f"media_{p}"].max()), 1) for p in PRODUTOS},
                         "maior_dia_na_celula_mm": {p: round(float(ev[f"max_celula_{p}"].max()), 1) for p in PRODUTOS}}})


@b.etapa
def figuras(b):
    """Mapas rnl x sat do maior dia do ano, correlação por distância, habilidade contra postos e Nova Friburgo."""
    import matplotlib.pyplot as plt
    from climarisco import estilo
    estilo.aplicar()
    cor = {"rnl": estilo.AZUL, "sat": estilo.LARANJA, "postos": estilo.TINTA}
    malha = json.loads((dr.MALHAS / "rj_municipios.geojson").read_text(encoding="utf-8"))
    cod = _cod_municipio()
    q = pd.read_csv(b.saida / "comparacao_municipios.csv", index_col=0)
    p = b.partes()
    periodo = " a ".join(d[:4] for d in p["municipios"]["periodo_comum"])

    # 1. mapas: maior dia do ano em cada produto (mesma escala) e a diferença
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.7), layout="constrained")
    vmax = float(max(q["rx1_rnl"].max(), q["rx1_sat"].max())); vmin = float(min(q["rx1_rnl"].min(), q["rx1_sat"].min()))
    for ax, prod in zip(axs, PRODUTOS):
        m = mapas.coropletico(ax, malha, q[f"rx1_{prod}"], f"Maior dia do ano, {prod}", vmin=vmin, vmax=vmax)
        mapas.contornos(ax, malha, cod, MUNICIPIO, lw=0)
        mapas.barra(fig, m, ax, "mm em 1 dia (mediana dos anos, média do município)")
    lim = float(np.ceil(q["dif_rx1_pct"].abs().max() / 5) * 5)
    m = mapas.coropletico(axs[2], malha, q["dif_rx1_pct"], "Diferença: sat em relação a rnl", cmap=mapas.DIVERGENTE, vmin=-lim, vmax=lim)
    mapas.contornos(axs[2], malha, cod, MUNICIPIO, lw=0)
    mapas.barra(fig, m, axs[2], "% (laranja: sat maior; azul: rnl maior)")
    fig.suptitle(f"Mesmo total em cada pêntada, repartição diária diferente: o extremo de um dia muda ({periodo})",
                 fontsize=10, x=0.01, ha="left", color=estilo.TINTA2)
    fig.savefig(b.saida / "mapa_rx1day_rnl_vs_sat.png"); plt.close(fig)

    # 2. resolução efetiva e habilidade contra os postos
    re_, hab = p["resolucao_efetiva"], p["tabela_resolucao"]["contra_postos"]
    centro = [np.mean(f) for f in re_["faixas_km"]]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.5), layout="constrained", gridspec_kw={"width_ratios": [1.35, 1]})
    for k, rot in (("postos", f"Pluviômetros do CEMADEN ({re_['postos']['pontos']})"), ("rnl", PRODUTOS["rnl"]), ("sat", PRODUTOS["sat"])):
        y = [np.nan if v is None else v for v in re_[k]["correlacao"]]
        axs[0].plot(centro, y, color=cor[k], marker="o", ms=4, label=rot)
    axs[0].set_ylim(0, 1.02); axs[0].set_xlim(0, FAIXAS_KM[-1])
    axs[0].set_xlabel("Distância entre os dois pontos (km)"); axs[0].set_ylabel("Correlação da chuva diária")
    axs[0].set_title("Resolução efetiva: quanto dois pontos próximos diferem")
    axs[0].legend(fontsize=7, loc="lower left")
    escalas = [("diario", "1 dia"), ("pentada", "5 dias"), ("mensal", "1 mês")]
    x = np.arange(len(escalas))
    for i, prod in enumerate(PRODUTOS):
        v = [hab[prod][e]["correlacao"] for e, _ in escalas]
        barras = axs[1].bar(x + (i - 0.5) * 0.36, v, 0.34, color=cor[prod], label=PRODUTOS[prod])
        axs[1].bar_label(barras, fmt="%.2f", fontsize=7, padding=2, color=estilo.TINTA)
    axs[1].set_xticks(x, [r for _, r in escalas]); axs[1].set_ylim(0, 1.08); axs[1].grid(axis="x", visible=False)
    axs[1].set_ylabel("Correlação com a média dos postos"); axs[1].set_title("Concordância com os postos, por escala")
    axs[1].legend(fontsize=7, loc="upper left")
    fig.savefig(b.saida / "resolucao_efetiva.png"); plt.close(fig)

    # 3. Nova Friburgo: janeiro de 2011 dia a dia e o maior dia de cada ano
    d = pd.read_csv(b.saida / "nova_friburgo_rnl_vs_sat_diaria.csv", index_col=0, parse_dates=True)
    a = pd.read_csv(b.saida / "nova_friburgo_rnl_vs_sat_anual.csv", index_col=0)
    ev = d.loc[EVENTO_2011[0]:EVENTO_2011[1]]
    fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.4), layout="constrained", gridspec_kw={"width_ratios": [1, 1.35]})
    x = np.arange(len(ev))
    for i, prod in enumerate(PRODUTOS):
        axs[0].bar(x + (i - 0.5) * 0.4, ev[f"media_{prod}"], 0.38, color=cor[prod], label=PRODUTOS[prod])
    axs[0].set_xticks(x, [k.strftime("%d") for k in ev.index]); axs[0].grid(axis="x", visible=False)
    axs[0].set_xlabel("Dia de janeiro de 2011 (UTC)"); axs[0].set_ylabel("mm no dia, média do município")
    axs[0].set_title(f"{MUNICIPIO}, janeiro de 2011"); axs[0].legend(fontsize=7, loc="upper left")
    for prod in PRODUTOS:
        axs[1].plot(a.index, a[f"rx1_media_{prod}"], color=cor[prod], marker="o", ms=3, label=PRODUTOS[prod])
    axs[1].set_xlabel("Ano hidrológico (julho a junho)"); axs[1].set_ylabel("mm, média do município")
    axs[1].set_title(f"{MUNICIPIO}: maior dia de cada ano"); axs[1].legend(fontsize=7, loc="upper left")
    fig.savefig(b.saida / "nova_friburgo_rnl_vs_sat.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/real/chuva_rj_comparacao/resumo.json."""
    out = {"aviso": "DADOS REAIS de fonte oficial (CHIRPS v3) comparados entre si e com pluviômetros do CEMADEN (derivado de terceiro, "
                    "jan-ago 2026). Os dois produtos diários têm o mesmo total por pêntada por construção.", **b.partes()}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    b.executar()
