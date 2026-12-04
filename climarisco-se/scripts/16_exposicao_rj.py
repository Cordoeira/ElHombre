"""Exposição municipal do RJ com DADOS REAIS de fonte oficial (IBGE) e prejuízos em valores comparáveis.

População (censos de 1991 a 2022 e estimativas), PIB municipal (2002 em diante) e IPCA, pela API do
SIDRA. Com eles, os prejuízos informados no Atlas de Desastres para os registros ligados a chuva
passam a ser lidos por habitante e como fração do PIB, no estado e em Nova Friburgo.

MOEDA. A planilha oficial do Atlas traz os valores originais (os que o município informou, a preços do ano do
registro) e os corrigidos pelo IGP-DI para dezembro de 2025; o CSV traz só os corrigidos. As tabelas padronizadas
usam os originais. Aqui há duas leituras lado a lado: `como_informado` (o original) e `deflacionado` (o original
levado ao ano-base pelo IPCA médio anual). A fração do PIB divide o original pelo PIB corrente do mesmo ano. A
etapa `moeda` compara a deflação pelo IPCA com a correção do Atlas pelo IGP-DI.

Etapas: obter -> padronizar -> moeda -> perdas -> figuras -> resumo
Uso:    python scripts/16_exposicao_rj.py [--listar | --etapas a,b | --a-partir-de a | --forcar]
Requer: python scripts/10_dados_reais.py (Atlas e municípios) e a malha do script 11
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import dados_reais as dr, download as dl  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

b = Bloco("exposicao_rj", "real", __doc__)
MUNICIPIO = "Nova Friburgo"
ANO_POP = 2022                                       # censo usado nos valores por habitante


def _municipios():
    return dr.ler("municipios_sudeste").query("uf == 'RJ'").set_index("cod_ibge")["nome"]


def _eventos():
    """Registros ligados a chuva no RJ, de 1995 em diante (antes do real não há fator de correção)."""
    ev = dr.ler("atlas_sudeste_eventos", parse_dates=["data_evento"])
    ev = ev[(ev["uf"] == "RJ") & (ev["grupo"] != "outros")].copy()
    fator = dr.ler("ipca_anual").set_index("ano")["fator_para_base"]
    ev["fator"] = ev["ano"].map(fator)
    ev["deflacionado"] = ev["prejuizo"] * ev["fator"]
    # Danos materiais (moradias, saúde, ensino, infraestrutura) e perda total = danos + prejuízos: só
    # existem quando a tabela veio do arquivo oficial do Atlas; com o derivado ficam vazios.
    ev["danos_deflacionado"] = ev["danos_materiais"] * ev["fator"]
    ev["total_deflacionado"] = ev["perda_total"] * ev["fator"]
    ev["total_corrigido_atlas"] = ev["perda_total_corrigida_atlas"]              # correção do próprio Atlas: IGP-DI, dez/2025
    return ev.rename(columns={"prejuizo": "como_informado"})


@b.etapa
def obter(b):
    """Baixa do SIDRA população (censos e estimativas), PIB municipal e IPCA; e a malha municipal."""
    arqs = dl.exposicao("RJ")
    dl.malha_municipios("RJ")
    b.parte("obter", {"fonte": "IBGE/SIDRA", "consultas": {k: dl.SIDRA_API.format(consulta=v.format(uf=33)) for k, v in dl.EXPOSICAO.items()},
                      "arquivos": {k: v.name for k, v in arqs.items()}})


@b.etapa
def padronizar(b):
    """Grava ipca_anual.csv e rj_exposicao_municipio.csv em dados/processados/."""
    ipca = dr.processar_ipca()
    d = dr.processar_exposicao_rj()
    nomes = _municipios()
    cod = int(nomes[nomes == MUNICIPIO].index[0])
    ult_pib = int(d.loc[d["pib_mil_correntes"].notna(), "ano"].max())
    nf, rj = d[d["cod_ibge"] == cod].set_index("ano"), d.groupby("ano")[["populacao", "pib_mil_base"]].sum(min_count=1)
    b.parte("padronizar", {
        "ano_base_dos_valores": int(ipca["ano_base"].iloc[0]), "ipca_anos": [int(ipca["ano"].min()), int(ipca["ano"].max())],
        "municipios": int(d["cod_ibge"].nunique()), "anos": [int(d["ano"].min()), int(d["ano"].max())],
        "pib_anos": [int(d.loc[d["pib_mil_correntes"].notna(), "ano"].min()), ult_pib],
        "sem_populacao_em_1991": sorted(nomes.get(c, str(c)) for c in d[(d["ano"] == 1991) & d["populacao"].isna()]["cod_ibge"]),
        "estado": {"populacao_2022": int(rj.loc[2022, "populacao"]), f"pib_{ult_pib}_bi_base": float(rj.loc[ult_pib, "pib_mil_base"] / 1e6)},
        "nova_friburgo": {"cod_ibge": cod, "populacao": {str(a): int(nf.loc[a, "populacao"]) for a in (1991, 2000, 2010, 2022)},
                          f"pib_{ult_pib}_bi_base": float(nf.loc[ult_pib, "pib_mil_base"] / 1e6),
                          f"pib_per_capita_{ult_pib}_base": float(nf.loc[ult_pib, "pib_per_capita_base"]),
                          "posicao_no_estado_em_populacao_2022": int((d[d["ano"] == 2022].set_index("cod_ibge")["populacao"].rank(ascending=False))[cod])}})


@b.etapa
def moeda(b):
    """Em que moeda estão os valores: originais (a preços do ano do registro), deflacionados pelo IPCA e corrigidos pelo Atlas."""
    ev = _eventos()
    com = ev[(ev["como_informado"] > 0) & ev["fator"].notna()].copy()
    com["periodo"] = pd.cut(com["ano"], [1994, 2002, 2012, 2019, 2026], labels=["1995-2002", "2003-2012", "2013-2019", "2020-2025"])
    tab = com.groupby("periodo", observed=True).agg(registros=("como_informado", "size"),
                                                    mediana_como_informado=("como_informado", "median"),
                                                    mediana_deflacionado=("deflacionado", "median"),
                                                    fator_medio=("fator", "mean")).reset_index()
    tab.round(2).to_csv(b.saida / "moeda_mediana_por_periodo.csv", index=False)
    t = com["ano"].to_numpy() - com["ano"].mean()
    incl = {k: float(np.polyfit(t, np.log(com[k]), 1)[0]) for k in ("como_informado", "deflacionado")}
    ipca = dr.ler("ipca_anual")
    ipca_aa = float(np.polyfit(ipca["ano"] - ipca["ano"].mean(), np.log(ipca["indice"]), 1)[0])
    antes = dr.ler("atlas_sudeste_eventos").query("uf == 'RJ' and grupo != 'outros' and ano < 1995")
    tot = ev[ev["perda_total"] > 0]
    # fator implícito da correção do Atlas por ano (IGP-DI de dezembro do ano do registro a dezembro de 2025), ao lado do IPCA
    fat = tot.assign(fator_atlas=tot["total_corrigido_atlas"] / tot["perda_total"]).groupby("ano").agg(
        fator_atlas_igpdi=("fator_atlas", "median"), fator_ipca=("fator", "median")).round(3)
    fat.to_csv(b.saida / "moeda_fatores_por_ano.csv")
    b.parte("moeda", {
        "o_que_a_fonte_documenta": "A planilha oficial do Atlas tem os valores originais, informados pelo município a preços do ano do "
                                   "registro, e os corrigidos pelo IGP-DI de dezembro do ano do registro a dezembro de 2025; o CSV traz só "
                                   "os corrigidos. Aqui `como_informado` é o valor original e `deflacionado` é o original levado a reais de "
                                   f"{int(ipca['ano_base'].iloc[0])} pelo IPCA médio anual.",
        "perda_total_no_estado_bi": {"original": float(tot["perda_total"].sum() / 1e9), "deflacionada_ipca": float(tot["total_deflacionado"].sum() / 1e9),
                                     "corrigida_atlas_igpdi": float(tot["total_corrigido_atlas"].sum() / 1e9)},
        "fator_de_2011": {"atlas_igpdi": float(fat.loc[2011, "fator_atlas_igpdi"]), "ipca": float(fat.loc[2011, "fator_ipca"])},
        "fator_de_1995": {"atlas_igpdi": float(fat.loc[1995, "fator_atlas_igpdi"]) if 1995 in fat.index else None,
                          "ipca": float(ipca.set_index("ano")["fator_para_base"].loc[1995])},
        "mediana_por_periodo": tab.round(2).to_dict(orient="records"),
        "crescimento_anual_da_perda_por_registro": {k: round(100 * (np.exp(v) - 1), 1) for k, v in incl.items()},
        "inflacao_media_anual_ipca_pct": round(100 * (np.exp(ipca_aa) - 1), 1),
        "registros_antes_de_1995": {"n": int(len(antes)), "com_valor": int((antes["prejuizo"] > 0).sum()),
                                    "nota": "A fonte zera os valores anteriores a 1995 (antes do real)."},
        "como_ler": "O IGP-DI subiu mais do que o IPCA no período, de modo que a correção do Atlas infla os registros antigos mais do "
                    "que a deflação pelo IPCA. Para dividir pelo PIB do mesmo ano usam-se os valores originais."})


@b.etapa
def perdas(b):
    """Prejuízo informado por município (total, por habitante, fração do PIB) nas duas leituras; Nova Friburgo por ano."""
    ev, nomes = _eventos(), _municipios()
    expo = dr.ler("rj_exposicao_municipio")
    pop = expo[expo["ano"] == ANO_POP].set_index("cod_ibge")["populacao"]
    leituras = ["como_informado", "deflacionado"]
    m = ev.groupby("cod_ibge").agg(registros=("protocolo", "size"), com_valor=("como_informado", lambda s: int((s > 0).sum())),
                                   mortes=("mortes", "sum"), como_informado=("como_informado", "sum"),
                                   deflacionado=("deflacionado", "sum")).reindex(nomes.index).fillna(0)
    extra = ev.groupby("cod_ibge").agg(casas_destruidas=("casas_destruidas", "sum"), casas_danificadas=("casas_danificadas", "sum"),
                                       danos_materiais=("danos_materiais", "sum"), danos_deflacionado=("danos_deflacionado", "sum"),
                                       perda_total=("perda_total", "sum"), total_deflacionado=("total_deflacionado", "sum"))
    m = m.join(extra.reindex(nomes.index).fillna(0))
    m.insert(0, "municipio", nomes)
    m["populacao_2022"] = pop
    m["total_deflacionado_por_habitante"] = m["total_deflacionado"] / pop
    for k in leituras:
        m[f"{k}_por_habitante"] = m[k] / pop
    # fração do PIB: prejuízo do ano sobre o PIB do mesmo ano, nos anos em que há PIB (os dois em moeda do mesmo ano)
    anual = ev.groupby(["cod_ibge", "ano"]).agg(prejuizo=("como_informado", "sum"), total=("perda_total", "sum")).reset_index()
    j = expo[expo["pib_mil_correntes"].notna()].merge(anual, on=["cod_ibge", "ano"], how="left").fillna({"prejuizo": 0.0, "total": 0.0})
    j["pct_pib"] = 100 * j["prejuizo"] / (1000 * j["pib_mil_correntes"])
    j["pct_pib_total"] = 100 * j["total"] / (1000 * j["pib_mil_correntes"])
    g = j.groupby("cod_ibge")["pct_pib"]
    m["pct_pib_media_anual"], m["pct_pib_pior_ano"] = g.mean(), g.max()
    m["pior_ano"] = j.loc[g.idxmax(), ["cod_ibge", "ano"]].set_index("cod_ibge")["ano"]
    m["pct_pib_total_pior_ano"] = j.groupby("cod_ibge")["pct_pib_total"].max()
    m.rename_axis("cod_ibge").round(4).to_csv(b.saida / "perdas_por_municipio.csv")

    cod = int(nomes[nomes == MUNICIPIO].index[0])
    nf = ev[ev["cod_ibge"] == cod].groupby("ano").agg(registros=("protocolo", "size"), mortes=("mortes", "sum"),
                                                     como_informado=("como_informado", "sum"), deflacionado=("deflacionado", "sum"),
                                                     casas_destruidas=("casas_destruidas", "sum"), casas_danificadas=("casas_danificadas", "sum"),
                                                     danos_materiais=("danos_materiais", "sum"), danos_deflacionado=("danos_deflacionado", "sum"),
                                                     total_deflacionado=("total_deflacionado", "sum"))
    nf = nf.join(expo[expo["cod_ibge"] == cod].set_index("ano")[["populacao", "pib_mil_correntes"]])
    nf["pct_pib"] = 100 * nf["como_informado"] / (1000 * nf["pib_mil_correntes"])
    nf["pct_pib_total"] = 100 * (nf["como_informado"] + nf["danos_materiais"]) / (1000 * nf["pib_mil_correntes"])
    tem_dm = bool(ev["danos_materiais"].notna().any())
    nf.round(3).to_csv(b.saida / "nova_friburgo_perdas_por_ano.csv")
    posto = lambda c: int(m[c].rank(ascending=False)[cod])  # noqa: E731
    topo = lambda c, n=8: [{"municipio": r["municipio"], c: round(float(r[c]), 2)} for _, r in m.nlargest(n, c).iterrows()]  # noqa: E731
    b.parte("perdas", {
        "periodo": [int(ev["ano"].min()), int(ev["ano"].max())], "registros": int(len(ev)), "mortes": int(ev["mortes"].sum()),
        "estado_bi": {k: float(ev[k].sum() / 1e9) for k in leituras},
        "registros_sem_fator_antes_de_1995": int(ev["fator"].isna().sum()),
        "danos_materiais": None if not tem_dm else {
            "fonte": "arquivo oficial do Atlas (colunas DM)", "registros_com_dano_informado": int((ev["danos_materiais"] > 0).sum()),
            "registros_com_dano_ou_prejuizo": int((ev["perda_total"] > 0).sum()),
            "estado_bi": {"como_informado": float(ev["danos_materiais"].sum() / 1e9), "deflacionado": float(ev["danos_deflacionado"].sum() / 1e9)},
            "perda_total_estado_bi": {"como_informado": float(ev["perda_total"].sum() / 1e9), "deflacionado": float(ev["total_deflacionado"].sum() / 1e9)},
            "casas_destruidas": int(ev["casas_destruidas"].sum()), "casas_danificadas": int(ev["casas_danificadas"].sum()),
            "maiores_perda_total_por_habitante": topo("total_deflacionado_por_habitante"),
            "nova_friburgo": {"casas_destruidas": int(m.loc[cod, "casas_destruidas"]), "casas_danificadas": int(m.loc[cod, "casas_danificadas"]),
                              "danos_milhoes": {"como_informado": float(m.loc[cod, "danos_materiais"] / 1e6),
                                                "deflacionado": float(m.loc[cod, "danos_deflacionado"] / 1e6)},
                              "perda_total_milhoes": {"como_informado": float(m.loc[cod, "perda_total"] / 1e6),
                                                      "deflacionado": float(m.loc[cod, "total_deflacionado"] / 1e6)},
                              "perda_total_pct_pib_pior_ano": float(m.loc[cod, "pct_pib_total_pior_ano"]),
                              "posicao_entre_92": {"casas_destruidas": posto("casas_destruidas"), "perda_total_deflacionado": posto("total_deflacionado"),
                                                   "perda_total_por_habitante": posto("total_deflacionado_por_habitante")}}},
        "maiores_por_habitante_deflacionado": topo("deflacionado_por_habitante"),
        "maiores_pct_pib_no_pior_ano": [{**d, "ano": int(m.loc[m["municipio"] == d["municipio"], "pior_ano"].iloc[0])}
                                        for d in topo("pct_pib_pior_ano")],
        "nova_friburgo": {
            "registros": int(m.loc[cod, "registros"]), "com_valor": int(m.loc[cod, "com_valor"]), "mortes": int(m.loc[cod, "mortes"]),
            "prejuizo_milhoes": {k: float(m.loc[cod, k] / 1e6) for k in leituras},
            "por_habitante": {k: float(m.loc[cod, f"{k}_por_habitante"]) for k in leituras},
            "pct_pib_pior_ano": float(m.loc[cod, "pct_pib_pior_ano"]), "pior_ano": int(m.loc[cod, "pior_ano"]),
            "posicao_entre_92": {"registros": posto("registros"), "mortes": posto("mortes"),
                                 "prejuizo_deflacionado": posto("deflacionado"),
                                 "por_habitante_deflacionado": posto("deflacionado_por_habitante"),
                                 "pct_pib_pior_ano": posto("pct_pib_pior_ano")},
            "anos_com_mais_prejuizo": [{"ano": int(a), "registros": int(r["registros"]), "mortes": int(r["mortes"]),
                                        "deflacionado_milhoes": round(float(r["deflacionado"] / 1e6), 1),
                                        "pct_pib": None if pd.isna(r["pct_pib"]) else round(float(r["pct_pib"]), 2)}
                                       for a, r in nf.nlargest(5, "deflacionado").iterrows()]}})


@b.etapa
def figuras(b):
    """Mapas do prejuízo por habitante e do pior ano em fração do PIB, com Nova Friburgo em destaque; série do município."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from climarisco import estilo, mapas
    estilo.aplicar()
    malha = json.loads((dr.MALHAS / "rj_municipios.geojson").read_text(encoding="utf-8"))
    m = pd.read_csv(b.saida / "perdas_por_municipio.csv", index_col=0)
    cod = int(m.index[m["municipio"] == MUNICIPIO][0])
    base = int(dr.ler("ipca_anual")["ano_base"].iloc[0])
    positivo = lambda s: s.where(s > 0)  # noqa: E731  (zero fica sem cor: escala logarítmica)

    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.0), layout="constrained")
    v = positivo(m["deflacionado_por_habitante"])
    pc = mapas.coropletico(axs[0], malha, v, "Prejuízo informado por habitante, 1995-2025",
                           norma=LogNorm(vmin=max(float(v.min()), 1.0), vmax=float(v.max())))
    mapas.contornos(axs[0], malha, cod, MUNICIPIO, lw=0.3)
    mapas.barra(fig, pc, axs[0], f"R$ de {base} por habitante de {ANO_POP} (escala logarítmica; branco = sem valor informado)")
    v = positivo(m["pct_pib_pior_ano"])
    pc = mapas.coropletico(axs[1], malha, v, "Pior ano: prejuízo informado como fração do PIB municipal",
                           norma=LogNorm(vmin=max(float(v.min()), 0.01), vmax=float(v.max())))
    mapas.contornos(axs[1], malha, cod, MUNICIPIO, lw=0.3)
    mapas.barra(fig, pc, axs[1], "% do PIB do mesmo ano, 2002 em diante (escala logarítmica)")
    fig.suptitle("Desastres ligados a chuva no estado do RJ: prejuízos informados ao Atlas (leitura: valores correntes)",
                 fontsize=10, x=0.01, ha="left", color=estilo.TINTA2)
    fig.savefig(b.saida / "mapa_perdas_rj.png"); plt.close(fig)

    nf = pd.read_csv(b.saida / "nova_friburgo_perdas_por_ano.csv", index_col=0)
    anos = np.arange(1995, int(nf.index.max()) + 1)
    y = nf["deflacionado"].reindex(anos).fillna(0) / 1e6
    fig, ax = plt.subplots(figsize=(8.2, 3.2))
    ax.bar(anos, y, width=0.75, color=estilo.AZUL)
    for a in y.nlargest(3).index:
        if y[a] > 0:
            ax.annotate(f"{a}: R$ {y[a]:.0f} mi".replace(".", ","), (a, y[a]), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=7, color=estilo.TINTA)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Ano do evento"); ax.set_ylabel(f"R$ milhões de {base}")
    ax.set_title(f"{MUNICIPIO}: prejuízo informado em desastres ligados a chuva (leitura: valores correntes)")
    fig.savefig(b.saida / "nova_friburgo_perdas.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/real/exposicao_rj/resumo.json."""
    out = {"aviso": "DADOS REAIS. Exposição: fonte oficial (IBGE/SIDRA). Prejuízos: Atlas de Desastres por derivado de terceiro; "
                    "não está confirmado se os valores são correntes ou já corrigidos, e as duas leituras são apresentadas. "
                    "Prejuízo informado não é prejuízo ocorrido: só um terço dos registros traz valor.", **b.partes()}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    b.executar()
