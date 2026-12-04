"""Chuva diária por município do estado do RJ com DADOS REAIS de fonte oficial: CHIRPS v3 (UCSB/CHC).

Baixa do servidor do CHC só o bloco da grade que cobre o RJ (byte-range em GeoTIFF otimizado para
nuvem), agrega nas 92 malhas municipais do IBGE e confere contra os pluviômetros do CEMADEN.
Nova Friburgo ganha uma tabela própria.

O CHIRPS diário não é um produto diário independente: é o total de cinco dias (pêntada), que mistura
satélite e estações, repartido entre os dias pela chuva do ERA5 (`rnl`) ou do IMERG (`sat`). O total
da pêntada é o dado; o dia em que a chuva cai é emprestado. Extremos de um dia saem atenuados e o
CHC recomenda métricas de pêntada sempre que a ciência permitir. O dia do arquivo é o dia UTC.

Etapas: obter -> agregar -> conferir -> nova_friburgo -> figuras -> resumo
Uso:    python scripts/11_chuva_rj.py [--produto rnl|sat] [--ano-ini 1981]
                                      [--listar | --etapas a,b | --a-partir-de a | --forcar]
Para atualizar com os dias publicados desde a última execução: --a-partir-de obter
Requer: python scripts/10_dados_reais.py (municípios e CEMADEN, usados na conferência)
"""
import argparse
import json
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import dados_reais as dr, download as dl  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

# O produto entra no nome do bloco (como --calibrado no script 02): cada um tem seu cache e sua
# pasta de saída, cache/chuva_rj_<produto>/ e saidas/real/chuva_rj_<produto>/.
_ap = argparse.ArgumentParser(add_help=False)
_ap.add_argument("--produto", default="rnl", choices=["rnl", "sat"])
PRODUTO = _ap.parse_known_args()[0].produto
b = Bloco(f"chuva_rj_{PRODUTO}", "real", __doc__)
b.argumento("--produto", default="rnl", choices=["rnl", "sat"], help="desagregação diária: ERA5 (rnl) ou IMERG (sat)")
b.argumento("--ano-ini", type=int, default=1981)
MUNICIPIO = "Nova Friburgo"
EVENTO_2011 = ("2011-01-09", "2011-01-15")          # megadesastre da Região Serrana: madrugada de 12/01/2011


def _sem_acento(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s.casefold()) if unicodedata.category(c) != "Mn").strip()


def _pentada(datas: pd.DatetimeIndex) -> np.ndarray:
    """Rótulo da pêntada do CHIRPS: dias 1-5, 6-10, ..., 21-25 e 26 ao fim do mês."""
    return datas.year * 1000 + datas.month * 10 + np.minimum((datas.day - 1) // 5, 5)


def _ano_hidro(datas: pd.DatetimeIndex) -> np.ndarray:
    return datas.year + (datas.month >= 7)


@b.etapa
def obter(b):
    """Baixa a malha municipal do IBGE e o CHIRPS v3 recortado no RJ (só os dias que faltam)."""
    dl.malha_municipios("RJ")
    ini = max(b.opcoes.ano_ini, 1998 if b.opcoes.produto == "sat" else 1981)
    arqs = dl.chirps3(ini, produto=b.opcoes.produto)
    c = dr.ler_chirps3(b.opcoes.produto)
    esperadas = pd.date_range(c["datas"].min(), c["datas"].max())
    b.parte("obter", {
        "fonte": "CHIRPS v3 diário final, 0,05 grau (UCSB/CHC), COG por byte-range",
        "produto": b.opcoes.produto, "url": dl.CHIRPS3_URL, "malha": dl.MALHA_URL.format(uf=33),
        "periodo": [str(c["datas"].min().date()), str(c["datas"].max().date())], "n_dias": int(len(c["datas"])),
        "dias_faltando": [str(d.date()) for d in esperadas.difference(c["datas"])],
        "grade": {"lat": int(len(c["lat"])), "lon": int(len(c["lon"])),
                  "celulas_com_dado": int((~np.isnan(c["chuva"]).all(0)).sum())},
        "arquivos": len(arqs), "bytes_em_disco": int(sum(a.stat().st_size for a in arqs))})


@b.etapa
def agregar(b):
    """Média e máximo das células de cada município, por dia: duas tabelas em dados/processados/."""
    media, _, cel = dr.processar_chuva_rj(b.opcoes.produto)
    n = pd.Series({k: len(v["celulas"]) for k, v in cel.items()})
    nomes = dr.ler("municipios_sudeste").set_index("cod_ibge")["nome"]
    b.parte("agregar", {
        "municipios": int(len(cel)), "dias": int(len(media)),
        "celulas_por_municipio": {"min": int(n.min()), "mediana": float(n.median()), "max": int(n.max())},
        "sem_centro_de_celula_dentro": sorted(nomes.get(k, str(k)) for k, v in cel.items() if v["metodo"] == "mais_proxima"),
        "tabelas": [f"chirps3_{b.opcoes.produto}_rj_media.csv", f"chirps3_{b.opcoes.produto}_rj_max.csv"]})


@b.etapa
def conferir(b):
    """Confere o CHIRPS municipal contra a média dos pluviômetros do CEMADEN no mesmo município (jan-ago 2026)."""
    chirps = dr.ler_chuva_rj(b.opcoes.produto)
    mun = dr.ler("municipios_sudeste").query("uf == 'RJ'")
    cod = {_sem_acento(n): c for n, c in zip(mun["nome"], mun["cod_ibge"])}
    cem = dr.ler("cemaden_rj_2026", parse_dates=["data"])
    qc = dr.postos_cemaden_validos(cem[~cem["suspeita"]])
    todos = cem[~cem["suspeita"] & cem["chuva"].notna()]
    cem = todos[todos["estacao"].isin(qc.index[qc["valido"]])].assign(cod_ibge=lambda d: d["municipio"].map(_sem_acento).map(cod))
    # o mesmo confronto sem o controle de consistência, para registrar o efeito dele sobre o total
    bruto = todos.assign(cod_ibge=lambda d: d["municipio"].map(_sem_acento).map(cod)).dropna(subset=["cod_ibge"]).astype({"cod_ibge": int})
    gb = bruto.groupby(["cod_ibge", "data"])["chuva"].mean().rename("posto").reset_index().merge(
        chirps.rename_axis(columns="cod_ibge").stack().rename("chirps").reset_index(), on=["cod_ibge", "data"])
    sem_codigo = sorted(cem.loc[cem["cod_ibge"].isna(), "municipio"].unique())
    cem = cem.dropna(subset=["cod_ibge"]).astype({"cod_ibge": int})
    g = cem.groupby(["cod_ibge", "data"]).agg(posto=("chuva", "mean"), n_postos=("chuva", "size")).reset_index()
    longo = chirps.rename_axis(columns="cod_ibge").stack().rename("chirps").reset_index()
    j = g.merge(longo, on=["cod_ibge", "data"])
    datas = pd.DatetimeIndex(j["data"])
    j["pentada"], j["mes"] = _pentada(datas), datas.month

    def escores(d, minimo):
        d = d[d["n"] >= minimo] if "n" in d else d
        dif = d["chirps"] - d["posto"]
        return {"pares": int(len(d)), "correlacao": float(np.corrcoef(d["chirps"], d["posto"])[0, 1]),
                "spearman": float(d["chirps"].corr(d["posto"], method="spearman")),
                "media_posto_mm": float(d["posto"].mean()), "media_chirps_mm": float(d["chirps"].mean()),
                "erro_abs_medio_mm": float(dif.abs().mean())}

    soma = lambda chave: j.groupby(["cod_ibge", chave]).agg(posto=("posto", "sum"), chirps=("chirps", "sum"),  # noqa: E731
                                                            n=("posto", "size")).reset_index()
    forte = j[j["posto"] >= j["posto"].quantile(0.99)]
    por_mun = j.groupby("cod_ibge").apply(lambda d: np.corrcoef(d["chirps"], d["posto"])[0, 1], include_groups=False)
    j.to_csv(b.saida / "chirps_vs_cemaden_diario.csv", index=False, float_format="%.2f")
    b.parte("conferir", {
        "periodo": [str(j["data"].min().date()), str(j["data"].max().date())],
        "controle_dos_postos": {"regra": "total do período abaixo de 0,4 vez a mediana dos postos a até 30 km (ao menos 3 vizinhos)",
                                "postos": int(len(qc)), "descartados": int((~qc["valido"]).sum()),
                                "fracao_de_dias_sem_chuva_nos_descartados_mediana": float(qc.loc[~qc["valido"], "dias_sem_chuva"].median()),
                                "fracao_de_dias_sem_chuva_nos_mantidos_mediana": float(qc.loc[qc["valido"], "dias_sem_chuva"].median()),
                                "razao_do_total_chirps_sobre_postos": {"sem_o_controle": float(gb["chirps"].sum() / gb["posto"].sum()),
                                                                       "com_o_controle": float(j["chirps"].sum() / j["posto"].sum())}},
        "municipios_comparados": int(j["cod_ibge"].nunique()), "municipios_do_cemaden_sem_codigo": sem_codigo,
        "diario": escores(j, 0), "pentada": escores(soma("pentada"), 4), "mensal": escores(soma("mes"), 25),
        "correlacao_diaria_por_municipio": {"mediana": float(por_mun.median()), "p10": float(por_mun.quantile(0.1)),
                                            "p90": float(por_mun.quantile(0.9))},
        "dias_mais_chuvosos_do_posto_1pct": {"pares": int(len(forte)), "media_posto_mm": float(forte["posto"].mean()),
                                             "media_chirps_mm": float(forte["chirps"].mean()),
                                             "razao": float(forte["chirps"].mean() / forte["posto"].mean())},
        "nota": "O posto mede um ponto e o CHIRPS a média de células de ~30 km2; o acumulado de 24 h do CEMADEN "
                "e o dia UTC do CHIRPS não cobrem a mesma janela. A comparação por pêntada evita as duas coisas."})


@b.etapa
def nova_friburgo(b):
    """Série de Nova Friburgo: extremos por ano hidrológico, maiores dias e o evento de janeiro de 2011."""
    mun = dr.ler("municipios_sudeste").query("uf == 'RJ'")
    cod = int(mun.loc[mun["nome"] == MUNICIPIO, "cod_ibge"].iloc[0])
    s = pd.DataFrame({"media": dr.ler_chuva_rj(b.opcoes.produto)[cod], "max_celula": dr.ler_chuva_rj(b.opcoes.produto, "max")[cod]})
    s["soma_5d"] = s["media"].rolling(5).sum()
    s["pentada"] = s.groupby(_pentada(s.index))["media"].transform("sum")
    ah = _ano_hidro(s.index)
    anual = s.groupby(ah).agg(dias=("media", "size"), total_mm=("media", "sum"), rx1day_media=("media", "max"),
                              rx1day_max_celula=("max_celula", "max"), rx5day_media=("soma_5d", "max"),
                              dias_acima_de_50mm=("media", lambda v: int((v >= 50).sum())))
    anual = anual[anual["dias"] >= 300].rename_axis("ano_hidro")
    anual.round(1).to_csv(b.saida / "nova_friburgo_anual.csv")
    s.round(2).to_csv(b.saida / "nova_friburgo_diaria.csv")
    topo = s.nlargest(10, "media")
    ev = s.loc[EVENTO_2011[0]:EVENTO_2011[1]]
    posto = s.rank(pct=True)
    b.parte("nova_friburgo", {
        "cod_ibge": cod, "anos_hidrologicos": [int(anual.index.min()), int(anual.index.max())],
        "total_anual_mm": {"media": float(anual["total_mm"].mean()), "min": float(anual["total_mm"].min()), "max": float(anual["total_mm"].max())},
        "rx1day_media_mm": {"mediana": float(anual["rx1day_media"].median()), "max": float(anual["rx1day_media"].max()),
                            "ano_do_max": int(anual["rx1day_media"].idxmax())},
        "rx5day_media_mm": {"mediana": float(anual["rx5day_media"].median()), "max": float(anual["rx5day_media"].max()),
                            "ano_do_max": int(anual["rx5day_media"].idxmax())},
        "dez_maiores_dias": [{"data": str(d.date()), "media_mm": round(float(r["media"]), 1),
                              "max_celula_mm": round(float(r["max_celula"]), 1)} for d, r in topo.iterrows()],
        "janeiro_2011": {"por_dia": [{"data": str(d.date()), "media_mm": round(float(r["media"]), 1),
                                      "max_celula_mm": round(float(r["max_celula"]), 1)} for d, r in ev.iterrows()],
                         "soma_11_e_12_mm": round(float(s.loc["2011-01-11":"2011-01-12", "media"].sum()), 1),
                         "pentada_de_11_a_15_mm": round(float(s.loc["2011-01-11":"2011-01-15", "media"].sum()), 1),
                         "percentil_da_pentada_na_serie": round(float(posto.loc["2011-01-12", "pentada"]), 4),
                         "percentil_do_dia_12_na_serie": round(float(posto.loc["2011-01-12", "media"]), 4)}})


@b.etapa
def figuras(b):
    """Mapas do RJ com Nova Friburgo em destaque (grade, municípios e zoom) e extremos anuais do município."""
    import matplotlib.pyplot as plt
    from climarisco import estilo, mapas
    estilo.aplicar()
    prod = b.opcoes.produto
    malha = json.loads((dr.MALHAS / "rj_municipios.geojson").read_text(encoding="utf-8"))
    mun = dr.ler("municipios_sudeste").query("uf == 'RJ'")
    cod = int(mun.loc[mun["nome"] == MUNICIPIO, "cod_ibge"].iloc[0])
    c = dr.ler_chirps3(prod)
    anual = np.nanmean(c["chuva"], axis=0) * 365.25                       # mm por ano em cada célula
    media = dr.ler_chuva_rj(prod)
    rx5 = media.rolling(5).sum().groupby(_ano_hidro(media.index)).max()
    rx5 = rx5[media.groupby(_ano_hidro(media.index)).size() >= 300].median()
    periodo = f"{c['datas'].min().year}-{c['datas'].max().year}"

    fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.9), layout="constrained", gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
    m = mapas.grade(axs[0], malha, c["lat"], c["lon"], anual, "Chuva média anual, por célula de 0,05°")
    mapas.contornos(axs[0], malha, cod, MUNICIPIO)
    mapas.barra(fig, m, axs[0], "mm por ano")
    m = mapas.coropletico(axs[1], malha, rx5, "Maior chuva de 5 dias no ano, por município")
    mapas.contornos(axs[1], malha, cod, MUNICIPIO, lw=0)
    mapas.barra(fig, m, axs[1], "mm em 5 dias (mediana dos anos)")
    # zoom: as células que formam a média de Nova Friburgo e os postos do CEMADEN no município
    nf = np.concatenate(mapas.aneis(malha)[cod])
    m = mapas.grade(axs[2], malha, c["lat"], c["lon"], anual, f"{MUNICIPIO}: células e pluviômetros",
                    vmin=np.nanmin(anual), vmax=np.nanmax(anual), edgecolors="white", linewidth=0.4)
    mapas.contornos(axs[2], malha, cod, lw=0.6, cor=estilo.TINTA2)
    cem = dr.ler("cemaden_rj_2026")
    postos = cem[cem["municipio"].map(_sem_acento) == _sem_acento(MUNICIPIO)].drop_duplicates("estacao")
    axs[2].scatter(postos["lon"], postos["lat"], s=26, color=estilo.LARANJA, edgecolors="white", linewidths=0.8, zorder=6,
                   label=f"Pluviômetro do CEMADEN ({len(postos)})")
    axs[2].set_xlim(nf[:, 0].min() - 0.12, nf[:, 0].max() + 0.12); axs[2].set_ylim(nf[:, 1].min() - 0.12, nf[:, 1].max() + 0.12)
    axs[2].legend(fontsize=7, loc="lower left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)
    mapas.barra(fig, m, axs[2], "mm por ano (mesma escala do primeiro mapa)")
    fig.suptitle(f"Estado do Rio de Janeiro, CHIRPS v3 ({prod}), {periodo}", fontsize=10, x=0.01, ha="left", color=estilo.TINTA2)
    fig.savefig(b.saida / "mapa_chuva_rj.png"); plt.close(fig)

    a = pd.read_csv(b.saida / "nova_friburgo_anual.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(8.4, 3.3))
    for col, rot, cor in (("rx5day_media", "Maior total de 5 dias (média do município)", estilo.AZUL),
                          ("rx1day_max_celula", "Maior dia na célula mais chuvosa", estilo.LARANJA),
                          ("rx1day_media", "Maior dia (média do município)", estilo.AQUA)):
        ax.plot(a.index, a[col], color=cor, label=rot, marker="o", ms=3)
    ax.axvline(2011, color=estilo.TINTA2, lw=0.8, ls=":")
    ax.text(2011.3, ax.get_ylim()[1] * 0.97, "jan/2011", fontsize=7, color=estilo.TINTA2, va="top")
    ax.set_xlabel("Ano hidrológico (julho a junho)"); ax.set_ylabel("mm")
    ax.set_title(f"{MUNICIPIO}: extremos anuais de chuva no CHIRPS v3 ({prod})")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2))       # fora da área dos dados
    fig.savefig(b.saida / "nova_friburgo_extremos.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/real/chuva_rj_<produto>/resumo.json."""
    p = b.partes()
    out = {"aviso": "DADOS REAIS de fonte oficial (CHIRPS v3, UCSB/CHC; malha do IBGE). O valor diário é o total da pêntada "
                    "repartido pelo ERA5 (rnl) ou pelo IMERG (sat): extremos de um dia saem atenuados.",
           **{k: p[k] for k in ("obter", "agregar", "conferir", "nova_friburgo") if k in p}}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    b.executar()
