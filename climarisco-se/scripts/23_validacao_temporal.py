"""Validação no tempo: cada versão diária do CHIRPS põe a chuva na data em que o desastre foi registrado?

PERGUNTA. As duas versões diárias do CHIRPS v3 somam o mesmo total em cada pêntada e diferem no dia. Se a
repartição importa, a versão que reparte melhor deve pôr mais chuva perto da data dos desastres registrados.
O teste usa todos os registros ligados a chuva do Atlas de Desastres no estado do RJ desde 1998, e não um
evento só; não depende de inventário de cicatrizes nem da resolução espacial dos produtos.

MÉTODO. Para cada registro (município m, data d) e cada fonte de chuva (CHIRPS rnl, CHIRPS sat e a grade de
pluviômetros BR-DWGD), na janela de 11 dias [d - 5, d + 5]:
    deslocamento   = dia do máximo da janela, menos d
    acerto         = |deslocamento| <= 1                      (a data do registro e o dia do arquivo têm folga de um dia)
    fração         = chuva de d - 1 a d + 1, sobre o total da janela
    excedência     = a chuva de d - 1 a d + 1 passa do percentil 95 (ou 99) das somas de 3 dias da própria fonte
                     no município, 1998-2025? (compara cada fonte com a sua própria climatologia)
A chuva do CHIRPS é a média das células do município; a do BR-DWGD, a da célula mais próxima do centro do município.
As diferenças entre as versões são pareadas por registro. O intervalo vem de reamostragem por data: registros de
municípios diferentes na mesma data pertencem ao mesmo sistema de chuva e não são independentes.

Etapas: registros -> analise -> figuras -> resumo
Uso:    python scripts/23_validacao_temporal.py [--reamostras 2000]
Requer: scripts 10 (Atlas) e 11 (chuva municipal, rnl e sat) e os recortes do BR-DWGD
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import dados_reais as dr  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

b = Bloco("validacao_temporal", "real", "Data dos desastres registrados contra o dia da chuva em cada versão do CHIRPS")
b.argumento("--reamostras", type=int, default=2000)

FONTES = {"rnl": "CHIRPS v3 rnl", "sat": "CHIRPS v3 sat", "postos": "BR-DWGD (pluviômetros)"}
PERIODO = ("1998-02-01", "2025-11-30")
MEIA = 5                                     # dias de cada lado da data do registro


def _centros():
    """Centro aproximado de cada município: média dos vértices do maior anel do polígono."""
    malha = json.loads((dr.MALHAS / "rj_municipios.geojson").read_text(encoding="utf-8"))
    cen = {}
    for f in malha["features"]:
        c = f["geometry"]["coordinates"]
        aneis = [r for pol in c for r in pol] if f["geometry"]["type"] == "MultiPolygon" else c
        cen[int(f["properties"]["codarea"])] = np.asarray(max(aneis, key=len))[:, :2].mean(0)
    return cen


@b.etapa
def registros(b):
    """Uma linha por registro do Atlas, com deslocamento do pico, fração e excedência em cada fonte de chuva."""
    at = dr.ler("atlas_sudeste_eventos", parse_dates=["data_evento"])
    at = at[(at["uf"] == "RJ") & (at["grupo"] != "outros") & at["data_evento"].between(*PERIODO)]
    chirps = {p: dr.ler_chuva_rj(p) for p in ("rnl", "sat")}
    g = dr.ler_br_dwgd("grade")
    gd = pd.DatetimeIndex(g["datas"]).normalize()
    cen = _centros()
    linhas = []
    for cod, grp in at.groupby("cod_ibge"):
        cod = int(cod)
        if cod not in chirps["rnl"].columns or cod not in cen:
            continue
        lo, la = cen[cod]
        posto = pd.Series(g["chuva"][:, int(np.abs(g["lat"] - la).argmin()), int(np.abs(g["lon"] - lo).argmin())].astype("float64"), index=gd)
        series = {"rnl": chirps["rnl"][cod].astype("float64"), "sat": chirps["sat"][cod].astype("float64"), "postos": posto}
        s3 = {p: v.rolling(3, center=True).sum() for p, v in series.items()}             # chuva de d-1 a d+1
        q = {p: v.loc[PERIODO[0][:4]:PERIODO[1][:4]].quantile([0.95, 0.99]).to_numpy() for p, v in s3.items()}
        for _, reg in grp.iterrows():
            d = pd.Timestamp(reg["data_evento"]).normalize()
            jan = pd.date_range(d - pd.Timedelta(days=MEIA), d + pd.Timedelta(days=MEIA))
            r = {"cod_ibge": cod, "data": d, "grupo": reg["grupo"], "tipo": reg["tipo"]}
            for p, v in series.items():
                w = v.reindex(jan).to_numpy()
                if not np.isfinite(w).all():
                    continue
                tot, c3 = float(w.sum()), float(w[MEIA - 1:MEIA + 2].sum())
                r.update({f"tot_{p}": tot, f"desl_{p}": int(np.argmax(w)) - MEIA if tot > 0 else np.nan, f"c3_{p}": c3,
                          f"frac_{p}": c3 / tot if tot > 0 else np.nan, f"p95_{p}": float(c3 > q[p][0]), f"p99_{p}": float(c3 > q[p][1])})
            linhas.append(r)
    t = pd.DataFrame(linhas)
    t = t.dropna(subset=["desl_rnl", "desl_sat"]).reset_index(drop=True)
    b.saida.mkdir(parents=True, exist_ok=True)
    t.to_csv(b.saida / "registros.csv", index=False, float_format="%.3f")
    b.arq("registros.csv").write_text(t.to_csv(index=False))
    b.parte("registros", {"periodo": list(PERIODO), "registros_ligados_a_chuva": int(len(at)), "com_serie_completa_nas_duas_versoes": int(len(t)),
                          "com_pluviometro": int(t["desl_postos"].notna().sum()), "datas_distintas": int(t["data"].nunique()),
                          "municipios": int(t["cod_ibge"].nunique()), "por_grupo": {k: int(v) for k, v in t["grupo"].value_counts().items()},
                          "diferenca_media_do_total_da_janela_sat_menos_rnl_mm": float((t["tot_sat"] - t["tot_rnl"]).mean()),
                          "nota": "A janela de 11 dias não coincide com pêntadas inteiras; os totais das duas versões diferem pouco, não zero."})


@b.etapa
def analise(b):
    """Taxas por fonte e diferenças pareadas entre as versões, com intervalo por reamostragem de datas."""
    t = pd.read_csv(b.arq("registros.csv"), parse_dates=["data"])
    rng = np.random.default_rng(0)

    def medidas(df, p):
        x = df.dropna(subset=[f"desl_{p}"])
        return {"registros": int(len(x)), "pico_a_ate_1_dia": float((x[f"desl_{p}"].abs() <= 1).mean()), "pico_no_dia": float((x[f"desl_{p}"] == 0).mean()),
                "fracao_do_total_em_3_dias": float(x[f"frac_{p}"].mean()), "acima_do_p95_proprio": float(x[f"p95_{p}"].mean()),
                "acima_do_p99_proprio": float(x[f"p99_{p}"].mean())}

    DIFS = {"pico_a_ate_1_dia": lambda z, p: (z[f"desl_{p}"].abs() <= 1).mean(), "pico_no_dia": lambda z, p: (z[f"desl_{p}"] == 0).mean(),
            "fracao_do_total_em_3_dias": lambda z, p: z[f"frac_{p}"].mean(), "acima_do_p95_proprio": lambda z, p: z[f"p95_{p}"].mean(),
            "acima_do_p99_proprio": lambda z, p: z[f"p99_{p}"].mean()}

    def diferencas(df, a="sat", c="rnl"):
        x = df.dropna(subset=[f"desl_{a}", f"desl_{c}"])
        indices = list(x.groupby("data").indices.values())
        sorteios = [np.concatenate([indices[k] for k in rng.integers(0, len(indices), len(indices))]) for _ in range(b.opcoes.reamostras)]
        saida = {}
        for nome, f in DIFS.items():
            v = np.array([f(x.iloc[i], a) - f(x.iloc[i], c) for i in sorteios])
            saida[nome] = {"diferenca": float(f(x, a) - f(x, c)), "ic90": [float(q) for q in np.percentile(v, [5, 95])], "fracao_positiva": float((v > 0).mean())}
        return saida

    recortes = {"todos": t, "janela_com_100_mm_ou_mais": t[t["tot_rnl"] >= 100], "movimento_de_massa": t[t["grupo"].str.contains("massa", case=False)],
                "enxurrada_inundacao_alagamento": t[~t["grupo"].str.contains("massa", case=False)]}
    resultado = {}
    for nome, df in recortes.items():
        resultado[nome] = {"registros": int(len(df)), "datas": int(df["data"].nunique()), "por_fonte": {p: medidas(df, p) for p in FONTES},
                           "sat_menos_rnl": diferencas(df), "postos_menos_sat": diferencas(df, "postos", "sat")}
    hist = {p: {int(k): float(v) for k, v in t[f"desl_{p}"].dropna().astype(int).value_counts(normalize=True).sort_index().items()} for p in FONTES}
    b.parte("analise", {"recortes": resultado, "deslocamento_do_pico_em_dias": hist, "grupos_presentes": sorted(t["grupo"].unique().tolist())})


@b.etapa
def figuras(b):
    """Distribuição do deslocamento do pico por fonte, e taxa de acerto por recorte."""
    import matplotlib.pyplot as plt
    from climarisco import estilo
    estilo.aplicar()
    p = b.partes()["analise"]
    cor = {"rnl": estilo.AZUL, "sat": estilo.LARANJA, "postos": estilo.TINTA}
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 3.9), layout="constrained")
    dias = np.arange(-MEIA, MEIA + 1)
    for k, (f, rot) in enumerate(FONTES.items()):
        h = p["deslocamento_do_pico_em_dias"][f]
        axs[0].bar(dias + (k - 1) * 0.27, [100 * h.get(str(d), h.get(d, 0.0)) for d in dias], width=0.26, color=cor[f], label=rot)
    axs[0].set_xticks(dias); axs[0].set_xlabel("Dia do pico da chuva, em relação à data do registro"); axs[0].set_ylabel("Registros (%)")
    axs[0].grid(axis="x", visible=False); axs[0].legend(fontsize=7.5); axs[0].set_title("Onde cada fonte põe o dia mais chuvoso")
    recortes = [("todos", "Todos"), ("janela_com_100_mm_ou_mais", "Janela com 100 mm\nou mais"), ("movimento_de_massa", "Movimento\nde massa")]
    for k, f in enumerate(("rnl", "sat")):
        v = [100 * p["recortes"][r]["por_fonte"][f]["pico_a_ate_1_dia"] for r, _ in recortes]
        barras = axs[1].bar(np.arange(len(recortes)) + (k - 0.5) * 0.36, v, width=0.34, color=cor[f], label=FONTES[f])
        axs[1].bar_label(barras, fmt="%.1f", fontsize=7.5, padding=2, color=estilo.TINTA)
    axs[1].set_xticks(range(len(recortes)), [f"{rot}\n({p['recortes'][r]['registros']} registros)" for r, rot in recortes], fontsize=7.5)
    axs[1].set_ylabel("Pico a até um dia da data do registro (%)"); axs[1].grid(axis="x", visible=False); axs[1].set_ylim(0, 80); axs[1].legend(fontsize=7.5, loc="upper right")
    axs[1].set_title("Acerto do dia, por versão do CHIRPS")
    fig.savefig(b.saida / "validacao_temporal.png"); plt.close(fig)


@b.etapa
def resumo(b):
    b.saida.mkdir(parents=True, exist_ok=True)
    out = {"aviso": "DADOS REAIS: registros do Atlas de Desastres no RJ, CHIRPS v3 municipal (rnl e sat) e grade BR-DWGD.", **b.partes()}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


if __name__ == "__main__":
    b.executar()
