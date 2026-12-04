"""Outros eventos: cicatrizes por Landsat e a chuva de cada produto como preditor de onde a encosta rompeu.

PERGUNTA. O que se viu em Nova Friburgo em janeiro de 2011 (scripts 20 e 21) se repete em outros municípios e
em outros eventos? Em particular: com o total da janela fixo, a repartição diária de cada versão do CHIRPS muda
a capacidade da chuva de ordenar as células que romperam?

EVENTOS (climarisco/cicatrizes.py): serrana_2011 (Nova Friburgo, Teresópolis e Petrópolis), niteroi_2010
(Niterói e Rio de Janeiro) e paraty_2022 (Paraty e Angra dos Reis).

MÉTODO, por evento.
  1. Cicatrizes: queda de NDVI entre duas cenas Landsat da mesma estação, antes e depois do evento, em célula
     com vegetação; confirmação pela cena logo após o evento, quando existe; par de controle sem o evento.
  2. Chuva: BR-DWGD (grade de pluviômetros), MERGE, CHIRPS v3 rnl e sat. Para cada célula de 30 m, a maior
     chuva de 3 dias e o total da janela (pêntadas inteiras: os dois CHIRPS têm o mesmo total).
  3. AUC de cada preditor contra as células de cicatriz, nas células com vegetação e declividade >= 30 e >= 15
     graus. Intervalo por reamostragem de blocos (células de 0,1 grau do BR-DWGD); diferenças pareadas.
  4. Controles geográficos: latitude e longitude sozinhas; placebo (os mesmos preditores contra a detecção do par
     de controle); AUC só entre células da mesma faixa de latitude ou de longitude.

A AUC é calculada por contagens agrupadas (bloco x valor do preditor), o que é exato e torna a reamostragem barata.
Aqui não entra o modelo de encosta: ele foi calibrado para Nova Friburgo (script 19).

Etapas: baixar -> grade -> deteccao -> chuva -> validacao -> figuras -> resumo
Uso:    python scripts/22_eventos_cicatrizes.py --evento serrana_2011 [--limiar 0.20] [--reamostras 500]
"""
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import cicatrizes as cz  # noqa: E402
from climarisco import dados_reais as dr  # noqa: E402
from climarisco import download as dw  # noqa: E402
from climarisco import raster  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

CHAVE = next((sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == "--evento"), "serrana_2011")
assert CHAVE in cz.EVENTOS, f"evento desconhecido: {CHAVE}; opções: {list(cz.EVENTOS)}"
EV = cz.EVENTOS[CHAVE]

b = Bloco(f"evento_{CHAVE}", "real", f"{EV['titulo']}: cicatrizes por Landsat e chuva de cada produto")
b.argumento("--evento", default="serrana_2011", help="chave em climarisco.cicatrizes.EVENTOS")
b.argumento("--limiar", type=float, default=0.20, help="queda mínima de NDVI")
b.argumento("--reamostras", type=int, default=500)

PRODUTOS = {"br_dwgd": "BR-DWGD (pluviômetros)", "merge": "MERGE", "rnl": "CHIRPS v3 rnl", "sat": "CHIRPS v3 sat"}
RECORTES = (30.0, 15.0)
FAIXAS = 4
PARES = [("r3_sat", "r3_rnl"), ("r3_sat", "tot_sat"), ("r3_rnl", "tot_rnl"), ("r3_br_dwgd", "r3_sat"), ("r3_br_dwgd", "tot_br_dwgd"),
         ("r3_br_dwgd", "latitude"), ("r3_br_dwgd", "longitude")]


def _arquivo(cena):
    return dw.LANDSAT / f"{cena}_{CHAVE}.npz"


@b.etapa
def baixar(b):
    """Recortes das cenas Landsat e do relevo Copernicus na caixa do evento (só o que ainda não está em disco)."""
    novos = []
    for cena in cz.cenas_do_evento(EV):
        if not _arquivo(cena).exists():
            dw.landsat_recorte(cena, EV["caixa"], CHAVE); novos.append(cena)
    if not (dw.RELEVO / f"dem_{CHAVE}.npz").exists():
        dw.dem_copernicus_mosaico(EV["caixa"], CHAVE); novos.append("relevo")
    b.parte("baixar", {"cenas": cz.cenas_do_evento(EV), "baixados_nesta_chamada": novos})


@b.etapa
def grade(b):
    """Grade comum de 30 m, máscara dos municípios, NDVI de cada cena e declividade."""
    x, y = cz.grade_da_caixa(EV["caixa"])
    malha = json.loads((dr.MALHAS / "rj_municipios.geojson").read_text(encoding="utf-8"))
    rotulo, borda = cz.mascara_municipios(malha, list(EV["municipios"]), x, y)
    campos, datas, cobertura = {}, {}, {}
    for k, cena in enumerate(cz.cenas_do_evento(EV)):
        campos[f"ndvi_{k}"], datas[cena] = cz.ndvi_da_cena(_arquivo(cena), x, y)
        cobertura[cena] = round(float(np.isfinite(campos[f"ndvi_{k}"])[rotulo > 0].mean()), 3)
    d = np.load(dw.RELEVO / f"dem_{CHAVE}.npz")
    z = raster.reamostrar(d["z"], d["lon"], d["lat"], 4326, x, y, cz.EPSG, "bilinear", np.nan)
    decl = cz.declividade(z)
    b.salvar_npz("grade", x=x, y=y, municipio=rotulo, borda=borda, declividade=decl, **campos)
    dentro = rotulo > 0
    b.parte("grade", {"celulas": [len(y), len(x)], "area_km2": round(float(dentro.sum()) * 9e-4, 1), "datas": datas, "cobertura_valida": cobertura,
                      "area_por_municipio_km2": {n: round(float((rotulo == k).sum()) * 9e-4, 1) for k, n in enumerate(EV["municipios"].values(), start=1)},
                      "declividade_graus": {"mediana": float(np.nanmedian(decl[dentro])), "p90": float(np.nanpercentile(decl[dentro], 90))}})


@b.etapa
def deteccao(b):
    """Detector no par do evento e no par de controle de cada órbita, e a combinação das órbitas."""
    g = b.carregar_npz("grade")
    cenas = cz.cenas_do_evento(EV)
    nd = lambda cena: g[f"ndvi_{cenas.index(cena)}"] if cena else None                   # noqa: E731
    dentro, decl, L = g["municipio"] > 0, g["declividade"], b.opcoes.limiar
    val_e, conf_e, val_c, det_c, veg = [], [], [], [], np.zeros(dentro.shape, bool)
    por_orbita = {}
    for orb, c in EV["orbitas"].items():
        v, _, conf = cz.detectar(nd(c["antes"]), nd(c["depois"]), L, nd(c["logo"]))
        vc, dc, _ = cz.detectar(nd(c["ctrl_antes"]), nd(c["ctrl_depois"]), L)
        val_e.append(v); conf_e.append(conf); val_c.append(vc); det_c.append(dc)
        with np.errstate(invalid="ignore"):
            veg |= nd(c["antes"]) >= cz.NDVI_VEG
        por_orbita[orb] = {"vista_no_evento_km2": round(float((v & dentro).sum()) * 9e-4, 1), "vista_no_controle_km2": round(float((vc & dentro).sum()) * 9e-4, 1)}
    vista_e, evento = cz.combinar(val_e, conf_e)
    vista_c, controle = cz.combinar(val_c, det_c)
    vista_e, evento, vista_c, controle = vista_e & dentro, evento & dentro, vista_c & dentro, controle & dentro
    extra, compara = {}, None
    if "publicado" in EV:
        from scipy.ndimage import binary_dilation
        pub = cz.rasterizar_poligonos(cz.ler_shp_poligonos(dw.DADOS / EV["publicado"]["poligonos"]), g["x"], g["y"]) & dentro
        mapeada = cz.rasterizar_poligonos(cz.ler_shp_poligonos(dw.DADOS / EV["publicado"]["area_mapeada"]), g["x"], g["y"]) & dentro
        extra = {"publicado": pub, "mapeada": mapeada}
        comum = mapeada & vista_e & (decl >= 15)
        nosso, deles = evento & comum, pub & comum
        perto = lambda a, c: float((a & binary_dilation(c, iterations=2)).sum()) / max(float(a.sum()), 1)   # noqa: E731
        compara = {"fonte": EV["publicado"]["fonte"], "area_mapeada_km2": round(float(mapeada.sum()) * 9e-4, 1),
                   "publicado_km2_na_grade": round(float(pub.sum()) * 9e-4, 2),
                   "no_dominio_comum_15_graus": {
                       "nosso_km2": round(float(nosso.sum()) * 9e-4, 2), "publicado_km2": round(float(deles.sum()) * 9e-4, 2),
                       "fracao_do_nosso_a_ate_60_m_do_publicado": round(perto(nosso, deles), 3),
                       "fracao_do_publicado_a_ate_60_m_do_nosso": round(perto(deles, nosso), 3),
                       "fracao_do_controle_a_ate_60_m_do_publicado": round(perto(controle & comum, deles), 3),
                       "fracao_do_terreno_a_ate_60_m_do_publicado": round(float(binary_dilation(deles, iterations=2)[comum].mean()), 3)}}
    b.salvar_npz("deteccao", evento=evento, controle=controle, vista_evento=vista_e, vista_controle=vista_c, vegetacao=veg & dentro, **extra)
    linhas = []
    for a, c in ((0, 15), (15, 30), (30, 45), (45, 90)):
        m = (decl >= a) & (decl < c)
        linhas.append({"classe_graus": f"{a}-{c}", "evento_por_mil": round(1000 * float((evento & m).sum()) / max(float((vista_e & m).sum()), 1), 2),
                       "controle_por_mil": round(1000 * float((controle & m).sum()) / max(float((vista_c & m).sum()), 1), 2)})
    km2 = lambda m: round(float(m.sum()) * 9e-4, 3)                                       # noqa: E731
    rot, n = cz.manchas(evento & (decl >= 15), 2)
    b.parte("deteccao", {"limiar": L, "por_orbita": por_orbita, "area_vista_km2": {"evento": km2(vista_e), "controle": km2(vista_c)},
                         "encosta_15_graus_ou_mais": {"evento_km2": km2(evento & (decl >= 15)), "controle_km2": km2(controle & (decl >= 15)), "manchas_do_evento": n},
                         "encosta_30_graus_ou_mais": {"evento_km2": km2(evento & (decl >= 30)), "controle_km2": km2(controle & (decl >= 30))},
                         "por_municipio_evento_km2_15_graus": {nome: km2(evento & (decl >= 15) & (g["municipio"] == k))
                                                               for k, nome in enumerate(EV["municipios"].values(), start=1)},
                         "por_classe_de_declividade": linhas, **({"comparacao_com_inventario_publicado": compara} if compara else {})})


def _ler(produto):
    return {"br_dwgd": lambda: dr.ler_br_dwgd("grade"), "merge": dr.ler_merge,
            "rnl": lambda: dr.ler_chirps3("rnl"), "sat": lambda: dr.ler_chirps3("sat")}[produto]()


@b.etapa
def chuva(b):
    """Chuva diária de cada produto na janela, e a célula de cada produto que contém cada célula de 30 m."""
    g = b.carregar_npz("grade")
    dentro = g["municipio"] > 0
    o, s_, l, n_ = EV["caixa"]
    campos, resumo = {}, {}
    for nome in PRODUTOS:
        d = _ler(nome)
        t = (d["datas"] >= EV["janela"][0]) & (d["datas"] <= EV["janela"][1])
        il = np.flatnonzero((d["lat"] > s_ - 0.11) & (d["lat"] < n_ + 0.11))
        jl = np.flatnonzero((d["lon"] > o - 0.11) & (d["lon"] < l + 0.11))
        serie = d["chuva"][t][:, il][:, :, jl]                                           # (dias, lat, lon)
        assert serie.shape[0] == int(t.sum()) > 0, (nome, serie.shape)
        indice = np.arange(len(il) * len(jl), dtype="float32").reshape(len(il), len(jl))
        mapa = raster.reamostrar(indice, d["lon"][jl], d["lat"][il], 4326, g["x"], g["y"], cz.EPSG, "nearest", -1.0).astype("int32")
        serie = serie.reshape(serie.shape[0], -1).T                                      # (células do produto, dias)
        tot = serie.sum(1)
        r3 = np.max([serie[:, k:k + 3].sum(1) for k in range(serie.shape[1] - 2)], axis=0)
        usadas = np.unique(mapa[dentro & (mapa >= 0)])
        boas = usadas[np.isfinite(tot[usadas])]
        campos[f"indice_{nome}"], campos[f"tot_{nome}"], campos[f"r3_{nome}"], campos[f"serie_{nome}"] = mapa, tot, r3, serie
        datas = d["datas"][t]
        mais = int(boas[np.argmax(tot[boas])])
        resumo[nome] = {"rotulo": PRODUTOS[nome], "celulas_nos_municipios": int(len(usadas)), "celulas_sem_dado": int(len(usadas) - len(boas)),
                        "total_da_janela_mm": {"min": float(tot[boas].min()), "max": float(tot[boas].max())},
                        "maior_chuva_de_3_dias_mm": {"min": float(r3[boas].min()), "max": float(r3[boas].max())},
                        "dia_mais_chuvoso": {str(dt_)[:10]: int(c) for dt_, c in zip(*np.unique(np.asarray(datas)[np.argmax(serie[boas], axis=1)], return_counts=True))},
                        "dia_mais_chuvoso_da_celula_mais_chuvosa": str(np.asarray(datas)[int(np.argmax(serie[mais]))])[:10]}
    dif = float(np.nanmax(np.abs(campos["tot_rnl"] - campos["tot_sat"])))
    b.salvar_npz("chuva", **campos)
    b.parte("chuva", {"janela": list(EV["janela"]), "produtos": resumo, "maior_diferenca_de_total_entre_rnl_e_sat_mm": dif})


def _contagens(y, bloco, valor, nb, nv, faixa=None, nf=1):
    """Contagens de positivas e negativas por (faixa, bloco, valor do preditor)."""
    f = np.zeros(len(y), dtype=np.int64) if faixa is None else faixa
    chave = (f * nb + bloco) * nv + valor
    pos = np.bincount(chave, weights=y, minlength=nf * nb * nv).reshape(nf, nb, nv)
    tot = np.bincount(chave, minlength=nf * nb * nv).reshape(nf, nb, nv)
    return pos, tot - pos


def _auc_agrupada(pos, neg, pesos):
    """AUC de contagens (faixa, bloco, valor), com valores em ordem crescente e os blocos ponderados por `pesos`
    (reamostragens x blocos). Com mais de uma faixa, só contam pares da mesma faixa. Devolve um valor por reamostragem."""
    P = np.einsum("rb,fbv->rfv", pesos, pos); N = np.einsum("rb,fbv->rfv", pesos, neg)
    antes = np.cumsum(N, axis=2) - N
    u = (P * (antes + 0.5 * N)).sum(axis=(1, 2))
    pares = (P.sum(2) * N.sum(2)).sum(1)
    return np.where(pares > 0, u / np.maximum(pares, 1), np.nan)


@b.etapa
def validacao(b):
    """AUC da chuva de cada produto, da latitude e da longitude contra as cicatrizes; diferenças pareadas; placebo; faixas."""
    g, dt, ch = b.carregar_npz("grade"), b.carregar_npz("deteccao"), b.carregar_npz("chuva")
    decl = g["declividade"]
    lin, col = np.indices(decl.shape)
    campo = lambda n, q: ch[f"{q}_{n}"][np.clip(ch[f"indice_{n}"], 0, None)]            # noqa: E731
    pred = {"latitude": ("Latitude (para o norte)", -lin.astype("float64")), "longitude": ("Longitude (para o leste)", col.astype("float64"))}
    for n in PRODUTOS:
        pred[f"r3_{n}"] = (f"Chuva de 3 dias, {PRODUTOS[n]}", campo(n, "r3"))
        pred[f"tot_{n}"] = (f"Total da janela, {PRODUTOS[n]}", campo(n, "tot"))
    com_chuva = np.all([np.isfinite(pred[f"tot_{n}"][1]) & (ch[f"indice_{n}"] >= 0) for n in PRODUTOS], axis=0)
    _, bloco_id = np.unique(ch["indice_br_dwgd"], return_inverse=True)
    bloco_id = bloco_id.reshape(decl.shape)
    rng = np.random.default_rng(1)
    ic = lambda v: [round(float(q), 4) for q in np.nanpercentile(v, [5, 95])]            # noqa: E731
    dif = lambda v: {"media": round(float(np.nanmean(v)), 4), "ic90": ic(v), "fracao_positiva": round(float(np.nanmean(v > 0)), 3)}   # noqa: E731

    def avaliar(m, y, chaves, estratos=False):
        """AUC pontual e reamostrada de cada preditor no domínio m; com `estratos`, também dentro de faixas."""
        bl = bloco_id[m]
        blocos, bl = np.unique(bl, return_inverse=True)
        nb = len(blocos)
        pesos = np.vstack([np.ones((1, nb)), rng.multinomial(nb, np.full(nb, 1 / nb), size=b.opcoes.reamostras).astype("float64")])
        faixas = {}
        if estratos:
            for nome, eixo in (("latitude", lin[m]), ("longitude", col[m])):
                faixas[nome] = np.minimum(((eixo - eixo.min()) / max(eixo.max() - eixo.min(), 1) * FAIXAS).astype(np.int64), FAIXAS - 1)
        saida = {}
        for k in chaves:
            valores, vid = np.unique(pred[k][1][m], return_inverse=True)
            a = _auc_agrupada(*_contagens(y, bl, vid, nb, len(valores)), pesos)
            saida[k] = {"boot": a[1:], "linha": {"rotulo": pred[k][0], "auc": round(float(a[0]), 4), "ic90": ic(a[1:])}}
            for nome, f in faixas.items():
                if k != nome:
                    e = _auc_agrupada(*_contagens(y, bl, vid, nb, len(valores), f, FAIXAS), pesos)
                    saida[k][f"boot_{nome}"] = e[1:]
                    saida[k]["linha"][f"dentro_de_faixas_de_{nome}"] = {"auc": round(float(e[0]), 4), "ic90": ic(e[1:])}
        return saida, nb

    resultado = {}
    for corte in RECORTES:
        m = dt["vista_evento"] & dt["vegetacao"] & com_chuva & (decl >= corte)
        y = dt["evento"][m].astype("float64")
        r, nb = avaliar(m, y, list(pred), estratos=True)
        diferencas = {f"{a_} - {c_}": dif(r[a_]["boot"] - r[c_]["boot"]) for a_, c_ in PARES}
        dif_faixas = {eixo: {f"{a_} - {c_}": dif(r[a_][f"boot_{eixo}"] - r[c_][f"boot_{eixo}"]) for a_, c_ in PARES if eixo not in (a_, c_) and "tude" not in c_}
                      for eixo in ("latitude", "longitude")}
        mc = dt["vista_evento"] & dt["vista_controle"] & com_chuva & (decl >= corte)
        placebo = {}
        chaves_p = ["latitude", "longitude"] + [f"r3_{n}" for n in PRODUTOS]
        for alvo in ("evento", "controle"):
            yc = dt[alvo][mc].astype("float64")
            rp, _ = avaliar(mc, yc, chaves_p)
            placebo[alvo] = {"positivas": int(yc.sum()), "preditores": {k: rp[k]["linha"] for k in chaves_p}}
        resultado[f"declividade_minima_{corte:.0f}"] = {
            "celulas": int(m.sum()), "area_km2": round(float(m.sum()) * 9e-4, 1), "positivas": int(y.sum()), "blocos": int(nb),
            "preditores": {k: r[k]["linha"] for k in pred}, "diferencas_pareadas": diferencas, "diferencas_pareadas_dentro_de_faixas": dif_faixas,
            "placebo": {"celulas": int(mc.sum()), **placebo}}
        if "publicado" in dt:
            # alvo independente: o inventário publicado, na área que os autores mapearam (sem depender do que o Landsat viu)
            mp_ = dt["mapeada"] & com_chuva & (decl >= corte)
            yp = dt["publicado"][mp_].astype("float64")
            rp, nbp = avaliar(mp_, yp, list(pred), estratos=True)
            resultado[f"declividade_minima_{corte:.0f}"]["inventario_publicado"] = {
                "celulas": int(mp_.sum()), "positivas": int(yp.sum()), "blocos": int(nbp), "preditores": {k: rp[k]["linha"] for k in pred},
                "diferencas_pareadas": {f"{a_} - {c_}": dif(rp[a_]["boot"] - rp[c_]["boot"]) for a_, c_ in PARES},
                "diferencas_pareadas_dentro_de_faixas": {
                    eixo: {f"{a_} - {c_}": dif(rp[a_][f"boot_{eixo}"] - rp[c_][f"boot_{eixo}"]) for a_, c_ in PARES if "tude" not in c_}
                    for eixo in ("latitude", "longitude")}}
    # por município, só a estimativa pontual: mostra se o padrão do conjunto se repete em cada um
    por_mun = {}
    for k, nome in enumerate(EV["municipios"].values(), start=1):
        por_mun[nome] = {}
        for alvo, dom_a in [("nosso", dt["vista_evento"] & dt["vegetacao"])] + ([("publicado", dt["mapeada"])] if "publicado" in dt else []):
            mm = dom_a & com_chuva & (g["municipio"] == k) & (decl >= 30)
            ym = (dt["evento"] if alvo == "nosso" else dt["publicado"])[mm]
            linha = {"celulas": int(mm.sum()), "positivas": int(ym.sum())}
            if 50 <= ym.sum() < mm.sum():
                linha["auc"] = {q: round(cz.auc(ym, pred[q][1][mm]), 3) for q in pred}
            por_mun[nome][alvo] = linha
    resultado["por_municipio_declividade_30"] = por_mun
    dom = dt["vista_evento"] & dt["vegetacao"] & com_chuva
    cc = {n: {"latitude": round(float(np.corrcoef(pred[f"r3_{n}"][1][dom], -lin[dom])[0, 1]), 3),
              "longitude": round(float(np.corrcoef(pred[f"r3_{n}"][1][dom], col[dom])[0, 1]), 3)} for n in PRODUTOS}
    b.parte("validacao", {**resultado, "faixas": FAIXAS, "correlacao_da_chuva_de_3_dias_com": cc,
                          "celulas_sem_chuva_em_algum_produto_km2": round(float((dt["vista_evento"] & dt["vegetacao"] & ~com_chuva).sum()) * 9e-4, 1)})


@b.etapa
def figuras(b):
    """Chuva de 3 dias de cada produto com as cicatrizes, e a AUC de cada preditor com os controles."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from scipy.ndimage import binary_dilation
    from climarisco import estilo, mapas
    estilo.aplicar()
    g, dt, ch, p = b.carregar_npz("grade"), b.carregar_npz("deteccao"), b.carregar_npz("chuva"), b.partes()
    x, y = g["x"], g["y"]
    dentro = g["municipio"] > 0
    ext = [0, (x[-1] - x[0] + 30) / 1000, (y[0] - y[-1] + 30) / 1000, 0]
    bx, by = (g["borda"][:, 0] - (x[0] - 15)) / 1000, ((y[0] + 15) - g["borda"][:, 1]) / 1000
    cic = binary_dilation(dt["evento"] & (g["declividade"] >= 15), iterations=2)
    cic = np.ma.masked_where(~cic, np.ones(cic.shape))
    r3 = {n: np.where(dentro, ch[f"r3_{n}"][np.clip(ch[f"indice_{n}"], 0, None)], np.nan) for n in PRODUTOS}
    vmax = max(float(np.nanmax(v)) for v in r3.values())
    prop = ext[2] / ext[1]
    fig, axs = plt.subplots(2, 2, figsize=(11.6, max(4.0, 11.0 * prop + 0.8)), layout="constrained")
    for ax, n in zip(axs.ravel(), PRODUTOS):
        im = ax.imshow(r3[n], extent=ext, cmap=mapas.SEQUENCIAL, vmin=0, vmax=vmax, interpolation="nearest")
        ax.imshow(cic, cmap=ListedColormap([estilo.TINTA]), extent=ext, interpolation="nearest")
        ax.plot(bx, by, color=estilo.TINTA, lw=0.6); ax.grid(False); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(PRODUTOS[n], fontsize=9)
        for lado in ax.spines.values():
            lado.set_visible(False)
    fig.colorbar(im, ax=axs, shrink=0.7, label=f"Maior chuva de 3 dias, {EV['janela'][0]} a {EV['janela'][1]} (mm)")
    fig.savefig(b.saida / "chuva_por_produto.png"); plt.close(fig)

    v = p["validacao"]["declividade_minima_30"]
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.2), layout="constrained")
    chaves = ["latitude", "longitude"] + [f"r3_{n}" for n in PRODUTOS]
    pos = np.arange(len(chaves))
    for desl, alvo, cor, rot in ((-0.2, "evento", estilo.AZUL, "Cicatrizes do evento"), (0.2, "controle", estilo.CINZA, "Placebo: par de controle")):
        r = v["placebo"][alvo]["preditores"]
        a = np.array([r[k]["auc"] for k in chaves]); ic = np.array([r[k]["ic90"] for k in chaves])
        axs[0].bar(pos + desl, a - 0.5, bottom=0.5, width=0.38, color=cor, label=rot)
        axs[0].errorbar(pos + desl, a, yerr=np.abs([a - ic[:, 0], ic[:, 1] - a]), fmt="none", ecolor=estilo.TINTA, elinewidth=1.0, capsize=2)
    axs[0].axhline(0.5, color=estilo.TINTA2, lw=0.8)
    axs[0].set_xticks(pos, ["Latitude", "Longitude"] + [PRODUTOS[n].replace("CHIRPS v3 ", "").split(" (")[0] for n in PRODUTOS], fontsize=7.5)
    axs[0].set_ylabel("Área sob a curva ROC"); axs[0].grid(axis="x", visible=False); axs[0].legend(fontsize=7.5)
    axs[0].set_title("Geografia e chuva de 3 dias: evento e placebo")
    chaves = [f"{q}_{n}" for n in PRODUTOS for q in ("r3", "tot")]
    pos = np.arange(len(chaves))
    for desl, sub, cor, rot in ((-0.27, None, estilo.AZUL, "Todo o domínio"), (0.0, "dentro_de_faixas_de_latitude", estilo.LARANJA, "Dentro de faixas de latitude"),
                                (0.27, "dentro_de_faixas_de_longitude", estilo.VIOLETA, "Dentro de faixas de longitude")):
        r = [v["preditores"][k] if sub is None else v["preditores"][k][sub] for k in chaves]
        a = np.array([q["auc"] for q in r]); ic = np.array([q["ic90"] for q in r])
        axs[1].bar(pos + desl, a - 0.5, bottom=0.5, width=0.25, color=cor, label=rot)
        axs[1].errorbar(pos + desl, a, yerr=np.abs([a - ic[:, 0], ic[:, 1] - a]), fmt="none", ecolor=estilo.TINTA, elinewidth=0.9, capsize=1.5)
    axs[1].axhline(0.5, color=estilo.TINTA2, lw=0.8)
    axs[1].set_xticks(pos, [f"{PRODUTOS[n].replace('CHIRPS v3 ', '').split(' (')[0]}\n{'3 dias' if q == 'r3' else 'total'}" for n in PRODUTOS for q in ("r3", "tot")], fontsize=7.5)
    axs[1].set_ylabel("Área sob a curva ROC"); axs[1].grid(axis="x", visible=False); axs[1].legend(fontsize=7)
    axs[1].set_title("Chuva de 3 dias e total da janela, com e sem gradiente geográfico")
    fig.savefig(b.saida / "auc_e_controles.png"); plt.close(fig)


@b.etapa
def resumo(b):
    b.saida.mkdir(parents=True, exist_ok=True)
    out = {"evento": CHAVE, "titulo": EV["titulo"], "municipios": list(EV["municipios"].values()), **b.partes()}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


if __name__ == "__main__":
    b.executar()
