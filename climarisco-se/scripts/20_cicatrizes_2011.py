"""Inventário de cicatrizes do evento de janeiro de 2011 em Nova Friburgo, por imagens Landsat 5 e relevo abertos.

PERGUNTA. Sem inventário de campo disponível, dá para mapear onde a encosta rompeu só com dados abertos, e
com que confiança?

MÉTODO. Para cada célula de 30 m e cada órbita (leste 216/075, oeste 217/075):

    NDVI = (IVP - V) / (IVP + V)                              índice de vegetação (V: vermelho; IVP: infravermelho próximo)
    dNDVI = NDVI(depois, mesma estação de 2011) - NDVI(antes, 2010)
    candidata  <=>  NDVI(antes) >= 0,60  e  dNDVI <= -L  e  NDVI(depois) <= 0,60          (L = 0,20 por padrão)
    confirmada <=>  candidata e, onde a cena logo após o evento está limpa, NDVI(logo depois) - NDVI(antes) <= -L/2

A confirmação descarta a perda de vegetação que só aparece meses depois do evento (corte, queimada de inverno).
No trecho visto pelas duas órbitas exige-se que as duas concordem; fora dele vale a única que vê a célula.
A declividade vem do modelo de elevação Copernicus GLO-30:  tan(beta) = |grad z|.  "Cicatriz" é a célula
confirmada com beta >= 15 graus (limite inferior das cicatrizes mapeadas na literatura); abaixo disso a perda
de vegetação é atribuída a depósito em fundo de vale, inundação ou mudança de uso, e fica à parte.

CONTROLE. O mesmo detector (sem a confirmação, que não se aplica) roda no par 2008 -> 2010, em que não houve
o evento. A área detectada nesse par mede o ruído de fundo: mudança de uso do solo, queimadas, diferenças de
iluminação. Como o par de controle cobre dois anos e o do evento um, o ruído de fundo fica, se tanto,
superestimado.

O QUE ISTO NÃO É. Um inventário de campo. A 30 m, cicatrizes estreitas somem ou se fundem, e a contagem de
manchas não se compara à de inventários feitos em imagem de 0,5 m. O que se compara é a área, a posição e a
distribuição por declividade.

Etapas: grade -> relevo -> deteccao -> inventario -> validacao -> figuras -> resumo
Uso:    python scripts/20_cicatrizes_2011.py [--limiar 0.20] [--declividade 15] [--minimo 2]
Requer: download.dem_copernicus() e download.landsat_recorte() para as cenas de download.CENAS_2011
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import dados_reais as dr  # noqa: E402
from climarisco import download as dw  # noqa: E402
from climarisco import raster  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

b = Bloco("cicatrizes_2011", "real", "Inventário de cicatrizes de janeiro de 2011 em Nova Friburgo por Landsat e relevo abertos")
b.argumento("--limiar", type=float, default=0.20, help="queda mínima de NDVI (L)")
b.argumento("--declividade", type=float, default=15.0, help="declividade mínima da cicatriz, em graus")
b.argumento("--minimo", type=int, default=2, help="menor mancha aceita, em células de 30 m")

COD, MUNICIPIO = 3303401, "Nova Friburgo"
EPSG, PASSO = 32623, 30.0                                    # grade comum: UTM 23S, a da órbita oeste
NDVI_VEG = 0.60
BANDAS = ("red", "nir08", "swir16")
ORBITAS = ("oeste", "leste")
LIMIARES = (0.15, 0.20, 0.25, 0.30)
CLASSES = ((0, 10), (10, 20), (20, 30), (30, 45), (45, 90))  # graus; as do estudo do Córrego D'Antas
# fração da área deslizada por classe de declividade na bacia do Córrego D'Antas (382 cicatrizes, MDE de 10 m)
DANTAS = {"fonte": "Soils and Rocks, doi 10.28927/SR.2023.005623, tabela 3", "area_deslizada_pct": (0.08, 7.81, 33.77, 55.33, 3.01),
          "area_da_bacia_pct": (11.00, 24.06, 33.34, 27.74, 3.85)}
PUBLICADOS = {"Cardozo et al. (2019), GeoEye-1": 2272, "Marques et al. (2017), 421 km2": 3622}


def _afim(x, y):
    return raster.afim(x, y)


def _para_grade(origem, x_o, y_o, epsg_o, g, metodo, vazio):
    """Reamostra uma matriz para a grade comum."""
    return raster.reamostrar(origem, x_o, y_o, epsg_o, g["x"], g["y"], EPSG, metodo, vazio)


def _ndvi(nome, g):
    """NDVI de uma cena na grade comum; NaN onde não há dado, há nuvem ou sombra, ou a refletância é impossível
    (o que cobre a linha de varredura defeituosa da cena de 04/09/2010). Devolve também a composição falsa-cor."""
    from scipy.ndimage import binary_dilation
    r = np.load(dw.LANDSAT / f"{dw.CENAS_2011[nome]}_nova_friburgo.npz")
    xo, yo, epsg = r["x"], r["y"], int(r["epsg"])
    refl = {k: _para_grade(np.where(r[k] == 0, np.nan, r[k] * 2.75e-5 - 0.2), xo, yo, epsg, g, "bilinear", np.nan) for k in BANDAS}
    sujo = _para_grade(((r["qa_pixel"] & 0b11110) != 0).astype("float32"), xo, yo, epsg, g, "nearest", 1.0) > 0   # nuvem, cirro, sombra
    ruim = np.zeros_like(sujo)
    for v in refl.values():
        ruim |= ~np.isfinite(v) | (v <= 0) | (v > 0.7)
    ruim = binary_dilation(ruim | sujo, iterations=1)
    ndvi = (refl["nir08"] - refl["red"]) / (refl["nir08"] + refl["red"])
    cor = np.clip(np.dstack([refl["swir16"], refl["nir08"], refl["red"]]) / 0.4, 0, 1)
    return np.where(ruim, np.nan, ndvi).astype("float32"), str(r["data"]), np.nan_to_num(cor).astype("float32")


def _detectar(antes, depois, limiar, logo=None):
    """Candidatas e, se houver cena logo após o evento, confirmadas. Devolve (válidas, candidatas, confirmadas)."""
    valida = np.isfinite(antes) & np.isfinite(depois)
    with np.errstate(invalid="ignore"):
        cand = valida & (antes >= NDVI_VEG) & (depois - antes <= -limiar) & (depois <= NDVI_VEG)
        conf = cand if logo is None else cand & ~(np.isfinite(logo) & (logo - antes > -limiar / 2))
    return valida, cand, conf


def _combinar(valida, det):
    """Junta as órbitas: onde as duas veem, as duas precisam detectar; onde só uma vê, vale ela."""
    vo, vl = valida["oeste"], valida["leste"]
    return (vo & vl & det["oeste"] & det["leste"]) | (vo & ~vl & det["oeste"]) | (vl & ~vo & det["leste"])


def _manchas(mascara, minimo):
    """Rotula manchas com vizinhança de oito e descarta as menores que `minimo` células."""
    from scipy.ndimage import label
    rot, n = label(mascara, structure=np.ones((3, 3)))
    tam = np.bincount(rot.ravel(), minlength=n + 1)
    manter = tam >= minimo
    manter[0] = False
    return np.where(manter[rot], rot, 0), int(manter.sum())


@b.etapa
def grade(b):
    """Grade comum de 30 m (UTM 23S), máscara do município e NDVI das oito cenas."""
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    r = np.load(dw.LANDSAT / f"{dw.CENAS_2011['oeste_antes']}_nova_friburgo.npz")
    g = {"x": r["x"].astype("float64"), "y": r["y"].astype("float64")}
    malha = json.loads((dr.MALHAS / "rj_municipios.geojson").read_text(encoding="utf-8"))
    geom = next(f["geometry"] for f in malha["features"] if int(f["properties"]["codarea"]) == COD)
    geom_utm = transform_geom("EPSG:4326", f"EPSG:{EPSG}", geom)
    dentro = geometry_mask([geom_utm], out_shape=(len(g["y"]), len(g["x"])), transform=_afim(g["x"], g["y"]), invert=True)
    aneis = geom_utm["coordinates"] if geom_utm["type"] == "Polygon" else [a for pol in geom_utm["coordinates"] for a in pol]
    borda = max((np.asarray(a) for a in aneis), key=len)
    campos, datas = {}, {}
    for orb in ORBITAS:
        for papel in ("controle", "antes", "depois", "depois_mesma_estacao"):
            nome = f"{orb}_{papel}"
            campos[f"ndvi_{nome}"], datas[nome], cor = _ndvi(nome, g)
            if papel in ("antes", "depois_mesma_estacao"):
                campos[f"cor_{nome}"] = cor
    b.salvar_npz("grade", x=g["x"], y=g["y"], dentro=dentro, borda=borda, **campos)
    b.parte("grade", {"epsg": EPSG, "passo_m": PASSO, "celulas": [len(g["y"]), len(g["x"])], "area_do_municipio_km2": round(float(dentro.sum()) * 9e-4, 1),
                      "datas": datas, "cobertura_valida_no_municipio": {
                          k: round(float(np.isfinite(campos[f"ndvi_{k}"])[dentro].mean()), 3) for k in datas}})


@b.etapa
def relevo(b):
    """Elevação, declividade e sombreamento na grade comum, a partir do Copernicus GLO-30."""
    g = b.carregar_npz("grade")
    d = np.load(dw.RELEVO / "dem_nova_friburgo.npz")
    z = _para_grade(d["z"], d["lon"], d["lat"], 4326, g, "bilinear", np.nan)
    dzdy, dzdx = np.gradient(z, PASSO)
    decl = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    # sombreamento com sol a noroeste, 45 graus de altura (só para as figuras)
    az, alt = np.radians(315.0), np.radians(45.0)
    aspecto = np.arctan2(dzdy, -dzdx)
    sombra = np.sin(alt) * np.cos(np.radians(decl)) + np.cos(alt) * np.sin(np.radians(decl)) * np.cos(az - np.pi / 2 - aspecto)
    b.salvar_npz("relevo", z=z, declividade=decl.astype("float32"), sombra=np.clip(sombra, 0, 1).astype("float32"))
    m = g["dentro"] & np.isfinite(decl)
    b.parte("relevo", {"fonte": str(d["fonte"]), "altitude_m": {"min": float(np.nanmin(z[m])), "max": float(np.nanmax(z[m]))},
                       "declividade_graus": {"mediana": float(np.median(decl[m])), "p90": float(np.percentile(decl[m], 90))},
                       "area_por_classe_pct": [round(100 * float(((decl[m] >= a) & (decl[m] < c)).mean()), 2) for a, c in CLASSES]})


@b.etapa
def deteccao(b):
    """Detector no par do evento e no par de controle, por órbita e combinado, para vários limiares."""
    g, rv = b.carregar_npz("grade"), b.carregar_npz("relevo")
    dentro, decl = g["dentro"], rv["declividade"]
    ingreme = decl >= b.opcoes.declividade
    saida, tabela = {}, []
    for L in sorted(set(LIMIARES) | {b.opcoes.limiar}):
        val_e, cand_e, conf_e, val_c, det_c = {}, {}, {}, {}, {}
        for orb in ORBITAS:
            n = lambda papel: g[f"ndvi_{orb}_{papel}"]                                   # noqa: E731
            val_e[orb], cand_e[orb], conf_e[orb] = _detectar(n("antes"), n("depois_mesma_estacao"), L, n("depois"))
            val_c[orb], det_c[orb], _ = _detectar(n("controle"), n("antes"), L)
        evento_cand, evento, controle = _combinar(val_e, cand_e) & dentro, _combinar(val_e, conf_e) & dentro, _combinar(val_c, det_c) & dentro
        vista_e, vista_c = (val_e["oeste"] | val_e["leste"]) & dentro, (val_c["oeste"] | val_c["leste"]) & dentro
        km2 = lambda m: round(float(m.sum()) * 9e-4, 3)                                 # noqa: E731
        tabela.append({"limiar": L, "evento_candidatas_encosta_km2": km2(evento_cand & ingreme), "evento_confirmadas_encosta_km2": km2(evento & ingreme),
                       "controle_encosta_km2": km2(controle & ingreme), "evento_confirmadas_fundo_de_vale_km2": km2(evento & ~ingreme),
                       "controle_fundo_de_vale_km2": km2(controle & ~ingreme),
                       "razao_evento_sobre_controle_na_encosta": round(float((evento_cand & ingreme).sum()) / max(int((controle & ingreme).sum()), 1), 2)})
        if L == b.opcoes.limiar:
            ambas = val_e["oeste"] & val_e["leste"] & dentro & ingreme
            so_o, so_l, as_duas = (int((ambas & conf_e["oeste"] & ~conf_e["leste"]).sum()), int((ambas & conf_e["leste"] & ~conf_e["oeste"]).sum()),
                                   int((ambas & conf_e["oeste"] & conf_e["leste"]).sum()))
            saida = {"evento": evento, "evento_candidatas": evento_cand, "controle": controle, "vista_evento": vista_e, "vista_controle": vista_c,
                     "sobreposicao": val_e["oeste"] & val_e["leste"] & dentro}
            concordancia = {"celulas_de_encosta_vistas_pelas_duas": int(ambas.sum()), "detectadas_pelas_duas": as_duas, "so_pela_oeste": so_o,
                            "so_pela_leste": so_l, "jaccard": round(as_duas / max(as_duas + so_o + so_l, 1), 3)}
    b.salvar_npz("deteccao", **saida)
    b.parte("deteccao", {"limiar": b.opcoes.limiar, "declividade_minima_graus": b.opcoes.declividade,
                         "area_vista_no_municipio_km2": {"evento": round(float(saida["vista_evento"].sum()) * 9e-4, 1),
                                                         "controle": round(float(saida["vista_controle"].sum()) * 9e-4, 1),
                                                         "pelas_duas_orbitas": round(float(saida["sobreposicao"].sum()) * 9e-4, 1)},
                         "concordancia_entre_orbitas": concordancia, "por_limiar": tabela})


@b.etapa
def inventario(b):
    """Manchas de cicatriz (encosta) e de fundo de vale; tabela por mancha e polígonos em GeoJSON."""
    from rasterio.features import shapes
    from rasterio.warp import transform as transformar
    from rasterio.warp import transform_geom
    from scipy.ndimage import center_of_mass, maximum, mean
    g, rv, dt = b.carregar_npz("grade"), b.carregar_npz("relevo"), b.carregar_npz("deteccao")
    decl, z = rv["declividade"], rv["z"]
    ingreme = decl >= b.opcoes.declividade
    rot, n = _manchas(dt["evento"] & ingreme, b.opcoes.minimo)
    rot_c, n_c = _manchas(dt["controle"] & ingreme, b.opcoes.minimo)
    rot_v, n_v = _manchas(dt["evento"] & ~ingreme, b.opcoes.minimo)
    ids = np.unique(rot)[1:]
    dn = np.nanmean(np.stack([g[f"ndvi_{o}_depois_mesma_estacao"] - g[f"ndvi_{o}_antes"] for o in ORBITAS]), axis=0)
    cm = np.array(center_of_mass(rot > 0, rot, ids))
    xs, ys = g["x"][0] + PASSO * cm[:, 1], g["y"][0] - PASSO * cm[:, 0]
    lon, lat = transformar(f"EPSG:{EPSG}", "EPSG:4326", xs.tolist(), ys.tolist())
    area = np.bincount(rot.ravel())[ids] * 0.09
    linhas = [{"id": k + 1, "lon": round(lon[k], 5), "lat": round(lat[k], 5), "area_ha": round(float(area[k]), 2),
               "declividade_media_graus": round(float(mean(decl, rot, ids[k])), 1), "declividade_max_graus": round(float(maximum(decl, rot, ids[k])), 1),
               "altitude_m": round(float(mean(z, rot, ids[k])), 0), "dndvi_medio": round(float(mean(np.nan_to_num(dn), rot, ids[k])), 3),
               "vista_pelas_duas_orbitas": int(dt["sobreposicao"][int(round(cm[k, 0])), int(round(cm[k, 1]))])} for k in range(len(ids))]
    b.saida.mkdir(parents=True, exist_ok=True)
    with open(b.saida / "inventario_cicatrizes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0])); w.writeheader(); w.writerows(linhas)
    feicoes = [{"type": "Feature", "properties": {"id": int(np.searchsorted(ids, v)) + 1, "area_ha": round(float(area[np.searchsorted(ids, v)]), 2)},
                "geometry": transform_geom(f"EPSG:{EPSG}", "EPSG:4326", geo, precision=6)}
               for geo, v in shapes(rot.astype("int32"), mask=rot > 0, transform=_afim(g["x"], g["y"]))]
    (b.saida / "cicatrizes_2011.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feicoes}), encoding="utf-8")
    b.salvar_npz("inventario", cicatriz=rot, controle=rot_c, vale=rot_v)
    b.parte("inventario", {
        "menor_mancha_celulas": b.opcoes.minimo,
        "cicatrizes": {"manchas": n, "area_km2": round(float(area.sum()) / 100, 3), "area_mediana_ha": float(np.median(area)),
                       "area_p90_ha": float(np.percentile(area, 90)), "maior_ha": float(area.max()),
                       "fracao_da_area_vista": round(float((rot > 0).sum()) / float(dt["vista_evento"].sum()), 5)},
        "controle_na_encosta": {"manchas": n_c, "area_km2": round(float((rot_c > 0).sum()) * 9e-4, 3)},
        "fundo_de_vale": {"manchas": n_v, "area_km2": round(float((rot_v > 0).sum()) * 9e-4, 3)},
        "arquivos": ["inventario_cicatrizes.csv", "cicatrizes_2011.geojson"]})


@b.etapa
def validacao(b):
    """Distribuição por declividade contra o terreno e contra o publicado; sinal do evento sobre o controle."""
    g, rv, dt, inv = b.carregar_npz("grade"), b.carregar_npz("relevo"), b.carregar_npz("deteccao"), b.carregar_npz("inventario")
    decl = rv["declividade"]
    cic, ctl = inv["cicatriz"] > 0, inv["controle"] > 0
    todas_e, todas_c = dt["evento"], dt["controle"]                       # sem filtro de declividade nem de tamanho
    vista_e, vista_c = dt["vista_evento"] & np.isfinite(decl), dt["vista_controle"] & np.isfinite(decl)
    linhas = []
    for (a, c), pub_d, pub_b in zip(CLASSES, DANTAS["area_deslizada_pct"], DANTAS["area_da_bacia_pct"]):
        m = (decl >= a) & (decl < c)
        terreno, ev, ct = float((vista_e & m).sum()), float((todas_e & m).sum()), float((todas_c & m).sum())
        linhas.append({"classe_graus": f"{a}-{c}", "terreno_pct": round(100 * terreno / vista_e.sum(), 2),
                       "evento_pct_da_area_detectada": round(100 * ev / max(todas_e.sum(), 1), 2),
                       "controle_pct_da_area_detectada": round(100 * ct / max(todas_c.sum(), 1), 2),
                       "evento_por_mil_do_terreno": round(1000 * ev / terreno, 2), "controle_por_mil_do_terreno": round(1000 * ct / float((vista_c & m).sum()), 2),
                       "dantas_area_deslizada_pct": pub_d, "dantas_area_da_bacia_pct": pub_b,
                       "razao_de_frequencia_evento": round((ev / max(todas_e.sum(), 1)) / (terreno / vista_e.sum()), 2),
                       "razao_de_frequencia_dantas": round(pub_d / pub_b, 2)})
    ev_km2, ct_km2 = float(cic.sum()) * 9e-4, float(ctl.sum()) * 9e-4
    b.parte("validacao", {
        "por_classe_de_declividade": linhas, "referencia_publicada": DANTAS["fonte"],
        "sinal_sobre_ruido": {"evento_km2": round(ev_km2, 3), "controle_km2": round(ct_km2, 3), "razao": round(ev_km2 / max(ct_km2, 1e-9), 2),
                              "fracao_estimada_de_falsos": round(min(ct_km2 / max(ev_km2, 1e-9), 1.0), 3),
                              "nota": "O controle cobre dois anos e o evento um; a fração de falsos tende a estar superestimada."},
        "contagens_publicadas": PUBLICADOS,
        "nota_sobre_contagem": "A 30 m as cicatrizes estreitas somem ou se fundem; a contagem de manchas não se compara à de inventários em imagem submétrica."})


@b.etapa
def figuras(b):
    """Mapa do inventário, antes e depois na área mais atingida, e a distribuição por declividade."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from scipy.ndimage import uniform_filter
    from climarisco import estilo
    estilo.aplicar()
    g, rv, inv, p = b.carregar_npz("grade"), b.carregar_npz("relevo"), b.carregar_npz("inventario"), b.partes()
    x, y = g["x"], g["y"]
    km = lambda v, o: (np.asarray(v) - o) / 1000                                        # noqa: E731
    ext = [0, (x[-1] - x[0] + PASSO) / 1000, (y[0] - y[-1] + PASSO) / 1000, 0]
    cic, vale = inv["cicatriz"] > 0, inv["vale"] > 0
    camada = lambda m, cor: (np.ma.masked_where(~m, m.astype(float)), ListedColormap([cor]))   # noqa: E731

    fig, ax = plt.subplots(figsize=(11.0, 6.9), layout="constrained")
    ax.imshow(np.where(g["dentro"], rv["sombra"], np.nan), cmap="Greys_r", vmin=0.1, vmax=1.0, extent=ext, alpha=0.75)
    for m, cor in ((vale, estilo.AZUL), (cic, estilo.VERMELHO)):
        cam, cm_ = camada(m, cor)
        ax.imshow(cam, cmap=cm_, extent=ext, interpolation="nearest")
    ax.plot(km(g["borda"][:, 0], x[0] - PASSO / 2), -km(g["borda"][:, 1], y[0] + PASSO / 2), color=estilo.TINTA, lw=0.8)
    ax.plot([], [], "s", color=estilo.VERMELHO, label=f"Cicatriz em encosta ({p['inventario']['cicatrizes']['area_km2']:.2f} km²)")
    ax.plot([], [], "s", color=estilo.AZUL, label=f"Perda de vegetação em fundo de vale ({p['inventario']['fundo_de_vale']['area_km2']:.2f} km²)")
    ax.set_xlabel("Distância para leste (km)"); ax.set_ylabel("Distância para sul (km)"); ax.grid(False); ax.legend(loc="lower right", fontsize=8, frameon=True)
    ax.set_title(f"{MUNICIPIO}: perda de vegetação entre 2010 e 2011 (Landsat 5, 30 m)")
    fig.savefig(b.saida / "mapa_cicatrizes.png"); plt.close(fig)

    # janela de 9 km em torno da maior concentração de cicatrizes, na órbita oeste
    n = 150
    dens = uniform_filter(cic.astype(float), 2 * n)
    cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
    cy, cx = int(np.clip(cy, n, len(y) - n)), int(np.clip(cx, n, len(x) - n))
    sl = (slice(cy - n, cy + n), slice(cx - n, cx + n))
    orb = "oeste" if np.isfinite(g["ndvi_oeste_antes"][sl]).mean() >= np.isfinite(g["ndvi_leste_antes"][sl]).mean() else "leste"
    e2 = [0, 2 * n * PASSO / 1000, 2 * n * PASSO / 1000, 0]
    fig, axs = plt.subplots(1, 3, figsize=(13.0, 4.6), layout="constrained")
    axs[0].imshow(g[f"cor_{orb}_antes"][sl], extent=e2); axs[0].set_title(f"Antes ({p['grade']['datas'][orb + '_antes']})")
    axs[1].imshow(g[f"cor_{orb}_depois_mesma_estacao"][sl], extent=e2); axs[1].set_title(f"Depois ({p['grade']['datas'][orb + '_depois_mesma_estacao']})")
    axs[2].imshow(rv["sombra"][sl], cmap="Greys_r", vmin=0.1, vmax=1.0, extent=e2, alpha=0.75)
    for m, cor in ((vale[sl], estilo.AZUL), (cic[sl], estilo.VERMELHO)):
        cam, cm_ = camada(m, cor)
        axs[2].imshow(cam, cmap=cm_, extent=e2, interpolation="nearest")
    axs[2].set_title("Detectado: encosta (vermelho), fundo de vale (azul)")
    for ax in axs:
        ax.grid(False); ax.set_xlabel("km"); ax.set_ylabel("")
    axs[0].set_ylabel("km")
    fig.savefig(b.saida / "antes_depois.png"); plt.close(fig)

    v = p["validacao"]["por_classe_de_declividade"]
    rot = [l["classe_graus"].replace("45-90", "> 45") for l in v]
    fig, axs = plt.subplots(1, 3, figsize=(13.0, 3.9), layout="constrained")
    pos, lg = np.arange(len(v)), 0.27
    for k, (chave, nome, cor) in enumerate((("terreno_pct", "Terreno do município", estilo.CINZA), ("evento_pct_da_area_detectada", "Área detectada, 2010-2011", estilo.VERMELHO),
                                            ("dantas_area_deslizada_pct", "Publicado (Córrego D'Antas, MDE de 10 m)", estilo.TINTA))):
        axs[0].bar(pos + (k - 1) * lg, [l[chave] for l in v], lg, color=cor, label=nome)
    axs[0].set_xticks(pos, rot); axs[0].set_xlabel("Declividade (graus)"); axs[0].set_ylabel("Fração da área (%)")
    axs[0].set_title("Onde está a área detectada"); axs[0].legend(fontsize=7); axs[0].grid(axis="x", visible=False)
    for k, (chave, nome, cor) in enumerate((("evento_por_mil_do_terreno", "2010-2011 (evento)", estilo.VERMELHO), ("controle_por_mil_do_terreno", "2008-2010 (controle)", estilo.CINZA))):
        axs[1].bar(pos + (k - 0.5) * 0.38, [l[chave] for l in v], 0.38, color=cor, label=nome)
    axs[1].set_xticks(pos, rot); axs[1].set_xlabel("Declividade (graus)"); axs[1].set_ylabel("Área detectada por mil do terreno")
    axs[1].set_title("Evento contra controle"); axs[1].legend(fontsize=7); axs[1].grid(axis="x", visible=False)
    t = p["deteccao"]["por_limiar"]
    axs[2].plot([l["limiar"] for l in t], [l["evento_confirmadas_encosta_km2"] for l in t], "o-", color=estilo.VERMELHO, label="Evento (confirmadas)")
    axs[2].plot([l["limiar"] for l in t], [l["evento_candidatas_encosta_km2"] for l in t], "o--", color=estilo.VERMELHO, lw=1.2, label="Evento (candidatas)")
    axs[2].plot([l["limiar"] for l in t], [l["controle_encosta_km2"] for l in t], "o-", color=estilo.CINZA, label="Controle")
    axs[2].set_xlabel("Queda mínima de NDVI (L)"); axs[2].set_ylabel("Área em encosta (km²)"); axs[2].set_yscale("log")
    axs[2].set_title("Sensibilidade ao limiar"); axs[2].legend(fontsize=7)
    fig.savefig(b.saida / "declividade_e_controle.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/real/cicatrizes_2011/resumo.json."""
    b.saida.mkdir(parents=True, exist_ok=True)
    (b.saida / "resumo.json").write_text(json.dumps(b.partes(), indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    b.executar()
