"""Detecção de cicatrizes de deslizamento por queda de NDVI em pares de cenas Landsat, para vários eventos.

MÉTODO (o mesmo do script 20, aqui em forma reutilizável). Para cada célula de 30 m e cada órbita:

    NDVI = (IVP - V) / (IVP + V)
    candidata  <=>  NDVI(antes) >= 0,60  e  NDVI(depois) - NDVI(antes) <= -L  e  NDVI(depois) <= 0,60
    confirmada <=>  candidata e, onde há cena limpa logo após o evento, NDVI(logo) - NDVI(antes) <= -L/2

Entre órbitas: onde mais de uma vê a célula, todas as que veem precisam detectar. O par de controle (duas
cenas sem o evento entre elas, com a mesma diferença de estação do par do evento) passa pelo mesmo detector
e mede o ruído de fundo.

EVENTOS traz, para cada episódio, os municípios, a janela de chuva (pêntadas inteiras, para que as duas versões
do CHIRPS somem o mesmo total) e as cenas de cada órbita.
"""
from __future__ import annotations

import numpy as np

from . import raster

NDVI_VEG = 0.60
EPSG = 32623                       # UTM 23, a projeção das cenas Landsat da região
PASSO = 30.0

EVENTOS = {
    "serrana_2011": {
        "titulo": "Região Serrana, janeiro de 2011",
        "municipios": {3303401: "Nova Friburgo", 3305802: "Teresópolis", 3303906: "Petrópolis"},
        "caixa": (-43.40, -22.62, -42.19, -22.14),
        "janela": ("2011-01-06", "2011-01-15"),
        "orbitas": {
            "217/075": {"antes": "LT05_L2SP_217075_20100826_02_T1", "depois": "LT05_L2SP_217075_20110813_02_T1", "logo": "LT05_L2SP_217075_20110509_02_T1",
                        "ctrl_antes": "LT05_L2SP_217075_20080905_02_T1", "ctrl_depois": "LT05_L2SP_217075_20100826_02_T1"},
            "216/075": {"antes": "LT05_L2SP_216075_20100904_02_T1", "depois": "LT05_L2SP_216075_20110907_02_T1", "logo": "LT05_L2SP_216075_20110211_02_T1",
                        "ctrl_antes": "LT05_L2SP_216075_20080829_02_T1", "ctrl_depois": "LT05_L2SP_216075_20100904_02_T1"}},
        # inventário publicado e independente do nosso: polígonos mapeados em imagens de alta resolução, com correção manual
        "publicado": {"poligonos": "externos/emberson2022/Brazil_Teresopolis/poly_layer_Latlon.shp",
                      "area_mapeada": "externos/emberson2022/Brazil_Teresopolis/Landslides_mapped_within.shp",
                      "fonte": "Marc et al. (2018), doi 10.5194/esurf-6-903-2018; arquivos no suplemento de Emberson et al. (2022), doi 10.5194/nhess-22-1129-2022"},
    },
    "niteroi_2010": {
        "titulo": "Niterói e Rio de Janeiro, abril de 2010",
        "municipios": {3303302: "Niterói", 3304557: "Rio de Janeiro"},
        "caixa": (-43.80, -23.09, -42.94, -22.74),
        "janela": ("2010-04-01", "2010-04-10"),
        # não há cena limpa do Landsat 5 entre abril e agosto de 2010; o par do evento vai de junho a setembro,
        # e o de controle repete essa diferença de estação (junho de 2007 a agosto de 2008)
        "orbitas": {
            "217/076": {"antes": "LT05_L2SP_217076_20090604_02_T1", "depois": "LT05_L2SP_217076_20100911_02_T1", "logo": None,
                        "ctrl_antes": "LT05_L2SP_217076_20070615_02_T1", "ctrl_depois": "LT05_L2SP_217076_20080820_02_T1"}},
    },
    "paraty_2022": {
        "titulo": "Paraty e Angra dos Reis, abril de 2022",
        "municipios": {3303807: "Paraty", 3300100: "Angra dos Reis"},
        "caixa": (-44.90, -23.38, -44.05, -22.85),
        "janela": ("2022-03-26", "2022-04-05"),
        "orbitas": {
            "218/076": {"antes": "LC08_L2SP_218076_20210628_02_T1", "depois": "LC09_L2SP_218076_20220623_02_T1", "logo": "LC08_L2SP_218076_20220428_02_T1",
                        "ctrl_antes": "LC08_L2SP_218076_20190623_02_T1", "ctrl_depois": "LC08_L2SP_218076_20200609_02_T1"}},
    },
}


def cenas_do_evento(ev: dict) -> list:
    """Cenas distintas que o evento usa."""
    return sorted({c for o in ev["orbitas"].values() for c in o.values() if c})


def grade_da_caixa(caixa) -> tuple:
    """Centros (x crescente, y decrescente) de uma grade de 30 m alinhada à das cenas Landsat que cobre a caixa (graus)."""
    from rasterio.warp import transform_bounds
    xmin, ymin, xmax, ymax = transform_bounds("EPSG:4326", f"EPSG:{EPSG}", *caixa)
    x = np.arange(np.floor(xmin / PASSO) * PASSO + PASSO / 2, xmax, PASSO)
    y = np.arange(np.ceil(ymax / PASSO) * PASSO - PASSO / 2, ymin, -PASSO)
    return x, y


def mascara_municipios(malha: dict, codigos, x, y) -> tuple:
    """Máscara das células dentro de cada município (inteiro: 0 fora, k para o k-ésimo código) e as bordas, em UTM,
    concatenadas com linhas de NaN entre os anéis."""
    from rasterio.features import geometry_mask
    from rasterio.warp import transform_geom
    rotulo, bordas = np.zeros((len(y), len(x)), dtype="int8"), []
    for k, cod in enumerate(codigos, start=1):
        geom = next(f["geometry"] for f in malha["features"] if int(f["properties"]["codarea"]) == int(cod))
        g = transform_geom("EPSG:4326", f"EPSG:{EPSG}", geom)
        rotulo[geometry_mask([g], out_shape=rotulo.shape, transform=raster.afim(x, y), invert=True)] = k
        aneis = g["coordinates"] if g["type"] == "Polygon" else [a for pol in g["coordinates"] for a in pol]
        for a in aneis:
            if len(a) >= 40:
                bordas += [np.asarray(a, dtype="float64")[:, :2], np.full((1, 2), np.nan)]
    return rotulo, np.concatenate(bordas)


def ndvi_da_cena(arquivo, x, y) -> tuple:
    """NDVI de um recorte de cena (download.landsat_recorte) na grade; NaN onde não há dado, há nuvem, cirro ou sombra,
    ou a refletância é impossível. Devolve (ndvi, data)."""
    from scipy.ndimage import binary_dilation
    r = np.load(arquivo)
    xo, yo, epsg = r["x"], r["y"], int(r["epsg"])
    para = lambda m, metodo, vazio: raster.reamostrar(m, xo, yo, epsg, x, y, EPSG, metodo, vazio)          # noqa: E731
    refl = {k: para(np.where(r[k] == 0, np.nan, r[k] * 2.75e-5 - 0.2), "bilinear", np.nan) for k in ("red", "nir08")}
    sujo = para(((r["qa_pixel"] & 0b11110) != 0).astype("float32"), "nearest", 1.0) > 0
    ruim = sujo.copy()
    for v in refl.values():
        ruim |= ~np.isfinite(v) | (v <= 0) | (v > 0.7)
    ruim = binary_dilation(ruim, iterations=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi = (refl["nir08"] - refl["red"]) / (refl["nir08"] + refl["red"])
    return np.where(ruim, np.nan, ndvi).astype("float32"), str(r["data"])


def detectar(antes, depois, limiar: float, logo=None) -> tuple:
    """(válidas, candidatas, confirmadas) para um par de NDVI; `logo` é a cena logo após o evento, se houver."""
    valida = np.isfinite(antes) & np.isfinite(depois)
    with np.errstate(invalid="ignore"):
        cand = valida & (antes >= NDVI_VEG) & (depois - antes <= -limiar) & (depois <= NDVI_VEG)
        conf = cand if logo is None else cand & ~(np.isfinite(logo) & (logo - antes > -limiar / 2))
    return valida, cand, conf


def combinar(validas: list, deteccoes: list) -> tuple:
    """Junta as órbitas: a célula é detectada se alguma órbita a vê e todas as que a veem detectam.
    Devolve (vista por alguma, detectada)."""
    vista = np.any(validas, axis=0)
    todas = np.all([~v | d for v, d in zip(validas, deteccoes)], axis=0)
    return vista, vista & todas


def manchas(mascara, minimo: int) -> tuple:
    """Rotula manchas com vizinhança de oito e descarta as menores que `minimo` células. Devolve (rótulos, número)."""
    from scipy.ndimage import label
    rot, n = label(mascara, structure=np.ones((3, 3)))
    tam = np.bincount(rot.ravel(), minlength=n + 1)
    manter = tam >= minimo
    manter[0] = False
    return np.where(manter[rot], rot, 0), int(manter.sum())


def declividade(z) -> np.ndarray:
    """Declividade em graus de um modelo de elevação na grade de 30 m."""
    dzdy, dzdx = np.gradient(z, PASSO)
    return np.degrees(np.arctan(np.hypot(dzdx, dzdy))).astype("float32")


def auc(y, x) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, x))


def auc_estratificada(y, x, faixa) -> float:
    """Concordância só entre pares (positiva, negativa) da mesma faixa: soma dos U de Mann-Whitney sobre a soma dos pares."""
    num = den = 0.0
    for k in np.unique(faixa):
        m = faixa == k
        pos = float(y[m].sum()); neg = float(m.sum()) - pos
        if pos > 0 and neg > 0:
            num += auc(y[m], x[m]) * pos * neg; den += pos * neg
    return num / den if den > 0 else np.nan


def ler_shp_poligonos(arquivo) -> list:
    """Anéis (lon, lat) dos polígonos de um shapefile, lidos direto do binário (tipos 5, 15 e 25). Devolve uma lista
    de polígonos, cada um uma lista de matrizes (n, 2). Não depende de biblioteca de vetores nem executa nada do arquivo."""
    import struct
    dados = open(arquivo, "rb").read()
    assert struct.unpack(">i", dados[:4])[0] == 9994, "não é um shapefile"
    pos, saida = 100, []
    while pos + 8 <= len(dados):
        tam = struct.unpack(">i", dados[pos + 4:pos + 8])[0] * 2
        reg = dados[pos + 8:pos + 8 + tam]
        pos += 8 + tam
        if len(reg) < 44 or struct.unpack("<i", reg[:4])[0] not in (5, 15, 25):
            continue
        n_partes, n_pontos = struct.unpack("<ii", reg[36:44])
        partes = list(struct.unpack(f"<{n_partes}i", reg[44:44 + 4 * n_partes])) + [n_pontos]
        pts = np.frombuffer(reg, dtype="<f8", count=2 * n_pontos, offset=44 + 4 * n_partes).reshape(n_pontos, 2)
        saida.append([pts[partes[k]:partes[k + 1]] for k in range(n_partes)])
    return saida


def rasterizar_poligonos(poligonos, x, y, tocadas: bool = True) -> np.ndarray:
    """Máscara das células da grade cobertas por polígonos em (lon, lat). Com `tocadas`, basta o polígono tocar a
    célula: cicatrizes mais estreitas que 30 m não somem."""
    from rasterio.features import rasterize
    from rasterio.warp import transform_geom
    formas = [transform_geom("EPSG:4326", f"EPSG:{EPSG}", {"type": "Polygon", "coordinates": [a.tolist() for a in pol]}) for pol in poligonos if len(pol)]
    return rasterize(formas, out_shape=(len(y), len(x)), transform=raster.afim(x, y), all_touched=tocadas, dtype="uint8").astype(bool)
