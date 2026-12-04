"""Mapas do estado do RJ em matplotlib puro (sem geopandas): grade, coroplético e contornos.

A malha é o GeoJSON do IBGE lido por `json.loads`; os municípios são identificados pelo código
IBGE (inteiro). Cores: sequencial de um matiz só para magnitude, divergente de dois matizes com
meio cinza para diferença, como no restante das figuras (`estilo`).
"""
from __future__ import annotations

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap

from . import estilo

SEQUENCIAL = LinearSegmentedColormap.from_list("chuva", ["#eaf2fc", "#9cc4f1", estilo.AZUL, "#0f3f7a"])
DIVERGENTE = LinearSegmentedColormap.from_list("diferenca", [estilo.AZUL, "#e9e9e9", estilo.LARANJA])
ASPECTO = 1 / np.cos(np.radians(22.3))                    # um grau de longitude vale menos que um de latitude
KM_POR_GRAU = 111.32


def aneis(malha: dict) -> dict[int, list[np.ndarray]]:
    """Anéis externos de cada município: {cod_ibge: [matriz (n, 2) de lon, lat, ...]}."""
    out = {}
    for f in malha["features"]:
        g = f["geometry"]
        pol = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        out[int(f["properties"]["codarea"])] = [np.asarray(p[0]) for p in pol]
    return out


def _moldura(ax, malha, titulo):
    xy = np.concatenate([a for an in aneis(malha).values() for a in an])
    ax.set_xlim(xy[:, 0].min() - 0.08, xy[:, 0].max() + 0.08)
    ax.set_ylim(xy[:, 1].min() - 0.08, xy[:, 1].max() + 0.08)
    ax.set_aspect(ASPECTO)
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(titulo)


def contornos(ax, malha: dict, destaque: int | None = None, rotulo: str = "", cor=estilo.EIXO, lw=0.4):
    """Limites municipais finos e, se pedido, um município em traço forte com o nome ao lado."""
    an = aneis(malha)
    ax.add_collection(LineCollection([a for v in an.values() for a in v], colors=cor, linewidths=lw, zorder=3))
    if destaque is not None:
        ax.add_collection(LineCollection(an[destaque], colors=estilo.TINTA, linewidths=1.4, zorder=5))
        if rotulo:
            maior = max(an[destaque], key=len)
            ax.annotate(rotulo, (maior[:, 0].max(), maior[:, 1].mean()), xytext=(14, 16), textcoords="offset points",
                        fontsize=7.5, color=estilo.TINTA, zorder=6,
                        arrowprops=dict(arrowstyle="-", color=estilo.TINTA, lw=0.7))


def grade(ax, malha: dict, lat, lon, campo, titulo: str = "", cmap=SEQUENCIAL, vmin=None, vmax=None, **kw):
    """Campo em grade regular (lat de norte para sul), uma célula por valor, sem interpolar."""
    dx, dy = abs(lon[1] - lon[0]), abs(lat[1] - lat[0])
    bx = np.append(lon - dx / 2, lon[-1] + dx / 2)
    by = np.append(lat + dy / 2, lat[-1] - dy / 2)
    m = ax.pcolormesh(bx, by, np.ma.masked_invalid(campo), cmap=cmap, vmin=vmin, vmax=vmax, zorder=1, **kw)
    _moldura(ax, malha, titulo)
    return m


def coropletico(ax, malha: dict, valores, titulo: str = "", cmap=SEQUENCIAL, vmin=None, vmax=None, norma=None):
    """Um valor por município. `valores`: dicionário ou Series indexado pelo código IBGE.
    `norma`: escala de cor do matplotlib (por exemplo `LogNorm`) no lugar de vmin e vmax."""
    an = aneis(malha)
    pol, val = [], []
    for cod, lista in an.items():
        for a in lista:
            pol.append(a); val.append(float(valores[cod]))
    pc = PolyCollection(pol, array=np.ma.masked_invalid(val), cmap=cmap, norm=norma, edgecolors="white", linewidths=0.3, zorder=1)
    if norma is None:
        pc.set_clim(vmin, vmax)
    ax.add_collection(pc)
    _moldura(ax, malha, titulo)
    return pc


def barra(fig, m, ax, rotulo: str):
    cb = fig.colorbar(m, ax=ax, orientation="horizontal", fraction=0.045, pad=0.03, aspect=32)
    cb.set_label(rotulo, fontsize=7.5)
    cb.ax.tick_params(labelsize=7, length=2)
    cb.outline.set_visible(False)
    return cb


def distancia_km(lat1, lon1, lat2, lon2):
    """Distância em km na aproximação plana, suficiente na escala do estado."""
    return KM_POR_GRAU * np.hypot((lon1 - lon2) * np.cos(np.radians((lat1 + lat2) / 2)), lat1 - lat2)
