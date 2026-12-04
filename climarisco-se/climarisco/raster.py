"""Utilidades mínimas de grade regular: transformação afim a partir dos centros e reamostragem entre grades."""
from __future__ import annotations

import numpy as np


def afim(x, y):
    """Transformação afim de uma grade regular dada pelos centros das células (`x` crescente; `y` em qualquer sentido)."""
    from rasterio.transform import Affine
    dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
    return Affine(dx, 0, float(x[0]) - dx / 2, 0, dy, float(y[0]) - dy / 2)


def reamostrar(origem, x_o, y_o, epsg_o: int, x_d, y_d, epsg_d: int, metodo: str = "bilinear", vazio=np.nan):
    """Leva a matriz `origem` (centros `x_o`, `y_o`, sistema `epsg_o`) para a grade de centros `x_d`, `y_d`.
    `metodo`: "bilinear" para campos contínuos, "nearest" para rótulos e máscaras."""
    from rasterio.warp import Resampling, reproject
    destino = np.full((len(y_d), len(x_d)), vazio, dtype="float32")
    reproject(np.asarray(origem, dtype="float32"), destino, src_transform=afim(x_o, y_o), src_crs=f"EPSG:{epsg_o}", src_nodata=vazio,
              dst_transform=afim(x_d, y_d), dst_crs=f"EPSG:{epsg_d}", dst_nodata=vazio, resampling=getattr(Resampling, metodo))
    return destino
