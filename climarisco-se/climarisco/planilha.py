"""Leitura de planilhas .xlsx só com a biblioteca padrão (zipfile e XML).

Serve para arquivos baixados de terceiros: não executa nada do arquivo, não depende de biblioteca de planilhas
e lê uma aba por vez em fluxo, sem carregar o documento inteiro. Só valores: fórmulas, formatos e datas ficam como
estão gravados (as datas do Excel vêm como número de dias desde 30/12/1899; ver `data_do_excel`).
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import pandas as pd

_M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_P = "{http://schemas.openxmlformats.org/package/2006/relationships}"


def abas(arquivo: Path) -> dict:
    """Nome de cada aba -> caminho da aba dentro do arquivo."""
    with zipfile.ZipFile(arquivo) as z:
        livro = ET.fromstring(z.read("xl/workbook.xml"))
        rel = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    alvo = {r.get("Id"): r.get("Target") for r in rel.findall(_P + "Relationship")}
    return {s.get("name"): "xl/" + alvo[s.get(_R + "id")].lstrip("/").removeprefix("xl/") for s in livro.find(_M + "sheets")}


def _cadeias(z: zipfile.ZipFile) -> list:
    """Tabela de textos compartilhados do arquivo."""
    if "xl/sharedStrings.xml" not in z.namelist():
        return []
    out = []
    with z.open("xl/sharedStrings.xml") as f:
        for _, el in ET.iterparse(f):
            if el.tag == _M + "si":
                out.append("".join(t.text or "" for t in el.iter(_M + "t")))
                el.clear()
    return out


def _coluna(ref: str) -> int:
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def ler_aba(arquivo: Path, aba: str, colunas: list | None = None) -> pd.DataFrame:
    """Uma aba como tabela de textos, com a primeira linha de cabeçalho. `colunas` restringe às colunas pedidas
    (pelo nome no cabeçalho), o que poupa memória em abas largas. Células vazias viram None."""
    with zipfile.ZipFile(arquivo) as z:
        caminho = abas(arquivo)[aba]
        ss = _cadeias(z)
        cab, indices, linhas = None, None, []
        with z.open(caminho) as f:
            for _, el in ET.iterparse(f):
                if el.tag != _M + "row":
                    continue
                linha = {}
                for c in el.findall(_M + "c"):
                    t, v = c.get("t"), c.find(_M + "v")
                    if t == "inlineStr":
                        valor = "".join(x.text or "" for x in c.iter(_M + "t"))
                    elif v is None:
                        continue
                    else:
                        valor = ss[int(v.text)] if t == "s" else v.text
                    linha[_coluna(c.get("r"))] = valor
                el.clear()
                if cab is None:
                    cab = [linha.get(i, "") for i in range(max(linha) + 1)]
                    faltam = [c for c in (colunas or []) if c not in cab]
                    if faltam:
                        raise KeyError(f"aba {aba!r} sem as colunas {faltam}")
                    indices = [cab.index(c) for c in (colunas or cab)]
                    continue
                linhas.append([linha.get(i) for i in indices])
    return pd.DataFrame(linhas, columns=colunas or cab)


def data_do_excel(serie: pd.Series) -> pd.Series:
    """Datas gravadas como número de dias do Excel (ou, por exceção, como texto dia/mês/ano) -> datas."""
    num = pd.to_numeric(serie, errors="coerce")
    datas = pd.to_datetime(num, unit="D", origin="1899-12-30", errors="coerce")
    texto = num.isna() & serie.notna()
    if texto.any():
        datas[texto] = pd.to_datetime(serie[texto], format="%d/%m/%Y", errors="coerce")
    return datas.dt.normalize()
