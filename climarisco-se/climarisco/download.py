"""Download das bases públicas.

Os endereços ficam nas constantes `*_URL` abaixo, que `climarisco.monitor` importa: assim
`python scripts/98_monitor_fontes.py` sonda exatamente o que estas funções usam. Rode o monitor
antes de um download longo.

Dos quatro serviços, só `enso()` foi executado de ponta a ponta. `chirps()` e `pam()` tiveram
o endereço e a consulta conferidos pelo monitor (206 ao byte-range; 200 na consulta fatiada),
mas o download completo não foi feito. `era5_land()` depende de conta no CDS e nunca rodou.

`chirps3()` (CHIRPS v3 recortado no RJ por byte-range) e `malha_municipios()` rodam de ponta a
ponta em `scripts/11_chuva_rj.py`. `chirps()` é o caminho antigo, do v2, que sai de operação em
dezembro de 2026.

Uso: python -m climarisco.download enso
     python -m climarisco.download chirps3 1981 2026 [rnl|sat]
     python -m climarisco.download chirps 1981 2025
     python -m climarisco.download pam
"""
from __future__ import annotations

import http.client
import math
import os
import re
import shutil
import struct
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

from .dados_reais import UFS_SUDESTE
from .enso import TODAS as TRIMESTRES

DADOS = Path(__file__).resolve().parents[1] / "dados"
# caixa do Sudeste (SP, RJ, MG, ES), com folga: oeste, sul, leste, norte
SUDESTE = (-53.5, -25.5, -39.0, -14.0)
AGENTE = "climarisco-se (pesquisa academica)"              # o IBGE recusa o urllib sem User-Agent

ONI_URL = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
# O caminho antigo (products/CHIRPS-2.0/...) responde 404 desde a reorganização do servidor do CHC.
CHIRPS_URL = "https://data.chc.ucsb.edu/products/CHIRPS/v2.0/global_daily/netcdf/p05/chirps-v2.0.{ano}.days_p05.nc"
SIDRA_URL = "https://apisidra.ibge.gov.br/values/t/{tabela}/n6/in%20n3%20{uf}/v/{var}/p/{ano}/c782/all?formato=json"
# O CDS legado (/api/v2) foi desativado; esta é a raiz da API nova.
CDS_API = "https://cds.climate.copernicus.eu/api"
# CHIRPS v3 diário em GeoTIFF otimizado para nuvem (COG): um arquivo global por dia, em blocos de
# 512 x 512, o que permite pedir por byte-range só o bloco que cobre a área. O CHIRPS v2 sai de
# operação em dezembro de 2026. `produto`: rnl (desagregação diária pelo ERA5, 1981 em diante) ou
# sat (pelo IMERG, 1998 em diante).
CHIRPS3_DIR = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/daily/final/{produto}/cogs/{ano}/"
CHIRPS3_URL = CHIRPS3_DIR + "chirps-v3.0.{produto}.{ano}.{mes:02d}.{dia:02d}.cog"
MALHA_URL = ("https://servicodados.ibge.gov.br/api/v3/malhas/estados/{uf}"
             "?intrarregiao=municipio&formato=application/vnd.geo%2Bjson&qualidade=intermediaria")
# caixa do estado do RJ, com folga de uma célula: oeste, sul, leste, norte
RJ = (-44.95, -23.45, -40.90, -20.70)
# Exposição municipal e deflator, pela API do SIDRA (uma consulta por tabela; todas pequenas).
# população: censos de 1991, 2000 e 2010 (tabela 200), censo de 2022 (4709) e estimativas anuais (6579);
# PIB municipal a preços correntes, em mil reais (5938); IPCA número-índice mensal, Brasil (1737).
SIDRA_API = "https://apisidra.ibge.gov.br/values/{consulta}?formato=json"
EXPOSICAO = {
    "populacao_censos": "t/200/n6/in%20n3%20{uf}/v/93/p/1991,2000,2010/c2/0/c1/0/c58/0",
    "populacao_censo_2022": "t/4709/n6/in%20n3%20{uf}/v/93/p/2022",
    "populacao_estimada": "t/6579/n6/in%20n3%20{uf}/v/9324/p/all",
    "pib": "t/5938/n6/in%20n3%20{uf}/v/37/p/all",
    "ipca": "t/1737/n1/all/v/2266/p/all",
}
# Base consolidada do Atlas Digital de Desastres (MIDR/Sedec), arquivo oficial: um registro por
# protocolo do S2iD, com danos humanos, danos materiais (DM) e prejuízos públicos e privados (PE).
ATLAS_URL = "https://atlasdigital.mdr.gov.br/arquivos/2026/BD_Atlas_1991_2025_v1.1_2026.08.06_Consolidado.csv"
ATLAS_SHA256 = "78f7efd2d853021678ff4af891e938375b9fd0ce77026cbe052a53dae12bf425"
# A mesma base em planilha, com três abas que o CSV não tem: os valores ORIGINAIS (a preços do ano do registro),
# os fatores de correção pelo IGP-DI e os valores corrigidos. O CSV traz só os corrigidos.
ATLAS_PLANILHA_URL = ATLAS_URL[:-4] + ".xlsx"
ATLAS_PLANILHA_SHA256 = "b7871f503d57887f5a77e7064cbf278cb8a34edfc46c9daddb241c465341cf7e"
# Espelho do CHIRPS v3 diário no Source Cooperative (mantido pelo Programa Mundial de Alimentos), em
# bucket S3 aberto. Mesmos arquivos diários, mesma grade e mesmos blocos; muda a compressão (DEFLATE
# com preditor de ponto flutuante). Conferido contra o servidor do CHC: valores idênticos.
ESPELHO_S3 = "https://s3.eu-central-1.amazonaws.com/eu-central-1.opendata.source.coop"
ESPELHO_PREFIXO = "wfp/chirps-{produto}-daily/v3.0/{ano}/"
ESPELHO_URL = ESPELHO_S3 + "/" + ESPELHO_PREFIXO + "{mes:02d}/{dia:02d}/chirps-v3.0.{produto}.{ano}.{mes:02d}.{dia:02d}.tif"
# BR-DWGD (Xavier et al., 2022), versão 3.2.4: pasta pública no Google Drive apontada pelo repositório
# github.com/AlexandreCandidoXavier/BR-DWGD. `pr.npz` são as observações diárias dos pluviômetros
# (1961-2025, todo o Brasil); o zip traz a grade diária de 0,1 grau de chuva e temperatura.
DRIVE_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
BR_DWGD = {"observed_data/pr.npz": "1VC9UGPHyhcyPppOMw-Wp3TEvaN3g5AsA",
           "pr_Tmax_Tmin_NetCDF_Files.zip": "1oQWHpXwFgTKNH4Fa2GwCPJ3QN1AMgNPJ"}
COG_CABECALHO = 16384                                      # bytes iniciais que trazem o índice dos blocos


def _baixar(url: str, destino: Path) -> Path:
    """Grava num arquivo temporário e renomeia: download interrompido não deixa em `destino` um
    arquivo truncado que as execuções seguintes tomariam por completo."""
    destino.parent.mkdir(parents=True, exist_ok=True)
    if not destino.exists():
        print("baixando", url)
        parcial = destino.with_suffix(destino.suffix + ".parcial")
        req = urllib.request.Request(url, headers={"User-Agent": AGENTE})
        with urllib.request.urlopen(req) as r, open(parcial, "wb") as f:
            shutil.copyfileobj(r, f)
        parcial.replace(destino)
    return destino


def chave_cds() -> str:
    """Chave da API do CDS, de `CDSAPI_KEY` ou de ~/.cdsapirc. Usada também pelo monitor."""
    if os.environ.get("CDSAPI_KEY"):
        return os.environ["CDSAPI_KEY"]
    rc = Path.home() / ".cdsapirc"
    instrucao = ("Crie conta em https://cds.climate.copernicus.eu e grave em ~/.cdsapirc "
                 f"'url: {CDS_API}' e 'key: <sua chave>'.")
    if not rc.exists():
        raise RuntimeError(f"sem CDSAPI_KEY e sem ~/.cdsapirc. {instrucao}")
    valores = dict(l.split(":", 1) for l in rc.read_text().splitlines() if ":" in l)
    if "key" not in valores:
        raise RuntimeError(f"~/.cdsapirc não tem linha 'key:'. {instrucao}")
    return valores["key"].strip()


def enso() -> None:
    """ONI oficial (arquivo texto do CPC) convertido para o formato ano x 12 trimestres usado em climarisco.enso.
    Para o RONI, o CPC publica arquivo análogo; confira o endereço na página do índice."""
    arq = _baixar(ONI_URL, DADOS / "enso" / "bruto" / "oni.ascii.txt")
    t = pd.read_csv(arq, sep=r"\s+")                      # colunas SEAS, YR, TOTAL, ANOM
    largo = t.pivot(index="YR", columns="SEAS", values="ANOM")
    largo[TRIMESTRES].rename_axis("Year").to_csv(DADOS / "enso" / "oni_oficial_cpc.csv")
    print("gravado", DADOS / "enso" / "oni_oficial_cpc.csv",
          "\nCompare com oni_v6_cpc.csv (transcrito da página) antes de substituir.")


def chirps(ano_ini: int, ano_fim: int) -> None:
    """CHIRPS v2.0 diário 0,05 graus; recorta o Sudeste e grava um NetCDF por ano.
    São 1,3 GB por ano no global antes do recorte."""
    import xarray as xr
    o, s, l, n = SUDESTE
    for ano in range(ano_ini, ano_fim + 1):
        bruto = _baixar(CHIRPS_URL.format(ano=ano), DADOS / "chirps" / "bruto" / f"chirps_{ano}.nc")
        with xr.open_dataset(bruto) as ds:
            ds.sel(longitude=slice(o, l), latitude=slice(s, n)).to_netcdf(DADOS / "chirps" / f"chirps_sudeste_{ano}.nc")


# ------------------------------------------------------------------ CHIRPS v3 por byte-range
def cog_indice(cab: bytes) -> dict:
    """Lê do começo de um COG do CHIRPS v3 o que é preciso para pedir blocos avulsos: tamanho da
    grade, origem, passo e a posição de cada bloco no arquivo. Confere o formato que o leitor
    supõe (TIFF clássico, float32, em blocos de 512; LZW sem preditor, como no CHC, ou DEFLATE com
    preditor de ponto flutuante, como no espelho) e levanta erro claro se mudar."""
    if cab[:4] != b"II*\x00":
        raise RuntimeError(f"não é TIFF clássico little-endian: {cab[:4]!r}")
    ifd = struct.unpack("<I", cab[4:8])[0]
    n = struct.unpack("<H", cab[ifd:ifd + 2])[0]
    tags = {}
    for i in range(n):
        tag, _, cont, val = struct.unpack("<HHII", cab[ifd + 2 + 12 * i: ifd + 14 + 12 * i])
        tags[tag] = (cont, val)
    um = lambda t, padrao=None: tags[t][1] if t in tags else padrao  # noqa: E731

    def vetor(tag, fmt):
        cont, pos = tags[tag]
        fim = pos + struct.calcsize(fmt) * cont
        if fim > len(cab):
            raise RuntimeError(f"a tag {tag} termina no byte {fim}, além dos {len(cab)} baixados")
        return struct.unpack(f"<{cont}{fmt}", cab[pos:fim])

    formato = dict(compressao=um(259), preditor=um(317, 1), bits=um(258), amostra=um(339), bloco=(um(322), um(323)))
    aceitos = [dict(compressao=5, preditor=1, bits=32, amostra=3, bloco=(512, 512)),          # servidor do CHC
               dict(compressao=8, preditor=3, bits=32, amostra=3, bloco=(512, 512))]          # espelho
    if formato not in aceitos:
        raise RuntimeError(f"formato do COG mudou: {formato}; o leitor aceita {aceitos}")
    passo, amarra = vetor(33550, "d"), vetor(33922, "d")
    return dict(largura=um(256), altura=um(257), lado=512, dx=passo[0], dy=passo[1], lon0=amarra[3], lat0=amarra[4],
                pos=vetor(324, "I"), tam=vetor(325, "I"), compressao=formato["compressao"], preditor=formato["preditor"])


def cog_janela(ind: dict, caixa: tuple) -> tuple[int, int, int, int]:
    """(linha0, linha1, coluna0, coluna1) da grade que cobre a caixa (oeste, sul, leste, norte)."""
    o, s, l, n = caixa
    return (math.floor((ind["lat0"] - n) / ind["dy"] + 1e-9), math.ceil((ind["lat0"] - s) / ind["dy"] - 1e-9),
            math.floor((o - ind["lon0"]) / ind["dx"] + 1e-9), math.ceil((l - ind["lon0"]) / ind["dx"] - 1e-9))


def cog_eixos(ind: dict, jan: tuple) -> tuple:
    """Latitude e longitude do centro das células da janela (latitude de norte para sul)."""
    import numpy as np
    r0, r1, c0, c1 = jan
    return ind["lat0"] - (np.arange(r0, r1) + 0.5) * ind["dy"], ind["lon0"] + (np.arange(c0, c1) + 0.5) * ind["dx"]


class _Servidor(threading.local):
    """Uma conexão HTTPS persistente por thread: são dois pedidos por dia e dezenas de milhares de dias."""
    con = None


_servidor = _Servidor()


def _faixa(url: str, ini: int, fim: int, tentativas: int = 5) -> bytes | None:
    """Bytes [ini, fim] do arquivo. Devolve None se o arquivo não existe (404)."""
    u = urlsplit(url)
    for k in range(tentativas):
        try:
            if _servidor.con is None:
                _servidor.con = http.client.HTTPSConnection(u.netloc, timeout=60)
            _servidor.con.request("GET", u.path, headers={"User-Agent": AGENTE, "Range": f"bytes={ini}-{fim}"})
            r = _servidor.con.getresponse()
            corpo = r.read()
            if r.status == 404:
                return None
            if r.status != 206:
                raise RuntimeError(f"HTTP {r.status} em vez de 206 para {url}")
            return corpo
        except (OSError, http.client.HTTPException, RuntimeError):
            if _servidor.con is not None:
                _servidor.con.close()
            _servidor.con = None
            if k == tentativas - 1:
                raise
            time.sleep(2 ** k)


def cog_ler(url: str, caixa: tuple):
    """Janela de um COG do CHIRPS v3, baixando só o cabeçalho e os blocos que a cobrem.
    Devolve (matriz float32 com NaN no mar, índice, janela), ou None se o arquivo não existe."""
    import imagecodecs
    import numpy as np
    cab = _faixa(url, 0, COG_CABECALHO - 1)
    if cab is None:
        return None
    ind = cog_indice(cab)
    r0, r1, c0, c1 = jan = cog_janela(ind, caixa)
    lado, por_linha = ind["lado"], math.ceil(ind["largura"] / ind["lado"])
    out = np.empty((r1 - r0, c1 - c0), dtype="float32")
    for bl in range(r0 // lado, (r1 - 1) // lado + 1):
        for bc in range(c0 // lado, (c1 - 1) // lado + 1):
            i = bl * por_linha + bc
            bruto = _faixa(url, ind["pos"][i], ind["pos"][i] + ind["tam"][i] - 1)
            if ind["compressao"] == 5:
                bloco = np.frombuffer(imagecodecs.lzw_decode(bruto), dtype="<f4").reshape(lado, lado)
            else:
                bloco = np.frombuffer(imagecodecs.zlib_decode(bruto), dtype="<f4").reshape(lado, lado).copy()
            if ind["preditor"] == 3:
                bloco = imagecodecs.floatpred_decode(bloco, axis=-1)
            a0, a1 = max(r0, bl * lado), min(r1, (bl + 1) * lado)
            b0, b1 = max(c0, bc * lado), min(c1, (bc + 1) * lado)
            out[a0 - r0:a1 - r0, b0 - c0:b1 - c0] = bloco[a0 - bl * lado:a1 - bl * lado, b0 - bc * lado:b1 - bc * lado]
    out[out < -9000] = np.nan                               # -9999 no mar
    return out, ind, jan


def _dias_no_espelho(produto: str, ano: int) -> list[str]:
    """Datas com arquivo no espelho, pela listagem do bucket S3 (até 1000 chaves por página)."""
    achados, marca = set(), ""
    while True:
        url = f"{ESPELHO_S3}?list-type=2&max-keys=1000&prefix={ESPELHO_PREFIXO.format(produto=produto, ano=ano)}" + (
            f"&continuation-token={urllib.parse.quote(marca, safe='')}" if marca else "")
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": AGENTE}), timeout=60) as r:
            xml = r.read().decode("utf-8", "replace")
        achados |= set(re.findall(rf"chirps-v3\.0\.{produto}\.(\d{{4}})\.(\d{{2}})\.(\d{{2}})\.tif<", xml))
        m = re.search(r"<NextContinuationToken>([^<]+)<", xml)
        if not m:
            return sorted("-".join(a) for a in achados)
        marca = m.group(1)


def chirps3_origem(produto: str = "rnl", tempo: int = 20) -> str:
    """"chc" se o servidor do CHC responde, senão "espelho"."""
    try:
        req = urllib.request.Request(CHIRPS3_DIR.format(produto=produto, ano=2024), headers={"User-Agent": AGENTE}, method="HEAD")
        urllib.request.urlopen(req, timeout=tempo).close()
        return "chc"
    except OSError:
        return "espelho"


def _dias_publicados(produto: str, ano: int) -> list[str]:
    """Datas (AAAA-MM-DD) com arquivo final publicado naquele ano, lidas do índice do diretório."""
    req = urllib.request.Request(CHIRPS3_DIR.format(produto=produto, ano=ano), headers={"User-Agent": AGENTE})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            html = r.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return []
        raise
    achados = set(re.findall(rf"chirps-v3\.0\.{produto}\.(\d{{4}})\.(\d{{2}})\.(\d{{2}})\.cog", html))
    return sorted("-".join(a) for a in achados)


def chirps3(ano_ini: int = 1981, ano_fim: int | None = None, produto: str = "rnl", caixa: tuple = RJ,
            nome: str = "rj", n_threads: int = 3, lote: int = 45, origem: str = "auto") -> list[Path]:
    """CHIRPS v3 diário (0,05 grau) recortado na caixa, um `.npz` por ano em `dados/chirps3/<produto>/`
    com `chuva` (dias, lat, lon) em mm, `datas`, `lat` e `lon`.

    Não baixa o arquivo global (18 MB por dia): pede o cabeçalho e os blocos que cobrem a caixa, que
    para o RJ é um só, de ~0,2 MB. Reexecutar só busca os dias que faltam, de modo que serve também
    para atualizar o ano corrente. O dia D do arquivo é o dia UTC, não o dia local.

    `origem`: "chc" (servidor do CHC), "espelho" (Source Cooperative, em S3 aberto) ou "auto", que usa
    o CHC se ele responder e o espelho se não. Os dois dão os mesmos valores (conferido célula a
    célula) e gravam os mesmos arquivos.

    Poucas conexões de propósito, e um produto por vez: com 16 conexões simultâneas (rnl e sat
    juntos, 8 threads cada) o servidor do CHC deixou de responder a esta máquina depois de ~800
    arquivos. Não rode duas cópias em paralelo."""
    import numpy as np
    ano_fim = ano_fim or time.gmtime().tm_year
    if origem == "auto":
        origem = chirps3_origem(produto)
        print(f"chirps3: origem {origem}", flush=True)
    modelo_url, listar = (CHIRPS3_URL, _dias_publicados) if origem == "chc" else (ESPELHO_URL, _dias_no_espelho)
    pasta = DADOS / "chirps3" / produto
    pasta.mkdir(parents=True, exist_ok=True)
    saida = []
    for ano in range(ano_ini, ano_fim + 1):
        destino = pasta / f"{nome}_{ano}.npz"
        tem = {}
        if destino.exists():
            with np.load(destino) as a:
                tem = dict(zip(a["datas"].tolist(), a["chuva"]))
                lat, lon = a["lat"], a["lon"]
        faltam = [d for d in listar(produto, ano) if d not in tem]
        if faltam:
            def um_dia(d):
                a, m, dd = (int(p) for p in d.split("-"))
                return d, cog_ler(modelo_url.format(produto=produto, ano=a, mes=m, dia=dd), caixa)
            # Em lotes, gravando a cada um: se o servidor parar de responder no meio do ano, o que
            # já veio fica em disco e a execução seguinte continua dali.
            with ThreadPoolExecutor(n_threads) as ex:
                for k in range(0, len(faltam), lote):
                    for d, res in ex.map(um_dia, faltam[k:k + lote]):
                        if res is not None:
                            tem[d] = res[0]
                            lat, lon = cog_eixos(res[1], res[2])
                    if not tem:
                        continue
                    datas = sorted(tem)
                    parcial = pasta / f"{nome}_{ano}.parcial.npz"
                    np.savez_compressed(parcial, chuva=np.stack([tem[d] for d in datas]), datas=np.array(datas), lat=lat, lon=lon)
                    parcial.replace(destino)
            print(f"chirps3 {produto} {ano}: {len(faltam)} dia(s) novos, {len(tem)} no arquivo", flush=True)
        if destino.exists():
            saida.append(destino)
    return saida


def malha_municipios(uf: str = "RJ") -> Path:
    """Malha municipal do IBGE (GeoJSON, qualidade intermediária) de uma UF do Sudeste."""
    return _baixar(MALHA_URL.format(uf=UFS_SUDESTE[uf]), DADOS / "malhas" / f"{uf.lower()}_municipios.geojson")


def _conferir_sha256(arq: Path, esperado: str) -> Path:
    import hashlib
    h = hashlib.sha256()
    with open(arq, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    if h.hexdigest() != esperado:
        raise RuntimeError(f"{arq.name}: SHA-256 {h.hexdigest()} difere do fixado; o arquivo mudou na fonte ou veio truncado")
    return arq


def atlas() -> Path:
    """Arquivo oficial do Atlas de Desastres em CSV (86 MB), conferido por SHA-256. Traz os valores monetários JÁ
    CORRIGIDOS pelo IGP-DI para dezembro de 2025; os originais estão na planilha (`atlas_planilha`). Quando o MIDR
    publicar versão nova, atualize `ATLAS_URL` e `ATLAS_SHA256` juntos."""
    return _conferir_sha256(_baixar(ATLAS_URL, DADOS / "atlas" / ATLAS_URL.rsplit("/", 1)[1]), ATLAS_SHA256)


def atlas_planilha() -> Path:
    """Planilha oficial do Atlas (71 MB), conferida por SHA-256: abas de valores originais, de fatores de correção
    (IGP-DI de dezembro de cada ano) e de valores corrigidos. É a fonte dos valores a preços do ano do registro."""
    destino = DADOS / "atlas" / ATLAS_PLANILHA_URL.rsplit("/", 1)[1]
    return _conferir_sha256(destino if destino.exists() else _baixar(ATLAS_PLANILHA_URL, destino), ATLAS_PLANILHA_SHA256)


def br_dwgd() -> dict[str, Path]:
    """Pluviômetros (1,3 GB) e grade diária (7,7 GB) do BR-DWGD, em `dados/externos/br_dwgd/drive/`.
    São 9 GB: baixa uma vez. `dados_reais.processar_br_dwgd()` recorta o RJ em arquivos pequenos."""
    return {nome: _baixar(DRIVE_URL.format(id=ident), DADOS / "externos" / "br_dwgd" / "drive" / nome)
            for nome, ident in BR_DWGD.items()}


def exposicao(uf: str = "RJ") -> dict[str, Path]:
    """População, PIB municipal e IPCA do IBGE, gravados como vieram (JSON) em `dados/ibge/`.
    Para atualizar com um ano novo, apague o arquivo correspondente e rode de novo."""
    sufixo = {"ipca": "brasil"}
    return {nome: _baixar(SIDRA_API.format(consulta=consulta.format(uf=UFS_SUDESTE[uf])),
                          DADOS / "ibge" / f"{nome}_{sufixo.get(nome, uf.lower())}.json")
            for nome, consulta in EXPOSICAO.items()}


def era5_land(ano: int) -> None:
    """ERA5-Land horário (precipitação e umidade do solo) via API do Copernicus CDS.
    Requer conta no CDS e chave em ~/.cdsapirc ou `CDSAPI_KEY`. Um ano entra numa fila que pode
    levar horas; `python scripts/98_monitor_fontes.py` confere a credencial em segundos."""
    import cdsapi
    o, s, l, n = SUDESTE
    destino = DADOS / "era5land" / f"era5land_sudeste_{ano}.nc"
    destino.parent.mkdir(parents=True, exist_ok=True)
    cdsapi.Client(url=CDS_API, key=chave_cds()).retrieve(
        "reanalysis-era5-land",
        {"variable": ["total_precipitation", "volumetric_soil_water_layer_1", "volumetric_soil_water_layer_2"],
         "year": str(ano), "month": [f"{m:02d}" for m in range(1, 13)], "day": [f"{d:02d}" for d in range(1, 32)],
         "time": [f"{h:02d}:00" for h in range(24)], "area": [n, o, s, l],
         "data_format": "netcdf", "download_format": "unarchived"},
        str(destino))


def pam(tabela: int = 5457, variaveis=(112,), anos=range(1974, 2026)) -> None:
    """Produção Agrícola Municipal (IBGE/SIDRA). A tabela 5457 reúne lavouras temporárias e permanentes;
    a variável 112 é o rendimento médio. Confira no SIDRA os códigos antes de mudar.

    Uma consulta por (UF, variável, ano): a API recusa acima de 100 mil valores, e pedir `p/all` de
    uma UF passa de 3 milhões. Mesmo fatiada, MG num ano traz ~73 mil valores em ~40 s, de modo que
    o padrão abaixo são ~200 consultas e mais de uma hora. Cada fatia vai para `dados/pam/fatias/`
    assim que chega e é pulada na execução seguinte: uma queda no meio não perde a hora já gasta,
    e nem a memória nem a concatenação final guardam mais de uma fatia.
    """
    fatias = DADOS / "pam" / "fatias"
    fatias.mkdir(parents=True, exist_ok=True)
    caminhos = []
    for uf, cod in UFS_SUDESTE.items():
        for var in variaveis:
            for ano in anos:
                p = fatias / f"{tabela}_{uf}_v{var}_{ano}.csv"
                caminhos.append(p)
                if p.exists():
                    continue
                q = pd.read_json(SIDRA_URL.format(tabela=tabela, uf=cod, var=var, ano=ano))
                q.columns = q.iloc[0]
                q.iloc[1:].assign(UF=uf).to_csv(p, index=False)
                print(f"pam {uf} v{var} {ano}: {len(q) - 1} valores")
    destino = DADOS / "pam" / f"pam_{tabela}_sudeste.csv"
    with open(destino, "w", encoding="utf-8") as saida:
        for i, p in enumerate(caminhos):
            with open(p, encoding="utf-8") as f:
                cabecalho = f.readline()
                if i == 0:
                    saida.write(cabecalho)
                shutil.copyfileobj(f, saida)
    print("gravado", destino, f"({len(caminhos)} fatias de {fatias})")


# ------------------------------------------------------------------ relevo e imagens para o inventário de cicatrizes
DEM_URL = "https://copernicus-dem-30m.s3.amazonaws.com/{t}/{t}.tif"          # Copernicus GLO-30, aberto (ESA)
STAC_LANDSAT = "https://planetarycomputer.microsoft.com/api/stac/v1/collections/landsat-c2-l2/items/{}"
FICHA_LANDSAT = "https://planetarycomputer.microsoft.com/api/sas/v1/token/landsateuwest/landsat-c2"
RELEVO, LANDSAT = DADOS / "relevo", DADOS / "landsat"
NOVA_FRIBURGO = (-42.74, -22.47, -42.19, -22.14)                             # caixa do município (oeste, sul, leste, norte)
# Landsat 5 TM em torno do evento de janeiro de 2011. A órbita 216/075 cobre o leste e o centro do município
# (cerca de 60% da caixa); a 217/075 cobre o oeste, e não tem cena limpa logo depois do evento.
CENAS_2011 = {"leste_antes": "LT05_L2SP_216075_20100904_02_T1", "leste_depois": "LT05_L2SP_216075_20110211_02_T1",
              "leste_depois_mesma_estacao": "LT05_L2SP_216075_20110907_02_T1",
              "oeste_antes": "LT05_L2SP_217075_20100826_02_T1", "oeste_depois": "LT05_L2SP_217075_20110509_02_T1",
              "oeste_depois_mesma_estacao": "LT05_L2SP_217075_20110813_02_T1",
              # controle: mesma estação de 2008, para medir quanta mudança aparece sem o evento (não há cena limpa em 2009)
              "leste_controle": "LT05_L2SP_216075_20080829_02_T1", "oeste_controle": "LT05_L2SP_217075_20080905_02_T1"}
_ficha: dict = {}


def _json_com_espera(url: str, tentativas: int = 6):
    """GET de JSON com espera crescente quando o servidor limita as requisições (HTTP 429)."""
    import json
    for k in range(tentativas):
        try:
            return json.loads(urllib.request.urlopen(url, timeout=60).read())
        except urllib.error.HTTPError as e:
            if e.code != 429 or k == tentativas - 1:
                raise
            time.sleep(10 * (k + 1))


def _ficha_landsat() -> str:
    """Ficha de acesso anônimo ao contêiner das cenas, pedida uma vez e reaproveitada enquanto vale."""
    if not _ficha or time.time() > _ficha["ate"]:
        _ficha.update(valor=_json_com_espera(FICHA_LANDSAT)["token"], ate=time.time() + 1800)
    return _ficha["valor"]


def dem_copernicus(caixa=NOVA_FRIBURGO, nome: str = "nova_friburgo") -> Path:
    """Recorte do modelo de elevação Copernicus GLO-30 (30 m) na caixa. Grava dados/relevo/dem_<nome>.npz
    com `z` (m), `lat` e `lon` dos centros das células (norte -> sul, oeste -> leste)."""
    import numpy as np
    import rasterio
    from rasterio.windows import from_bounds
    o, s_, l, n = caixa
    assert math.floor(o) == math.floor(l) and math.floor(s_) == math.floor(n), "a caixa precisa caber em um quadro de 1 grau"
    quadro = "Copernicus_DSM_COG_10_{}{:02d}_00_{}{:03d}_00_DEM".format(
        "S" if s_ < 0 else "N", abs(math.floor(s_)), "W" if o < 0 else "E", abs(math.floor(o)))
    with rasterio.open(DEM_URL.format(t=quadro)) as r:
        jan = from_bounds(o, s_, l, n, r.transform).round_offsets().round_lengths()
        z, tr = r.read(1, window=jan), r.window_transform(jan)
    lon = tr.c + tr.a * (np.arange(z.shape[1]) + 0.5)
    lat = tr.f + tr.e * (np.arange(z.shape[0]) + 0.5)
    RELEVO.mkdir(parents=True, exist_ok=True)
    destino = RELEVO / f"dem_{nome}.npz"
    np.savez_compressed(destino, z=z.astype("float32"), lat=lat, lon=lon, fonte=quadro)
    return destino


def landsat_recorte(cena: str, caixa=NOVA_FRIBURGO, nome: str = "nova_friburgo",
                    bandas=("blue", "green", "red", "nir08", "swir16", "swir22", "qa_pixel")) -> Path:
    """Recorte de uma cena Landsat Coleção 2 Nível 2 (30 m) na caixa, lido por faixa de bytes do Planetary
    Computer (acesso anônimo com ficha temporária). Grava dados/landsat/<cena>_<nome>.npz com as bandas como
    números digitais (refletância = DN * 0,0000275 - 0,2), `x` e `y` dos centros em UTM e `epsg`."""
    import numpy as np
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds
    item = _json_com_espera(STAC_LANDSAT.format(cena))
    saida = {"data": item["properties"]["datetime"][:10], "nuvens": item["properties"]["eo:cloud_cover"]}
    for b in bandas:
        href = item["assets"][b]["href"] + "?" + _ficha_landsat()
        with rasterio.open(href) as r:
            jan = from_bounds(*transform_bounds("EPSG:4326", r.crs, *caixa), r.transform).round_offsets().round_lengths()
            jan = jan.intersection(rasterio.windows.Window(0, 0, r.width, r.height))
            saida[b] = r.read(1, window=jan)
            tr = r.window_transform(jan)
            saida["epsg"] = r.crs.to_epsg()
    saida["x"] = tr.c + tr.a * (np.arange(saida[bandas[0]].shape[1]) + 0.5)
    saida["y"] = tr.f + tr.e * (np.arange(saida[bandas[0]].shape[0]) + 0.5)
    LANDSAT.mkdir(parents=True, exist_ok=True)
    destino = LANDSAT / f"{cena}_{nome}.npz"
    np.savez_compressed(destino, **saida)
    return destino


STAC_BUSCA = "https://planetarycomputer.microsoft.com/api/stac/v1/search"


def landsat_buscar(caixa, inicio: str, fim: str, nuvens_max: float = 40.0, limite: int = 200) -> list:
    """Cenas Landsat Coleção 2 Nível 2 que tocam a caixa entre duas datas, com cobertura de nuvens da cena até
    `nuvens_max` por cento. Devolve dicionários com `cena`, `data`, `nuvens`, `orbita` (WRS path/row) e `satelite`,
    por data. A cobertura é a da cena inteira: a da caixa só se sabe depois do recorte."""
    import json
    corpo = json.dumps({"collections": ["landsat-c2-l2"], "bbox": list(caixa), "datetime": f"{inicio}T00:00:00Z/{fim}T23:59:59Z",
                        "query": {"eo:cloud_cover": {"lt": nuvens_max}}, "limit": limite}).encode()
    req = urllib.request.Request(STAC_BUSCA, data=corpo, headers={"Content-Type": "application/json"})
    itens = json.loads(urllib.request.urlopen(req, timeout=120).read())["features"]
    saida = [{"cena": i["id"], "data": i["properties"]["datetime"][:10], "nuvens": round(i["properties"]["eo:cloud_cover"], 1),
              "orbita": f'{int(i["properties"]["landsat:wrs_path"]):03d}/{int(i["properties"]["landsat:wrs_row"]):03d}',
              "satelite": i["properties"]["platform"]} for i in itens]
    return sorted(saida, key=lambda d: d["data"])


def dem_copernicus_mosaico(caixa, nome: str) -> Path:
    """Como `dem_copernicus`, para caixas que cruzam quadros de 1 grau: lê o recorte de cada quadro e junta."""
    import numpy as np
    import rasterio
    from rasterio.windows import from_bounds
    o, s_, l, n = caixa
    linhas, lats, fontes = [], [], []
    lons = None
    for la in range(math.floor(n), math.floor(s_) - 1, -1):                    # norte -> sul
        partes, lons_l = [], []
        for lo in range(math.floor(o), math.floor(l) + 1):                     # oeste -> leste
            quadro = "Copernicus_DSM_COG_10_{}{:02d}_00_{}{:03d}_00_DEM".format("S" if la < 0 else "N", abs(la), "W" if lo < 0 else "E", abs(lo))
            with rasterio.open(DEM_URL.format(t=quadro)) as r:
                jan = from_bounds(max(o, lo), max(s_, la), min(l, lo + 1), min(n, la + 1), r.transform).round_offsets().round_lengths()
                z, tr = r.read(1, window=jan), r.window_transform(jan)
            partes.append(z); lons_l.append(tr.c + tr.a * (np.arange(z.shape[1]) + 0.5)); fontes.append(quadro)
            lat_q = tr.f + tr.e * (np.arange(z.shape[0]) + 0.5)
        linhas.append(np.concatenate(partes, axis=1)); lats.append(lat_q); lons = np.concatenate(lons_l)
    RELEVO.mkdir(parents=True, exist_ok=True)
    destino = RELEVO / f"dem_{nome}.npz"
    np.savez_compressed(destino, z=np.concatenate(linhas, axis=0).astype("float32"), lat=np.concatenate(lats), lon=lons, fonte=" + ".join(fontes))
    return destino


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "enso":
        enso()
    elif cmd == "chirps":
        chirps(int(sys.argv[2]), int(sys.argv[3]))
    elif cmd == "chirps3":
        chirps3(int(sys.argv[2]), int(sys.argv[3]), *(sys.argv[4:5]))
    elif cmd == "br_dwgd":
        br_dwgd()
    elif cmd == "atlas":
        atlas()
    elif cmd == "atlas_planilha":
        atlas_planilha()
    elif cmd == "exposicao":
        exposicao()
    elif cmd == "malha":
        malha_municipios()
    elif cmd == "era5land":
        era5_land(int(sys.argv[2]))
    elif cmd == "pam":
        pam()
    else:
        print(__doc__)
