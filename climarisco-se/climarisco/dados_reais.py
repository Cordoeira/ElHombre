"""Camada de dados reais: obtenção, conferência e padronização.

As bases oficiais (Atlas de Desastres, PAM/IBGE, CHIRPS, CEMADEN) não são alcançáveis do
ambiente em que o pipeline foi construído. O que este módulo usa são DERIVADOS dessas bases
publicados por terceiros em repositórios públicos do GitHub, fixados por commit e conferidos
por SHA-256. Cada fonte está descrita em `FONTES`, com a origem oficial e as ressalvas.

Para o artigo, troque cada derivado pelo arquivo oficial: basta apontar `CLIMARISCO_DADOS`
para uma pasta com os mesmos arquivos padronizados que as funções `processar_*` gravam.

Os repositórios são tratados como dado não confiável: são clonados cada um em sua pasta,
nenhum código deles é executado e só os arquivos listados são lidos.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
EXTERNOS = RAIZ / "dados" / "externos"
PROCESSADOS = Path(os.environ.get("CLIMARISCO_DADOS", RAIZ / "dados" / "processados"))
PROCEDENCIA = RAIZ / "dados" / "procedencia.json"
CHIRPS3 = RAIZ / "dados" / "chirps3"                  # gravado por download.chirps3()
ATLAS_OFICIAL = RAIZ / "dados" / "atlas"              # gravado por download.atlas()
BR_DWGD_BRUTO = EXTERNOS / "br_dwgd" / "drive"        # gravado por download.br_dwgd()
BR_DWGD = RAIZ / "dados" / "br_dwgd"                  # recortes do RJ gravados por processar_br_dwgd()
CAIXA_RJ = (-44.95, -23.45, -40.90, -20.70)           # oeste, sul, leste, norte
IBGE = RAIZ / "dados" / "ibge"                        # gravado por download.exposicao()
MALHAS = RAIZ / "dados" / "malhas"                    # gravado por download.malha_municipios()
UFS_SUDESTE = {"RJ": 33, "SP": 35, "MG": 31, "ES": 32}

FONTES = {
    "atlas": dict(
        repo="Leoneldfernandes/desastres-no-brasil", commit="1e9b8069255f4ae4dec6d68331cb32b6d74c1fa0",
        arquivos={"data/manifest.json": None, **{f"data/events/{uf}.json.gz": None for uf in UFS_SUDESTE}},
        oficial="Atlas Digital de Desastres no Brasil (MIDR/Sedec), base consolidada v1.1 de 06/08/2026, 1991-2025",
        url_oficial="https://atlasdigital.mdr.gov.br", licenca_repo="sem arquivo de licença",
        ressalva="Derivado de terceiro: um registro por protocolo, com prejuízos públicos (PEPL) e privados (PEPR). "
                 "Não traz danos materiais. Conferir no dicionário do Atlas se os valores são correntes ou corrigidos."),
    "rmsp": dict(
        repo="igorfmoraes/rainfall-and-flood-analisys-in-sao-paulo", commit="7896682b2ffce2e695162e76d766388fdbb6dffe",
        arquivos={"data/processed/dataset_rmsp_extended.csv": None},
        oficial="CHIRPS v2.0 diário (UCSB/CHC) agregado nos 39 municípios da RMSP, 1991-2025, e registros do Atlas",
        url_oficial="https://www.chc.ucsb.edu/data/chirps", licenca_repo="AGPL-3.0",
        ressalva="Série regional (média e máximo entre municípios por dia), não por município. O rótulo é "
                 "desastre REGISTRADO (enxurrada, inundação ou alagamento), não alagamento físico."),
    "pam": dict(
        repo="renecriz-lang/dashboard-agricola-brasil", commit="d3fb5814b3da8fdfb2cc1e8518836d712d5a263b",
        arquivos={"dados_consolidados.csv": None},
        oficial="Produção Agrícola Municipal (IBGE), municípios, 1974-2024: milho, feijão, soja, trigo, cevada",
        url_oficial="https://sidra.ibge.gov.br/pesquisa/pam/tabelas", licenca_repo="sem arquivo de licença",
        ressalva="Consolidação de terceiro, sem café, cana ou laranja. Conferida aqui contra uma exportação do SIDRA."),
    "pam_sidra": dict(
        repo="elisiara/agrodata", commit="9669a7ec5e968a3e6433681a4ebb232832938f9a",
        arquivos={"raw/tabela5457_rendimento_medio_da_producao.csv": None},
        oficial="Exportação da tabela 5457 do SIDRA/IBGE (rendimento médio, 2000-2025, 7 produtos)",
        url_oficial="https://sidra.ibge.gov.br/tabela/5457", licenca_repo="sem arquivo de licença",
        ressalva="Usada só para conferir a consolidação da PAM."),
    "cemaden_rj": dict(
        repo="Pimentel-Andre/monitor-chuva-rj", commit="26a6d6316af475add23d7760c1e840cb2562b811",
        arquivos={"web/public/data/serie.json": None},
        oficial="Pluviômetros automáticos do CEMADEN no estado do RJ, acumulados diários, jan-ago 2026",
        url_oficial="https://www.gov.br/cemaden", licenca_repo="sem arquivo de licença",
        ressalva="Oito meses de um único ano: serve para estrutura espacial e intensidade, não para variação interanual."),
    "municipios": dict(
        repo="kelvins/municipios-brasileiros", commit="503e2f70bbf1b4b7ec0b1f68b09086ccc38fe861",
        arquivos={"csv/municipios.csv": None},
        oficial="Código IBGE, nome e coordenadas da sede dos municípios", url_oficial="https://www.ibge.gov.br",
        licenca_repo="MIT", ressalva="Coordenadas de fonte não oficial."),
}
ERSST = dict(url="https://raw.githubusercontent.com/pydata/xarray-data/a35297e9da2cc99c811014f0c8a4297345a5c28d/ersstv5.nc",
             sha256="2ae53611d00069440641ad8ec36b216c9f543462161ae86589723c9d19ff90c6",
             oficial="NOAA ERSSTv5, TSM mensal global em 2 graus, 1970-2021 (cópia de exemplo do projeto xarray)")

TIPOS_ATLAS_CHUVA = {"Alagamentos": "hidrológico", "Chuvas Intensas": "hidrológico", "Enxurradas": "hidrológico",
                     "Inundações": "hidrológico", "Movimento de Massa": "movimento de massa"}


# ------------------------------------------------------------------ obtenção e conferência
def _sha256(arq: Path) -> str:
    h = hashlib.sha256()
    with open(arq, "rb") as f:
        for bloco in iter(lambda: f.read(1 << 20), b""):
            h.update(bloco)
    return h.hexdigest()


def caminho(apelido: str, arquivo: str) -> Path:
    return EXTERNOS / apelido / "repo" / arquivo


def obter(apelido: str) -> dict:
    """Clona o repositório no commit fixado (só leitura; nada é executado) e devolve o registro
    de procedência com o SHA-256 de cada arquivo usado."""
    f = FONTES[apelido]
    destino = EXTERNOS / apelido / "repo"
    if not (destino / ".git").exists():
        destino.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/{f['repo']}"
        subprocess.run(["git", "init", "-q", str(destino)], check=True)
        subprocess.run(["git", "-C", str(destino), "remote", "add", "origin", url], check=True)
        subprocess.run(["git", "-C", str(destino), "fetch", "-q", "--depth", "1", "origin", f["commit"]], check=True)
        subprocess.run(["git", "-C", str(destino), "-c", "advice.detachedHead=false", "checkout", "-q", "FETCH_HEAD"], check=True)
    head = subprocess.run(["git", "-C", str(destino), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != f["commit"]:
        raise RuntimeError(f"{apelido}: commit {head} difere do fixado {f['commit']}")
    reg = {"repo": f["repo"], "commit": head, "origem_oficial": f["oficial"], "url_oficial": f["url_oficial"],
           "licenca_repo": f["licenca_repo"], "ressalva": f["ressalva"], "arquivos": {}}
    for arq in f["arquivos"]:
        p = destino / arq
        reg["arquivos"][arq] = {"bytes": p.stat().st_size, "sha256": _sha256(p)}
    return reg


def obter_ersst() -> Path:
    destino = EXTERNOS / "ersst" / "ersstv5.nc"
    if not destino.exists():
        destino.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(ERSST["url"], destino)
    if _sha256(destino) != ERSST["sha256"]:
        raise RuntimeError("ersstv5.nc: SHA-256 difere do fixado")
    return destino


def conferir(procedencia: dict) -> list[str]:
    """Reconfere os SHA-256 gravados na procedência. Devolve a lista de divergências."""
    erros = []
    for apelido, reg in procedencia.items():
        if apelido not in FONTES:                           # ersst e atlas_oficial têm conferência própria
            continue
        for arq, meta in reg["arquivos"].items():
            if _sha256(caminho(apelido, arq)) != meta["sha256"]:
                erros.append(f"{apelido}/{arq}")
    return erros


def _gravar(df: pd.DataFrame, nome: str, **kw) -> pd.DataFrame:
    PROCESSADOS.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSADOS / f"{nome}.csv", index=False, **kw)
    return df


def ler(nome: str, **kw) -> pd.DataFrame:
    arq = PROCESSADOS / f"{nome}.csv"
    if not arq.exists():
        raise FileNotFoundError(f"{arq} não existe. Rode `python scripts/10_dados_reais.py` "
                                "ou coloque ali o arquivo oficial no mesmo formato (dados/LEIAME_dados.md).")
    return pd.read_csv(arq, **kw)


# ------------------------------------------------------------------ padronização
def processar_municipios() -> pd.DataFrame:
    m = pd.read_csv(caminho("municipios", "csv/municipios.csv"))
    uf = {v: k for k, v in UFS_SUDESTE.items()}
    m = m[m["codigo_uf"].isin(uf)].assign(uf=lambda d: d["codigo_uf"].map(uf))
    return _gravar(m.rename(columns={"codigo_ibge": "cod_ibge", "latitude": "lat", "longitude": "lon"})[
        ["cod_ibge", "nome", "uf", "lat", "lon"]].sort_values("cod_ibge"), "municipios_sudeste")


COLUNAS_ATLAS = ["protocolo", "cod_ibge", "uf", "data_evento", "ano", "ano_hidro", "tipo", "grupo", "afetados", "mortes",
                 "desabrigados", "desalojados", "prej_publico", "prej_privado", "prejuizo"]
# Só o arquivo oficial traz: situação do registro, feridos, moradias e o valor dos danos materiais.
COLUNAS_ATLAS_OFICIAL = ["status", "data_registro", "feridos", "desaparecidos", "casas_danificadas", "casas_destruidas",
                         "dm_habitacao", "dm_saude", "dm_ensino", "dm_infraestrutura", "danos_materiais", "perda_total",
                         "perda_total_corrigida_atlas"]


def atlas_oficial() -> Path | None:
    """Caminho do arquivo oficial do Atlas em CSV, se `download.atlas()` já o baixou."""
    arqs = sorted(ATLAS_OFICIAL.glob("BD_Atlas_*.csv"))
    return arqs[-1] if arqs else None


def atlas_planilha() -> Path | None:
    """Caminho da planilha oficial do Atlas, se `download.atlas_planilha()` já a baixou."""
    arqs = sorted(ATLAS_OFICIAL.glob("BD_Atlas_*.xlsx"))
    return arqs[-1] if arqs else None


_ATLAS_TEXTO = {"protocolo": "Protocolo_S2iD", "uf": "Sigla_UF", "tipo": "descricao_tipologia", "status": "Status"}
_ATLAS_NUMERO = {"cod_ibge": "Cod_IBGE_Mun", "afetados": "DH_total_danos_humanos_diretos", "mortes": "DH_MORTOS",
                 "desabrigados": "DH_DESABRIGADOS", "desalojados": "DH_DESALOJADOS", "prej_publico": "PEPL_total_publico",
                 "prej_privado": "PEPR_total_privado", "feridos": "DH_FERIDOS", "desaparecidos": "DH_DESAPARECIDOS",
                 "casas_danificadas": "DM_Uni Habita Danificadas", "casas_destruidas": "DM_Uni Habita Destruidas",
                 "dm_habitacao": "DM_Uni Habita Valor", "dm_saude": "DM_Inst Saúde Valor", "dm_ensino": "DM_Inst Ensino Valor",
                 "dm_infraestrutura": "DM_Obras de Infra Valor", "danos_materiais": "DM_total_danos_materiais"}
_ATLAS_DATA = {"data_evento": "Data_Evento", "data_registro": "Data_Registro"}


def _atlas_do_oficial(arq: Path | None = None) -> pd.DataFrame:
    """Registros do Sudeste lidos da planilha oficial, com os valores monetários ORIGINAIS: os que o município
    informou, a preços do ano do registro (aba "Atlas Valores Originais"). O CSV oficial e a aba "Atlas Valores
    Corrigidos" trazem esses valores multiplicados por IGP-DI(dez/2025)/IGP-DI(dez do ano do registro); a soma
    corrigida de danos e prejuízos vai em `perda_total_corrigida_atlas`, para quem quiser a correção do próprio
    Atlas. Os valores anteriores a 1995 (antes do real) vêm zerados da fonte."""
    from . import planilha
    pl = atlas_planilha()
    if pl is None:
        raise FileNotFoundError(f"sem a planilha oficial do Atlas em {ATLAS_OFICIAL}: o CSV só traz valores já corrigidos. "
                                "Rode `python -m climarisco.download atlas_planilha`.")
    nomes = _ATLAS_TEXTO | _ATLAS_NUMERO | _ATLAS_DATA
    a = planilha.ler_aba(pl, "Atlas Valores Originais", list(nomes.values()))
    c = planilha.ler_aba(pl, "Atlas Valores Corrigidos", ["Protocolo_S2iD", "DM_total_danos_materiais", "PEPL_total_publico", "PEPR_total_privado"])
    assert len(a) == len(c) and (a["Protocolo_S2iD"].to_numpy() == c["Protocolo_S2iD"].to_numpy()).all(), "abas da planilha desalinhadas"
    d = pd.DataFrame({k: a[v] for k, v in _ATLAS_TEXTO.items()})
    for k, v in _ATLAS_NUMERO.items():
        d[k] = pd.to_numeric(a[v], errors="coerce")
    for k, v in _ATLAS_DATA.items():
        d[k] = planilha.data_do_excel(a[v])
    d["perda_total_corrigida_atlas"] = sum(pd.to_numeric(c[k], errors="coerce") for k in c.columns[1:])
    d = d[d["uf"].isin(UFS_SUDESTE)].copy()
    d["cod_ibge"] = d["cod_ibge"].astype(int)
    return d


def _atlas_do_derivado() -> pd.DataFrame:
    man = json.loads(caminho("atlas", "data/manifest.json").read_text(encoding="utf-8"))
    nomes = {t["id"]: t["name"] for t in man["types"]}
    quadros = []
    for uf in UFS_SUDESTE:
        j = json.load(gzip.open(caminho("atlas", f"data/events/{uf}.json.gz"), "rt", encoding="utf-8"))
        quadros.append(pd.DataFrame(j["rows"], columns=j["columns"]).assign(uf=uf))
    d = pd.concat(quadros, ignore_index=True)
    d["data_evento"] = pd.to_datetime(d["eventDate"])
    d["tipo"] = d["type"].map(nomes)
    d = d.rename(columns={"municipalityCode": "cod_ibge", "protocol": "protocolo", "publicLoss": "prej_publico",
                          "privateLoss": "prej_privado", "deaths": "mortes", "homeless": "desabrigados",
                          "displaced": "desalojados", "humanTotal": "afetados"})
    d["cod_ibge"] = d["cod_ibge"].astype(int)
    return d.assign(**{c: np.nan for c in COLUNAS_ATLAS_OFICIAL if c != "perda_total"})


def processar_atlas(oficial: bool | None = None) -> pd.DataFrame:
    """Um registro por desastre nos quatro estados do Sudeste, com tipologia por nome e ano hidrológico
    (julho a junho, rotulado pelo ano de janeiro), que mantém a estação chuvosa em um único ano.

    Fonte: a planilha oficial do Atlas, se o arquivo oficial já foi baixado (`download.atlas()` e
    `download.atlas_planilha()`); senão o derivado de terceiro de `FONTES["atlas"]`. `oficial=True` ou `False`
    força um dos dois. Só o oficial preenche as colunas de `COLUNAS_ATLAS_OFICIAL`, entre elas os danos materiais.
    `perda_total` = danos materiais + prejuízos públicos e privados.

    MOEDA. Com a fonte oficial, todos os valores monetários são os ORIGINAIS, a preços do ano do registro. Para
    comparar anos é preciso deflacionar (`ler("ipca_anual")`) ou usar `perda_total_corrigida_atlas`, que é a
    correção do próprio Atlas pelo IGP-DI para dezembro de 2025. Para dividir pelo PIB do mesmo ano usam-se os
    originais. O derivado de terceiro traz os valores já corrigidos pelo Atlas, e não os originais."""
    arq = atlas_oficial()
    if oficial is None:
        oficial = arq is not None
    if oficial and arq is None:
        raise FileNotFoundError(f"sem arquivo oficial em {ATLAS_OFICIAL}. Rode `python -m climarisco.download atlas`.")
    d = _atlas_do_oficial(arq) if oficial else _atlas_do_derivado()
    d["grupo"] = d["tipo"].map(TIPOS_ATLAS_CHUVA).fillna("outros")
    d["ano"] = d["data_evento"].dt.year
    d["ano_hidro"] = d["ano"] + (d["data_evento"].dt.month >= 7)
    d["prejuizo"] = d["prej_publico"] + d["prej_privado"]
    d["perda_total"] = d["danos_materiais"] + d["prejuizo"]
    return _gravar(d[COLUNAS_ATLAS + COLUNAS_ATLAS_OFICIAL].sort_values(["data_evento", "cod_ibge"]), "atlas_sudeste_eventos")


def processar_rmsp() -> pd.DataFrame:
    d = pd.read_csv(caminho("rmsp", "data/processed/dataset_rmsp_extended.csv"), parse_dates=["data"])
    d = d.rename(columns={"media_1d": "chuva_media", "max_1d": "chuva_max", "y": "evento", "n_municipios_evento": "n_mun_evento"})
    cols = ["data", "chuva_media", "chuva_max", "media_2d", "max_2d", "media_3d", "max_3d", "media_7d", "max_7d",
            "media_15d", "max_15d", "media_30d", "max_30d", "evento", "n_mun_evento"]
    return _gravar(d[cols], "rmsp_chuva_diaria")


def processar_pam() -> pd.DataFrame:
    d = pd.read_csv(caminho("pam", "dados_consolidados.csv"))
    d = d[d["uf"].isin(UFS_SUDESTE) & d["rendimento_kg_ha"].notna() & (d["rendimento_kg_ha"] > 0)]
    return _gravar(d[["cod_ibge", "uf", "ano", "cultura", "area_plantada_ha", "producao_ton", "rendimento_kg_ha"]], "pam_sudeste")


def conferir_pam_contra_sidra(pam: pd.DataFrame) -> dict:
    """Compara o rendimento de milho e soja da consolidação com a exportação da tabela 5457 do SIDRA."""
    arq = caminho("pam_sidra", "raw/tabela5457_rendimento_medio_da_producao.csv")
    import csv
    with open(arq, encoding="utf-8-sig", newline="") as f:
        linhas = list(csv.reader(f, delimiter=";"))
    cab_ano, cab_prod = linhas[3], linhas[4]
    anos, atual = [], None
    for k in range(len(cab_prod)):                       # a linha dos anos só preenche a primeira coluna de cada ano
        v = cab_ano[k] if k < len(cab_ano) else ""
        atual = v if v.strip().isdigit() else atual
        anos.append(atual if k >= 3 else None)
    corpo = [l for l in linhas[5:] if len(l) == len(cab_prod) and l[1].strip().isdigit() and len(l[1].strip()) == 7]
    bruto = pd.DataFrame(corpo)
    reg = []
    for k, produto in enumerate(cab_prod):
        nome = {"Milho (em grão)": "Milho", "Soja (em grão)": "Soja", "Feijão (em grão)": "Feijão"}.get(produto)
        if nome and anos[k]:
            reg.append(pd.DataFrame({"cod_ibge": pd.to_numeric(bruto[1]), "ano": int(anos[k]), "cultura": nome,
                                     "sidra": pd.to_numeric(bruto[k], errors="coerce")}))
    s = pd.concat(reg).dropna()
    s["cod_ibge"] = s["cod_ibge"].astype(int)
    j = pam.merge(s, on=["cod_ibge", "ano", "cultura"])
    dif = (j["rendimento_kg_ha"] - j["sidra"]).abs()
    return {"pares_comparados": int(len(j)), "iguais": float((dif < 0.5).mean()),
            "dif_relativa_p99": float((dif / j["sidra"]).quantile(0.99)), "anos": [int(j["ano"].min()), int(j["ano"].max())]}


def processar_cemaden_rj() -> pd.DataFrame:
    j = json.loads(caminho("cemaden_rj", "web/public/data/serie.json").read_text(encoding="utf-8"))
    datas = pd.to_datetime(j["datas"])
    reg = []
    for e in j["estacoes"]:
        chuva = np.array([np.nan if v is None else v for v in e["acum_24h"]], dtype=float)
        presente = np.array(e.get("presenca", [1] * len(datas)), dtype=float)
        reg.append(pd.DataFrame({"estacao": e["codestacao"], "nome": e["nome"], "municipio": e["municipio"], "lat": e["lat"],
                                 "lon": e["lon"], "data": datas, "chuva": np.where(presente > 0, chuva, np.nan),
                                 "suspeita": bool(e.get("suspeita", False))}))
    return _gravar(pd.concat(reg, ignore_index=True), "cemaden_rj_2026")



def postos_cemaden_validos(cem: pd.DataFrame, raio_km: float = 30.0, fracao: float = 0.4, minimo: int = 3) -> pd.DataFrame:
    """Controle de consistência espacial dos pluviômetros: um posto é descartado se o seu total no período fica abaixo
    de `fracao` vezes a mediana dos totais dos postos a até `raio_km` (pelo menos `minimo` vizinhos; sem vizinhos
    suficientes, usa-se a mediana de todos os postos). Pega o posto parado cuja falha foi gravada como chuva zero,
    que nenhuma marca de ausência denuncia. Devolve uma tabela por posto com `total_mm`, `referencia_mm`, `vizinhos`,
    `dias_sem_chuva` (fração) e `valido`."""
    e = cem.groupby("estacao").agg(lat=("lat", "first"), lon=("lon", "first"), total_mm=("chuva", "sum"),
                                   dias_sem_chuva=("chuva", lambda v: float((v.fillna(0) == 0).mean())))
    la, lo = np.radians(e["lat"].to_numpy()), np.radians(e["lon"].to_numpy())
    h = np.sin((la[:, None] - la[None, :]) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la[None, :]) * np.sin((lo[:, None] - lo[None, :]) / 2) ** 2
    d = 2 * 6371.0 * np.arcsin(np.sqrt(h))
    np.fill_diagonal(d, np.inf)
    tot = e["total_mm"].to_numpy()
    ref, viz = np.full(len(e), float(np.median(tot))), np.zeros(len(e), dtype=int)
    for i in range(len(e)):
        perto = d[i] <= raio_km
        viz[i] = int(perto.sum())
        if viz[i] >= minimo:
            ref[i] = float(np.median(tot[perto]))
    e["referencia_mm"], e["vizinhos"] = ref, viz
    e["valido"] = e["total_mm"] >= fracao * e["referencia_mm"]
    return e


# ------------------------------------------------------------------ chuva em grade por município (fonte oficial)
def ler_chirps3(produto: str = "rnl", nome: str = "rj") -> dict:
    """Junta os arquivos anuais gravados por `download.chirps3()`.
    Devolve `chuva` (dias, lat, lon), `datas` (DatetimeIndex), `lat` e `lon`."""
    arqs = sorted((CHIRPS3 / produto).glob(f"{nome}_[0-9][0-9][0-9][0-9].npz"))
    if not arqs:
        raise FileNotFoundError(f"sem arquivos em {CHIRPS3 / produto}. Rode `python scripts/11_chuva_rj.py`.")
    partes = [np.load(a) for a in arqs]
    return {"chuva": np.concatenate([p["chuva"] for p in partes]),
            "datas": pd.DatetimeIndex(np.concatenate([p["datas"] for p in partes])),
            "lat": partes[0]["lat"], "lon": partes[0]["lon"]}


def celulas_por_municipio(malha: dict, lat: np.ndarray, lon: np.ndarray, valida: np.ndarray) -> dict:
    """Para cada município da malha (GeoJSON do IBGE), os índices das células da grade cujo centro cai
    dentro do polígono (furos descontados). Município pequeno demais para conter um centro fica com a
    célula válida mais próxima do seu centro geométrico; isso é registrado em `metodo`.
    `valida` (lat, lon) marca as células com dado (o CHIRPS não cobre o mar).
    Devolve {cod_ibge: {"celulas": índices na grade achatada, "metodo": "centros" | "mais_proxima"}}."""
    from matplotlib.path import Path as Contorno
    LON, LAT = np.meshgrid(lon, lat)
    pts = np.column_stack([LON.ravel(), LAT.ravel()])
    ok = valida.ravel()
    out = {}
    for f in malha["features"]:
        g = f["geometry"]
        poligonos = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        dentro = np.zeros(len(pts), dtype=bool)
        for aneis in poligonos:
            d = Contorno(np.asarray(aneis[0])).contains_points(pts)
            for furo in aneis[1:]:
                d &= ~Contorno(np.asarray(furo)).contains_points(pts)
            dentro |= d
        dentro &= ok
        metodo = "centros"
        if not dentro.any():
            maior = max((np.asarray(a[0]) for a in poligonos), key=len)
            dist = np.where(ok, np.hypot(*(pts - maior.mean(0)).T), np.inf)
            dentro[np.argmin(dist)] = True
            metodo = "mais_proxima"
        out[int(f["properties"]["codarea"])] = {"celulas": np.flatnonzero(dentro), "metodo": metodo}
    return out


def processar_chuva_rj(produto: str = "rnl") -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Chuva diária do CHIRPS v3 por município do RJ: média das células do município e máximo entre
    elas. Grava duas tabelas largas (uma linha por dia, uma coluna por código IBGE) e devolve também
    o mapa de células, para o relato de quantas células cada município tem."""
    c = ler_chirps3(produto)
    malha = json.loads((MALHAS / "rj_municipios.geojson").read_text(encoding="utf-8"))
    cel = celulas_por_municipio(malha, c["lat"], c["lon"], ~np.isnan(c["chuva"]).all(0))
    plano = c["chuva"].reshape(len(c["datas"]), -1)
    cods = sorted(cel)
    media = pd.DataFrame({str(k): np.nanmean(plano[:, cel[k]["celulas"]], axis=1) for k in cods})
    maximo = pd.DataFrame({str(k): np.nanmax(plano[:, cel[k]["celulas"]], axis=1) for k in cods})
    for d in (media, maximo):
        d.insert(0, "data", c["datas"].strftime("%Y-%m-%d"))
    _gravar(media, f"chirps3_{produto}_rj_media", float_format="%.2f")
    _gravar(maximo, f"chirps3_{produto}_rj_max", float_format="%.2f")
    return media, maximo, cel


def ler_chuva_rj(produto: str = "rnl", estatistica: str = "media") -> pd.DataFrame:
    """Tabela larga de chuva municipal com índice de datas e colunas de código IBGE (inteiros)."""
    d = ler(f"chirps3_{produto}_rj_{estatistica}", parse_dates=["data"]).set_index("data")
    d.columns = d.columns.astype(int)
    return d


# ------------------------------------------------------------------ BR-DWGD: pluviômetros e grade de estações
def processar_br_dwgd() -> dict:
    """Recorta o RJ do BR-DWGD (Xavier et al., 2022, v3.2.4) em dois arquivos pequenos em `dados/br_dwgd/`:
      rj_pr_1961_2025.npz        grade diária de 0,1 grau: `chuva` (dias, lat, lon), `datas`, `lat`, `lon`
      rj_postos_1961_2025.npz    pluviômetros na caixa do estado: `chuva` (dias, postos), `datas`, `lat`, `lon`, `alt`,
                                 `coluna` (posição do posto no arquivo original)
    A lista de identificadores dos postos (`ID`) é um vetor de objetos, que só abre executando pickle de
    arquivo baixado: não é lida, e os postos são identificados pela coordenada e pela coluna original.
    O zip tem mais de 4 GB e o `unzip` o acusa de sobreposição; as entradas são contíguas (conferido), e
    só as de chuva são extraídas, pelo `zipfile`, para uma pasta temporária apagada no fim."""
    import shutil
    import tempfile
    import zipfile
    import xarray as xr
    o, su, l, n = CAIXA_RJ
    BR_DWGD.mkdir(parents=True, exist_ok=True)
    z = np.load(BR_DWGD_BRUTO / "observed_data" / "pr.npz", allow_pickle=False)
    lla = z["lat_lon_alt"]
    col = np.flatnonzero((lla[:, 0] > su) & (lla[:, 0] < n) & (lla[:, 1] > o) & (lla[:, 1] < l))
    datas = pd.date_range("1961-01-01", periods=z["data"].shape[0]).strftime("%Y-%m-%d").to_numpy().astype(str)
    np.savez_compressed(BR_DWGD / "rj_postos_1961_2025.npz", chuva=z["data"][:, col], datas=datas, lat=lla[col, 0], lon=lla[col, 1],
                        alt=lla[col, 2], coluna=col)
    partes = []
    with zipfile.ZipFile(BR_DWGD_BRUTO / "pr_Tmax_Tmin_NetCDF_Files.zip") as zf, tempfile.TemporaryDirectory(dir=BR_DWGD_BRUTO) as tmp:
        for info in sorted((i for i in zf.infolist() if i.filename.startswith("pr_") and "/" not in i.filename), key=lambda i: i.filename):
            destino = Path(tmp) / info.filename
            with zf.open(info) as f, open(destino, "wb") as g:
                shutil.copyfileobj(f, g, 1 << 22)
            with xr.open_dataset(destino) as d:
                partes.append(d["pr"].sortby("latitude", ascending=False).sel(latitude=slice(n, su), longitude=slice(o, l)).load())
            destino.unlink()
    r = xr.concat(partes, dim="time")
    np.savez_compressed(BR_DWGD / "rj_pr_1961_2025.npz", chuva=r.values.astype("float32"),
                        datas=r.time.values.astype("datetime64[D]").astype(str), lat=r["latitude"].values, lon=r["longitude"].values)
    return {"postos": int(len(col)), "dias": int(len(datas)), "grade": list(r.shape[1:]), "periodo": [str(datas[0]), str(datas[-1])]}


def ler_br_dwgd(o_que: str = "grade") -> dict:
    """`o_que`: "grade" ou "postos". Devolve os vetores do recorte do RJ, com `datas` em DatetimeIndex."""
    arq = BR_DWGD / ("rj_pr_1961_2025.npz" if o_que == "grade" else "rj_postos_1961_2025.npz")
    if not arq.exists():
        raise FileNotFoundError(f"{arq} não existe. Rode `python -m climarisco.download br_dwgd` e `dados_reais.processar_br_dwgd()`.")
    with np.load(arq) as a:
        d = {k: a[k] for k in a.files}
    d["datas"] = pd.DatetimeIndex(d["datas"])
    return d


# ------------------------------------------------------------------ MERGE (CPTEC/INPE): satélite + estações, diário
MERGE_BRUTO = EXTERNOS / "merge" / "MERGE_NEW_1998_2024.tar.gz"     # baixado à mão de ftp.cptec.inpe.br/modelos/tempo/MERGE/GPM/
MERGE = RAIZ / "dados" / "merge"


def processar_merge() -> dict:
    """Recorta o RJ do MERGE diário do CPTEC/INPE (IMERG ajustado por estações, 0,1 grau, 1998-2024) e grava
    `dados/merge/rj_1998_2024.npz`: `chuva` (dias, lat, lon) em mm, `postos` (número de estações que entraram em
    cada célula), `datas`, `lat`, `lon`. O dia do arquivo é o acumulado de 24 h que TERMINA às 12 UTC da data.

    Lê os GRIB2 direto do .tar.gz, sem extrair: cada arquivo tem duas mensagens (chuva e número de estações),
    separadas pelo comprimento declarado no cabeçalho, e decodificadas pelo eccodes."""
    import tarfile
    import eccodes
    o, su, l, n = CAIXA_RJ
    datas, chuva, postos, lat, lon = [], [], [], None, None
    with tarfile.open(MERGE_BRUTO, "r:gz") as tar:
        for m in tar:
            if not m.name.endswith(".grib2"):
                continue
            bruto, campos, pos = tar.extractfile(m).read(), [], 0
            while pos < len(bruto) and bruto[pos:pos + 4] == b"GRIB":
                tam = int.from_bytes(bruto[pos + 8:pos + 16], "big")
                h = eccodes.codes_new_from_message(bruto[pos:pos + tam])
                try:
                    if lat is None:
                        nx, ny = eccodes.codes_get(h, "Ni"), eccodes.codes_get(h, "Nj")
                        la = eccodes.codes_get_array(h, "distinctLatitudes"); lo = eccodes.codes_get_array(h, "distinctLongitudes")
                        lo = np.where(lo > 180, lo - 360, lo)
                        sobe = bool(eccodes.codes_get(h, "jScansPositively"))
                        la_ord = np.sort(la) if sobe else np.sort(la)[::-1]
                        iy, ix = np.flatnonzero((la_ord > su) & (la_ord < n)), np.flatnonzero((lo > o) & (lo < l))
                        lat, lon = la_ord[iy], lo[ix]
                    campos.append(eccodes.codes_get_values(h).reshape(ny, nx)[np.ix_(iy, ix)])
                finally:
                    eccodes.codes_release(h)
                pos += tam
            if len(campos) >= 1:
                datas.append(m.name[-14:-6]); chuva.append(campos[0]); postos.append(campos[1] if len(campos) > 1 else np.full_like(campos[0], np.nan))
    ordem = np.argsort(datas)
    c = np.array(chuva, dtype="float32")[ordem]; c[(c < 0) | (c > 5000)] = np.nan
    if lat[0] < lat[-1]:                                    # norte para sul, como nas outras grades
        lat, c, postos = lat[::-1], c[:, ::-1], [p[::-1] for p in postos]
    MERGE.mkdir(parents=True, exist_ok=True)
    d = np.array([f"{x[:4]}-{x[4:6]}-{x[6:]}" for x in np.array(datas)[ordem]])
    np.savez_compressed(MERGE / "rj_1998_2024.npz", chuva=c, postos=np.array(postos, dtype="float32")[ordem], datas=d, lat=lat, lon=lon)
    return {"dias": int(len(d)), "periodo": [str(d[0]), str(d[-1])], "grade": list(c.shape[1:])}


def ler_merge() -> dict:
    arq = MERGE / "rj_1998_2024.npz"
    if not arq.exists():
        raise FileNotFoundError(f"{arq} não existe: ponha o MERGE em {MERGE_BRUTO} e rode dados_reais.processar_merge().")
    with np.load(arq) as a:
        d = {k: a[k] for k in a.files}
    d["datas"] = pd.DatetimeIndex(d["datas"])
    return d


# ------------------------------------------------------------------ exposição municipal e deflator (fonte oficial)
def _sidra(nome: str) -> pd.DataFrame:
    """Resposta do SIDRA gravada por `download.exposicao()` -> colunas `cod`, `periodo`, `valor`.
    O SIDRA usa "...", "-" e "X" para valor ausente, inexistente ou sigiloso: viram NaN."""
    linhas = json.loads((IBGE / f"{nome}.json").read_text(encoding="utf-8"))[1:]
    return pd.DataFrame({"cod": [int(l["D1C"]) for l in linhas], "periodo": [int(l["D3C"]) for l in linhas],
                         "valor": pd.to_numeric([l["V"] for l in linhas], errors="coerce")})


def processar_ipca() -> pd.DataFrame:
    """IPCA médio de cada ano e o fator que leva um valor em reais daquele ano a reais do ano-base
    (o último ano com os 12 meses publicados). Anos anteriores a 1995 ficam de fora: antes do real
    o índice atravessa trocas de moeda e hiperinflação, e um fator anual não tem sentido."""
    m = _sidra("ipca_brasil").assign(ano=lambda d: d["periodo"] // 100)
    a = m.groupby("ano")["valor"].agg(indice="mean", meses="size").reset_index()
    a = a[(a["meses"] == 12) & (a["ano"] >= 1995)]
    base = int(a["ano"].max())
    a["fator_para_base"] = a.loc[a["ano"] == base, "indice"].iloc[0] / a["indice"]
    return _gravar(a.assign(ano_base=base)[["ano", "indice", "fator_para_base", "ano_base"]], "ipca_anual")


def processar_exposicao_rj() -> pd.DataFrame:
    """Painel município x ano do RJ, 1991 em diante: população, PIB corrente e PIB em reais do ano-base.

    População: os censos (1991, 2000, 2010, 2022) são as âncoras, com interpolação log-linear entre
    eles; depois de 2022 valem as estimativas anuais do IBGE. As estimativas anteriores a 2022 ficam
    numa coluna à parte e não entram na série, porque foram projetadas do censo de 2010 e o censo de
    2022 as corrigiu, em geral para baixo: usá-las criaria um degrau em 2022. Município instalado
    depois de um censo fica sem população antes do primeiro censo em que aparece.
    PIB: preços correntes, 2002 em diante, levado ao ano-base pelo IPCA (deflator de consumo; o
    deflator do PIB seria mais próprio, mas não é publicado por município)."""
    censo = pd.concat([_sidra("populacao_censos_rj"), _sidra("populacao_censo_2022_rj")]).dropna()
    est = _sidra("populacao_estimada_rj").dropna()
    pib = _sidra("pib_rj").dropna()
    ipca = ler("ipca_anual").set_index("ano")["fator_para_base"]
    anos = np.arange(1991, max(est["periodo"].max(), 2022) + 1)
    quadros = []
    for cod in sorted(censo["cod"].unique()):
        c = censo[censo["cod"] == cod].set_index("periodo")["valor"]
        e = est[est["cod"] == cod].set_index("periodo")["valor"]
        ancora = pd.concat([c, e[e.index > 2022]]).sort_index()
        pop = np.exp(np.log(ancora).reindex(anos).interpolate(limit_area="inside"))
        origem = np.where(np.isin(anos, c.index), "censo", np.where(np.isin(anos, e.index[e.index > 2022]), "estimativa",
                                                                   np.where(pop.notna(), "interpolada", "")))
        p = pib[pib["cod"] == cod].set_index("periodo")["valor"].reindex(anos)
        quadros.append(pd.DataFrame({"cod_ibge": cod, "ano": anos, "populacao": pop.round().to_numpy(), "pop_origem": origem,
                                     "pop_estimada_ibge": e.reindex(anos).to_numpy(), "pib_mil_correntes": p.to_numpy(),
                                     "pib_mil_base": (p * ipca.reindex(anos)).to_numpy()}))
    d = pd.concat(quadros, ignore_index=True)
    d["pib_per_capita_base"] = 1000 * d["pib_mil_base"] / d["populacao"]
    return _gravar(d, "rj_exposicao_municipio", float_format="%.2f")


def nino34_ersst(arq: Path) -> pd.DataFrame:
    """Anomalia de TSM na região Niño 3.4 (5S-5N, 170W-120W) e média móvel de 3 meses, pelo método do ONI:
    climatologia de 30 anos centrada, atualizada a cada 5 anos. Serve para conferir a tabela transcrita."""
    import xarray as xr
    ds = xr.open_dataset(arq)
    sst = ds["sst"].sel(lat=slice(5, -5) if ds.lat[0] > ds.lat[-1] else slice(-5, 5), lon=slice(190, 240))
    peso = np.cos(np.deg2rad(sst.lat))
    serie = sst.weighted(peso).mean(("lat", "lon")).to_series()
    d = pd.DataFrame({"sst": serie.to_numpy()}, index=pd.DatetimeIndex(serie.index))
    d["ano"], d["mes"] = d.index.year, d.index.month
    anom = np.full(len(d), np.nan)
    for i, (ano, mes) in enumerate(zip(d["ano"], d["mes"])):
        ini = (ano // 5) * 5 - 14                             # ex.: 1991-1995 usa 1976-2005... (base centrada)
        ini = max(d["ano"].min(), min(ini, d["ano"].max() - 29))
        base = d[(d["mes"] == mes) & d["ano"].between(ini, ini + 29)]["sst"].mean()
        anom[i] = d["sst"].iloc[i] - base
    d["anom"] = anom
    d["oni_calc"] = d["anom"].rolling(3, center=True).mean()
    return d.reset_index(drop=True)


# ------------------------------------------------------------------ recortes usados pelos scripts
def enso_por_ano(indice_longo: pd.DataFrame, trimestre: str = "DJF") -> pd.Series:
    """Índice do trimestre por ano (para DJF, o ano é o de janeiro)."""
    s = indice_longo[indice_longo["trimestre"] == trimestre]
    return s.set_index("ano")["valor"]


def maximos_sazonais(diaria: pd.DataFrame, coluna: str, mes_inicio: int = 7) -> pd.Series:
    """Máximo diário por ano hidrológico (julho a junho, rotulado pelo ano de janeiro).
    Só entram anos com pelo menos 300 dias de dado."""
    d = diaria.assign(ano_hidro=diaria["data"].dt.year + (diaria["data"].dt.month >= mes_inicio))
    g = d.groupby("ano_hidro")[coluna]
    return g.max()[g.count() >= 300]


def temporadas_diarias(diaria: pd.DataFrame, coluna: str, meses=(11, 12, 1, 2, 3), n_dias: int = 150) -> tuple[np.ndarray, np.ndarray]:
    """Matriz (temporadas, dias) da estação chuvosa, de 1 de novembro em diante, com `n_dias` dias.
    A temporada é rotulada pelo ano de janeiro. Devolve (anos, matriz)."""
    d = diaria[diaria["data"].dt.month.isin(meses)].copy()
    d["temporada"] = d["data"].dt.year + (d["data"].dt.month >= 7)
    anos, linhas = [], []
    for ano, g in d.groupby("temporada"):
        v = g.sort_values("data")[coluna].to_numpy()
        if len(v) >= n_dias and g["data"].min().month == meses[0]:
            anos.append(ano); linhas.append(v[:n_dias])
    return np.array(anos), np.array(linhas)
