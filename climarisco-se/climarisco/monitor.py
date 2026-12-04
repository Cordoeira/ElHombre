"""Sondas das fontes de dados reais: alcançáveis, íntegras e no formato esperado?

Quem chama é `scripts/98_monitor_fontes.py`. As sondas ficam em quatro categorias, que pesam
diferente no código de saída (ver `CATEGORIAS` e `INFORMATIVAS`):

- `ambiente`    pacotes locais contra requirements.txt. Informativo.
- `implementada` o que o pipeline usa de fato: os seis repositórios fixados em `dados_reais.FONTES`,
  o ERSST e as cinco tabelas padronizadas. Falha aqui derruba o código de saída.
- `nao_testada` os endpoints de `climarisco.download` (CPC, CHIRPS, SIDRA, CDS). As URLs vêm de lá,
  então a sonda testa exatamente o que o download usa. Falha derruba o código de saída.
- `oficial`     fontes oficiais que ainda não têm código (`OFICIAIS`). Informativo: um GET numa
  página HTML prova que o servidor web está de pé, não que o dado continua publicado.

No modo completo as sondas `implementada` baixam de verdade, reusando `dados_reais.obter()`, que
cacheia em `dados/externos/`: rodar o monitor adianta o trabalho de `scripts/10_dados_reais.py`.
São ~230 MB em disco, porque o clone traz a árvore inteira do repositório; os arquivos que o
pipeline lê somam 61 MB. Execuções seguintes não rebaixam nada, mas reconferem o SHA-256 desses
61 MB e reprocessam as cinco tabelas. As tabelas vão para um rascunho em `cache/monitor/`, nunca
para `dados/processados/`: monitorar é operação de leitura e não pode sobrescrever dado do usuário.

As fontes grandes não cabem numa verificação completa (CHIRPS é 1,3 GB por ano; um pedido de
ERA5-Land entra numa fila de horas), então viram amostra mínima: byte-range do primeiro KB e
conferência da credencial sem entrar na fila.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as TempoEsgotado
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from . import dados_reais as dr
from .download import (AGENTE, ATLAS_URL, CDS_API, CHIRPS3_URL, CHIRPS_URL, COG_CABECALHO, MALHA_URL, ONI_URL, SIDRA_URL,
                       chave_cds, cog_indice, cog_janela)
from .download import RJ as CAIXA_RJ
from .enso import TODAS as TRIMESTRES

PROCEDENCIA = dr.PROCEDENCIA
RASCUNHO = dr.RAIZ / "cache" / "monitor" / "processados"
ANO_CHIRPS = 2024                                 # ano seguramente publicado, para o byte-range
ASSINATURAS = {b"\x89HDF\r\n\x1a\n": "HDF5", b"CDF\x01": "NetCDF-3", b"CDF\x02": "NetCDF-3 64 bits"}

CATEGORIAS = {
    "ambiente": "ambiente local",
    "implementada": "fontes ligadas ao pipeline",
    "nao_testada": "endpoints de climarisco/download.py",
    "oficial": "fontes oficiais ainda sem código",
}
INFORMATIVAS = {"ambiente", "oficial"}            # falha aqui não derruba o código de saída

# Tabela padronizada -> (colunas exigidas, mínimo de linhas, fonte de insumo, função que padroniza).
# As colunas vêm de dados/LEIAME_dados.md; o mínimo é ~95% do que saidas/real/dados/resumo.json
# registrou, para tolerar revisão da fonte sem deixar passar um truncamento.
TABELAS = {
    "municipios_sudeste": (["cod_ibge", "nome", "uf", "lat", "lon"], 1600, "municipios", dr.processar_municipios),
    "atlas_sudeste_eventos": (["protocolo", "cod_ibge", "uf", "data_evento", "ano_hidro", "grupo", "prejuizo"],
                              15600, "atlas", dr.processar_atlas),
    "rmsp_chuva_diaria": (["data", "chuva_media", "chuva_max", "evento", "n_mun_evento"], 12100, "rmsp", dr.processar_rmsp),
    "pam_sudeste": (["cod_ibge", "uf", "ano", "cultura", "rendimento_kg_ha"], 158000, "pam", dr.processar_pam),
    "cemaden_rj_2026": (["estacao", "nome", "municipio", "lat", "lon", "data", "chuva"],
                        44500, "cemaden_rj", dr.processar_cemaden_rj),
}

# (apelido, URL, ressalva). A ressalva registra o que a sondagem mostrou de errado no endereço
# que a documentação do projeto cita.
OFICIAIS = [
    ("atlas_oficial", "https://atlasdigital.mdr.gov.br", ""),
    ("s2id", "https://s2id.mi.gov.br", ""),
    ("sidra_metadados", "https://servicodados.ibge.gov.br/api/v3/agregados/5457/metadados",
     "sidra.ibge.gov.br recusa urllib com 403; use servicodados ou apisidra"),
    ("ipca_sidra", "https://servicodados.ibge.gov.br/api/v3/agregados/1737/metadados", "deflator das perdas"),
    ("inmet_bdmep", "https://bdmep.inmet.gov.br", ""),
    ("inmet_api", "https://apitempo.inmet.gov.br/estacoes/T", ""),
    ("ana_hidroweb", "https://www.snirh.gov.br/hidroweb/rest",
     "o endereço ana.gov.br/hidrowebservice responde 404; o HidroWeb está no SNIRH"),
    ("cemaden", "https://www.gov.br/cemaden", ""),
    ("cemaden_mapa", "https://mapainterativo.cemaden.gov.br", ""),
    ("alerta_rio", "https://alertario.rio.rj.gov.br", ""),
    ("data_rio", "https://www.data.rio",
     "rio.rj.gov.br/web/geo-rio cai na home da prefeitura; o acervo do GEO-Rio está no data.rio"),
    ("mapbiomas", "https://brasil.mapbiomas.org", ""),
    ("sgb_cprm", "https://geosgb.sgb.gov.br", ""),
    ("drm_rj", "https://www.drm.rj.gov.br", ""),
    ("copernicus_dem", "https://dataspace.copernicus.eu", ""),
    ("chc_chirps", "https://www.chc.ucsb.edu/data/chirps", ""),
    ("br_dwgd", "https://sites.google.com/site/alexandrecandidoxavierufes/brazilian-daily-weather-gridded-data",
     "só Google Sites pessoal; procurar DOI em repositório citável antes de usar no artigo"),
]


# ------------------------------------------------------------------ estruturas
@dataclass
class Resultado:
    fonte: str
    alvo: str
    categoria: str
    ok: bool = False
    ms: float = 0.0
    detalhe: str = ""
    erro: str = ""

    @property
    def informativo(self) -> bool:
        return self.categoria in INFORMATIVAS


@dataclass
class Contexto:
    completo: bool = True
    timeout: int = 20
    cds_pedido: bool = False
    procedencia: dict = field(default_factory=dict)


@dataclass
class Sonda:
    fonte: str
    alvo: str
    categoria: str
    rodar: Callable[[Contexto], tuple[bool, str]]
    paralela: bool = False          # só para sondas sem efeito em disco: ver sondas()


# ------------------------------------------------------------------ rede (único ponto de saída)
def abrir(url: str, *, timeout: int = 20, intervalo: tuple[int, int] | None = None,
          cabecalhos: dict | None = None, metodo: str = "GET"):
    cab = {"User-Agent": AGENTE, **(cabecalhos or {})}
    if intervalo is not None:
        cab["Range"] = f"bytes={intervalo[0]}-{intervalo[1]}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=cab, method=metodo), timeout=timeout)


def _tamanho(n: int) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB"


def _motivo(e: BaseException) -> str:
    if isinstance(e, urllib.error.HTTPError):
        return f"HTTP {e.code} {e.reason}"
    if isinstance(e, urllib.error.URLError):
        return f"rede: {e.reason}"
    return f"{type(e).__name__}: {e}"


def refs_remotas(repo: str, timeout: int) -> set[str]:
    r = subprocess.run(["git", "ls-remote", f"https://github.com/{repo}"], capture_output=True, text=True,
                       timeout=timeout, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    if r.returncode != 0:                       # a causa vem no fim da mensagem do git, não no começo
        raise RuntimeError(f"git ls-remote saiu {r.returncode}: ...{' '.join(r.stderr.split())[-110:]}")
    return {l.split("\t")[0] for l in r.stdout.splitlines() if "\t" in l}


def commit_alcancavel(repo: str, sha: str, timeout: int) -> tuple[bool, str]:
    """`git ls-remote <url> <sha>` sai com código 0 e saída vazia, então não serve de filtro:
    listamos todas as refs e procuramos o SHA ali. Commit que deixou de ser cabeça de ref continua
    existindo, e nesse caso só a API do GitHub responde."""
    if sha in refs_remotas(repo, timeout):
        return True, "commit é cabeça de ref"
    try:
        with abrir(f"https://api.github.com/repos/{repo}/commits/{sha}", timeout=timeout) as r:
            json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (404, 422):                # 422 quando o SHA nem tem forma de commit
            return False, f"o commit fixado não existe mais no repositório (API do GitHub: {e.code})"
        raise
    return True, "commit vivo, já não é cabeça de ref"


# ------------------------------------------------------------------ sondas
def sonda_ambiente(ctx: Contexto) -> tuple[bool, str]:
    import importlib.metadata as md
    fixado = {}
    for linha in (dr.RAIZ / "requirements.txt").read_text().splitlines():
        linha = linha.strip()
        if linha and not linha.startswith("#"):
            nome, _, versao = linha.partition("==")
            fixado[nome] = versao
    ausentes, diferentes = [], []
    for nome, versao in fixado.items():
        try:
            instalada = md.version(nome)
        except md.PackageNotFoundError:
            ausentes.append(nome)
            continue
        if versao and instalada != versao:
            diferentes.append(f"{nome} {instalada} em vez de {versao}")
    partes = [f"{len(fixado) - len(ausentes)}/{len(fixado)} instalados"]
    if ausentes:
        partes.append("ausentes: " + ", ".join(ausentes))
    if diferentes:
        partes.append("versão diferente: " + ", ".join(diferentes))
    return not ausentes and not diferentes, "; ".join(partes)


def sonda_github(ctx: Contexto) -> tuple[bool, str]:
    """A cota anônima é de 60 pedidos por hora e uma execução gasta até 7, então o 403 por cota
    estourada é verossímil e merece mensagem própria: só esperar resolve."""
    try:
        with abrir("https://api.github.com", timeout=ctx.timeout) as r:
            limite = r.headers.get("X-RateLimit-Remaining")
    except urllib.error.HTTPError as e:
        if e.code in (403, 429):
            reset = e.headers.get("X-RateLimit-Reset", "")
            quando = f", libera às {datetime.fromtimestamp(int(reset)).strftime('%H:%M')}" if reset.isdigit() else ""
            return False, f"cota anônima da API esgotada (HTTP {e.code}{quando})"
        raise
    return True, f"API responde (cota restante {limite})" if limite else "API responde"


def sonda_repo(apelido: str, ctx: Contexto) -> tuple[bool, str]:
    f = dr.FONTES[apelido]
    if not ctx.completo:
        return commit_alcancavel(f["repo"], f["commit"], ctx.timeout)
    reg = dr.obter(apelido)                                 # clona se faltar; conferido contra o fixado
    esperado = ctx.procedencia.get(apelido)
    if esperado is None:
        return False, f"{apelido} não está em {PROCEDENCIA.name}"
    if reg["commit"] != esperado["commit"]:
        return False, f"commit {reg['commit'][:10]} difere do da procedência {esperado['commit'][:10]}"
    novos = [a for a in reg["arquivos"] if a not in esperado["arquivos"]]
    if novos:                                   # arquivo entrou em FONTES e a procedência ficou atrás
        return False, f"{', '.join(novos)} não está em {PROCEDENCIA.name}; regrave com o script 10"
    divergentes = [a for a, m in reg["arquivos"].items() if m["sha256"] != esperado["arquivos"][a]["sha256"]]
    if divergentes:
        return False, "SHA-256 difere em " + ", ".join(divergentes)
    total = sum(m["bytes"] for m in reg["arquivos"].values())
    return True, f"{len(reg['arquivos'])} arquivo(s), {_tamanho(total)}, SHA-256 confere"


def sonda_ersst(ctx: Contexto) -> tuple[bool, str]:
    fixado = ctx.procedencia.get("ersst", {}).get("arquivos", {}).get("ersstv5.nc")
    if fixado is None:
        return False, f"ersst não está em {PROCEDENCIA.name}; rode o script 10 para gravá-la"
    bytes_fixados = fixado["bytes"]
    if not ctx.completo:
        with abrir(dr.ERSST["url"], timeout=ctx.timeout, metodo="HEAD") as r:
            tamanho = int(r.headers["Content-Length"])
        if tamanho != bytes_fixados:
            return False, f"{_tamanho(tamanho)} em vez dos {_tamanho(bytes_fixados)} fixados"
        return True, f"{_tamanho(tamanho)} como na procedência"
    arq = dr.obter_ersst()                                  # levanta se o SHA-256 divergir
    return True, f"{_tamanho(arq.stat().st_size)}, SHA-256 confere"


def sonda_tabela(nome: str, ctx: Contexto) -> tuple[bool, str]:
    """`processar_*` grava onde `dados_reais.PROCESSADOS` aponta, que é `CLIMARISCO_DADOS` quando
    definido — isto é, a pasta onde se espera que estejam os arquivos OFICIAIS. Monitorar não pode
    sobrescrever dado do usuário, então desviamos a gravação para um rascunho em cache/."""
    colunas, minimo, apelido, processar = TABELAS[nome]
    faltando = [a for a in dr.FONTES[apelido]["arquivos"] if not dr.caminho(apelido, a).exists()]
    if faltando:
        return False, f"insumo {faltando[0]} não está em dados/externos/ (ver a sonda {apelido})"
    destino_real = dr.PROCESSADOS
    dr.PROCESSADOS = RASCUNHO
    try:
        d = processar()
    finally:
        dr.PROCESSADOS = destino_real
    ausentes = [c for c in colunas if c not in d.columns]
    if ausentes:
        return False, "sem a(s) coluna(s) " + ", ".join(ausentes)
    if len(d) < minimo:
        return False, f"{len(d)} linhas, abaixo do mínimo {minimo}"
    return True, f"{len(d)} linhas, {len(d.columns)} colunas"


def sonda_cpc_oni(ctx: Contexto) -> tuple[bool, str]:
    with abrir(ONI_URL, timeout=ctx.timeout) as r:
        linhas = [l.split() for l in r.read().decode("utf-8", "replace").splitlines() if l.strip()]
    if linhas[0][:4] != ["SEAS", "YR", "TOTAL", "ANOM"]:
        return False, "cabeçalho inesperado: " + " ".join(linhas[0][:5])
    vistos = {l[0] for l in linhas[1:]}
    faltando = [t for t in TRIMESTRES if t not in vistos]
    if faltando:
        return False, "sem os trimestres " + ", ".join(faltando)
    anos = [int(l[1]) for l in linhas[1:] if l[1].isdigit()]
    return True, f"{len(linhas) - 1} linhas, {min(anos)}-{max(anos)}, 12 trimestres"


def sonda_chirps(ctx: Contexto) -> tuple[bool, str]:
    """1,3 GB por ano não cabe numa verificação completa: pedimos o primeiro KB. Exigir 206 prova
    que o servidor aceita byte-range, de que o recorte do Sudeste depende."""
    with abrir(CHIRPS_URL.format(ano=ANO_CHIRPS), timeout=ctx.timeout, intervalo=(0, 1023)) as r:
        cabeca, status, faixa = r.read(1024), r.status, r.headers.get("Content-Range", "")
    if status != 206:
        return False, f"respondeu {status} em vez de 206: não aceitou byte-range"
    formato = next((v for k, v in ASSINATURAS.items() if cabeca.startswith(k)), "")
    if not formato:
        return False, f"os primeiros bytes não são NetCDF nem HDF5: {cabeca[:8]!r}"
    total = _tamanho(int(faixa.rpartition("/")[2])) if "/" in faixa else "tamanho não informado"
    return True, f"206 ao byte-range, {formato}, {total} em {ANO_CHIRPS}"


def sonda_chirps3(ctx: Contexto) -> tuple[bool, str]:
    """Pede só o cabeçalho de um COG diário e passa pelo mesmo leitor de `download.chirps3()`, que
    levanta erro se a compressão, o tamanho dos blocos ou o tipo de dado mudarem."""
    url = CHIRPS3_URL.format(produto="rnl", ano=ANO_CHIRPS, mes=1, dia=1)
    with abrir(url, timeout=ctx.timeout, intervalo=(0, COG_CABECALHO - 1)) as r:
        cab, status = r.read(), r.status
    if status != 206:
        return False, f"respondeu {status} em vez de 206: não aceitou byte-range"
    ind = cog_indice(cab)
    r0, r1, c0, c1 = cog_janela(ind, CAIXA_RJ)
    blocos = ((r1 - 1) // ind["lado"] - r0 // ind["lado"] + 1) * ((c1 - 1) // ind["lado"] - c0 // ind["lado"] + 1)
    return True, f"206, COG {ind['largura']}x{ind['altura']} em blocos LZW, RJ em {blocos} bloco(s)"


def sonda_atlas_csv(ctx: Contexto) -> tuple[bool, str]:
    """Primeiro KB do arquivo oficial do Atlas: existe, aceita byte-range e mantém as colunas lidas."""
    with abrir(ATLAS_URL, timeout=max(ctx.timeout, 60), intervalo=(0, 4095)) as r:
        cab, faixa = r.read().decode("latin1").splitlines()[0], r.headers.get("Content-Range", "")
    exigidas = ["Protocolo_S2iD", "Sigla_UF", "Data_Evento", "descricao_tipologia", "Cod_IBGE_Mun", "DH_MORTOS",
                "DM_total_danos_materiais", "PEPL_total_publico", "PEPR_total_privado"]
    faltam = [c for c in exigidas if c not in cab.split(";")]
    if faltam:
        return False, "sem a(s) coluna(s) " + ", ".join(faltam)
    total = _tamanho(int(faixa.rpartition("/")[2])) if "/" in faixa else "tamanho não informado"
    return True, f"{len(cab.split(';'))} colunas, {total}"


def sonda_malha(ctx: Contexto) -> tuple[bool, str]:
    with abrir(MALHA_URL.format(uf=dr.UFS_SUDESTE["RJ"]), timeout=max(ctx.timeout, 60)) as r:
        malha = json.load(r)
    n = len(malha.get("features", []))
    if n != 92:
        return False, f"{n} municípios na malha do RJ em vez de 92"
    return True, "92 municípios, GeoJSON"


def sonda_sidra(ctx: Contexto) -> tuple[bool, str]:
    """Consulta pelo mesmo molde que `download.pam()` monta, na menor UF, para provar que a forma
    fatiada passa. Pedir `p/all` de uma UF pede 3,8 milhões de valores e a API recusa com 400."""
    url = SIDRA_URL.format(tabela=5457, uf=dr.UFS_SUDESTE["RJ"], var=112, ano=2023)
    with abrir(url, timeout=max(ctx.timeout, 60)) as r:
        linhas = json.load(r)
    cabecalho, valores = linhas[0], linhas[1:]
    if "V" not in cabecalho or "D1C" not in cabecalho:
        return False, f"resposta sem as chaves V e D1C: {sorted(cabecalho)[:6]}"
    if len(valores) >= 100000:
        return False, f"{len(valores)} valores: o molde de download.pam() encosta no limite de 100 mil"
    return True, f"{len(valores)} valores em RJ/2023/v112, limite 100 mil"


def sonda_cds(ctx: Contexto) -> tuple[bool, str]:
    """Catálogo anônimo e, se houver chave, o endpoint de conta: prova a credencial sem entrar na
    fila. `--cds-pedido` faz um pedido de uma hora numa caixa pequena, que a fila ainda atrasa."""
    with abrir(f"{CDS_API}/catalogue/v1/collections/reanalysis-era5-land", timeout=ctx.timeout) as r:
        catalogo = json.load(r)
    if catalogo.get("id") != "reanalysis-era5-land":
        return False, f"o catálogo não devolveu a coleção: {str(catalogo)[:60]}"
    try:
        chave = chave_cds()
    except RuntimeError as e:
        return False, f"catálogo ok, mas {e}"
    with abrir(f"{CDS_API}/profiles/v1/account", timeout=ctx.timeout, cabecalhos={"PRIVATE-TOKEN": chave}) as r:
        conta = json.load(r)
    detalhe = f"catálogo ok, credencial aceita (uid {conta.get('uid', '?')})"
    if ctx.cds_pedido:
        import cdsapi
        destino = dr.RAIZ / "cache" / "monitor" / "era5land_amostra.nc"
        destino.parent.mkdir(parents=True, exist_ok=True)
        cdsapi.Client(url=CDS_API, key=chave).retrieve(
            "reanalysis-era5-land",
            {"variable": ["total_precipitation"], "year": "2024", "month": "01", "day": "01", "time": ["00:00"],
             "area": [-22.0, -44.0, -23.0, -43.0], "data_format": "netcdf", "download_format": "unarchived"},
            str(destino))
        detalhe += f", pedido mínimo trouxe {_tamanho(destino.stat().st_size)}"
    return True, detalhe


def sonda_oficial(url: str, ressalva: str, ctx: Contexto) -> tuple[bool, str]:
    """Critério frouxo de propósito: só provamos que o servidor está de pé, e 4xx numa raiz de API
    é resposta normal. Nada disso diz que o dado continua publicado no formato esperado."""
    try:
        with abrir(url, timeout=ctx.timeout) as r:
            status, destino = r.status, r.geturl()
    except urllib.error.HTTPError as e:
        status, destino = e.code, e.url
    partes = [f"HTTP {status}"]
    if urlsplit(destino).netloc != urlsplit(url).netloc:
        partes.append(f"redirecionado para {urlsplit(destino).netloc}")
    if ressalva:
        partes.append(ressalva)
    return status < 500, "; ".join(partes)


def sondas(ctx: Contexto) -> list[Sonda]:
    """Marca `paralela` só onde a sonda é um pedido de leitura: no modo completo os repositórios
    clonam e as tabelas gravam em disco, e aí a ordem importa. As sondas de tabela nem entram no
    modo rápido, porque sem os insumos baixados a ausência é o estado esperado, não uma falha."""
    leitura = not ctx.completo                      # no modo rápido ninguém escreve em disco
    s = [Sonda("ambiente", "requirements.txt", "ambiente", sonda_ambiente),
         Sonda("github", "api.github.com", "implementada", sonda_github, paralela=True)]
    s += [Sonda(ap, f["repo"], "implementada", lambda ctx, ap=ap: sonda_repo(ap, ctx), paralela=leitura)
          for ap, f in dr.FONTES.items()]
    s.append(Sonda("ersst", urlsplit(dr.ERSST["url"]).netloc, "implementada", sonda_ersst, paralela=leitura))
    if ctx.completo:
        s += [Sonda(f"tabela:{n}", f"dados_reais.{v[3].__name__}()", "implementada",
                    lambda ctx, n=n: sonda_tabela(n, ctx)) for n, v in TABELAS.items()]
    s += [Sonda("cpc_oni", urlsplit(ONI_URL).netloc, "nao_testada", sonda_cpc_oni, paralela=True),
          Sonda("chirps", urlsplit(CHIRPS_URL).netloc, "nao_testada", sonda_chirps, paralela=True),
          Sonda("chirps3", urlsplit(CHIRPS3_URL).netloc, "nao_testada", sonda_chirps3, paralela=True),
          Sonda("atlas_csv", urlsplit(ATLAS_URL).netloc, "nao_testada", sonda_atlas_csv, paralela=True),
          Sonda("ibge_malha", urlsplit(MALHA_URL).netloc, "nao_testada", sonda_malha, paralela=True),
          Sonda("sidra_pam", urlsplit(SIDRA_URL).netloc, "nao_testada", sonda_sidra, paralela=True),
          # --cds-pedido entra na fila do Copernicus e grava um NetCDF: fora da guarda de relógio
          Sonda("cds_era5land", urlsplit(CDS_API).netloc, "nao_testada", sonda_cds, paralela=not ctx.cds_pedido)]
    s += [Sonda(nome, urlsplit(url).netloc, "oficial", lambda ctx, u=url, r=res: sonda_oficial(u, r, ctx),
                paralela=True) for nome, url, res in OFICIAIS]
    nomes = [x.fonte for x in s]
    repetidos = sorted({n for n in nomes if nomes.count(n) > 1})
    if repetidos:                                   # os resultados são indexados por nome no JSON
        raise RuntimeError(f"nome de sonda repetido: {repetidos}")
    return s


# ------------------------------------------------------------------ execução e relato
def _rodar(s: Sonda, ctx: Contexto) -> Resultado:
    """Cada sonda é isolada de propósito: uma fonte fora do ar não pode abortar as outras."""
    t = time.monotonic()
    try:
        ok, detalhe = s.rodar(ctx)
        return Resultado(s.fonte, s.alvo, s.categoria, ok, (time.monotonic() - t) * 1e3, detalhe)
    except Exception as e:
        return Resultado(s.fonte, s.alvo, s.categoria, False, (time.monotonic() - t) * 1e3, erro=_motivo(e))


def executar(lista: list[Sonda], ctx: Contexto) -> list[Resultado]:
    """Sondas de leitura em paralelo; as que escrevem em disco em série. O tempo aqui é quase todo
    latência de rede, então o paralelismo é o que encurta a execução.

    A guarda de relógio devolve o controle sem esperar as threads, mas não as mata: uma presa em
    DNS mantém o interpretador vivo por até `timeout` segundos depois do relatório, porque o
    `atexit` do ThreadPoolExecutor junta as threads. Por isso `scripts/98_monitor_fontes.py`
    termina com `os._exit` depois de esvaziar a saída.
    """
    limite = max(30, ctx.timeout * 2)
    paralelas = [i for i, s in enumerate(lista) if s.paralela]
    saida: dict[int, Resultado] = {}
    ex = ThreadPoolExecutor(max_workers=min(32, len(paralelas))) if paralelas else None
    futuros = {i: ex.submit(_rodar, lista[i], ctx) for i in paralelas} if ex else {}
    t0 = time.monotonic()
    for i, s in enumerate(lista):
        if i not in futuros:
            saida[i] = _rodar(s, ctx)
    if ex:
        fim = time.monotonic() + limite         # a guarda só conta depois do trabalho em série
        for i in paralelas:
            try:
                saida[i] = futuros[i].result(timeout=max(0.1, fim - time.monotonic()))
            except TempoEsgotado:
                saida[i] = Resultado(lista[i].fonte, lista[i].alvo, lista[i].categoria,
                                     ms=(time.monotonic() - t0) * 1e3, erro=f"nada em {limite} s de relógio")
        ex.shutdown(wait=False, cancel_futures=True)
    return [saida[i] for i in range(len(lista))]


def tabela(res: list[Resultado]) -> str:
    """Um bloco por categoria, porque elas pesam diferente no código de saída."""
    if not res:
        return "(nenhuma sonda selecionada)"
    w1 = max(len("FONTE"), *(len(r.fonte) for r in res))
    w2 = min(40, max(len("ALVO"), *(len(r.alvo) for r in res)))
    blocos = []
    for cat, titulo in CATEGORIAS.items():
        do_grupo = [r for r in res if r.categoria == cat]
        if not do_grupo:
            continue
        peso = "informativo, não derruba o código de saída" if cat in INFORMATIVAS else "falha derruba o código de saída"
        linhas = [f"\n{titulo} ({peso})",
                  f"{'FONTE':<{w1}}  {'ALVO':<{w2}}  {'ms':>6}  ESTADO",
                  "-" * (w1 + w2 + 18)]
        for r in do_grupo:
            alvo = r.alvo if len(r.alvo) <= w2 else r.alvo[:w2 - 3] + "..."
            estado = "ok" if r.ok else ("aviso" if r.informativo else "FALHA")
            linhas.append(f"{r.fonte:<{w1}}  {alvo:<{w2}}  {r.ms:6.0f}  "
                          f"{estado} {r.detalhe or r.erro}".rstrip())
        blocos.append("\n".join(linhas))
    return "\n".join(blocos)


def falhas(res: list[Resultado]) -> list[str]:
    """O que derruba o código de saída: só as categorias não informativas."""
    return [r.fonte for r in res if not r.ok and not r.informativo]


def avisos(res: list[Resultado]) -> list[str]:
    return [r.fonte for r in res if not r.ok and r.informativo]


def estado(res: list[Resultado], ctx: Contexto) -> dict:
    return {"carimbo": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "modo": "completo" if ctx.completo else "rapido",
            "ok": sum(r.ok for r in res), "falhas": falhas(res), "avisos": avisos(res),
            "sondas": {r.fonte: {"alvo": r.alvo, "categoria": r.categoria, "ok": r.ok, "ms": round(r.ms),
                                 "detalhe": r.detalhe, "erro": r.erro} for r in res}}


def contexto(completo: bool, timeout: int, cds_pedido: bool) -> Contexto:
    proc = json.loads(PROCEDENCIA.read_text()) if PROCEDENCIA.exists() else {}
    return Contexto(completo=completo, timeout=timeout, cds_pedido=cds_pedido, procedencia=proc)


def gravar(est: dict, destino: Path) -> None:
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(est, indent=1, ensure_ascii=False))
