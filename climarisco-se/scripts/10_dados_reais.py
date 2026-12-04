"""Dados reais: obtém, confere e padroniza as bases abertas alcançáveis do ambiente.

Etapas: obter -> padronizar -> conferir_enso -> conferir_pam -> inventario
Uso:    python scripts/10_dados_reais.py [--listar | --etapas a,b | --a-partir-de a | --forcar]

Grava os arquivos padronizados em dados/processados/ (ou em CLIMARISCO_DADOS), a procedência em
dados/procedencia.json e o inventário em saidas/real/dados/. Os scripts 12, 14 e 15 leem daqui.
As fontes são derivados de terceiros das bases oficiais; veja climarisco/dados_reais.py.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import dados_reais as dr, download as dl, enso  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

b = Bloco("dados", "real", __doc__)


@b.etapa
def obter(b):
    """Clona cada repositório no commit fixado e registra o SHA-256 dos arquivos usados."""
    proc = {ap: dr.obter(ap) for ap in dr.FONTES}
    arq = dr.obter_ersst()
    proc["ersst"] = {"url": dr.ERSST["url"], "origem_oficial": dr.ERSST["oficial"],
                     "arquivos": {"ersstv5.nc": {"bytes": arq.stat().st_size, "sha256": dr.ERSST["sha256"]}}}
    # Arquivo oficial do Atlas: é o que `padronizar` usa quando está em disco. Se o servidor do MIDR
    # não responder, o pipeline segue com o derivado de terceiro, que traz os mesmos registros sem
    # os danos materiais.
    try:
        of, pl = dl.atlas(), dl.atlas_planilha()
        proc["atlas_oficial"] = {"url": dl.ATLAS_URL, "url_da_planilha": dl.ATLAS_PLANILHA_URL, "origem_oficial": dr.FONTES["atlas"]["oficial"],
                                 "moeda": "CSV: valores corrigidos pelo IGP-DI para dezembro de 2025. Planilha: abas de valores originais "
                                          "(a preços do ano do registro), de fatores de correção e de valores corrigidos. As tabelas "
                                          "padronizadas usam os originais.",
                                 "arquivos": {of.name: {"bytes": of.stat().st_size, "sha256": dl.ATLAS_SHA256},
                                              pl.name: {"bytes": pl.stat().st_size, "sha256": dl.ATLAS_PLANILHA_SHA256}}}
    except OSError as e:
        print(f"aviso: arquivo oficial do Atlas indisponível ({e}); usando o derivado")
    dr.PROCEDENCIA.write_text(json.dumps(proc, indent=1, ensure_ascii=False))
    erros = dr.conferir(proc)
    assert not erros, f"SHA-256 divergente: {erros}"


@b.etapa
def padronizar(b):
    """Converte cada fonte para uma tabela padronizada em dados/processados/."""
    mun, atlas, rmsp, pam, cem = (dr.processar_municipios(), dr.processar_atlas(), dr.processar_rmsp(),
                                  dr.processar_pam(), dr.processar_cemaden_rj())
    b.parte("padronizar", {"atlas": "oficial" if dr.atlas_oficial() else "derivado de terceiro", "linhas": {"municipios_sudeste": len(mun), "atlas_sudeste_eventos": len(atlas),
                                      "rmsp_chuva_diaria": len(rmsp), "pam_sudeste": len(pam), "cemaden_rj_2026": len(cem)}})


@b.etapa
def conferir_enso(b):
    """Confere a tabela transcrita do ONI contra um Niño 3.4 calculado aqui a partir do ERSSTv5."""
    calc = dr.nino34_ersst(dr.EXTERNOS / "ersst" / "ersstv5.nc")
    oni = enso.carregar_indice(RAIZ / "dados/enso/oni_v6_cpc.csv")
    oni["mes"] = oni["ordem"] + 1                           # trimestre centrado no mês ordem + 1
    j = oni.merge(calc[["ano", "mes", "oni_calc"]], on=["ano", "mes"]).dropna()
    j = j[j["ano"].between(1975, 2018)]                     # miolo, onde a base de 30 anos centrada existe
    dif = j["valor"] - j["oni_calc"]
    pior = j.assign(dif=dif).reindex(dif.abs().sort_values(ascending=False).index).head(5)
    j.assign(dif=dif).to_csv(b.saida / "enso_transcrito_vs_ersstv5.csv", index=False)
    b.parte("conferir_enso", {
        "periodo": [int(j["ano"].min()), int(j["ano"].max())], "n_trimestres": int(len(j)),
        "correlacao": float(np.corrcoef(j["valor"], j["oni_calc"])[0, 1]),
        "dif_media": float(dif.mean()), "dif_abs_media": float(dif.abs().mean()), "dif_abs_max": float(dif.abs().max()),
        "fracao_dentro_de_0.2": float((dif.abs() <= 0.2).mean()),
        "mesma_fase": float((np.sign(np.where(j["valor"].abs() >= 0.5, j["valor"], 0))
                             == np.sign(np.where(j["oni_calc"].abs() >= 0.5, j["oni_calc"], 0))).mean()),
        "maiores_diferencas": pior[["ano", "trimestre", "valor", "oni_calc", "dif"]].round(2).to_dict(orient="records"),
        "nota": "A tabela transcrita é o ONI em ERSSTv6; o cálculo usa ERSSTv5 em grade de 2 graus. "
                "Diferenças de até cerca de 0,2 são esperadas; uma célula transcrita errada apareceria como diferença isolada grande."})


@b.etapa
def conferir_pam(b):
    """Confere a consolidação da PAM contra uma exportação independente da tabela 5457 do SIDRA."""
    b.parte("conferir_pam", dr.conferir_pam_contra_sidra(dr.ler("pam_sudeste")))


@b.etapa
def inventario(b):
    """Resume o que há de dado real: período, cobertura e lacunas de cada tabela."""
    atlas = dr.ler("atlas_sudeste_eventos", parse_dates=["data_evento"])
    rmsp = dr.ler("rmsp_chuva_diaria", parse_dates=["data"])
    pam = dr.ler("pam_sudeste")
    cem = dr.ler("cemaden_rj_2026", parse_dates=["data"])
    mun = dr.ler("municipios_sudeste")
    chuva = atlas[atlas["grupo"] != "outros"]
    linhas = [
        ("ENSO (ONI, RONI)", "NOAA/CPC", "1950 a 2026", "trimestres móveis", "transcrito; conferido contra ERSSTv5"),
        ("Desastres, Sudeste", "Atlas Digital (derivado)", f"{atlas['ano'].min()} a {atlas['ano'].max()}",
         f"{len(atlas)} registros; {len(chuva)} ligados a chuva; {int((chuva['prejuizo'] > 0).sum())} com prejuízo informado",
         "sem danos materiais; valor informado em minoria dos registros"),
        ("Chuva diária, RMSP", "CHIRPS (derivado)", f"{rmsp['data'].min().date()} a {rmsp['data'].max().date()}",
         f"{len(rmsp)} dias; média e máximo entre 39 municípios", "série regional, não por município"),
        ("Rendimento agrícola, Sudeste", "PAM/IBGE (derivado)", f"{pam['ano'].min()} a {pam['ano'].max()}",
         f"{pam['cod_ibge'].nunique()} municípios; " + ", ".join(sorted(pam['cultura'].unique())), "sem café, cana e laranja"),
        ("Chuva diária, estações do RJ", "CEMADEN (derivado)", f"{cem['data'].min().date()} a {cem['data'].max().date()}",
         f"{cem['estacao'].nunique()} estações em {cem['municipio'].nunique()} municípios", "um único ano"),
        ("Municípios do Sudeste", "IBGE (derivado)", "", f"{len(mun)} municípios com coordenadas da sede", "fonte não oficial"),
    ]
    inv = pd.DataFrame(linhas, columns=["tabela", "origem", "periodo", "conteudo", "limite"])
    inv.to_csv(b.saida / "inventario.csv", index=False)
    por_uf = (chuva.groupby(["uf", "tipo"]).agg(registros=("protocolo", "size"), com_valor=("prejuizo", lambda s: int((s > 0).sum())),
                                                 prejuizo_bi=("prejuizo", lambda s: s.sum() / 1e9)).round(2).reset_index())
    por_uf.to_csv(b.saida / "atlas_chuva_por_uf_tipo.csv", index=False)
    partes = b.partes()
    out = {"inventario": inv.to_dict(orient="records"), **partes.get("padronizar", {}),
           "conferencia_enso": partes.get("conferir_enso"), "conferencia_pam": partes.get("conferir_pam"),
           "atlas_rj_chuva": por_uf[por_uf["uf"] == "RJ"].to_dict(orient="records"),
           "ainda_sem_dado_real": ["chuva por município ou em grade fora da RMSP", "inventário pontual de deslizamentos",
                                   "sensores de sucção ou umidade em encosta", "população e PIB municipal (exposição)",
                                   "café, cana e laranja"]}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))
    print(inv.to_string(index=False))


if __name__ == "__main__":
    b.executar()
