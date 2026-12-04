# Dados: onde obter e em que formato entregar ao pipeline

Só `enso/` vem preenchido. O restante precisa ser baixado por você; os scripts de simulação
mostram exatamente as colunas que cada modelo espera, de modo que trocar o dado sintético
pelo real é substituir a chamada a `climarisco.sintetico` pela leitura do arquivo.

## Dados reais já ligados (script 10)

`python scripts/10_dados_reais.py` grava em `dados/processados/` as tabelas abaixo, a partir de derivados
abertos fixados por commit (ver `dados/procedencia.json`). Para usar o arquivo oficial, grave a mesma
tabela, com as mesmas colunas, nessa pasta (ou aponte `CLIMARISCO_DADOS` para outra) e rode os scripts
12, 14 e 15 com `--forcar`.

| Tabela | Colunas | Usada por |
| --- | --- | --- |
| `atlas_sudeste_eventos.csv` | `protocolo, cod_ibge, uf, data_evento, ano, ano_hidro, tipo, grupo, afetados, mortes, desabrigados, desalojados, prej_publico, prej_privado, prejuizo`; com o arquivo oficial do Atlas, também `status, data_registro, feridos, desaparecidos, casas_danificadas, casas_destruidas, dm_habitacao, dm_saude, dm_ensino, dm_infraestrutura, danos_materiais, perda_total` (vazias com o derivado) **Moeda:** com o arquivo oficial, os valores são os originais, a preços do ano do registro (aba de valores originais da planilha do Atlas); `perda_total_corrigida_atlas` traz a correção do Atlas pelo IGP-DI para dezembro de 2025. | 15, 16 |
| `rmsp_chuva_diaria.csv` | `data, chuva_media, chuva_max, media_2d ... max_30d, evento, n_mun_evento` | 12, 14 |
| `pam_sudeste.csv` | `cod_ibge, uf, ano, cultura, area_plantada_ha, producao_ton, rendimento_kg_ha` | 15 |
| `cemaden_rj_2026.csv` | `estacao, nome, municipio, lat, lon, data, chuva, suspeita` | ainda não usada |
| `municipios_sudeste.csv` | `cod_ibge, nome, uf, lat, lon` | 15 |
| `chirps3_rnl_rj_media.csv`, `chirps3_rnl_rj_max.csv` | `data` e uma coluna por código IBGE dos 92 municípios do RJ: média das células do município e máximo entre elas, mm por dia (UTC), 1981 em diante. Gravadas pelo script 11, de fonte oficial | ainda não usada pelos modelos |
| `rj_exposicao_municipio.csv` | `cod_ibge, ano, populacao, pop_origem, pop_estimada_ibge, pib_mil_correntes, pib_mil_base, pib_per_capita_base` (1991 em diante; PIB de 2002 em diante). Gravada pelo script 16, de fonte oficial | 16 |
| `ipca_anual.csv` | `ano, indice, fator_para_base, ano_base` (1995 em diante) | 16 |
| `calibracao_extremos.json`, `calibracao_perdas.json` | parâmetros estimados nos scripts 12 e 15 | 02 e 05 com `--calibrado` |

## Antes de baixar: `python scripts/98_monitor_fontes.py`

O monitor sonda todas as fontes externas e imprime uma tabela por categoria. Ele não substitui o
script 10: no modo completo chama as mesmas funções (`dados_reais.obter`, `processar_*`) e compartilha
o cache de `dados/externos/`, de modo que rodar o monitor adianta o trabalho do script 10 e vice-versa.
O que ele **não** compartilha é `dados/processados/`: as tabelas que ele reprocessa vão para um
rascunho em `cache/monitor/`, para que monitorar nunca sobrescreva o arquivo oficial que você
tenha colocado ali (ou em `CLIMARISCO_DADOS`). Gravar a tabela padronizada é tarefa do script 10.

| Categoria | Sondas | Falha derruba o código de saída? |
| --- | --- | --- |
| `ambiente` | pacotes instalados contra `requirements.txt` | não |
| `implementada` | os 6 repositórios de `dados_reais.FONTES`, o ERSST e as 5 tabelas padronizadas | **sim** |
| `nao_testada` | os endpoints de `climarisco/download.py`: CPC, CHIRPS, SIDRA, Copernicus CDS | **sim** |
| `oficial` | as fontes oficiais da tabela abaixo, que ainda não têm código | não |

O que cada falha quer dizer:

- **`ambiente`**: pacote ausente ou versão diferente da fixada. Não impede o monitor, mas um `xarray`
  ausente derruba a etapa `conferir_enso` do script 10, e `jax`/`numpyro` derrubam os blocos 02 a 05.
- **repositório** (`atlas`, `rmsp`, ...): se diz que *o commit fixado não existe mais*, o autor reescreveu
  o histórico; escolha outro commit, atualize `dados_reais.FONTES` e `dados/procedencia.json`. Se diz
  que *o SHA-256 difere*, o arquivo em `dados/externos/` não é o da procedência: apague a pasta do
  repositório e deixe o monitor clonar de novo.
- **`tabela:<nome>`**: os insumos estão em disco, mas `processar_*` não produz mais as colunas ou o
  número de linhas esperados (os mínimos estão em `monitor.TABELAS`). Suspeite de mudança de versão
  do pandas ou de revisão na fonte, e compare `cache/monitor/processados/` com
  `saidas/real/dados/resumo.json`. Esta sonda só existe no modo completo.
- **`nao_testada`**: o endpoint mudou. Corrija a constante correspondente em `climarisco/download.py`
  (`ONI_URL`, `CHIRPS_URL`, `SIDRA_URL`, `CDS_API`), que é o que o monitor sonda.
- **`cds_era5land`**: sem `~/.cdsapirc` nem `CDSAPI_KEY` a sonda falha com a instrução de como criar a
  credencial. É a única falha esperada em instalação nova.
- **`oficial`**: só um GET na raiz. Prova que o servidor web responde, não que o dado continua
  publicado no formato esperado; por isso nunca derruba o código de saída.

Duas fontes grandes não são baixadas em nenhum modo: o CHIRPS vai por `Range: bytes=0-1023` (1,3 GB
por ano) e o ERA5-Land só tem a credencial conferida, porque um pedido entra numa fila de horas
(`--cds-pedido` submete um pedido mínimo, se você quiser a prova de ponta a ponta).

## Onde o dado real entra no código

Cada script tem etapas de dados separadas das de ajuste. Para usar dado real, reescreva só a
etapa de dados para gravar em `cache/<bloco>/` os mesmos arquivos que a versão sintética grava;
as etapas seguintes não mudam.

| Script | Etapa a trocar | Arquivo que ela grava no cache | Conteúdo |
| --- | --- | --- | --- |
| 02 | `dados_gev` | `gev_dados.npz` | `y` (estações x anos), `x` (índice ENSO por ano), `elev` |
| 02 | `dados_nhmm` | `nhmm_dados.npz` | `y` (temporadas x dias x estações), `x` (índice por temporada) |
| 03 | `inverso_dados` | `sensores.npz` | `z`, `t`, `psi` das leituras de campo |
| 04 | `painel` | `painel_bruto.pkl` | tabela célula x evento com as colunas de `sintetico.encostas` |
| 05 | `dados_desastres` | `desastres_painel.csv`, `desastres_eventos.csv` | painel município x ano; um registro por desastre |
| 05 | `dados_safras` | `safras_painel.csv` | `mun, uf, ano, spi, enso, log_prod` |

Com dado real não há "verdade": as etapas de avaliação que comparam com os parâmetros geradores
(`gev_avaliacao`, `nhmm_avaliacao`, a parte de recuperação de `desastres_ajuste` e `safras_efeitos`)
precisam virar verificação preditiva. Esses blocos de leitura ainda não estão escritos.

## enso/ (incluído)

- `oni_v6_cpc.csv`: ONI (ERSSTv6), NOAA/CPC, 1950 a ASO 2026.
- `roni_v5_cpc.csv`: RONI, NOAA/CPC, 1950 a AMJ 2026 (a página v5 parou de ser atualizada; há uma v6).

As duas tabelas foram transcritas das páginas do CPC por consulta web em 25/11/2026.
Antes de submeter, rode `python -m climarisco.download enso` e confira valor a valor.

## Artigo 1 (extremos)

| Arquivo esperado | Conteúdo | Fonte |
| --- | --- | --- |
| `chuva/maximos_sazonais.csv` | colunas `estacao, ano, rx1day` (máximo diário da estação chuvosa out-mar), mais `lat, lon, elev` | BR-DWGD, CHIRPS ou estações INMET/ANA |
| `chuva/diaria_multissitio.nc` | chuva diária `(temporada, dia, estacao)` | idem |
| `chuva/mensal.csv` | `ponto, ano, mes, chuva_mm` para o SPI | idem |

Modelos: `extremos.ajustar_gev(y, x, elev)` com `y` de forma (estações, anos);
`extremos.ajustar_nhmm(y, x)` com `y` de forma (temporadas, dias, estações).

## Artigo 2 (deslizamentos)

| Arquivo esperado | Conteúdo | Fonte |
| --- | --- | --- |
| `desliz/inventario.csv` | `id, data_hora, lat, lon, tipologia, volume` | GEO-Rio, Defesa Civil de Petrópolis, DRM-RJ, SGB/CPRM |
| `desliz/chuva_15min.parquet` | `estacao, data_hora, chuva_mm` | Alerta Rio, CEMADEN |
| `desliz/terreno.tif` | declividade, curvatura, área de contribuição, espessura de solo estimada, litologia, uso | Copernicus DEM, ALOS PALSAR, MapBiomas, SGB |
| `desliz/sensores.csv` | `sitio, prof_m, data_hora, psi_m` ou umidade | estações geotécnicas do CEMADEN, campanhas próprias |

O painel de treino é célula x evento com as colunas de `sintetico.encostas`
(`declividade, espessura, curvatura, litologia, urbano, intensidade, duracao, total, antecedente, desliza, bloco, ano`).
A amostragem de não ocorrências precisa de regra explícita (mesma data, células fora do raio do evento, por exemplo).

## Artigo 3 (perdas)

| Arquivo esperado | Conteúdo | Fonte |
| --- | --- | --- |
| `perdas/eventos.csv` | `mun, ano, perda` (R$ deflacionados, um registro por desastre) | Atlas Digital de Desastres, S2iD |
| `perdas/painel.csv` | `mun, ano, n, chuva, enso, expo` | contagem do Atlas; extremo local do Artigo 1; IBGE |
| `pam/painel.csv` | `mun, uf, ano, spi, enso, log_prod` | PAM/IBGE (SIDRA), SPI do Artigo 1 |

Deflacione pelo IPCA para um ano-base único e documente o tratamento de registros sem valor.

## Relevo, imagens e solo de Nova Friburgo (para o inventário de cicatrizes de 2011)

| Pasta | Conteúdo | Origem | Como refazer |
|---|---|---|---|
| `relevo/dem_nova_friburgo.npz` | Elevação a 30 m (Copernicus GLO-30), 1188 x 1980 células | Bucket público `copernicus-dem-30m` (ESA) | `download.dem_copernicus()` |
| `landsat/LT05_*_nova_friburgo.npz` | Seis cenas Landsat 5 TM (Coleção 2, Nível 2, 30 m), seis bandas e máscara de qualidade, recortadas na caixa do município | Planetary Computer, acesso anônimo | `download.landsat_recorte(cena)` para cada cena de `download.CENAS_2011` |
| `solo/nova_friburgo_literatura.csv` | Resistência, condutividade, espessura e contagens de cicatrizes publicadas, com fonte por linha | Quatro publicações (cópias em `externos/literatura_solo/`) | Leitura manual; ver `solo/LEIAME.md` |

Cenas: órbita 216/075 (leste e centro, cerca de 60% da caixa) em 04/09/2010, 11/02/2011 e 07/09/2011; órbita
217/075 (oeste e centro) em 26/08/2010, 09/05/2011 e 13/08/2011. As duas se sobrepõem no centro do município.
Refletância = número digital x 0,0000275 - 0,2. A cena de 04/09/2010 tem uma linha de varredura com defeito.
