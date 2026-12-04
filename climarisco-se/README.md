# climarisco-se

Pipeline para três artigos sobre riscos climáticos no Rio de Janeiro e no Sudeste do Brasil,
com o ENSO como forçante comum.

| Script | Artigo | Dados | O que faz |
| --- | --- | --- | --- |
| `scripts/01_enso_markov.py` | camada comum | **reais** (ONI e RONI, NOAA/CPC) | Cadeia de Markov bayesiana das fases do ENSO: matrizes homogênea e periódica, fatores de Bayes entre estruturas, validação fora da amostra, previsão a partir do estado atual |
| `scripts/02_extremos_simulacao.py` | 1 | sintéticos | GEV hierárquica com covariável ENSO, HMM não homogêneo de chuva diária, SPI e cadeia de classes de seca: recuperação de parâmetros |
| `scripts/03_pinn_richards.py` | 2 | experimento numérico | PINN da equação de Richards 1D contra volumes finitos; problema inverso (Ks), com controle sem ruído; fator de segurança |
| `scripts/04_deslizamentos_ml.py` | 2 | sintéticos | Limiar I-D, modelo físico regional, regressão logística, gradient boosting e híbrido, sob cinco esquemas de validação |
| `scripts/05_perdas_simulacao.py` | 3 | sintéticos | Frequência e severidade hierárquicas de perdas por desastre, perda anual esperada e curvas de excedência por fase do ENSO; painel bayesiano de produtividade agrícola |
| `scripts/07_treino_redes.py` | 2 | experimento numérico, chuva real | Treino passo a passo de três redes com a chuva de Nova Friburgo de janeiro de 2011: rede neural só de dados, PINN e PINN com dados; erro contra a referência a cada registro, figuras das etapas e animação do treino |
| `scripts/08_otimizadores.py` | 2 | experimento numérico | Comparativo de otimizadores da PINN (Adam + L-BFGS, Adam, SOAP, SOAP + L-BFGS, Levenberg-Marquardt) em seis cenários de solo e chuva, três sementes |
| `scripts/09_reparticao_chuva.py` | 1 e 2 | experimento numérico, chuva real | O dia da chuva como incerteza: totais de pêntada mantidos e repartição diária sorteada; distribuição do fator de segurança, decomposição da variância contra o solo e modelo substituto do solucionador |
| `scripts/10_dados_reais.py` | todos | **reais** (derivados abertos) | Obtém, confere e padroniza Atlas de Desastres, PAM, chuva CHIRPS da RMSP, pluviômetros do CEMADEN no RJ e municípios; confere o ONI contra o ERSSTv5 e a PAM contra o SIDRA |
| `scripts/11_chuva_rj.py` | todos | **reais** (oficiais: CHIRPS v3, IBGE) | Chuva diária 1981-2026 nos 92 municípios do RJ: baixa só o bloco da grade que cobre o estado, agrega na malha municipal, confere contra os pluviômetros do CEMADEN; série e extremos de Nova Friburgo |
| `scripts/13_chuva_rj_comparacao.py` | todos | **reais** | Compara as fontes de chuva do RJ: resolução nominal de cada uma, resolução efetiva (correlação por distância na grade `rnl`, na grade `sat` e entre pluviômetros), extremos e dias de chuva por município nos dois produtos, concordância com os postos e Nova Friburgo em janeiro de 2011; mapas do estado com o município em destaque |
| `scripts/12_extremos_real.py` | 1 | **reais** | RMSP 1991-2025: GEV dos máximos anuais com ENSO, NHMM da chuva diária com verificação preditiva, SPI-3 e cadeia de seca por fase |
| `scripts/14_alagamentos_real.py` | 2 | **reais** | RMSP: dias com desastre hidrológico registrado; validação aleatória, por ano e temporal |
| `scripts/15_perdas_real.py` | 3 | **reais** | RJ: frequência e severidade dos registros ligados a chuva com efeitos de ano e de regime de notificação; Sudeste: ENSO e rendimento de milho, feijão e soja |
| `scripts/16_exposicao_rj.py` | 3 | **reais** (oficiais: IBGE) | RJ: população (censos e estimativas), PIB municipal e IPCA pelo SIDRA; prejuízos do Atlas por habitante e como fração do PIB, em duas leituras (como informado e deflacionado), com conferência de qual moeda os dados sugerem; mapas e série de Nova Friburgo |
| `scripts/17_perdas_exposicao.py` | 3 | **reais** (oficiais) | RJ: frequência e severidade com população, perda total (danos materiais + prejuízos) e erro t de Student; efeito do ENSO, posição de Nova Friburgo e verificação preditiva |
| `scripts/18_perdas_cauda.py` | 3 | **reais** (oficiais) | RJ: cauda das perdas por excedentes acima de limiar (distribuição generalizada de Pareto), estabilidade da forma com o limiar, verificação contra o maior registro, curva de excedência da perda anual e período de retorno do evento de 2011 em Nova Friburgo |
| `scripts/19_inferencia_acelerada.py` | 2 | **reais** (pluviômetro do BR-DWGD e Atlas) | Nova Friburgo: calibração bayesiana do modelo de encosta (Richards + talude infinito) contra os desastres registrados, por três motores: solucionador puro (Metropolis), rede neural substituta (NUTS) e PINN paramétrica (NUTS); compara posterioris e custo |
| `scripts/20_cicatrizes_2011.py` | 2 | **reais** (Landsat 5 e relevo Copernicus) | Nova Friburgo: inventário de cicatrizes de janeiro de 2011 por queda de NDVI e declividade, com par de controle 2008-2010 |
| `scripts/21_validacao_espacial_2011.py` | 2 | **reais** (quatro produtos de chuva, relevo, inventário do script 20) | Nova Friburgo, janeiro de 2011: probabilidade de ruptura por célula de 30 m contra as cicatrizes mapeadas; AUC por preditor com reamostragem de blocos |
| `scripts/22_eventos_cicatrizes.py --evento <chave>` | 2 | **reais** (Landsat, relevo, quatro produtos de chuva; inventário publicado de 2011) | Região Serrana 2011, Niterói/Rio 2010 e Paraty/Angra 2022: cicatrizes com par de controle, AUC da chuva por produto com controles de latitude, longitude e placebo; comparação com o inventário de Marc et al. (2018) |
| `scripts/23_validacao_temporal.py` | 2 | **reais** (Atlas de Desastres, CHIRPS v3 rnl e sat, BR-DWGD) | Em 1.266 registros de desastre do RJ desde 1998: em que dia cada versão do CHIRPS põe o pico da chuva em relação à data do registro; diferenças pareadas com reamostragem por data |
| `scripts/00_executar_tudo.py` | | | Roda tudo em sequência e imprime o tempo por etapa |
| `scripts/98_monitor_fontes.py` | | | Testa as conexões com as fontes de dados reais: alcançáveis, íntegras e no formato esperado |
| `scripts/99_testes_rapidos.py` | | | Verificações numéricas rápidas dos módulos |

## Dados reais

`scripts/10_dados_reais.py` clona, em commits fixados e conferidos por SHA-256, repositórios públicos que
publicam derivados das bases oficiais, e grava tabelas padronizadas em `dados/processados/`. A procedência
de cada arquivo fica em `dados/procedencia.json`. São derivados de terceiros: servem para desenvolver e
para resultados preliminares; para o artigo, troque pelos arquivos oficiais (basta gravar as mesmas tabelas
em `dados/processados/` ou apontar `CLIMARISCO_DADOS` para outra pasta). Os repositórios clonados e as
tabelas padronizadas não vão no pacote; o script os refaz em menos de um minuto, com acesso ao GitHub.

`--calibrado` nos scripts 02 e 05 faz os geradores sintéticos usarem os parâmetros estimados nos dados
reais (scripts 12 e 15). O estudo de simulação passa a responder se, com efeitos do tamanho observado,
o desenho amostral os detecta.

A chuva do RJ (`scripts/11_chuva_rj.py`) é a exceção: vem direto da fonte oficial, o CHIRPS v3 do CHC, e
da malha municipal do IBGE. O CHIRPS diário é o total de cinco dias repartido entre os dias pelo ERA5
(`--produto rnl`, 1981 em diante) ou pelo IMERG (`--produto sat`, 1998 em diante): extremos de um dia saem
atenuados, e as métricas de cinco dias são as confiáveis. O dia do arquivo é o dia UTC.

A exposição municipal do RJ (`scripts/16_exposicao_rj.py`) também é oficial: população, PIB e IPCA do
IBGE. Os modelos de perdas (script 15) ainda não a usam como covariável.

Ainda sem dado real: inventário pontual de deslizamentos, sensores em encosta e café, cana e laranja.
O Atlas de Desastres também vem do arquivo oficial (`download.atlas()`, conferido por SHA-256), que
`scripts/10_dados_reais.py` baixa e usa quando o servidor do MIDR responde; senão o pipeline segue com
o derivado de terceiro. Na v1.1 os dois coincidem registro a registro nas 15 colunas comuns; só o
oficial traz os danos materiais (moradias, saúde, ensino, infraestrutura), usados no script 16. Os scripts 12 e 14 ainda usam a série regional da RMSP.

### Monitor das fontes

`python scripts/98_monitor_fontes.py` diz, numa tabela, quais fontes estão alcançáveis, íntegras e no
formato esperado, e sai 1 se alguma que o pipeline usa falhar. Rode antes de `10_dados_reais.py` e
depois de qualquer erro de dados; as quatro categorias e o que cada falha significa estão em
`dados/LEIAME_dados.md`. As URLs sondadas são as constantes de `climarisco/download.py`, de modo que o
monitor serve de teste de regressão daquele módulo. Monitorar é só leitura: as tabelas que ele
reprocessa vão para um rascunho em `cache/monitor/`, nunca para `dados/processados/`.

```bash
python scripts/98_monitor_fontes.py --rapido       # ~3 s, sem baixar nada
python scripts/98_monitor_fontes.py               # completo: clona, confere SHA-256 e processa as tabelas
python scripts/98_monitor_fontes.py --so atlas,chirps --json /tmp/estado.json
```

## O que é resultado e o que não é

- `saidas/real/`: resultados empíricos: ENSO, extremos e seca na RMSP, dias com desastre registrado na
  RMSP, desastres no RJ e rendimento agrícola no Sudeste. Fora o ENSO, vêm de fontes derivadas e são preliminares.
- `saidas/simulacao/`: dados sintéticos com verdade conhecida. Servem para mostrar que cada modelo
  recupera os parâmetros que geraram os dados e que o código roda de ponta a ponta. **Não descrevem
  o clima, as encostas nem a economia do Sudeste e não podem entrar no artigo como achado.** Toda
  figura dessa pasta leva o carimbo "SIMULAÇÃO".

Cada estudo de simulação aqui usa uma única réplica. Para o artigo, repita com pelo menos 200
réplicas (mude `seed`) e relate viés, erro quadrático e cobertura.

## Etapas e cache

Cada script é uma sequência de etapas pequenas. Uma etapa lê seus insumos de `cache/<bloco>/`,
grava ali o que produz e deixa um marcador; na execução seguinte ela é pulada. Refazer uma
etapa invalida as posteriores.

```bash
python scripts/02_extremos_simulacao.py --listar            # etapas e estado de cada uma
python scripts/02_extremos_simulacao.py                     # roda o que falta
python scripts/02_extremos_simulacao.py --etapas figuras    # refaz só as figuras
python scripts/02_extremos_simulacao.py --a-partir-de nhmm_ajuste
python scripts/02_extremos_simulacao.py --forcar            # ignora o cache
```

| Bloco | Etapas |
| --- | --- |
| 01 ENSO | `dados`, `ajuste`, `validacao`, `eventos_fortes`, `previsao`, `figuras`, `resumo` |
| 02 Extremos | `dados_gev`, `gev_ajuste`, `gev_avaliacao`, `dados_nhmm`, `nhmm_ajuste`, `nhmm_avaliacao`, `seca`, `figuras`, `resumo` |
| 03 PINN | `verificacao`, `referencia`, `direto_treino`, `direto_avaliacao`, `inverso_dados`, `inverso_treino`, `inverso_sem_ruido`, `figuras`, `resumo` |
| 04 Deslizamentos | `painel`, `fisica`, `val_aleatoria`, `val_blocos`, `val_temporal`, `val_extrapolacao`, `val_escassos`, `shap`, `figuras`, `resumo` |
| 05 Perdas | `dados_desastres`, `desastres_ajuste`, `desastres_agregado`, `dados_safras`, `safras_ajuste`, `safras_efeitos`, `figuras`, `resumo` |
| 07 Treino das redes | `chuva`, `referencia`, `sensores`, `treino_nn`, `treino_pinn`, `treino_hibrida`, `avaliacao`, `figuras`, `animacao`, `resumo` |
| 08 Otimizadores | `treino`, `tabela`, `figuras`, `resumo` |
| 09 Repartição da chuva | `biblioteca`, `conjunto_a`, `conjunto_b`, `analise`, `substituto`, `figuras`, `resumo` |
| 17 Perdas com exposição | `dados`, `ajuste`, `resultados`, `verificacao`, `figuras`, `resumo` |
| 18 Cauda das perdas | `dados`, `limiar`, `ajuste`, `verificacao`, `anual`, `figuras`, `resumo` |
| 19 Inferência acelerada | `dados`, `puro`, `projeto`, `rede`, `pinn`, `comparacao`, `figuras`, `resumo` |
| 10 Dados reais | `obter`, `padronizar`, `conferir_enso`, `conferir_pam`, `inventario` |
| 11 Chuva RJ | `obter`, `agregar`, `conferir`, `nova_friburgo`, `figuras`, `resumo` (um bloco por `--produto`: `chuva_rj_rnl`, `chuva_rj_sat`) |
| 13 Comparação da chuva | `tabela_resolucao`, `municipios`, `resolucao_efetiva`, `nova_friburgo`, `figuras`, `resumo` |
| 12 Extremos reais | `dados`, `gev_ajuste`, `gev_avaliacao`, `nhmm_ajuste`, `nhmm_avaliacao`, `seca`, `calibracao`, `figuras`, `resumo` |
| 14 Alagamentos reais | `dados`, `val_aleatoria`, `val_por_ano`, `val_temporal`, `figuras`, `resumo` |
| 16 Exposição RJ | `obter`, `padronizar`, `moeda`, `perdas`, `figuras`, `resumo` |
| 15 Perdas reais | `dados_desastres`, `desastres_ajuste`, `desastres_resultados`, `dados_safras`, `safras_ajuste`, `safras_resultados`, `calibracao`, `figuras`, `resumo` |

O cache não percebe mudança de código: depois de editar um modelo, use `--a-partir-de`.
As etapas `dados*`, `painel` e `inverso_dados` são o ponto de troca para dados reais: elas gravam
no cache exatamente o que as etapas seguintes consomem (ver `dados/LEIAME_dados.md`).

## Como rodar

```bash
pip install -r requirements.txt
python scripts/00_executar_tudo.py
```

Tempos medidos em 2 CPUs, com cache vazio: ENSO 2 s; extremos 2,4 min; PINN 8,7 min; deslizamentos
3 min; perdas 50 s (15 min nos cinco blocos sintéticos). Blocos reais: dados 20 s; extremos 3,2 min;
alagamentos 1,1 min; perdas 2,7 min. Simulações calibradas: mais 3,6 min. Cada `saidas/.../tempos.json` traz o tempo por etapa.

`python scripts/99_testes_rapidos.py` confere as peças numéricas em menos de um minuto (derivadas da
PINN, balanço de massa da referência, densidade da GEV, perda esperada em forma fechada contra a
simulação, evidência marginal das cadeias de Markov). Rode depois de mexer nos módulos.

## Desempenho: o que foi otimizado

- **PINN.** Derivadas por propagação de Taylor em uma passada em lote, no lugar de diferenciação
  automática aninhada ponto a ponto; condutividade de van Genuchten em forma sem cancelamento
  (`x/(1+x)`), o que permite precisão simples; laço de treino em blocos compilados; L-BFGS depois
  do Adam. A etapa `verificacao` confere as derivadas contra a diferenciação automática.
- **NUTS.** Cadeias em paralelo, uma por núcleo (`inferencia.preparar_cpus`), com R-hat e tamanho
  efetivo de amostra em todos os ajustes.
- **Perdas.** Perda anual esperada em forma fechada (sem ruído de Monte Carlo) e simulação dos
  anos em lote.
- **Deslizamentos.** LightGBM com todos os núcleos; cada esquema de validação em etapa própria.
- **ENSO.** Contagens incrementais na validação expansiva e bootstrap vetorizado.

Testado e descartado: amostragem adaptativa de pontos de colocação por resíduo na PINN
(`adaptativa=True`), que neste problema convergiu pior que o esquema fixo.

## Cuidados de execução

- Rode um bloco por vez. Com mais threads que núcleos livres o LightGBM fica ordens de grandeza mais lento;
  `CLIMARISCO_N_JOBS` limita as threads.
- `CLIMARISCO_PINN_X64=1` liga precisão dupla na PINN (cerca de 2x mais lenta).
- O monitor no modo padrão clona ~230 MB em `dados/externos/` (61 MB são os arquivos lidos; o resto é a
  árvore dos repositórios). Use `--rapido` se só quiser saber se as fontes respondem.
- O CHIRPS v3 diário tem um espelho aberto no Source Cooperative (bucket S3 do Programa Mundial de
  Alimentos; `rnl` de 1981 e `sat` de 1998 em diante), com valores idênticos aos do servidor do CHC
  (conferido célula a célula). `download.chirps3(origem="auto")` usa o CHC se ele responder e o
  espelho se não; `origem="espelho"` força o espelho.
- Baixe um produto do CHIRPS v3 por vez. Com `rnl` e `sat` em paralelo (16 conexões) o servidor do CHC
  deixou de responder a esta máquina; `download.chirps3()` usa 3 conexões e grava a cada 45 dias.
- O ambiente do sistema não tem os pacotes; use um ambiente virtual (`python -m venv .venv`). O script 11
  só precisa de numpy, pandas, matplotlib e imagecodecs.
- De `climarisco/download.py`, rodaram de ponta a ponta `enso()`, `chirps3()` e `malha_municipios()`. O monitor confere o endereço e o
  formato de resposta de `chirps()` e `pam()`; `era5_land()` depende de conta no Copernicus e nunca rodou.
  `pam()` são ~200 consultas e mais de uma hora, mas grava cada fatia em `dados/pam/fatias/` e pula as
  que já existem: interromper e reexecutar não perde o que já veio.

## Estrutura

```
climarisco/
  etapas.py          orquestrador de etapas com cache
  dados_reais.py     obtenção, conferência e padronização das bases abertas; procedência
  monitor.py         sondas das fontes externas (alcance, SHA-256, formato)
  inferencia.py      NUTS em paralelo, diagnósticos, cobertura
  enso.py            cadeias de Markov bayesianas (Dirichlet-multinomial, forma fechada)
  extremos.py        GEV hierárquica e NHMM (NumPyro/NUTS), SPI
  pinn_richards.py   PINN em JAX, referência por volumes finitos, fator de segurança
  deslizamentos.py   modelos e esquemas de validação
  perdas.py          frequência-severidade e painel de safras (NumPyro/NUTS)
  sintetico.py       geradores com verdade conhecida
  download.py        acesso às bases públicas (URLs em constantes, sondadas pelo monitor)
  estilo.py          estilo das figuras (Seaborn e letras em LaTeX)
  mapas.py           mapas do RJ em matplotlib puro
  otimizadores.py    SOAP em JAX (o optax instalado não traz)
  encosta_bayes.py   modelo de deflagração e os três motores de inferência (puro, rede neural, PINN paramétrica)
dados/enso/          ONI e RONI
dados/procedencia.json   repositório, commit e SHA-256 de cada arquivo real usado
dados/externos/, dados/processados/   bases clonadas e tabelas padronizadas (não vão no pacote)
cache/               intermediários por bloco (não vai no pacote; é refeito)
saidas/              tabelas (CSV), resumos (JSON), tempos e figuras (PNG)
```
