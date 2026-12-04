# Resultados do artigo 1 (dia da chuva)

Tudo o que o artigo usa: figuras, tabelas em CSV, o `resumo.json` de cada experimento (de onde saem os
números do texto), os tempos de cada etapa e os registros de execução. O `main.tex` lê as figuras desta
pasta (`\graphicspath{{resultados/}}`), de modo que `artigo/1_dia_da_chuva/` compila sozinha, junto com
`artigo/referencias.bib`.

Esta pasta é uma **cópia** gerada por `climarisco-se/scripts/24_pacote_artigo1.py` a partir de
`climarisco-se/saidas/`. Não edite aqui: refaça o bloco e rode o script de novo. Gerada em
04/12/2026 09:37.

`real/` é dado observado. `simulacao/` é experimento numérico (E4: chuva e modelo reais, repartições
sorteadas); as figuras de lá levam carimbo.

| Pasta | Experimento | Produzida por | O que o artigo tira dali | Arquivos | MB | Arquivo mais recente |
|---|---|---|---|---|---|---|
| `real/chuva_rj_rnl/` | E1, E2 | `scripts/11_chuva_rj.py --versao rnl` | CHIRPS v3 rnl por município; comparação com os pluviômetros do CEMADEN em 1 dia, 5 dias e 1 mês | 7 | 1.7 | 03/12/2026 |
| `real/chuva_rj_sat/` | E1, E2 | `scripts/11_chuva_rj.py --versao sat` | o mesmo para a versão sat | 7 | 1.5 | 03/12/2026 |
| `real/chuva_rj_comparacao/` | E1 | `scripts/13_chuva_rj_comparacao.py` | rnl contra sat com o total fixo; resolução efetiva (Tabela `tab:rnlsat`, figura da resolução efetiva) | 9 | 1.1 | 03/12/2026 |
| `real/inferencia_acelerada/` | E3 | `scripts/19_inferencia_acelerada.py` | calibração do modelo de encosta contra o registro de desastres (figura da posteriori); a comparação entre motores é do artigo de métodos e vem junto por ser do mesmo bloco | 12 | 1.9 | 03/12/2026 |
| `simulacao/reparticao_chuva/` | E4 | `scripts/09_reparticao_chuva.py` | resposta do modelo calibrado à repartição diária (Tabela `tab:reparticao`, figura do fator de segurança) | 4 | 0.4 | 03/12/2026 |
| `real/cicatrizes_2011/` | E5 | `scripts/20_cicatrizes_2011.py` | inventário de cicatrizes por Landsat em Nova Friburgo (Tabela `tab:cicatrizes`, mapa e controle) | 7 | 4.8 | 02/12/2026 |
| `real/validacao_espacial_2011/` | E6 | `scripts/21_validacao_espacial_2011.py` | chuva e modelo contra as cicatrizes (Tabela `tab:espacial`, figuras da chuva, dos controles e da espessura) | 7 | 1.4 | 03/12/2026 |
| `real/evento_serrana_2011/` | E7 | `scripts/22_eventos_cicatrizes.py --evento serrana_2011` | Nova Friburgo, Teresópolis e Petrópolis, com o inventário publicado (Tabela `tab:regiao`) | 4 | 0.4 | 03/12/2026 |
| `real/evento_niteroi_2010/` | E7 | `scripts/22_eventos_cicatrizes.py --evento niteroi_2010` | Niterói e Rio de Janeiro, abril de 2010 | 4 | 0.4 | 03/12/2026 |
| `real/evento_paraty_2022/` | E7 | `scripts/22_eventos_cicatrizes.py --evento paraty_2022` | Paraty e Angra dos Reis, abril de 2022 | 4 | 0.5 | 03/12/2026 |
| `real/eventos_log/` | E7 | `scripts/22_eventos_cicatrizes.py` | registro das execuções dos três eventos | 5 | 0.0 | 03/12/2026 |
| `real/validacao_temporal/` | E8 | `scripts/23_validacao_temporal.py` | chuva de cada versão em torno da data dos desastres registrados (Tabela `tab:temporal`, figura) | 4 | 0.3 | 03/12/2026 |

`procedencia.json`: origem, versão e soma SHA-256 dos dados de entrada (os dados em si não vão para o
repositório; os scripts os baixam das fontes abertas).

`sha256.txt`: soma de cada arquivo desta pasta. Para conferir: `sha256sum -c sha256.txt`.

## Figuras citadas no artigo

- `real/chuva_rj_comparacao/resolucao_efetiva.png`
- `real/inferencia_acelerada/posteriori_rede.png`
- `simulacao/reparticao_chuva/reparticao_fs.png`
- `real/cicatrizes_2011/mapa_cicatrizes.png`
- `real/cicatrizes_2011/declividade_e_controle.png`
- `real/validacao_espacial_2011/chuva_por_produto.png`
- `real/validacao_espacial_2011/controles_geograficos.png`
- `real/validacao_espacial_2011/auc_espessura_variavel.png`
- `real/evento_serrana_2011/chuva_por_produto.png`
- `real/validacao_temporal/validacao_temporal.png`

## Tempo de cada etapa (segundos)

Tempo de relógio em computador de mesa com 12 núcleos. No bloco `inferencia_acelerada`, a etapa `puro` já
desconta 5.318 s em que a máquina esteve suspensa (anotado no `resumo.json` do bloco).

| Bloco | Etapas | Total |
|---|---|---|
| `real/chuva_rj_rnl` | obter 59, agregar 3, conferir 1, resumo 0 | 63 |
| `real/chuva_rj_sat` | obter 44, agregar 2, conferir 1, resumo 0 | 47 |
| `real/chuva_rj_comparacao` | tabela_resolucao 0, municipios 0, resolucao_efetiva 2, nova_friburgo 0, figuras 2, resumo 0 | 4 |
| `real/inferencia_acelerada` | dados 1, projeto 513, rede 6, pinn 642, puro 18187, puro_sub 3339, comparacao 0, figuras 8, resumo 0 | 22697 |
| `simulacao/reparticao_chuva` | biblioteca 1, conjunto_a 246, conjunto_b 258, grade 1934, analise 0, substituto 32, figuras 8, resumo 0 | 2478 |
| `real/cicatrizes_2011` | grade 11, relevo 3, deteccao 1, inventario 9, validacao 1, figuras 8, resumo 0 | 33 |
| `real/validacao_espacial_2011` | chuva 3, parametros 0, solucoes 226, mapa 11, validacao 348, espessura 710, figuras 4, resumo 1 | 1302 |
| `real/evento_serrana_2011` | baixar 186, grade 10, deteccao 2, chuva 3, validacao 6, resumo 0 | 207 |
| `real/evento_niteroi_2010` | baixar 104, grade 4, deteccao 0, chuva 2, validacao 2, resumo 0 | 112 |
| `real/evento_paraty_2022` | baixar 155, grade 7, deteccao 1, chuva 3, validacao 3, resumo 0 | 169 |
| `real/validacao_temporal` | registros 1, analise 57, figuras 1, resumo 0 | 59 |

## Para refazer

Dentro de `climarisco-se/`, um bloco por vez: `python scripts/<script>` (use `--listar` para ver as etapas e
`--a-partir-de <etapa>` depois de mudar o código, porque o cache não percebe mudança de código). Em seguida,
`python scripts/24_pacote_artigo1.py` e `latexmk -pdf main.tex` em `artigo/1_dia_da_chuva/`.
