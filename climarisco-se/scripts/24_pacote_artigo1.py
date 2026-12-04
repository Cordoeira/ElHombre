"""Reúne em uma única pasta todos os resultados que o artigo 1 (dia da chuva) usa.

Copia as saídas dos blocos dos experimentos E1 a E8 de `saidas/` para `artigo/1_dia_da_chuva/resultados/`,
mantendo a separação `real/` e `simulacao/`, e escreve ali:

  LEIAME.md     o que é cada pasta, que script a produz, que figuras e tabelas do artigo saem dela e quanto
                tempo cada etapa levou;
  sha256.txt    a soma de cada arquivo copiado (confere com `sha256sum -c sha256.txt` dentro da pasta);
  procedencia.json   cópia de `dados/procedencia.json` (origem e soma dos dados de entrada).

Não refaz nenhuma conta: só copia. A pasta de destino é apagada e recriada a cada execução, de modo que nunca
mistura resultados de rodadas diferentes. O script falha se alguma figura citada no `main.tex` não estiver no
pacote.

Uso:    python scripts/24_pacote_artigo1.py
"""
import hashlib
import json
import re
import shutil
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ARTIGO = RAIZ.parent / "artigo" / "1_dia_da_chuva"
DESTINO = ARTIGO / "resultados"

# (pasta em saidas/, script, experimentos, o que o artigo tira dali)
BLOCOS = [
    ("real/chuva_rj_rnl", "11_chuva_rj.py --versao rnl", "E1, E2",
     "CHIRPS v3 rnl por município; comparação com os pluviômetros do CEMADEN em 1 dia, 5 dias e 1 mês"),
    ("real/chuva_rj_sat", "11_chuva_rj.py --versao sat", "E1, E2",
     "o mesmo para a versão sat"),
    ("real/chuva_rj_comparacao", "13_chuva_rj_comparacao.py", "E1",
     "rnl contra sat com o total fixo; resolução efetiva (Tabela `tab:rnlsat`, figura da resolução efetiva)"),
    ("real/inferencia_acelerada", "19_inferencia_acelerada.py", "E3",
     "calibração do modelo de encosta contra o registro de desastres (figura da posteriori); a comparação "
     "entre motores é do artigo de métodos e vem junto por ser do mesmo bloco"),
    ("simulacao/reparticao_chuva", "09_reparticao_chuva.py", "E4",
     "resposta do modelo calibrado à repartição diária (Tabela `tab:reparticao`, figura do fator de segurança)"),
    ("real/cicatrizes_2011", "20_cicatrizes_2011.py", "E5",
     "inventário de cicatrizes por Landsat em Nova Friburgo (Tabela `tab:cicatrizes`, mapa e controle)"),
    ("real/validacao_espacial_2011", "21_validacao_espacial_2011.py", "E6",
     "chuva e modelo contra as cicatrizes (Tabela `tab:espacial`, figuras da chuva, dos controles e da espessura)"),
    ("real/evento_serrana_2011", "22_eventos_cicatrizes.py --evento serrana_2011", "E7",
     "Nova Friburgo, Teresópolis e Petrópolis, com o inventário publicado (Tabela `tab:regiao`)"),
    ("real/evento_niteroi_2010", "22_eventos_cicatrizes.py --evento niteroi_2010", "E7",
     "Niterói e Rio de Janeiro, abril de 2010"),
    ("real/evento_paraty_2022", "22_eventos_cicatrizes.py --evento paraty_2022", "E7",
     "Paraty e Angra dos Reis, abril de 2022"),
    ("real/eventos_log", "22_eventos_cicatrizes.py", "E7", "registro das execuções dos três eventos"),
    ("real/validacao_temporal", "23_validacao_temporal.py", "E8",
     "chuva de cada versão em torno da data dos desastres registrados (Tabela `tab:temporal`, figura)"),
]

# registros de rodadas anteriores (outras prioris), que não correspondem aos números atuais
FORA = {"execucao.log", "execucao_longa.log", "execucao_prioris_medidas.log",
        "execucao_grade.log", "execucao_solo_calibrado.log"}


def soma(caminho):
    h = hashlib.sha256()
    with open(caminho, "rb") as f:
        for pedaco in iter(lambda: f.read(1 << 20), b""):
            h.update(pedaco)
    return h.hexdigest()


def main():
    if DESTINO.exists():
        shutil.rmtree(DESTINO)
    DESTINO.mkdir(parents=True)

    linhas, etapas = [], []
    for pasta, script, exps, descricao in BLOCOS:
        origem = RAIZ / "saidas" / pasta
        if not origem.is_dir():
            raise SystemExit(f"falta a saída {origem}: rode scripts/{script}")
        arquivos = sorted(p for p in origem.iterdir() if p.is_file() and p.name not in FORA)
        (DESTINO / pasta).mkdir(parents=True)
        for p in arquivos:
            shutil.copy2(p, DESTINO / pasta / p.name)
        tamanho = sum(p.stat().st_size for p in arquivos)
        recente = max(p.stat().st_mtime for p in arquivos)
        linhas.append(f"| `{pasta}/` | {exps} | `scripts/{script}` | {descricao} | {len(arquivos)} | "
                      f"{tamanho / 1e6:.1f} | {time.strftime('%d/%m/%Y', time.localtime(recente))} |")
        tempos = origem / "tempos.json"
        if tempos.exists():
            t = json.loads(tempos.read_text())
            if isinstance(t, dict) and all(isinstance(v, (int, float)) for v in t.values()):
                etapas.append(f"| `{pasta}` | " + ", ".join(f"{k} {v:.0f}" for k, v in t.items())
                              + f" | {sum(t.values()):.0f} |")

    shutil.copy2(RAIZ / "dados" / "procedencia.json", DESTINO / "procedencia.json")

    # toda figura do artigo tem de estar no pacote
    tex = (ARTIGO / "main.tex").read_text()
    figuras = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    faltam = [f for f in figuras if not (DESTINO / f).exists()]
    if faltam:
        raise SystemExit("figuras do main.tex fora do pacote: " + ", ".join(faltam))

    leia = f"""# Resultados do artigo 1 (dia da chuva)

Tudo o que o artigo usa: figuras, tabelas em CSV, o `resumo.json` de cada experimento (de onde saem os
números do texto), os tempos de cada etapa e os registros de execução. O `main.tex` lê as figuras desta
pasta (`\\graphicspath{{{{resultados/}}}}`), de modo que `artigo/1_dia_da_chuva/` compila sozinha, junto com
`artigo/referencias.bib`.

Esta pasta é uma **cópia** gerada por `climarisco-se/scripts/24_pacote_artigo1.py` a partir de
`climarisco-se/saidas/`. Não edite aqui: refaça o bloco e rode o script de novo. Gerada em
{time.strftime('%d/%m/%Y %H:%M')}.

`real/` é dado observado. `simulacao/` é experimento numérico (E4: chuva e modelo reais, repartições
sorteadas); as figuras de lá levam carimbo.

| Pasta | Experimento | Produzida por | O que o artigo tira dali | Arquivos | MB | Arquivo mais recente |
|---|---|---|---|---|---|---|
{chr(10).join(linhas)}

`procedencia.json`: origem, versão e soma SHA-256 dos dados de entrada (os dados em si não vão para o
repositório; os scripts os baixam das fontes abertas).

`sha256.txt`: soma de cada arquivo desta pasta. Para conferir: `sha256sum -c sha256.txt`.

## Figuras citadas no artigo

{chr(10).join(f"- `{f}`" for f in figuras)}

## Tempo de cada etapa (segundos)

Tempo de relógio em computador de mesa com 12 núcleos. No bloco `inferencia_acelerada`, a etapa `puro` já
desconta 5.318 s em que a máquina esteve suspensa (anotado no `resumo.json` do bloco).

| Bloco | Etapas | Total |
|---|---|---|
{chr(10).join(etapas)}

## Para refazer

Dentro de `climarisco-se/`, um bloco por vez: `python scripts/<script>` (use `--listar` para ver as etapas e
`--a-partir-de <etapa>` depois de mudar o código, porque o cache não percebe mudança de código). Em seguida,
`python scripts/24_pacote_artigo1.py` e `latexmk -pdf main.tex` em `artigo/1_dia_da_chuva/`.
"""
    (DESTINO / "LEIAME.md").write_text(leia)

    todos = sorted(p for p in DESTINO.rglob("*") if p.is_file())
    (DESTINO / "sha256.txt").write_text(
        "".join(f"{soma(p)}  {p.relative_to(DESTINO).as_posix()}\n" for p in todos))
    total = sum(p.stat().st_size for p in todos) / 1e6
    print(f"{len(todos)} arquivos, {total:.1f} MB em {DESTINO}")


if __name__ == "__main__":
    main()
