"""Testa as conexões com as fontes de dados reais e diz quais estão alcançáveis, íntegras e no
formato esperado. Sai 1 se alguma fonte que o pipeline usa falhar.

Uso: python scripts/98_monitor_fontes.py                 # completo: baixa, confere SHA-256 e formato
     python scripts/98_monitor_fontes.py --rapido        # ~3 s, sem baixar nada
     python scripts/98_monitor_fontes.py --so atlas,sidra_pam
     python scripts/98_monitor_fontes.py --sem-oficiais --timeout 40
     python scripts/98_monitor_fontes.py --cds-pedido    # submete um pedido mínimo ao Copernicus

O modo completo reusa `dados/externos/`, a mesma pasta de `scripts/10_dados_reais.py`: a primeira
execução clona ~230 MB (a árvore inteira dos repositórios; 61 MB são os arquivos que o pipeline lê)
e adianta o trabalho daquele script. As seguintes não baixam nada, mas reconferem o SHA-256 desses
61 MB e reprocessam as cinco tabelas, num rascunho em `cache/monitor/` para não tocar em
`dados/processados/`. Medido: ~6 s com as fontes já em disco, 35 sondas (30 no modo rápido).

Fontes grandes não são baixadas em nenhum modo: CHIRPS é 1,3 GB por ano (vai por byte-range do
primeiro KB) e um pedido de ERA5-Land entra numa fila de horas (só a credencial é conferida).
"""
import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import monitor as mo  # noqa: E402

DESTINO = RAIZ / "saidas" / "real" / "monitor" / "estado.json"
OPCOES = {"--rapido", "--sem-oficiais", "--cds-pedido", "--so", "--timeout", "--json"}


def argumento(nome: str, padrao: str) -> str:
    if nome not in sys.argv:
        return padrao
    i = sys.argv.index(nome) + 1
    if i >= len(sys.argv) or sys.argv[i].startswith("--"):
        raise SystemExit(f"{nome} precisa de um valor")
    return sys.argv[i]


if __name__ == "__main__":
    # Um `--rapdio` digitado errado não pode passar batido e cair no modo completo, que baixa 230 MB.
    desconhecidas = [a for a in sys.argv[1:] if a.startswith("--") and a not in OPCOES]
    if desconhecidas:
        raise SystemExit(f"opção desconhecida: {', '.join(desconhecidas)}\n{__doc__}")
    completo = "--rapido" not in sys.argv
    ctx = mo.contexto(completo, int(argumento("--timeout", "20")), "--cds-pedido" in sys.argv)
    if not ctx.procedencia:
        print(f"aviso: {mo.PROCEDENCIA} não existe; as sondas que conferem SHA-256 vão falhar\n")

    todas = mo.sondas(ctx)
    lista = [s for s in todas if s.categoria != "oficial"] if "--sem-oficiais" in sys.argv else todas
    if "--so" in sys.argv:
        pedidas = {p.strip() for p in argumento("--so", "").split(",") if p.strip()}
        lista = [s for s in lista if s.fonte in pedidas or s.fonte.removeprefix("tabela:") in pedidas]
        if not lista:
            raise SystemExit("--so não casou com nenhuma sonda. Disponíveis: "
                             + ", ".join(s.fonte for s in todas))

    print(f"{len(lista)} sonda(s), modo {'completo' if completo else 'rápido'}"
          + (", baixando o que faltar em dados/externos/" if completo else ""))
    res = mo.executar(lista, ctx)
    print(mo.tabela(res))

    est = mo.estado(res, ctx)
    mo.gravar(est, Path(argumento("--json", str(DESTINO))))
    print(f"\n{est['ok']} ok, {len(est['falhas'])} falha(s), {len(est['avisos'])} aviso(s) informativo(s)")
    if est["falhas"]:
        print("falhou: " + ", ".join(est["falhas"]))
    if est["avisos"]:
        print("aviso em: " + ", ".join(est["avisos"]))
    # Uma sonda presa em DNS mantém o interpretador vivo no atexit do ThreadPoolExecutor, que
    # junta as threads vivas, muito depois do relatório. Esvaziar a saída e sair sem passar pelo
    # atexit é o que fecha na hora; não há nada a persistir além do JSON, já gravado.
    sys.stdout.flush()
    os._exit(1 if est["falhas"] else 0)
