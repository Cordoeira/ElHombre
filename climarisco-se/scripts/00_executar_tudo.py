"""Roda todos os blocos em sequência, um processo por bloco, e imprime os tempos por etapa.

Uso: python scripts/00_executar_tudo.py [--forcar] [--listar] [--sem-dados-reais]
--sem-dados-reais pula a obtenção das bases abertas (precisa de acesso ao GitHub), as análises reais e as
simulações calibradas nelas.
Os argumentos são repassados a cada script. Um bloco por vez: os modelos já usam todos os
núcleos, e dois blocos em paralelo disputam CPU (o LightGBM em especial fica muito mais lento).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
# (script, argumentos extras). Ordem: ENSO; dados reais e análises reais; calibração -> simulações.
SCRIPTS = [("01_enso_markov.py", []), ("10_dados_reais.py", []), ("11_chuva_rj.py", []), ("11_chuva_rj.py", ["--produto", "sat"]),
           ("13_chuva_rj_comparacao.py", []), ("12_extremos_real.py", []),
           ("14_alagamentos_real.py", []), ("15_perdas_real.py", []), ("16_exposicao_rj.py", []),
           ("17_perdas_exposicao.py", []), ("18_perdas_cauda.py", []), ("19_inferencia_acelerada.py", []), ("20_cicatrizes_2011.py", []), ("21_validacao_espacial_2011.py", []),
           ("22_eventos_cicatrizes.py", ["--evento", "serrana_2011"]), ("22_eventos_cicatrizes.py", ["--evento", "niteroi_2010"]),
           ("22_eventos_cicatrizes.py", ["--evento", "paraty_2022"]), ("23_validacao_temporal.py", []),
           ("07_treino_redes.py", []), ("08_otimizadores.py", []), ("09_reparticao_chuva.py", []),
           ("02_extremos_simulacao.py", []), ("02_extremos_simulacao.py", ["--calibrado"]),
           ("03_pinn_richards.py", []), ("04_deslizamentos_ml.py", []),
           ("05_perdas_simulacao.py", []), ("05_perdas_simulacao.py", ["--calibrado"])]

if __name__ == "__main__":
    t0 = time.monotonic()
    so_sinteticos = "--sem-dados-reais" in sys.argv
    repassar = [a for a in sys.argv[1:] if a != "--sem-dados-reais"]
    for s, extra in SCRIPTS:
        if so_sinteticos and (s[:2] in ("07", "08", "09", "10", "11", "12", "13", "14", "15", "16", "17", "18", "19") or "--calibrado" in extra):
            continue
        r = subprocess.run([sys.executable, str(RAIZ / "scripts" / s), *extra, *repassar])
        if r.returncode != 0:
            raise SystemExit(f"{s} falhou (código {r.returncode})")
    if "--listar" not in sys.argv:
        print(f"\nTempo desta chamada: {time.monotonic() - t0:.0f} s\nTempo por etapa (inclui o que veio do cache):")
        for arq in sorted(RAIZ.glob("saidas/*/*/tempos.json")):
            tempos = json.loads(arq.read_text())
            print(f"  {arq.parent.name:14s} {sum(tempos.values()):7.1f} s   " +
                  ", ".join(f"{k} {v}" for k, v in tempos.items() if v >= 1))
