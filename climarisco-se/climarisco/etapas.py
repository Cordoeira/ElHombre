"""Orquestrador mínimo de etapas com cache.

Cada script declara um `Bloco` e registra funções com `@bloco.etapa`, na ordem de execução.
Uma etapa lê o que precisa de `cache/<bloco>/`, grava ali o que produz e, se for o caso,
tabelas e figuras em `saidas/`. Etapa concluída deixa um marcador; na execução seguinte ela
é pulada. Quando uma etapa roda de novo, os marcadores das etapas posteriores são apagados,
porque dependem dela.

Linha de comando comum a todos os scripts:
    --listar              mostra as etapas e o estado de cada uma
    --etapas a,b          roda só as etapas citadas (e invalida as posteriores)
    --a-partir-de a       roda `a` e todas as seguintes
    --forcar              ignora o cache
O cache não percebe mudança de código: depois de editar um modelo, use --a-partir-de.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]


class Bloco:
    def __init__(self, nome: str, tipo: str, descricao: str = ""):
        assert tipo in ("real", "simulacao")
        self.nome, self.tipo, self.descricao = nome, tipo, descricao
        self.cache = RAIZ / "cache" / nome
        self.saida = RAIZ / "saidas" / tipo / nome
        self._etapas: list[tuple[str, callable]] = []
        self.opcoes: argparse.Namespace | None = None
        self._extra: list[tuple[tuple, dict]] = []

    # ------------------------------------------------------------ registro
    def etapa(self, func):
        self._etapas.append((func.__name__, func))
        return func

    def argumento(self, *a, **k):
        """Argumento de linha de comando específico do script (lido em `self.opcoes`)."""
        self._extra.append((a, k))

    # ------------------------------------------------------------ entrada e saída do cache
    def arq(self, nome: str) -> Path:
        return self.cache / nome

    def salvar_npz(self, nome: str, **arrays) -> None:
        np.savez_compressed(self.cache / f"{nome}.npz", **{k: np.asarray(v) for k, v in arrays.items()})

    def carregar_npz(self, nome: str) -> dict:
        with np.load(self.cache / f"{nome}.npz", allow_pickle=False) as a:
            return {k: a[k] for k in a.files}

    def salvar_json(self, nome: str, obj) -> None:
        (self.cache / f"{nome}.json").write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=_json))

    def carregar_json(self, nome: str):
        return json.loads((self.cache / f"{nome}.json").read_text())

    def partes(self) -> dict:
        """Junta os resultados parciais `parte_<etapa>.json`, na ordem das etapas."""
        out = {}
        for nome, _ in self._etapas:
            p = self.cache / f"parte_{nome}.json"
            if p.exists():
                out[nome] = json.loads(p.read_text())
        return out

    def parte(self, etapa: str, obj) -> None:
        self.salvar_json(f"parte_{etapa}", obj)

    # ------------------------------------------------------------ execução
    def _marca(self, nome: str) -> Path:
        return self.cache / f"_ok_{nome}.json"

    def executar(self, argv=None) -> None:
        ap = argparse.ArgumentParser(description=self.descricao)
        ap.add_argument("--listar", action="store_true")
        ap.add_argument("--etapas", default="")
        ap.add_argument("--a-partir-de", default="")
        ap.add_argument("--forcar", action="store_true")
        for a, k in self._extra:
            ap.add_argument(*a, **k)
        op = self.opcoes = ap.parse_args(argv)
        nomes = [n for n, _ in self._etapas]
        self.cache.mkdir(parents=True, exist_ok=True)
        self.saida.mkdir(parents=True, exist_ok=True)

        if op.listar:
            for i, (n, f) in enumerate(self._etapas, 1):
                m = self._marca(n)
                estado = f"ok ({json.loads(m.read_text())['tempo_s']} s)" if m.exists() else "pendente"
                print(f"{i:2d}. {n:26s} {estado:16s} {(f.__doc__ or '').strip().splitlines()[0]}")
            return

        pedidas = [e for e in op.etapas.split(",") if e]
        for e in pedidas + ([op.a_partir_de] if op.a_partir_de else []):
            if e not in nomes:
                raise SystemExit(f"etapa desconhecida: {e}. Use --listar.")
        if op.a_partir_de:
            pedidas = nomes[nomes.index(op.a_partir_de):]
        obrigatorias = set(pedidas)
        alvo = pedidas or nomes

        t_total = time.monotonic()                     # relógio monotônico: o tempo de máquina suspensa não entra na duração
        for i, (n, f) in enumerate(self._etapas):
            if n not in alvo:
                continue
            if self._marca(n).exists() and not op.forcar and n not in obrigatorias:
                print(f"[{self.nome}] {n}: em cache, pulando", flush=True)
                continue
            for posterior in nomes[i:]:
                self._marca(posterior).unlink(missing_ok=True)
            print(f"[{self.nome}] {n} ...", flush=True)
            t0 = time.monotonic()
            f(self)
            dt = round(time.monotonic() - t0, 1)
            self._marca(n).write_text(json.dumps({"tempo_s": dt, "fim": time.strftime("%Y-%m-%d %H:%M:%S")}))
            print(f"[{self.nome}] {n}: {dt} s", flush=True)
        tempos = {n: json.loads(self._marca(n).read_text())["tempo_s"] for n in nomes if self._marca(n).exists()}
        (self.saida / "tempos.json").write_text(json.dumps(tempos, indent=1))
        print(f"[{self.nome}] concluído em {time.monotonic() - t_total:.1f} s nesta chamada; "
              f"soma das etapas em cache: {sum(tempos.values()):.1f} s", flush=True)


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return float(o)
