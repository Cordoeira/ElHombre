"""Comparativo de otimizadores no treino da PINN de Richards, em seis cenários e várias sementes.

Mesma rede e mesma perda de `scripts/07_treino_redes.py` (PINN só de física); muda o método de
otimização. Para que a conclusão não dependa de um problema nem de uma inicialização, cada método
roda em seis cenários (três solos x duas chuvas) com mais de uma semente.

Otimizadores:
  adam_lbfgs   Adam e depois L-BFGS (o esquema usual na literatura e o padrão deste repositório)
  adam         só Adam, com o mesmo número total de passos
  soap         SOAP: Adam na base dos autovetores do pré-condicionador do Shampoo
  soap_lbfgs   SOAP e depois L-BFGS
  lm           Levenberg-Marquardt (Gauss-Newton amortecido), com jacobiano completo; só no cenário base
Solos (van Genuchten, valores típicos de classe textural): franco (o do script 07), franco-arenoso
e franco-siltoso. Chuvas: a real de Nova Friburgo de 9 a 16 de janeiro de 2011 (CHIRPS v3) e um
pulso idealizado de 80 mm/dia por 0,8 dia.

O erro é medido contra a solução de referência por volumes finitos a cada registro, em passos e em
tempo de relógio: um passo de Levenberg-Marquardt custa centenas de passos de Adam, e só o tempo
compara os dois com justiça.

EXPERIMENTO NUMÉRICO: solos hipotéticos (ver o script 07).

Etapas: treino -> tabela -> figuras -> resumo
Uso:    python scripts/08_otimizadores.py [--sementes 3] [--passos 10000] [--passos-lm 200] [--cenarios a,b]
                                          [--listar | --etapas a,b | --a-partir-de a | --forcar]
        Cada execução (cenário, otimizador e semente) tem cache próprio em cache/otimizadores/exec_*.json:
        apague o arquivo para refazer só aquela.
Requer: python scripts/07_treino_redes.py (a chuva de Nova Friburgo)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import estilo, pinn_richards as pr  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

b = Bloco("otimizadores", "simulacao", __doc__)
b.argumento("--sementes", type=int, default=3)
b.argumento("--passos", type=int, default=10000, help="passos totais das configurações de primeira ordem")
b.argumento("--passos-lm", type=int, default=200, help="passos de Levenberg-Marquardt")
b.argumento("--cenarios", default="", help="lista de cenários (padrão: todos)")
ORIGEM = RAIZ / "cache" / "treino_redes"
SOLOS = {"franco": ("Franco", pr.Solo()),
         "arenoso": ("Franco-arenoso", pr.Solo(theta_r=0.065, theta_s=0.41, alpha=7.5, n=1.89, Ks=1.06)),
         "siltoso": ("Franco-siltoso", pr.Solo(theta_r=0.067, theta_s=0.45, alpha=2.0, n=1.41, Ks=0.108))}
CHUVAS = {"nf2011": "chuva de Nova Friburgo, jan/2011", "pulso": "pulso de 80 mm/dia"}
CENARIOS = [f"{c}-{s}" for c in CHUVAS for s in SOLOS]
BASE = "nf2011-franco"
# nome: (rótulo, argumentos de treinar() em função do total de passos, cor)
CONFIG = {
    "adam_lbfgs": ("Adam + L-BFGS", lambda n: dict(passos=int(0.8 * n), passos_lbfgs=n - int(0.8 * n)), estilo.AZUL),
    "adam": ("Adam", lambda n: dict(passos=n), estilo.CINZA),
    "soap": ("SOAP", lambda n: dict(passos=n, otimizador="soap", lr=3e-3), estilo.LARANJA),
    "soap_lbfgs": ("SOAP + L-BFGS", lambda n: dict(passos=int(0.8 * n), passos_lbfgs=n - int(0.8 * n), otimizador="soap", lr=3e-3), estilo.AQUA),
    "lm": ("Levenberg-Marquardt", None, estilo.VIOLETA),
}


def _rotulo(cenario):
    c, s = cenario.split("-")
    return f"{SOLOS[s][0]}, {CHUVAS[c]}"


def _problema(b, cenario):
    """Solo, cenário de chuva e solução de referência (em cache) de um cenário."""
    c, s = cenario.split("-")
    solo = SOLOS[s][1]
    if c == "nf2011":
        if not (ORIGEM / "chuva.json").exists():
            raise SystemExit("rode antes `python scripts/07_treino_redes.py` (chuva de Nova Friburgo)")
        mm = json.loads((ORIGEM / "chuva.json").read_text())["mm_por_dia"]
        cen = pr.Cenario(T=float(len(mm)), chuva_t=tuple(float(i) for i in range(len(mm) + 1)), chuva_r=tuple(v / 1000 for v in mm))
    else:
        cen = pr.Cenario(Rp=0.08)
    arq = b.arq(f"ref_{cenario}.npz")
    if not arq.exists():
        t0 = time.monotonic()
        z, t, psi = pr.referencia(solo, cen, nt=385)
        np.savez(arq, z=z, t=t, psi=psi, tempo_s=time.monotonic() - t0)
    r = np.load(arq)
    return solo, cen, r["z"], r["t"], r["psi"], float(r["tempo_s"])


def _fs_min(psi, z, cen, solo):
    prof = cen.L - z
    m = prof >= 0.3
    return pr.fator_seguranca(psi[:, m], prof[m][None, :], solo).min(1)


@b.etapa
def treino(b):
    """Treina cada otimizador em cada cenário com cada semente, registrando o erro contra a referência."""
    pedidos = [c for c in b.opcoes.cenarios.split(",") if c] or CENARIOS
    for cenario in pedidos:
        solo, cen, z, t, ref, _ = _problema(b, cenario)
        iz, it = np.linspace(0, len(z) - 1, 60).astype(int), np.linspace(0, len(t) - 1, 97).astype(int)
        zg, tg, refg = z[iz], t[it], ref[np.ix_(it, iz)]
        fs_ref = _fs_min(ref, z, cen, solo).min()
        print(f"   == {_rotulo(cenario)}", flush=True)
        for nome, (rotulo, args, _) in CONFIG.items():
            if nome == "lm" and cenario != BASE:
                continue
            for semente in range(1 if nome == "lm" else b.opcoes.sementes):    # o jacobiano completo é caro: uma semente
                arq = b.arq(f"exec_{cenario}__{nome}_{semente}.json")
                if arq.exists() and not b.opcoes.forcar:
                    continue
                kw = (dict(passos=b.opcoes.passos_lm, otimizador="lm", n_col=768, n_cont=128, bloco=10, registrar_a_cada=10)
                      if nome == "lm" else dict(registrar_a_cada=250, **args(b.opcoes.passos)))
                linhas, t0 = [], time.monotonic()

                def ao_registrar(passo, par, reg):
                    rmse = float(np.sqrt(np.mean((pr.avaliar(par, cen, zg, tg) - refg) ** 2)))
                    linhas.append({"passo": passo, "fase": reg.get("fase", nome.split("_")[0]), "perda": reg["perda"],
                                   "rmse_m": rmse, "tempo_s": round(time.monotonic() - t0, 2)})

                par, _ = pr.treinar(solo, cen, seed=semente, verboso=False, ao_registrar=ao_registrar, **kw)
                psi = pr.avaliar(par, cen, z, t)
                final = {"cenario": cenario, "config": nome, "semente": semente, "tempo_s": round(time.monotonic() - t0, 1),
                         "rmse_m": float(np.sqrt(np.mean((psi - ref) ** 2))), "erro_max_m": float(np.abs(psi - ref).max()),
                         "erro_rel_L2": float(np.linalg.norm(psi - ref) / np.linalg.norm(ref - cen.psi0)),
                         "erro_fs_min": float(_fs_min(psi, z, cen, solo).min() - fs_ref), "menor_rmse_m": min(l["rmse_m"] for l in linhas)}
                arq.write_text(json.dumps({"final": final, "hist": linhas}))
                print(f"      {rotulo:22s} semente {semente}: erro final {100 * final['rmse_m']:7.3f} cm, "
                      f"menor {100 * final['menor_rmse_m']:7.3f} cm, {final['tempo_s']:6.1f} s", flush=True)


def _execucoes(b):
    return [json.loads(a.read_text()) for a in sorted(b.cache.glob("exec_*__*.json"))]


@b.etapa
def tabela(b):
    """Por cenário e otimizador: erro final (mediana e faixa entre sementes), erro no FS e tempo; e a razão contra Adam + L-BFGS."""
    d = pd.DataFrame([e["final"] for e in _execucoes(b)])
    d.to_csv(b.saida / "execucoes.csv", index=False)
    g = d.groupby(["cenario", "config"]).agg(sementes=("semente", "size"), rmse_cm=("rmse_m", lambda s: 100 * s.median()),
                                             rmse_cm_min=("rmse_m", lambda s: 100 * s.min()), rmse_cm_max=("rmse_m", lambda s: 100 * s.max()),
                                             erro_rel_L2=("erro_rel_L2", "median"), erro_fs_abs=("erro_fs_min", lambda s: s.abs().median()),
                                             tempo_s=("tempo_s", "median")).reset_index()
    base = g[g["config"] == "adam_lbfgs"].set_index("cenario")["rmse_cm"]
    g["razao_contra_adam_lbfgs"] = g["rmse_cm"] / g["cenario"].map(base)
    g.insert(1, "descricao", g["cenario"].map(_rotulo))
    g.round(5).to_csv(b.saida / "otimizadores.csv", index=False)
    geral = g[g["config"] != "lm"].groupby("config").agg(cenarios=("cenario", "size"), razao_mediana=("razao_contra_adam_lbfgs", "median"),
                                                         razao_min=("razao_contra_adam_lbfgs", "min"), razao_max=("razao_contra_adam_lbfgs", "max"),
                                                         tempo_s=("tempo_s", "median")).reindex([c for c in CONFIG if c != "lm"]).dropna()
    melhor = g[g["config"] != "lm"].loc[lambda x: x.groupby("cenario")["rmse_cm"].idxmin(), "config"].value_counts()
    geral["cenarios_em_que_e_o_melhor"] = melhor.reindex(geral.index).fillna(0).astype(int)
    geral.insert(0, "otimizador", [CONFIG[c][0] for c in geral.index])
    geral.round(4).to_csv(b.saida / "otimizadores_geral.csv")
    refs = {c: _problema(b, c)[5] for c in sorted(d["cenario"].unique())}
    b.parte("tabela", {"execucoes": int(len(d)), "cenarios": sorted(d["cenario"].unique()), "referencia_tempo_s": {k: round(v, 2) for k, v in refs.items()},
                       "geral": geral.round(4).reset_index().to_dict(orient="records"),
                       "por_cenario": g.round(5).to_dict(orient="records")})


@b.etapa
def figuras(b):
    """Erro contra a referência ao longo do treino em cada cenário (faixa = mínimo e máximo entre sementes) e erro final."""
    import matplotlib.pyplot as plt
    estilo.aplicar()
    ex = _execucoes(b)
    cens = [c for c in CENARIOS if any(e["final"]["cenario"] == c for e in ex)]
    fig, axs = plt.subplots(2, 3, figsize=(12.6, 6.4), layout="constrained", sharex=True)
    for ax, cen in zip(axs.ravel(), cens):
        for nome, (rotulo, _, cor) in CONFIG.items():
            runs = [e["hist"] for e in ex if e["final"]["cenario"] == cen and e["final"]["config"] == nome]
            if not runs or nome == "lm":                    # um passo de LM não é comparável a um de Adam
                continue
            n = min(len(r) for r in runs)
            erro = 100 * np.array([[l["rmse_m"] for l in r[:n]] for r in runs])
            x = [l["passo"] for l in runs[0][:n]]
            if len(runs) > 1:
                ax.fill_between(x, erro.min(0), erro.max(0), color=cor, alpha=0.18, lw=0)
            ax.plot(x, np.median(erro, axis=0), color=cor, label=rotulo, lw=1.6)
        ax.set_yscale("log"); ax.set_title(_rotulo(cen), fontsize=8.5)
    for ax in axs[1]:
        ax.set_xlabel("Passo de treino")
    for ax in axs[:, 0]:
        ax.set_ylabel("Erro em ψ contra a referência (cm)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), fontsize=8, loc="outside lower center", ncol=4)
    estilo.marca_simulacao(fig); fig.savefig(b.saida / "otimizadores_cenarios.png"); plt.close(fig)

    # cenário base: erro por tempo de relógio, com o Levenberg-Marquardt
    fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    for nome, (rotulo, _, cor) in CONFIG.items():
        runs = [e["hist"] for e in ex if e["final"]["cenario"] == BASE and e["final"]["config"] == nome]
        if not runs:
            continue
        n = min(len(r) for r in runs)
        erro = 100 * np.array([[l["rmse_m"] for l in r[:n]] for r in runs])
        x = np.median([[l["tempo_s"] for l in r[:n]] for r in runs], axis=0)
        if len(runs) > 1:
            ax.fill_between(x, erro.min(0), erro.max(0), color=cor, alpha=0.18, lw=0)
        ax.plot(x, np.median(erro, axis=0), color=cor, label=rotulo, lw=1.6)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Tempo de relógio (s)"); ax.set_ylabel("Erro em ψ contra a referência (cm)")
    ax.set_title(f"Erro por tempo de relógio: {_rotulo(BASE)}", fontsize=8.5); ax.legend(fontsize=7, loc="lower left")
    estilo.marca_simulacao(fig); fig.savefig(b.saida / "otimizadores_tempo.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/simulacao/otimizadores/resumo.json."""
    out = {"aviso": "EXPERIMENTO NUMERICO: solos hipoteticos; uma das chuvas e real (Nova Friburgo, janeiro de 2011). O SOAP e o "
                    "Levenberg-Marquardt sao implementacoes proprias (climarisco/otimizadores.py e pinn_richards.treinar).",
           "passos": b.opcoes.passos, "passos_lm": b.opcoes.passos_lm, "sementes": b.opcoes.sementes, **b.partes()}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    b.executar()
