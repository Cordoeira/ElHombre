"""Treinamento das redes, passo a passo: rede neural só de dados, PINN e PINN com dados.

O problema é a infiltração da chuva em um perfil de solo (equação de Richards 1D) e o fator de
segurança do talude. A CHUVA É REAL: a de Nova Friburgo de 9 a 16 de janeiro de 2011 no CHIRPS v3
(média das células do município). O SOLO É HIPOTÉTICO (não há ensaio nem sensor de campo), e as
leituras de tensiômetro são tiradas da solução de referência com ruído. Por isso o bloco fica em
`saidas/simulacao/` e as figuras levam o carimbo: nada aqui é medida de encosta.

As três redes têm a mesma arquitetura e o mesmo otimizador (Adam e depois L-BFGS); muda a perda:
  nn       só os dados: erro nas leituras dos tensiômetros (nenhuma física)
  pinn     só a física: resíduo da equação de Richards e condições de contorno (nenhum dado)
  hibrida  física e dados juntos
A condição inicial é imposta pela construção da rede nas três.

Durante o treino, a cada `--registro` passos, o campo previsto é gravado e comparado com a solução
de referência (volumes finitos): é isso que as figuras e a animação mostram.

Etapas: chuva -> referencia -> sensores -> treino_nn -> treino_pinn -> treino_hibrida -> avaliacao
        -> figuras -> animacao -> resumo
Uso:    python scripts/07_treino_redes.py [--adam 8000] [--lbfgs 2000] [--registro 250]
                                          [--listar | --etapas a,b | --a-partir-de a | --forcar]
Requer: dados/chirps3/rnl/rj_2011.npz (scripts/11_chuva_rj.py) e a malha municipal
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import dados_reais as dr, estilo, pinn_richards as pr  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

b = Bloco("treino_redes", "simulacao", __doc__)
b.argumento("--adam", type=int, default=8000, help="passos de Adam")
b.argumento("--lbfgs", type=int, default=2000, help="passos de L-BFGS depois do Adam")
b.argumento("--registro", type=int, default=250, help="passos entre registros do treino")
MUNICIPIO, COD = "Nova Friburgo", 3303401
EVENTO = ("2011-01-09", "2011-01-16")
SOLO = pr.Solo()
PROF_SENSORES = (0.3, 0.75, 1.2)     # m
PASSO_SENSOR = 0.25                  # dias entre leituras
RUIDO_SENSOR = 0.02                  # m
REDES = {"nn": ("Rede neural (só dados)", {"pde": 0.0, "topo": 0.0, "base": 0.0}, True),
         "pinn": ("PINN (só física)", None, False),
         "hibrida": ("PINN com dados", None, True)}
COR = {"nn": estilo.LARANJA, "pinn": estilo.AZUL, "hibrida": estilo.AQUA}
NZ, NT = 60, 97                      # grade em que o campo é gravado durante o treino


def _cenario(b) -> pr.Cenario:
    c = b.carregar_json("chuva")
    return pr.Cenario(T=float(len(c["mm_por_dia"])), chuva_t=tuple(float(i) for i in range(len(c["mm_por_dia"]) + 1)),
                      chuva_r=tuple(v / 1000 for v in c["mm_por_dia"]))


def _fs_min(psi, z, cen):
    prof = cen.L - z
    m = prof >= 0.3                                         # o termo de coesão diverge na superfície
    return pr.fator_seguranca(psi[:, m], prof[m][None, :], SOLO).min(1)


@b.etapa
def chuva(b):
    """Chuva diária de Nova Friburgo no evento de janeiro de 2011 (CHIRPS v3 rnl, média do município)."""
    c = dr.ler_chirps3("rnl")
    malha = json.loads((dr.MALHAS / "rj_municipios.geojson").read_text(encoding="utf-8"))
    cel = dr.celulas_por_municipio(malha, c["lat"], c["lon"], ~np.isnan(c["chuva"]).all(0))[COD]["celulas"]
    dias = (c["datas"] >= EVENTO[0]) & (c["datas"] <= EVENTO[1])
    campo = c["chuva"][dias].reshape(int(dias.sum()), -1)[:, cel]
    b.salvar_json("chuva", {"municipio": MUNICIPIO, "fonte": "CHIRPS v3 diário rnl (UCSB/CHC), média de %d células" % len(cel),
                            "datas": [str(d.date()) for d in c["datas"][dias]], "mm_por_dia": campo.mean(1).round(2).tolist(),
                            "mm_na_celula_mais_chuvosa": campo.max(1).round(2).tolist()})
    b.parte("chuva", b.carregar_json("chuva"))


@b.etapa
def referencia(b):
    """Solução de referência por volumes finitos + BDF, e o tempo que ela leva."""
    cen = _cenario(b)
    t0 = time.monotonic()
    z, t, psi = pr.referencia(SOLO, cen, nt=NT * 4 - 3)
    dt = time.monotonic() - t0
    b.salvar_npz("referencia", z=z, t=t, psi=psi)
    fs = _fs_min(psi, z, cen)
    b.parte("referencia", {"tempo_s": round(dt, 2), "celulas": int(len(z)), "instantes": int(len(t)),
                           "psi_min_m": float(psi.min()), "psi_max_m": float(psi.max()),
                           "fs_inicial": float(fs[0]), "fs_minimo": float(fs.min()), "dia_do_fs_minimo": float(t[fs.argmin()])})


@b.etapa
def sensores(b):
    """Leituras sintéticas de três tensiômetros: a referência amostrada, mais ruído gaussiano."""
    cen, r = _cenario(b), b.carregar_npz("referencia")
    z, t, ref = r["z"], r["t"], r["psi"]
    rng = np.random.default_rng(0)
    iz = [int(np.argmin(np.abs((cen.L - z) - p))) for p in PROF_SENSORES]
    it = [int(np.argmin(np.abs(t - x))) for x in np.arange(PASSO_SENSOR, cen.T + 1e-9, PASSO_SENSOR)]
    Zs, Ts = np.meshgrid(z[iz], t[it])
    psi = ref[np.ix_(it, iz)] + rng.normal(0, RUIDO_SENSOR, (len(it), len(iz)))
    b.salvar_npz("sensores", z=Zs.ravel(), t=Ts.ravel(), psi=psi.ravel())
    b.parte("sensores", {"profundidades_m": list(PROF_SENSORES), "leituras": int(psi.size), "ruido_m": RUIDO_SENSOR,
                         "intervalo_dias": PASSO_SENSOR})


def _treinar(b, nome):
    """Treina uma rede gravando o campo previsto a cada registro e o erro contra a referência."""
    import jax.numpy as jnp
    rotulo, pesos, usa_dados = REDES[nome]
    cen, r = _cenario(b), b.carregar_npz("referencia")
    z, t, ref = r["z"], r["t"], r["psi"]
    iz, it = np.linspace(0, len(z) - 1, NZ).astype(int), np.linspace(0, len(t) - 1, NT).astype(int)
    zg, tg, refg = z[iz], t[it], ref[np.ix_(it, iz)]
    obs = None
    if usa_dados:
        s = b.carregar_npz("sensores")
        obs = (jnp.asarray(s["z"]), jnp.asarray(s["t"]), jnp.asarray(s["psi"]))
    campos, linhas, t0 = [], [], time.monotonic()

    def ao_registrar(passo, par, reg):
        psi = pr.avaliar(par, cen, zg, tg)
        rmse = float(np.sqrt(np.mean((psi - refg) ** 2)))
        campos.append(psi.astype("float32"))
        linhas.append({**reg, "rmse_m": rmse, "tempo_s": round(time.monotonic() - t0, 1)})
        comp = "  ".join(f"{k} {reg[k]:.2e}" for k in ("pde", "topo", "base", "obs") if k in reg)
        print(f"   [{nome:7s}] passo {passo:6d}  {reg.get('fase', 'adam'):5s}  perda {reg['perda']:.3e}  {comp}  "
              f"|  erro contra a referência {100 * rmse:6.2f} cm", flush=True)

    print(f"   {rotulo}: {b.opcoes.adam} passos de Adam + {b.opcoes.lbfgs} de L-BFGS", flush=True)
    par, _ = pr.treinar(SOLO, cen, passos=b.opcoes.adam, passos_lbfgs=b.opcoes.lbfgs, obs=obs, pesos=pesos,
                        registrar_a_cada=b.opcoes.registro, ao_registrar=ao_registrar, verboso=False)
    pr.salvar_par(b.arq(f"pesos_{nome}.npz"), par)
    b.salvar_npz(f"treino_{nome}", campos=np.stack(campos), passos=np.array([l["passo"] for l in linhas]), z=zg, t=tg, ref=refg)
    b.salvar_json(f"hist_{nome}", linhas)
    b.parte(f"treino_{nome}", {"rede": rotulo, "passos_adam": b.opcoes.adam, "passos_lbfgs": b.opcoes.lbfgs,
                               "tempo_s": round(time.monotonic() - t0, 1), "registros": len(linhas),
                               "rmse_inicial_m": linhas[0]["rmse_m"], "rmse_final_m": linhas[-1]["rmse_m"],
                               "menor_rmse_m": min(l["rmse_m"] for l in linhas)})


@b.etapa
def treino_nn(b):
    """Rede neural só de dados: ajusta as leituras dos tensiômetros, sem a equação."""
    _treinar(b, "nn")


@b.etapa
def treino_pinn(b):
    """PINN: resíduo da equação de Richards e condições de contorno, sem nenhuma leitura."""
    _treinar(b, "pinn")


@b.etapa
def treino_hibrida(b):
    """PINN com dados: a física e as leituras dos tensiômetros na mesma perda."""
    _treinar(b, "hibrida")


@b.etapa
def avaliacao(b):
    """Erro final de cada rede contra a referência: no perfil todo, longe dos sensores e no fator de segurança."""
    cen, r = _cenario(b), b.carregar_npz("referencia")
    z, t, ref = r["z"], r["t"], r["psi"]
    prof = cen.L - z
    longe = np.min(np.abs(prof[:, None] - np.array(PROF_SENSORES)[None, :]), axis=1) > 0.15
    fs_ref = _fs_min(ref, z, cen)
    out = {}
    for nome, (rotulo, _, _) in REDES.items():
        psi = pr.avaliar(pr.carregar_par(b.arq(f"pesos_{nome}.npz")), cen, z, t)
        fs = _fs_min(psi, z, cen)
        b.salvar_npz(f"final_{nome}", psi=psi, fs=fs)
        e = psi - ref
        out[nome] = {"rede": rotulo, "rmse_m": float(np.sqrt(np.mean(e ** 2))), "erro_max_m": float(np.abs(e).max()),
                     "rmse_longe_dos_sensores_m": float(np.sqrt(np.mean(e[:, longe] ** 2))),
                     "erro_rel_L2": float(np.linalg.norm(e) / np.linalg.norm(ref - cen.psi0)),
                     "fs_minimo": float(fs.min()), "erro_no_fs_minimo": float(fs.min() - fs_ref.min()),
                     "rmse_fs": float(np.sqrt(np.mean((fs - fs_ref) ** 2))),
                     "tempo_de_treino_s": b.partes()[f"treino_{nome}"]["tempo_s"]}
    out["referencia"] = {"fs_minimo": float(fs_ref.min()), "tempo_s": b.partes()["referencia"]["tempo_s"]}
    b.parte("avaliacao", out)


def _instantes(t, cen):
    """Três instantes para os perfis: depois da primeira chuva, no pico e no fim."""
    return [int(np.argmin(np.abs(t - x))) for x in (3.5, 6.0, cen.T)]


@b.etapa
def figuras(b):
    """Curvas de treino, etapas do treino de cada rede contra a referência, e o resultado final com o fator de segurança."""
    import matplotlib.pyplot as plt
    estilo.aplicar()
    cen, ch = _cenario(b), b.carregar_json("chuva")
    hist = {n: b.carregar_json(f"hist_{n}") for n in REDES}
    tr = {n: b.carregar_npz(f"treino_{n}") for n in REDES}
    cores_t = [estilo.VIOLETA, estilo.MAGENTA, estilo.VERDE]

    # 1. curvas de treino: o erro contra a referência (mesma medida para as três) e os termos da perda de cada uma
    fig, axs = plt.subplots(1, 4, figsize=(13.6, 3.3), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1, 1, 1]})
    for n, (rot, _, _) in REDES.items():
        axs[0].plot([h["passo"] for h in hist[n]], [100 * h["rmse_m"] for h in hist[n]], color=COR[n], label=rot)
    axs[0].axvline(b.opcoes.adam, color=estilo.TINTA2, lw=0.8, ls=":")
    axs[0].set_yscale("log"); axs[0].set_xlabel("Passo de treino"); axs[0].set_ylabel("Erro em ψ contra a referência (cm)")
    axs[0].text(b.opcoes.adam, axs[0].get_ylim()[0], " L-BFGS", fontsize=7, color=estilo.TINTA2, va="bottom")
    axs[0].set_title("Erro ao longo do treino"); axs[0].legend(fontsize=7, loc="lower left")
    termos = {"pde": ("Equação", estilo.AZUL), "topo": ("Contorno do topo", estilo.AMARELO), "base": ("Contorno da base", estilo.VIOLETA),
              "obs": ("Leituras", estilo.LARANJA)}
    for ax, (n, (rot, pesos, _)) in zip(axs[1:], REDES.items()):
        adam = [h for h in hist[n] if "fase" not in h]
        for k, (nome_k, cor) in termos.items():
            if adam and k in adam[0]:
                usado = not (pesos and pesos.get(k) == 0.0)
                ax.plot([h["passo"] for h in adam], [h[k] for h in adam], color=cor, lw=1.6 if usado else 0.9,
                        ls="-" if usado else ":", label=nome_k + ("" if usado else " (fora da perda)"))
        ax.set_yscale("log"); ax.set_xlabel("Passo de treino (fase Adam)"); ax.set_title(rot)
        ax.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    axs[1].set_ylabel("Termo da perda (adimensional)")
    estilo.marca_simulacao(fig); fig.savefig(b.saida / "treino_curvas.png"); plt.close(fig)

    # 2. etapas do treino: perfis de psi em três instantes, rede (tracejado) sobre a referência (cheio)
    passos = tr["pinn"]["passos"]
    escolhidos = [0, int(np.argmin(np.abs(passos - 1000))), int(np.argmin(np.abs(passos - b.opcoes.adam))), len(passos) - 1]
    fig, axs = plt.subplots(3, 4, figsize=(11.6, 7.4), layout="constrained", sharex=True, sharey=True)
    for i, (n, (rot, _, usa_dados)) in enumerate(REDES.items()):
        z, t, ref = tr[n]["z"], tr[n]["t"], tr[n]["ref"]
        prof = cen.L - z
        for j, k in enumerate(escolhidos):
            ax = axs[i, j]
            for m, it in enumerate(_instantes(t, cen)):
                ax.plot(ref[it], prof, color=cores_t[m], lw=2, label=f"Referência, dia {t[it]:.1f}".replace(".", ",") if i + j == 0 else None)
                ax.plot(tr[n]["campos"][k][it], prof, color=estilo.TINTA, lw=1, ls="--", label="Rede" if (i + j == 0 and m == 0) else None)
            if usa_dados:
                for p in PROF_SENSORES:
                    ax.axhline(p, color=estilo.EIXO, lw=0.6, ls=":")
            rm = 100 * hist[n][k]["rmse_m"]
            ax.set_title(f"{rot}\npasso {int(passos[k])}, erro {rm:.1f} cm".replace(".", ","), fontsize=8)
            if j == 0:
                ax.set_ylabel("Profundidade (m)")
            if i == 2:
                ax.set_xlabel("Carga de pressão ψ (m)")
    axs[0, 0].invert_yaxis()
    fig.legend(*axs[0, 0].get_legend_handles_labels(), fontsize=7.5, loc="outside lower center", ncol=4)
    estilo.marca_simulacao(fig); fig.savefig(b.saida / "treino_etapas.png"); plt.close(fig)

    # 3. resultado final: chuva real, campo de psi da referência, erro de cada rede e fator de segurança
    r = b.carregar_npz("referencia")
    z, t, ref = r["z"], r["t"], r["psi"]
    prof = cen.L - z
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.4), layout="constrained")
    axs[0].bar(np.arange(len(ch["mm_por_dia"])) + 0.5, ch["mm_por_dia"], width=0.8, color=estilo.AZUL)
    axs[0].set_xticks(np.arange(len(ch["datas"])) + 0.5, [d[8:] for d in ch["datas"]]); axs[0].grid(axis="x", visible=False)
    axs[0].set_xlabel("Dia de janeiro de 2011 (UTC)"); axs[0].set_ylabel("mm no dia")
    axs[0].set_title(f"Chuva real de {MUNICIPIO} (CHIRPS v3)")
    for m, it in enumerate(_instantes(t, cen)):
        axs[1].plot(ref[it], prof, color=cores_t[m], lw=2.2, label=f"Dia {t[it]:.1f}".replace(".", ","))
    for n in REDES:
        f = b.carregar_npz(f"final_{n}")
        for it in _instantes(t, cen):
            axs[1].plot(f["psi"][it], prof, color=COR[n], lw=1, ls="--")
        axs[1].plot([], [], color=COR[n], lw=1, ls="--", label=REDES[n][0])
        axs[2].plot(t, f["fs"], color=COR[n], lw=1.4, ls="--", label=REDES[n][0])
    axs[1].invert_yaxis(); axs[1].set_xlabel("Carga de pressão ψ (m)"); axs[1].set_ylabel("Profundidade (m)")
    axs[1].set_title("Perfis finais: referência (cheio) e redes"); axs[1].legend(fontsize=6.5, loc="lower left")
    axs[2].plot(t, _fs_min(ref, z, cen), color=estilo.TINTA, lw=2.2, label="Referência", zorder=1)
    axs[2].axhline(1, color=estilo.VERMELHO, lw=0.8)
    axs[2].set_xlabel("Dias desde 9 de janeiro de 2011"); axs[2].set_ylabel("Fator de segurança mínimo no perfil")
    axs[2].set_title("Fator de segurança (solo hipotético)"); axs[2].legend(fontsize=6.5, loc="upper right")
    estilo.marca_simulacao(fig); fig.savefig(b.saida / "treino_resultado.png"); plt.close(fig)


@b.etapa
def animacao(b):
    """Animação do treino (GIF): as três redes se aproximando da referência, com o erro passo a passo."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    estilo.aplicar()
    plt.rcParams["text.usetex"] = False                      # um quadro por registro: sem compor LaTeX a cada um
    cen = _cenario(b)
    hist = {n: b.carregar_json(f"hist_{n}") for n in REDES}
    tr = {n: b.carregar_npz(f"treino_{n}") for n in REDES}
    cores_t = [estilo.VIOLETA, estilo.MAGENTA, estilo.VERDE]
    n_q = min(len(hist[n]) for n in REDES)
    fig, axs = plt.subplots(1, 4, figsize=(13.2, 3.6), layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1, 1.25]})
    linhas, titulos = {}, {}
    for ax, (n, (rot, _, usa_dados)) in zip(axs, REDES.items()):
        z, t, ref = tr[n]["z"], tr[n]["t"], tr[n]["ref"]
        prof = cen.L - z
        inst = _instantes(t, cen)
        for m, it in enumerate(inst):
            ax.plot(ref[it], prof, color=cores_t[m], lw=2.4, alpha=0.55)
        linhas[n] = [ax.plot(tr[n]["campos"][0][it], prof, color=estilo.TINTA, lw=1.2, ls="--")[0] for it in inst]
        if usa_dados:
            for p in PROF_SENSORES:
                ax.axhline(p, color=estilo.EIXO, lw=0.6, ls=":")
        ax.set_xlim(-1.25, 0.05); ax.set_ylim(cen.L, 0); ax.set_xlabel("Carga de pressão ψ (m)")
        titulos[n] = ax.set_title(rot, fontsize=8.5)
    axs[0].set_ylabel("Profundidade (m)")
    ax = axs[3]
    curvas = {n: ax.plot([], [], color=COR[n], label=REDES[n][0])[0] for n in REDES}
    todos = [100 * h["rmse_m"] for n in REDES for h in hist[n]]
    ax.set_xlim(0, max(h["passo"] for h in hist["pinn"])); ax.set_ylim(min(todos) * 0.7, max(todos) * 1.4); ax.set_yscale("log")
    ax.axvline(b.opcoes.adam, color=estilo.TINTA2, lw=0.8, ls=":")
    ax.set_xlabel("Passo de treino"); ax.set_ylabel("Erro contra a referência (cm)"); ax.legend(fontsize=7, loc="upper right")
    ax.set_title("Erro ao longo do treino", fontsize=8.5)
    fig.text(0.995, 0.005, "SIMULAÇÃO: chuva real, solo hipotético", ha="right", va="bottom", fontsize=7, color=estilo.VERMELHO, style="italic")

    def quadro(k):
        for n in REDES:
            for linha, it in zip(linhas[n], _instantes(tr[n]["t"], cen)):
                linha.set_xdata(tr[n]["campos"][k][it])
            titulos[n].set_text(f"{REDES[n][0]}\npasso {hist[n][k]['passo']}, erro {100 * hist[n][k]['rmse_m']:.1f} cm".replace(".", ","))
            curvas[n].set_data([h["passo"] for h in hist[n][:k + 1]], [100 * h["rmse_m"] for h in hist[n][:k + 1]])
        return []

    quadros = list(range(n_q)) + [n_q - 1] * 8              # segura o último quadro
    FuncAnimation(fig, quadro, frames=quadros).save(b.saida / "treino_animacao.gif", writer=PillowWriter(fps=6), dpi=80)
    plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/simulacao/treino_redes/resumo.json."""
    p = b.partes()
    out = {"aviso": "EXPERIMENTO NUMERICO: a chuva e real (Nova Friburgo, janeiro de 2011, CHIRPS v3), o solo e hipotetico e as "
                    "leituras de tensiometro sao sinteticas. Nao e medida de encosta.",
           **pr.descrever(SOLO, _cenario(b)), **p}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    b.executar()
