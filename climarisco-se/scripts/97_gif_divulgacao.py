"""GIFs de divulgação do treino das redes, em inglês e sem dados que identifiquem o estudo.

Lê o que `scripts/07_treino_redes.py` e `scripts/08_otimizadores.py` deixaram em cache e gera, em
`saidas/divulgacao/`:
  training_networks.gif    as três redes (só dados, PINN, PINN com dados) se aproximando da referência
  training_optimizers.gif  o erro ao longo do treino para quatro otimizadores

O que fica de fora de propósito: nome do município e do evento, fonte e datas da chuva, nomes de
arquivos e de pessoas, e os parâmetros do solo. O que fica: o aviso de que é experimento numérico
com solo hipotético, porque sem ele a figura sugere mais do que mostra.

Uso: python scripts/97_gif_divulgacao.py
Requer: python scripts/07_treino_redes.py  e  python scripts/08_otimizadores.py
"""
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import estilo  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

TREINO, OTIM = RAIZ / "cache" / "treino_redes", RAIZ / "cache" / "otimizadores"
SAIDA = RAIZ / "saidas" / "divulgacao"
REDES = {"nn": ("Neural network\n(data only)", estilo.LARANJA), "pinn": ("Physics-informed network\n(equation only)", estilo.AZUL),
         "hibrida": ("Physics-informed network\n(equation + data)", estilo.AQUA)}
INSTANTES = [(3.5, "early in the storm", estilo.VIOLETA), (6.0, "at the peak", estilo.MAGENTA), (8.0, "at the end", estilo.VERDE)]
RODAPE = "Numerical experiment: real rainfall record, hypothetical soil profile."
SENSORES = (0.3, 0.75, 1.2)                          # profundidades (m) das leituras usadas por "nn" e "hibrida"
FPS, PAUSA = 5, 12                                   # quadros por segundo e quadros parados no fim


def _estilo():
    estilo.aplicar()
    plt.rcParams.update({"text.usetex": False, "font.size": 10, "axes.titlesize": 10.5, "axes.titleweight": "normal"})


def redes():
    """Três painéis de perfis (rede tracejada sobre a referência) e o erro ao longo do treino."""
    _estilo()
    tr = {n: np.load(TREINO / f"treino_{n}.npz") for n in REDES}
    hist = {n: json.loads((TREINO / f"hist_{n}.json").read_text()) for n in REDES}
    L = float(tr["pinn"]["z"].max() + tr["pinn"]["z"].min())            # células centradas: soma dos extremos = espessura
    n_q = min(len(hist[n]) for n in REDES)
    adam = max(h["passo"] for h in hist["pinn"] if "fase" not in h)
    fig = plt.figure(figsize=(12.8, 6.8))
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.35], wspace=0.28, hspace=0.5, left=0.065, right=0.985, top=0.73, bottom=0.19)
    axs = [fig.add_subplot(gs[:, j]) for j in range(3)] + [fig.add_subplot(gs[0, 3])]
    ax_perda = fig.add_subplot(gs[1, 3], sharex=axs[3])
    fig.suptitle("Teaching a neural network how rain soaks into a hillslope", x=0.065, y=0.965, ha="left", fontsize=17, fontweight="bold")
    linhas, legendas = {}, {}
    for ax, (n, (rot, cor)) in zip(axs, REDES.items()):
        z, t, ref = tr[n]["z"], tr[n]["t"], tr[n]["ref"]
        prof = L - z
        idx = [int(np.argmin(np.abs(t - x))) for x, _, _ in INSTANTES]
        for it, (_, nome, c) in zip(idx, INSTANTES):
            ax.plot(ref[it], prof, color=c, lw=3, alpha=0.5, label=nome)
        linhas[n] = [ax.plot(tr[n]["campos"][0][it], prof, color=estilo.TINTA, lw=1.4, ls="--")[0] for it in idx]
        ax.set_xlim(-1.3, 0.1); ax.set_ylim(L, 0); ax.set_xlabel("Soil water pressure head (m)")
        if n != "pinn":                                                  # onde esta rede recebeu leituras
            ax.plot([0.012] * len(SENSORES), SENSORES, ">", transform=ax.get_yaxis_transform(), color=estilo.TINTA, ms=6, clip_on=False)
        ax.set_title(rot, fontweight="bold", pad=40)                     # texto em tinta; a cor da série fica na barra
        ax.plot([0, 1], [1.115, 1.115], transform=ax.transAxes, color=cor, lw=5, clip_on=False, solid_capstyle="butt")
        legendas[n] = ax.text(0.5, 1.025, "", transform=ax.transAxes, ha="center", va="bottom", fontsize=9.5, color=estilo.TINTA)
    axs[0].set_ylabel("Depth below surface (m)")
    h, r = axs[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=estilo.TINTA, lw=1.4, ls="--")); r.append("network")
    h.append(plt.Line2D([], [], color=estilo.TINTA, marker=">", ms=6, ls="")); r.append("sensor depth (training data)")
    fig.legend(h, [f"reference, {x}" for x in r[:3]] + r[3:], fontsize=8.5, loc="lower left", bbox_to_anchor=(0.065, 0.04), ncol=5)
    ax = axs[3]
    curtos = {"nn": "data only", "pinn": "equation only", "hibrida": "equation + data"}
    curvas = {n: ax.plot([], [], color=cor, lw=2.2, label=curtos[n])[0] for n, (rot, cor) in REDES.items()}
    pontos = {n: ax.plot([], [], "o", color=cor, ms=6)[0] for n, (_, cor) in REDES.items()}
    todos = [100 * h["rmse_m"] for n in REDES for h in hist[n]]
    ax.set_xlim(0, max(h["passo"] for h in hist["pinn"]) * 1.02); ax.set_ylim(min(todos) * 0.6, max(todos) * 1.6); ax.set_yscale("log")
    ax.axvline(adam, color=estilo.TINTA2, lw=0.9, ls=":")
    ax.text(adam * 0.985, max(todos) * 1.45, "second-order\npolishing starts", fontsize=8, color=estilo.TINTA2, va="top", ha="right")
    ax.set_ylabel("Error (cm)"); plt.setp(ax.get_xticklabels(), visible=False)
    ax.set_title("Error against the reference solution", fontweight="bold", pad=8)
    ax.legend(fontsize=8, loc="lower left")
    # o que cada rede minimiza, em relação ao primeiro registro: as perdas têm termos diferentes e não se comparam em valor
    rel = {n: [q["perda"] / hist[n][0]["perda"] for q in hist[n]] for n in REDES}
    curvas_p = {n: ax_perda.plot([], [], color=cor, lw=2.2)[0] for n, (_, cor) in REDES.items()}
    pontos_p = {n: ax_perda.plot([], [], "o", color=cor, ms=6)[0] for n, (_, cor) in REDES.items()}
    ax_perda.set_yscale("log"); ax_perda.set_ylim(min(min(v) for v in rel.values()) * 0.6, 1.6)
    ax_perda.axvline(adam, color=estilo.TINTA2, lw=0.9, ls=":")
    ax_perda.set_xlabel("Training step"); ax_perda.set_ylabel("Loss / first value")
    ax_perda.set_title("Training loss of each network", fontweight="bold", pad=8)
    fig.text(0.985, 0.012, RODAPE, ha="right", fontsize=8.5, color=estilo.TINTA2, style="italic")

    def quadro(k):
        k = min(k, n_q - 1)
        for n in REDES:
            for linha, it in zip(linhas[n], [int(np.argmin(np.abs(tr[n]["t"] - x))) for x, _, _ in INSTANTES]):
                linha.set_xdata(tr[n]["campos"][k][it])
            h = hist[n][k]
            legendas[n].set_text(f"step {h['passo']:,}   error {100 * h['rmse_m']:.1f} cm")
            x, y = [q["passo"] for q in hist[n][:k + 1]], [100 * q["rmse_m"] for q in hist[n][:k + 1]]
            curvas[n].set_data(x, y); pontos[n].set_data(x[-1:], y[-1:])
            curvas_p[n].set_data(x, rel[n][:k + 1]); pontos_p[n].set_data(x[-1:], rel[n][k:k + 1])
        return []

    FuncAnimation(fig, quadro, frames=list(range(n_q)) + [n_q - 1] * PAUSA).save(SAIDA / "training_networks.gif", writer=PillowWriter(fps=FPS), dpi=100)
    fig.savefig(SAIDA / "training_networks_final.png", dpi=150); plt.close(fig)


def otimizadores():
    """Erro ao longo do treino da mesma rede com quatro otimizadores (mediana e faixa de três sementes)."""
    _estilo()
    conf = {"adam": ("Adam", estilo.CINZA), "adam_lbfgs": ("Adam + L-BFGS (usual recipe)", estilo.AZUL),
            "soap": ("SOAP", estilo.LARANJA), "soap_lbfgs": ("SOAP + L-BFGS", estilo.AQUA)}
    dados = {}
    for nome in conf:
        runs = [json.loads(a.read_text())["hist"] for a in sorted(OTIM.glob(f"exec_nf2011-franco__{nome}_[0-9].json"))]
        n = min(len(r) for r in runs)
        erro = 100 * np.array([[l["rmse_m"] for l in r[:n]] for r in runs])
        dados[nome] = ([l["passo"] for l in runs[0][:n]], np.median(erro, 0), erro.min(0), erro.max(0))
    n_q = min(len(v[0]) for v in dados.values())
    fig, ax = plt.subplots(figsize=(11.0, 6.2))
    fig.subplots_adjust(left=0.085, right=0.7, top=0.86, bottom=0.17)
    fig.suptitle("Same network, same problem, four optimizers", x=0.085, y=0.955, ha="left", fontsize=17, fontweight="bold")
    todos = np.concatenate([v[2] for v in dados.values()] + [v[3] for v in dados.values()])
    ax.set_xlim(0, max(v[0][-1] for v in dados.values()) * 1.01); ax.set_ylim(todos.min() * 0.6, todos.max() * 1.5); ax.set_yscale("log")
    ax.set_xlabel("Training step"); ax.set_ylabel("Error against the reference solution (cm)")
    art = {}
    for nome, (rot, cor) in conf.items():
        art[nome] = (ax.plot([], [], color=cor, lw=2.4)[0], ax.plot([], [], "o", color=cor, ms=6)[0],
                     ax.text(0, 0, "", color=estilo.TINTA, fontsize=9.5, va="center", clip_on=False))
    faixas = []
    fig.text(0.985, 0.03, "Numerical experiment, one soil and one storm; line = median of three runs, band = range. "
             "In five more scenarios the ranking held in four.", ha="right",
             fontsize=8.5, color=estilo.TINTA2, style="italic")

    def quadro(k):
        k = min(k, n_q - 1)
        for f in faixas:
            f.remove()
        faixas.clear()
        fim = []
        for nome, (rot, cor) in conf.items():
            x, med, lo, hi = dados[nome]
            art[nome][0].set_data(x[:k + 1], med[:k + 1]); art[nome][1].set_data(x[k:k + 1], med[k:k + 1])
            faixas.append(ax.fill_between(x[:k + 1], lo[:k + 1], hi[:k + 1], color=cor, alpha=0.15, lw=0))
            fim.append((med[k], nome, x[k]))
        # rótulos diretos à direita, afastados entre si na escala logarítmica
        fim.sort()
        ys = []
        for y, nome, x in fim:
            y = max(y, ys[-1] * 1.75) if ys else y
            ys.append(y)
            art[nome][2].set_position((ax.get_xlim()[1] * 1.012, y)); art[nome][2].set_text(f"{conf[nome][0]}: {dados[nome][1][k]:.2f} cm")
        return []

    FuncAnimation(fig, quadro, frames=list(range(n_q)) + [n_q - 1] * PAUSA).save(SAIDA / "training_optimizers.gif", writer=PillowWriter(fps=FPS), dpi=100)
    fig.savefig(SAIDA / "training_optimizers_final.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    SAIDA.mkdir(parents=True, exist_ok=True)
    redes()
    otimizadores()
    for a in sorted(SAIDA.glob("*.gif")):
        print(f"{a.name}: {a.stat().st_size / 1e6:.1f} MB")
