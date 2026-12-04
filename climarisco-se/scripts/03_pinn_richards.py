"""Artigo 2, núcleo físico: verificação da PINN de Richards e problema inverso.

EXPERIMENTO NUMÉRICO com solo e chuva idealizados (não é um sítio real).

Etapas: verificacao -> referencia -> direto_treino -> direto_avaliacao -> inverso_dados
        -> inverso_treino -> inverso_sem_ruido -> figuras -> resumo
Uso:    python scripts/03_pinn_richards.py [--listar | --etapas a,b | --a-partir-de a | --forcar]
                                           [--adam 8000] [--lbfgs 4000]
Precisão simples por padrão; CLIMARISCO_PINN_X64=1 liga a dupla (cerca de 2x mais lenta).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import estilo, pinn_richards as pr  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

b = Bloco("pinn", "simulacao", __doc__)
b.argumento("--adam", type=int, default=8000, help="passos de Adam")
b.argumento("--lbfgs", type=int, default=4000, help="passos de L-BFGS depois do Adam")
SOLO, CEN = pr.Solo(), pr.Cenario()
KS_INICIAIS = (0.15, 1.2)            # chutes abaixo e acima da verdade
PROF_SENSORES = (0.3, 0.75, 1.2)     # m
RUIDO_SENSOR = 0.02                  # m


@b.etapa
def verificacao(b):
    """Confere as derivadas por propagação de Taylor contra diferenciação automática."""
    dif = pr.verificar_derivadas()
    limite = 1e-10 if pr.X64 else 1e-4
    assert dif < limite, f"derivadas divergem: {dif}"
    b.parte("verificacao", {"precisao": "dupla" if pr.X64 else "simples", "dif_max_derivadas": dif})


@b.etapa
def referencia(b):
    """Solução de referência por volumes finitos + BDF com jacobiano tridiagonal."""
    z, t, psi = pr.referencia(SOLO, CEN)
    b.salvar_npz("referencia", z=z, t=t, psi=psi)


@b.etapa
def direto_treino(b):
    """Treina a PINN do problema direto: Adam e depois L-BFGS; grava pesos e histórico."""
    t0 = time.monotonic()
    par, hist = pr.treinar(SOLO, CEN, passos=b.opcoes.adam, passos_lbfgs=b.opcoes.lbfgs)
    pr.salvar_par(b.arq("direto_pesos.npz"), par)
    b.salvar_json("direto_hist", hist)
    b.parte("direto_treino", {"passos_adam": b.opcoes.adam, "passos_lbfgs": b.opcoes.lbfgs,
                              "tempo_s": round(time.monotonic() - t0, 1), "perda_final": hist[-1]})


@b.etapa
def direto_avaliacao(b):
    """Erro da PINN contra a referência e fator de segurança ao longo do evento."""
    r = b.carregar_npz("referencia")
    z, t, ref = r["z"], r["t"], r["psi"]
    pin = pr.avaliar(pr.carregar_par(b.arq("direto_pesos.npz")), CEN, z, t)
    erro = pin - ref
    prof = CEN.L - z
    masc = prof >= 0.3                                    # o termo de coesão diverge na superfície
    fs_ref = pr.fator_seguranca(ref[:, masc], prof[masc][None, :], SOLO).min(1)
    fs_pin = pr.fator_seguranca(pin[:, masc], prof[masc][None, :], SOLO).min(1)
    b.salvar_npz("direto_avaliacao", pin=pin, fs_ref=fs_ref, fs_pin=fs_pin)
    b.parte("direto_avaliacao", {
        "direto": {"rmse_m": float(np.sqrt(np.mean(erro ** 2))),
                   "erro_rel_L2": float(np.linalg.norm(erro) / np.linalg.norm(ref - CEN.psi0)),
                   "erro_max_m": float(np.abs(erro).max()), "erro_abs_p95_m": float(np.quantile(np.abs(erro), 0.95))},
        "fs": {"fs_inicial": float(fs_ref[0]), "fs_min_ref": float(fs_ref.min()), "fs_min_pinn": float(fs_pin.min()),
               "t_fs_min_ref_dias": float(t[np.argmin(fs_ref)]), "t_fs_min_pinn_dias": float(t[np.argmin(fs_pin)]),
               "rmse_fs_min_serie": float(np.sqrt(np.mean((fs_ref - fs_pin) ** 2)))}})


@b.etapa
def inverso_dados(b):
    """Leituras sintéticas de três tensiômetros: referência amostrada mais ruído gaussiano."""
    r = b.carregar_npz("referencia")
    z, t, ref = r["z"], r["t"], r["psi"]
    rng = np.random.default_rng(0)
    t_sens = np.arange(0.05, CEN.T + 1e-9, 0.05)
    iz = [np.argmin(np.abs((CEN.L - z) - p)) for p in PROF_SENSORES]
    it = [np.argmin(np.abs(t - x)) for x in t_sens]
    Zs, Ts = np.meshgrid(z[iz], t[it])
    psi = ref[np.ix_(it, iz)] + rng.normal(0, RUIDO_SENSOR, (len(it), len(iz)))
    b.salvar_npz("sensores", z=Zs.ravel(), t=Ts.ravel(), psi=psi.ravel())


@b.etapa
def inverso_treino(b):
    """Problema inverso: recupera Ks a partir dos sensores, de dois chutes iniciais.
    Cada chute tem cache próprio; apague cache/pinn/inverso_ks0_*.json para refazer um só."""
    import jax.numpy as jnp
    r, s = b.carregar_npz("referencia"), b.carregar_npz("sensores")
    obs = (jnp.asarray(s["z"]), jnp.asarray(s["t"]), jnp.asarray(s["psi"]))
    ajustes = []
    for i, ks0 in enumerate(KS_INICIAIS):
        arq = b.arq(f"inverso_ks0_{ks0}.json")
        if arq.exists() and not b.opcoes.forcar:
            ajustes.append(json.loads(arq.read_text()))
            continue
        t0 = time.monotonic()
        par, hist = pr.treinar(SOLO, CEN, passos=b.opcoes.adam, passos_lbfgs=b.opcoes.lbfgs, obs=obs,
                               inferir_Ks=True, Ks_inicial=ks0, seed=10 + i, verboso=False)
        pin = pr.avaliar(par, CEN, r["z"], r["t"])
        ks = float(np.exp(par["logKs"]))
        aj = {"Ks_inicial": ks0, "Ks_estimado": ks, "erro_rel_Ks": ks / SOLO.Ks - 1,
              "rmse_psi_m": float(np.sqrt(np.mean((pin - r["psi"]) ** 2))), "tempo_s": round(time.monotonic() - t0, 1),
              "trajetoria_Ks": [(h["passo"], round(h["Ks"], 4)) for h in hist[::4]]}
        arq.write_text(json.dumps(aj))
        print("  ", {k: v for k, v in aj.items() if k != "trajetoria_Ks"}, flush=True)
        ajustes.append(aj)
    b.parte("inverso_treino", {"Ks_verdadeiro": SOLO.Ks, "n_obs": int(len(s["psi"])), "ruido_m": RUIDO_SENSOR,
                               "passos_adam": b.opcoes.adam, "passos_lbfgs": b.opcoes.lbfgs, "ajustes": ajustes})


@b.etapa
def inverso_sem_ruido(b):
    """Controle: o mesmo problema inverso com leituras sem ruído. Separa o erro do método
    (deve ficar perto de zero) do erro de estimação causado pelo ruído dos sensores."""
    import jax.numpy as jnp
    r, s = b.carregar_npz("referencia"), b.carregar_npz("sensores")
    iz = [np.argmin(np.abs(r["z"] - z)) for z in s["z"]]
    it = [np.argmin(np.abs(r["t"] - t)) for t in s["t"]]
    obs = (jnp.asarray(s["z"]), jnp.asarray(s["t"]), jnp.asarray(r["psi"][it, iz]))
    t0 = time.monotonic()
    par, _ = pr.treinar(SOLO, CEN, passos=b.opcoes.adam, passos_lbfgs=b.opcoes.lbfgs, obs=obs,
                        inferir_Ks=True, Ks_inicial=KS_INICIAIS[0], seed=10, verboso=False)
    ks = float(np.exp(par["logKs"]))
    b.parte("inverso_sem_ruido", {"Ks_inicial": KS_INICIAIS[0], "Ks_estimado": ks, "erro_rel_Ks": ks / SOLO.Ks - 1,
                                  "tempo_s": round(time.monotonic() - t0, 1)})


@b.etapa
def figuras(b):
    """Perfis de psi, mapa do erro e fator de segurança: PINN contra referência."""
    import matplotlib.pyplot as plt
    estilo.aplicar()
    r, a = b.carregar_npz("referencia"), b.carregar_npz("direto_avaliacao")
    z, t, ref, pin = r["z"], r["t"], r["psi"], a["pin"]
    prof = CEN.L - z
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.5))
    ax = axs[0]
    for i, td in enumerate([0.25, 0.5, 0.9, 1.5]):
        k = np.argmin(np.abs(t - td))
        ax.plot(ref[k], prof, color=estilo.SERIES[i], lw=2, label=f"t = {td} d")
        ax.plot(pin[k], prof, color=estilo.TINTA, lw=1, ls="--")
    ax.plot([], [], color=estilo.TINTA, lw=1, ls="--", label="PINN")
    ax.invert_yaxis(); ax.set_xlabel("Carga de pressão ψ (m)"); ax.set_ylabel("Profundidade (m)")
    ax.set_title("Perfis de ψ: referência (cor) e PINN (tracejado)"); ax.legend(fontsize=7)
    ax = axs[1]
    im = ax.pcolormesh(t, prof, np.abs(pin - ref).T, cmap="Blues", shading="auto")
    ax.invert_yaxis(); ax.set_xlabel("Tempo (dias)"); ax.set_ylabel("Profundidade (m)")
    ax.set_title("Erro absoluto |ψ PINN − ψ referência| (m)"); fig.colorbar(im, ax=ax)
    ax = axs[2]
    ax.plot(t, a["fs_ref"], color=estilo.AZUL, label="Referência")
    ax.plot(t, a["fs_pin"], color=estilo.TINTA, lw=1, ls="--", label="PINN")
    ax.axhline(1, color=estilo.VERMELHO, lw=0.8); ax.axvspan(CEN.t1, CEN.t2, color=estilo.CINZA, alpha=0.15, lw=0)
    ax.text((CEN.t1 + CEN.t2) / 2, ax.get_ylim()[1], "chuva", ha="center", va="top", fontsize=7, color=estilo.TINTA2)
    ax.set_xlabel("Tempo (dias)"); ax.set_ylabel("FS mínimo no perfil (≥ 0,3 m)")
    ax.set_title("Fator de segurança durante o evento"); ax.legend(fontsize=7)
    estilo.marca_simulacao(fig); fig.tight_layout(); fig.savefig(b.saida / "pinn_direto.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/simulacao/pinn/resumo.json."""
    p = b.partes()
    out = {"aviso": "EXPERIMENTO NUMERICO: solo e chuva idealizados; nao e um sitio real",
           **pr.descrever(SOLO, CEN), "verificacao": p["verificacao"],
           "direto": {**p["direto_treino"], **p["direto_avaliacao"]["direto"]},
           "fs": p["direto_avaliacao"]["fs"], "inverso": p["inverso_treino"],
           "inverso_sem_ruido": p["inverso_sem_ruido"]}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    b.executar()
