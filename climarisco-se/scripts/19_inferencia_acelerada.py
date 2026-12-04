"""Calibração bayesiana do modelo físico de deflagração em Nova Friburgo com DADOS REAIS, por três motores:
solucionador puro, rede neural substituta e PINN paramétrica.

DADOS. Chuva: pluviômetro mais próximo do centro do município (observações reunidas no BR-DWGD), com as
falhas preenchidas pela grade do BR-DWGD, 1991-2025. Resposta: registros de desastre ligado a chuva no
município no Atlas Digital de Desastres (arquivo oficial), 1991-2025.

EVENTOS. Os E maiores episódios de chuva de três dias, separados por pelo menos 10 dias. Cada evento é
uma janela de 10 dias, com o pico no oitavo. y_e = 1 se há registro de desastre de 1 dia antes a 3 dias
depois do pico.

MODELO (equações completas em `climarisco/encosta_bayes.py`):
    C(psi) dpsi/dt = d/dz[K(psi)(dpsi/dz + 1)],  topo: fluxo = min(r_e(t), 0,95 Ks),  base: dpsi/dz = 0,  psi(z,0) = psi0
    S_e = max_t gamma_w Se(psi) psi  em z = L - H
    FS_e = tan(phi)/tan(beta) + 2c/(gamma H sin 2beta) - S_e (tan(beta) + cot(beta)) tan(phi)/(gamma H)
    y_e ~ Bernoulli(Phi((1 - FS_e)/s))
    log Ks ~ N(log 0,27; 1,72),  log(-psi0) ~ N(log 0,8; 0,6),  F0 ~ LogNormal(0,334; 0,264),  s ~ MeiaNormal(0,2)
    F0 = tan(phi)/tan(beta) + 2c/(gamma H sin 2beta) é o fator de segurança da encosta saturada; c é relatada como
    coesão equivalente. Prioris sem borda rígida, tiradas dos valores publicados para Nova Friburgo
    (ver climarisco/encosta_bayes.py e dados/solo/).

MOTORES.
    puro   Metropolis dentro de Gibbs; a equação é resolvida em todos os eventos a cada passo.
    rede   Rede neural (log Ks, psi0) -> (S_1..S_E) treinada em um projeto de soluções; depois NUTS.
    pinn   Uma PINN paramétrica por evento, treinada só com a equação; depois NUTS. Por custo, só em um
           subconjunto de eventos; os outros dois motores também rodam nesse subconjunto, para comparar.

A resistência, a espessura e as faixas das prioris vêm de valores publicados para Nova Friburgo
(dados/solo/); a curva de retenção e a declividade seguem hipotéticas. Calibra-se um modelo de encosta
representativa do município contra o registro de desastres. Os resultados medem, antes de tudo, se os
motores acelerados reproduzem a posteriori do motor puro, e a que custo.

Etapas: dados -> projeto -> rede -> pinn -> puro -> puro_sub -> comparacao -> figuras -> resumo
Uso:    python scripts/19_inferencia_acelerada.py [--eventos 60] [--passos 600] [--projeto 200] [--subconjunto 12]
                                                  [--passos-pinn 6000] [--processos 10]
                                                  [--listar | --etapas a,b | --a-partir-de a | --forcar]
Requer: recortes do BR-DWGD (dados_reais.processar_br_dwgd) e a tabela do Atlas (script 10)
"""
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import inferencia  # noqa: E402

inferencia.preparar_cpus()
from climarisco import dados_reais as dr, encosta_bayes as eb  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

b = Bloco("inferencia_acelerada", "real", __doc__)
b.argumento("--eventos", type=int, default=60)
b.argumento("--passos", type=int, default=600, help="passos de Metropolis por cadeia no motor puro")
b.argumento("--projeto", type=int, default=200, help="pontos (Ks, psi0) resolvidos para treinar a rede")
b.argumento("--subconjunto", type=int, default=12, help="eventos com PINN paramétrica")
b.argumento("--passos-pinn", type=int, default=6000)
b.argumento("--processos", type=int, default=10)
COD, MUNICIPIO, CENTRO = 3303401, "Nova Friburgo", (-22.28, -42.53)
ANOS = ("1991-01-01", "2025-12-31")
JANELA, PICO = 10, 7                 # dias da janela e posição do pico (0 = primeiro dia)
SEPARACAO = 10                       # dias mínimos entre picos
ROTULO = {"puro": "Solucionador (puro)", "rede": "Rede neural", "pinn": "PINN paramétrica"}


def _pool(b):
    return get_context("spawn").Pool(b.opcoes.processos)


def _resumo(am):
    """Média, desvio e IC 90% de cada parâmetro, mais o fator de segurança saturado F0 e a fração de amostras
    junto às bordas da caixa de (log Ks, log(-psi0)), que deve ser da ordem da massa da priori ali (0,6%)."""
    col = {p: am[:, i] for i, p in enumerate(eb.PARAMETROS)} | {"F0": eb.FS_BASE + eb.FS_COESAO * am[:, 2]}
    out = {p: {"media": float(v.mean()), "dp": float(v.std()), "ic90": [float(x) for x in np.quantile(v, [0.05, 0.95])]} for p, v in col.items()}
    kn, pn = eb.para_norma(np.log(am[:, 0]), am[:, 1])
    out["junto_as_bordas"] = {"Ks_inferior": float((kn < -0.9).mean()), "Ks_superior": float((kn > 0.9).mean()),
                              "psi0_seco": float((pn > 0.9).mean()), "psi0_umido": float((pn < -0.9).mean()),
                              "coesao_equivalente_negativa": float((am[:, 2] < 0).mean())}
    return out


def _rhat(cadeias):
    """R-hat por parâmetro, de cadeias (n_cadeias, n, 4)."""
    n = cadeias.shape[1]
    W = cadeias.var(1, ddof=1).mean(0)
    B = n * cadeias.mean(1).var(0, ddof=1)
    return {p: float(np.sqrt(((n - 1) / n * W[i] + B[i] / n) / W[i])) for i, p in enumerate(eb.PARAMETROS)}


@b.etapa
def dados(b):
    """Série diária do pluviômetro, eventos de chuva e rótulo de desastre registrado."""
    postos, grade = dr.ler_br_dwgd("postos"), dr.ler_br_dwgd("grade")
    dist = 111.32 * np.hypot((postos["lon"] - CENTRO[1]) * np.cos(np.radians(CENTRO[0])), postos["lat"] - CENTRO[0])
    k = int(np.argmin(np.where(np.isfinite(postos["chuva"]).mean(0) > 0.8, dist, 1e9)))
    posto = pd.Series(postos["chuva"][:, k], index=postos["datas"])
    i, j = int(np.abs(grade["lat"] - CENTRO[0]).argmin()), int(np.abs(grade["lon"] - CENTRO[1]).argmin())
    serie = posto.fillna(pd.Series(grade["chuva"][:, i, j], index=grade["datas"])).loc[ANOS[0]:ANOS[1]]
    r3 = serie.rolling(3).sum()
    picos, usados = [], np.zeros(len(serie), dtype=bool)
    for pos in np.argsort(-r3.fillna(0).to_numpy()):          # do maior para o menor, respeitando a separação
        if len(picos) == b.opcoes.eventos:
            break
        if PICO <= pos < len(serie) - (JANELA - PICO) and not usados[max(0, pos - SEPARACAO):pos + SEPARACAO + 1].any():
            picos.append(pos); usados[pos] = True
    picos = np.sort(picos)
    at = dr.ler("atlas_sudeste_eventos", parse_dates=["data_evento"])
    at = at[(at["cod_ibge"] == COD) & (at["grupo"] != "outros") & at["data_evento"].between(*ANOS)]
    datas_pico = serie.index[picos]
    y = np.array([int(((at["data_evento"] >= d - pd.Timedelta(days=1)) & (at["data_evento"] <= d + pd.Timedelta(days=3))).any()) for d in datas_pico])
    chuvas = np.array([serie.iloc[p - PICO:p - PICO + JANELA].to_numpy() for p in picos])
    casados = [bool(((datas_pico >= d - pd.Timedelta(days=3)) & (datas_pico <= d + pd.Timedelta(days=1))).any()) for d in at["data_evento"]]
    b.salvar_npz("eventos", chuvas=chuvas, y=y, pico=np.array(datas_pico.strftime("%Y-%m-%d")).astype(str), r3=r3.iloc[picos].to_numpy())
    b.parte("dados", {
        "municipio": MUNICIPIO, "periodo": list(ANOS),
        "pluviometro": {"distancia_km": round(float(dist[k]), 1), "dias_com_medida": float(posto.loc[ANOS[0]:ANOS[1]].notna().mean()),
                        "preenchimento": "grade BR-DWGD na célula do centro do município"},
        "eventos": int(len(picos)), "janela_dias": JANELA, "chuva_3_dias_mm": {"min": float(r3.iloc[picos].min()), "max": float(r3.iloc[picos].max())},
        "eventos_com_desastre": int(y.sum()),
        "registros_no_atlas": int(len(at)), "datas_distintas_no_atlas": int(at["data_evento"].nunique()),
        "registros_fora_dos_eventos": [str(d.date()) for d, c in zip(at["data_evento"], casados) if not c],
        "maiores_eventos": [{"pico": str(datas_pico[q].date()), "chuva_3_dias_mm": round(float(r3.iloc[picos[q]]), 0), "desastre": int(y[q])}
                            for q in np.argsort(-r3.iloc[picos].to_numpy())[:8]]})


@b.etapa
def projeto(b):
    """Projeto de experimentos: a equação resolvida em uma amostra de (Ks, psi0) para todos os eventos."""
    e = b.carregar_npz("eventos")
    n = b.opcoes.projeto
    rng = np.random.default_rng(5)
    X = np.column_stack([(rng.permutation(n) + rng.random(n)) / n * 2 - 1 for _ in range(2)])       # hipercubo latino em [-1, 1]^2
    lks, psi0 = eb.de_norma(X[:, 0], X[:, 1])
    casos = [(list(c), np.exp(lks[i]), psi0[i]) for i in range(n) for c in e["chuvas"]]
    t0 = time.monotonic()
    with _pool(b) as pool:
        S = np.array(pool.map(eb.succao_maxima, casos, chunksize=16)).reshape(n, len(e["chuvas"]))
    b.salvar_npz("projeto", X=X, S=S)
    b.parte("projeto", {"pontos": int(n), "solucoes_da_equacao": int(len(casos)), "tempo_s": round(time.monotonic() - t0, 1),
                        "S_kPa": {"min": float(S.min()), "max": float(S.max())}})


@b.etapa
def rede(b):
    """Motor acelerado por rede neural: treina o emulador no projeto (um quinto fica de teste) e roda NUTS."""
    import jax.numpy as jnp
    e, pj = b.carregar_npz("eventos"), b.carregar_npz("projeto")
    n_te = len(pj["X"]) // 5
    t0 = time.monotonic()
    em = eb.treinar_emulador(pj["X"][n_te:], pj["S"][n_te:])
    t_treino = time.monotonic() - t0
    erro = np.asarray(eb.emular(em, pj["X"][:n_te])) - pj["S"][:n_te]
    b.salvar_npz("emulador", **em)
    emj = {k: jnp.asarray(v) for k, v in em.items()}
    am, diag, t_nuts = eb.nuts_acelerado(e["y"], lambda kn, pn: eb.emular(emj, jnp.stack([kn, pn])))
    b.salvar_npz("post_rede", amostras=am)
    b.parte("rede", {"treino": int(len(pj["X"]) - n_te), "teste": int(n_te), "erro_S_kPa": {"rmse": float(np.sqrt(np.mean(erro ** 2))), "max": float(np.abs(erro).max())},
                     "erro_FS": {"rmse": float(eb.FS_SUCCAO * np.sqrt(np.mean(erro ** 2)))}, "tempo_treino_s": round(t_treino, 1),
                     "tempo_nuts_s": round(t_nuts, 1), "diagnostico": diag, "posteriori": _resumo(am)})
    _figura_rede(b)


def _figura_rede(b):
    """Posteriori do motor de rede neural contra a priori, nos quatro parâmetros estimados (log10 Ks, psi0, F0, s)."""
    import matplotlib.pyplot as plt
    import seaborn as sns
    from scipy.stats import halfnorm, lognorm, norm
    from climarisco import estilo
    estilo.aplicar()
    am = b.carregar_npz("post_rede")["amostras"]
    massa = 1 - 2 * norm.cdf(-eb.LARGURA)
    paineis = [("log10 Ks (m/dia)", np.log10(am[:, 0]), tuple(np.array(eb.LIM_LKS) / np.log(10)),
                lambda x: norm.pdf(x * np.log(10), eb.LKS_MU, eb.LKS_DP) * np.log(10) / massa),
               ("ψ0 (m)", am[:, 1], eb.LIM_PSI0, lambda x: norm.pdf(np.log(-x), eb.ETA_MU, eb.ETA_DP) / (-x) / massa),
               ("F0 (fator de segurança saturado)", eb.FS_BASE + eb.FS_COESAO * am[:, 2], (0.4, 2.6), lambda x: lognorm.pdf(x, eb.F0_DP, scale=np.exp(eb.F0_MU))),
               ("s", am[:, 3], (0.0, 0.7), lambda x: halfnorm.pdf(x, scale=eb.S_ESCALA))]
    fig, axs = plt.subplots(1, 4, figsize=(12.6, 3.0), layout="constrained")
    from scipy.stats import gaussian_kde
    for ax, (nome, x, lim, priori) in zip(axs, paineis):
        refl = np.concatenate([x, -x]) if nome == "s" else x                       # s >= 0: reflexão em zero
        banda = 0.9 * min(x.std(), np.subtract(*np.percentile(x, [75, 25])) / 1.34) * len(x) ** -0.2
        g = np.linspace(lim[0] + 1e-6, lim[1] - 1e-6, 400)
        dens = gaussian_kde(refl, bw_method=banda / refl.std(ddof=1))(g) * (2 if nome == "s" else 1)
        ax.fill_between(g, dens, color=estilo.LARANJA, alpha=0.15, lw=0)
        ax.plot(g, dens, color=estilo.LARANJA, lw=1.8)
        ax.plot(g, priori(g), color=estilo.CINZA, lw=1.4, ls="--")
        ax.set_xlim(lim); ax.set_ylim(0, None); ax.set_xlabel(nome); ax.set_yticks([]); ax.grid(axis="y", visible=False)
    axs[0].set_ylabel("Densidade")
    axs[-1].plot([], [], color=estilo.LARANJA, lw=1.8, label="Posteriori"); axs[-1].plot([], [], color=estilo.CINZA, lw=1.4, ls="--", label="Priori")
    axs[-1].legend(fontsize=7.5, loc="upper right")
    sns.despine(fig=fig, left=True)
    b.saida.mkdir(parents=True, exist_ok=True)
    fig.savefig(b.saida / "posteriori_rede.png"); plt.close(fig)


def _subconjunto(e, n):
    """Eventos do subconjunto: todos os com desastre (até n/2), completados pelos de maior chuva sem desastre."""
    pos = np.flatnonzero(e["y"] == 1)[: n // 2]
    neg = [i for i in np.argsort(-e["r3"]) if e["y"][i] == 0][: n - len(pos)]
    return np.sort(np.concatenate([pos, neg]).astype(int))


@b.etapa
def pinn(b):
    """Motor acelerado por PINN: uma PINN paramétrica por evento do subconjunto; os três motores no subconjunto."""
    import jax
    import jax.numpy as jnp
    e, pj, em = b.carregar_npz("eventos"), b.carregar_npz("projeto"), b.carregar_npz("emulador")
    sub = _subconjunto(e, b.opcoes.subconjunto)
    y = e["y"][sub]
    T = float(e["chuvas"].shape[1])
    redes, t0, perdas_finais = [], time.monotonic(), []
    for q, i in enumerate(sub):
        ps, hist = eb.treinar_pinn_parametrica(list(e["chuvas"][i]), passos=b.opcoes.passos_pinn, seed=int(i))
        redes.append(ps); perdas_finais.append(hist[-1][1])
        print(f"   [pinn] evento {q + 1}/{len(sub)} ({e['pico'][i]}): perda final {hist[-1][1]:.2e}, {time.monotonic() - t0:.0f} s", flush=True)
    t_treino = time.monotonic() - t0
    for q, ps in enumerate(redes):
        b.salvar_npz(f"pinn_{q}", **{f"W{k}": W for k, (W, _) in enumerate(ps)}, **{f"b{k}": c for k, (_, c) in enumerate(ps)})
    redes_j = [[(jnp.asarray(W), jnp.asarray(c)) for W, c in ps] for ps in redes]
    f_pinn = lambda kn, pn: jnp.stack([eb.succao_pinn(ps, kn, pn, T) for ps in redes_j])  # noqa: E731
    # exatidão da PINN contra o solucionador, nos pontos do projeto (que ela nunca viu)
    S_pinn = np.asarray(jax.jit(jax.vmap(f_pinn))(jnp.asarray(pj["X"][:, 0]), jnp.asarray(pj["X"][:, 1])))
    erro = S_pinn - pj["S"][:, sub]
    b.salvar_npz("pinn_exatidao", S_pinn=S_pinn, S_ref=pj["S"][:, sub], sub=sub)
    am_p, diag_p, t_p = eb.nuts_acelerado(y, f_pinn)
    emj = {k: jnp.asarray(v) for k, v in em.items()}
    idx = jnp.asarray(sub)
    am_r, diag_r, t_r = eb.nuts_acelerado(y, lambda kn, pn: eb.emular(emj, jnp.stack([kn, pn]))[idx])
    b.salvar_npz("post_sub", rede=am_r, pinn=am_p)
    b.parte("pinn", {
        "eventos_no_subconjunto": int(len(sub)), "com_desastre": int(y.sum()), "picos": [str(x) for x in e["pico"][sub]],
        "pinn": {"passos_por_rede": b.opcoes.passos_pinn, "tempo_treino_s": round(t_treino, 1), "perda_final_mediana": float(np.median(perdas_finais)),
                 "erro_S_kPa": {"rmse": float(np.sqrt(np.mean(erro ** 2))), "max": float(np.abs(erro).max()),
                                "rmse_por_evento": [round(float(x), 3) for x in np.sqrt(np.mean(erro ** 2, axis=0))]},
                 "erro_FS": {"rmse": float(eb.FS_SUCCAO * np.sqrt(np.mean(erro ** 2)))}, "tempo_nuts_s": round(t_p, 1), "diagnostico": diag_p,
                 "solucoes_da_equacao": 0, "posteriori": _resumo(am_p)},
        "rede": {"tempo_nuts_s": round(t_r, 1), "diagnostico": diag_r, "posteriori": _resumo(am_r)}})


def _ess(cadeias):
    """Menor tamanho efetivo de amostra entre os parâmetros, de cadeias (n_cadeias, n, 4)."""
    from numpyro.diagnostics import effective_sample_size
    return {p: round(float(effective_sample_size(cadeias[:, :, i])), 0) for i, p in enumerate(eb.PARAMETROS)}


def _cadeias_puras(b, chuvas, y, sementes, rotulo):
    """Duas cadeias de Metropolis dentro de Gibbs com o solucionador; devolve as cadeias e o resumo."""
    aquec = min(b.opcoes.passos // 3, 500)
    with _pool(b) as pool:
        res = [eb.mcmc_puro(pool, chuvas, y, passos=b.opcoes.passos, aquec=aquec, seed=s, verboso=f"{rotulo}, cadeia {k + 1}")
               for k, s in enumerate(sementes)]
    cad = np.stack([r["amostras"] for r in res])
    return cad, {"cadeias": len(res), "passos": b.opcoes.passos, "aquecimento": aquec, "tempo_s": round(sum(r["tempo_s"] for r in res), 1),
                 "solucoes_da_equacao": int(sum(r["solucoes"] for r in res)), "aceitacao_ks_psi0": [round(r["aceitacao_pde"], 2) for r in res],
                 "rhat": _rhat(cad), "ess": _ess(cad), "posteriori": _resumo(cad.reshape(-1, 4))}


@b.etapa
def puro(b):
    """Motor puro no conjunto completo. Fica depois dos acelerados para que alongar a cadeia não os invalide."""
    e = b.carregar_npz("eventos")
    cad, resumo = _cadeias_puras(b, [list(c) for c in e["chuvas"]], e["y"], (0, 1), "puro")
    b.salvar_npz("post_puro", amostras=cad.reshape(-1, 4), cadeias=cad)
    b.parte("puro", resumo)


@b.etapa
def puro_sub(b):
    """Motor puro no subconjunto de eventos em que a PINN paramétrica foi treinada."""
    e = b.carregar_npz("eventos")
    sub = _subconjunto(e, b.opcoes.subconjunto)
    cad, resumo = _cadeias_puras(b, [list(c) for c in e["chuvas"][sub]], e["y"][sub], (10, 11), "puro, subconjunto")
    b.salvar_npz("post_sub_puro", amostras=cad.reshape(-1, 4), cadeias=cad)
    b.parte("puro_sub", resumo)


def _post_sub(b):
    """Posterioris do subconjunto: rede e PINN (etapa `pinn`) e motor puro (etapa `puro_sub`)."""
    d = b.carregar_npz("post_sub")
    return {"rede": d["rede"], "pinn": d["pinn"], "puro": b.carregar_npz("post_sub_puro")["amostras"]}


def _distancia(a, ref):
    """Para cada parâmetro: diferença das médias em desvios-padrão da referência, e razão dos desvios.
    Ks entra em logaritmo, que é a escala em que a priori é uniforme."""
    a, ref = (np.column_stack([np.log(v[:, 0]), v[:, 1:]]) for v in (a, ref))
    return {p: {"dif_media_em_dp": float((a[:, i].mean() - ref[:, i].mean()) / ref[:, i].std()), "razao_dp": float(a[:, i].std() / ref[:, i].std())}
            for i, p in enumerate(eb.PARAMETROS)}


@b.etapa
def comparacao(b):
    """Os motores acelerados reproduzem a posteriori do puro? A que custo? E o que o modelo calibrado diz dos eventos?"""
    from scipy.stats import norm
    from sklearn.metrics import roc_auc_score
    e, pj, p = b.carregar_npz("eventos"), b.carregar_npz("projeto"), b.partes()
    em = b.carregar_npz("emulador")
    pp, pr_, ps = b.carregar_npz("post_puro")["amostras"], b.carregar_npz("post_rede")["amostras"], _post_sub(b)
    t_rede = p["projeto"]["tempo_s"] + p["rede"]["tempo_treino_s"] + p["rede"]["tempo_nuts_s"]
    t_pinn = p["pinn"]["pinn"]["tempo_treino_s"] + p["pinn"]["pinn"]["tempo_nuts_s"]
    # preditiva por evento com a posteriori da rede (avaliação barata): P(desastre) e FS
    kn, pn = eb.para_norma(np.log(pr_[:, 0]), pr_[:, 1])
    S = np.asarray(eb.emular(em, np.column_stack([kn, pn])))                       # (amostras, eventos)
    fs = eb.fs_de(S, pr_[:, 2:3])
    prob = norm.cdf((1 - fs) / pr_[:, 3:4]).mean(0)
    y = e["y"]
    em2011 = np.flatnonzero((e["pico"] >= "2011-01-11") & (e["pico"] <= "2011-01-15"))      # o pico é o fim dos três dias mais chuvosos
    i11 = int(em2011[0]) if len(em2011) else None
    b.salvar_npz("preditiva", prob=prob, fs_media=fs.mean(0), y=y)
    b.parte("comparacao", {
        "conjunto_completo": {
            "eventos": int(len(y)), "rede_contra_puro": _distancia(pr_, pp),
            "tempo_s": {"puro": p["puro"]["tempo_s"], "rede_total": round(t_rede, 1), "rede_projeto": p["projeto"]["tempo_s"],
                        "rede_treino": p["rede"]["tempo_treino_s"], "rede_nuts": p["rede"]["tempo_nuts_s"]},
            "solucoes_da_equacao": {"puro": p["puro"]["solucoes_da_equacao"], "rede": p["projeto"]["solucoes_da_equacao"]},
            "aceleracao_da_rede": round(p["puro"]["tempo_s"] / t_rede, 1)},
        "subconjunto": {
            "eventos": p["pinn"]["eventos_no_subconjunto"], "rede_contra_puro": _distancia(ps["rede"], ps["puro"]),
            "pinn_contra_puro": _distancia(ps["pinn"], ps["puro"]),
            "tempo_s": {"puro": p["puro_sub"]["tempo_s"], "pinn_total": round(t_pinn, 1), "pinn_treino": p["pinn"]["pinn"]["tempo_treino_s"],
                        "pinn_nuts": p["pinn"]["pinn"]["tempo_nuts_s"], "rede_nuts": p["pinn"]["rede"]["tempo_nuts_s"]},
            "aceleracao_da_pinn": round(p["puro_sub"]["tempo_s"] / t_pinn, 2)},
        "modelo_calibrado": {
            "prob_media_nos_eventos_com_desastre": float(prob[y == 1].mean()), "prob_media_nos_eventos_sem_desastre": float(prob[y == 0].mean()),
            "auc_na_amostra": float(roc_auc_score(y, prob)), "brier": float(np.mean((prob - y) ** 2)), "brier_da_frequencia_base": float(y.mean() * (1 - y.mean())),
            "evento_de_janeiro_de_2011": None if i11 is None else {"prob_de_desastre": float(prob[i11]), "fs_medio": float(fs[:, i11].mean()),
                                                                 "fs_ic90": [float(x) for x in np.quantile(fs[:, i11], [0.05, 0.95])]},
            "nota": "Avaliação na própria amostra de calibração: mede ajuste, não previsão."}})


@b.etapa
def figuras(b):
    """Posterioris por motor (KDE, conjunto completo e subconjunto), traços das cadeias, exatidão dos substitutos e custo."""
    import matplotlib.pyplot as plt
    from climarisco import estilo
    estilo.aplicar()
    cor = {"puro": estilo.TINTA, "rede": estilo.LARANJA, "pinn": estilo.AZUL}
    nomes = ["log10 Ks (m/dia)", "ψ0 (m)", "F0 (fator de segurança saturado)", "s"]
    # nas escalas em que os parâmetros são estimados: Ks em log10 (a priori cobre mais de três ordens de grandeza) e F0 no lugar da coesão equivalente
    lg = lambda a: np.concatenate([np.log10(a[..., :1]), a[..., 1:2], eb.FS_BASE + eb.FS_COESAO * a[..., 2:3], a[..., 3:]], axis=-1)      # noqa: E731
    pp, pr_, ps, p = lg(b.carregar_npz("post_puro")["amostras"]), lg(b.carregar_npz("post_rede")["amostras"]), {k: lg(v) for k, v in _post_sub(b).items()}, b.partes()
    from scipy.stats import halfnorm, lognorm, norm
    import seaborn as sns
    # suporte de cada parâmetro (None = sem limite) e densidade da priori nesse suporte
    suporte = [tuple(np.array(eb.LIM_LKS) / np.log(10)), eb.LIM_PSI0, (None, None), (0.0, None)]
    massa = 1 - 2 * norm.cdf(-eb.LARGURA)                                            # massa da normal dentro da caixa
    priori = [lambda x: norm.pdf(x * np.log(10), eb.LKS_MU, eb.LKS_DP) * np.log(10) / massa,
              lambda x: norm.pdf(np.log(-x), eb.ETA_MU, eb.ETA_DP) / (-x) / massa,
              lambda x: lognorm.pdf(x, eb.F0_DP, scale=np.exp(eb.F0_MU)),
              lambda x: halfnorm.pdf(x, scale=eb.S_ESCALA)]

    def kde(ax, x, lim, **kw):
        """KDE gaussiana do seaborn com reflexão nas bordas do suporte: sem ela a densidade cai artificialmente
        junto aos limites da priori. A banda é a de Silverman das amostras originais. Devolve o número de cópias
        (a curva desenhada é a densidade dividida por ele)."""
        copias = [x] + [2 * v - x for v in lim if v is not None]
        tudo = np.concatenate(copias)
        banda = 0.9 * min(x.std(), np.subtract(*np.percentile(x, [75, 25])) / 1.34) * len(x) ** -0.2
        sns.kdeplot(x=tudo, ax=ax, bw_method=banda / tudo.std(ddof=1), clip=(lim[0], lim[1]), gridsize=400, **kw)
        return len(copias)

    fig, axs = plt.subplots(2, 4, figsize=(12.6, 5.8), layout="constrained")
    for linha, conj, rot in ((0, {"puro": pp, "rede": pr_}, f"{p['dados']['eventos']} eventos"),
                             (1, {k: ps[k] for k in ("puro", "rede", "pinn")}, f"{p['pinn']['eventos_no_subconjunto']} eventos")):
        for j in range(4):
            ax = axs[linha, j]
            lo = suporte[j][0] if suporte[j][0] is not None else min(np.quantile(a[:, j], 0.005) for a in conj.values())
            hi = suporte[j][1] if suporte[j][1] is not None else max(np.quantile(a[:, j], 0.995) for a in conj.values())
            for k, a in conj.items():
                n = kde(ax, a[:, j], suporte[j], color=cor[k], lw=1.8, fill=True, alpha=0.10, label=ROTULO[k])
                kde(ax, a[:, j], suporte[j], color=cor[k], lw=1.8)
            x = np.linspace(lo + 1e-6, hi, 300)
            ax.plot(x, priori[j](x) / n, color=estilo.CINZA, lw=1.2, ls="--", label="Priori")
            ax.set_xlim(lo, hi); ax.set_ylim(0, None); ax.set_xlabel(nomes[j]); ax.set_yticks([]); ax.set_ylabel("")
            if j == 0:
                ax.set_ylabel(f"Densidade a posteriori\n({rot})")
        axs[linha, 3].legend(fontsize=7, loc="upper right")
    sns.despine(fig=fig, left=True)
    fig.suptitle(f"{MUNICIPIO}: posteriori dos parâmetros por motor de inferência", fontsize=10, x=0.01, ha="left", color=estilo.TINTA2)
    fig.savefig(b.saida / "posteriori_por_motor.png"); plt.close(fig)

    # traços das cadeias: uma coluna por motor e conjunto, uma linha por parâmetro
    nuts = lambda am: am.reshape(eb.CADEIAS_NUTS, -1, 4)                     # noqa: E731  get_samples() concatena as cadeias em ordem
    paineis = [("puro", f"Solucionador\n{p['dados']['eventos']} eventos", lg(b.carregar_npz("post_puro")["cadeias"])),
               ("rede", f"Rede neural\n{p['dados']['eventos']} eventos", nuts(pr_)),
               ("puro", f"Solucionador\n{p['pinn']['eventos_no_subconjunto']} eventos", lg(b.carregar_npz("post_sub_puro")["cadeias"])),
               ("rede", f"Rede neural\n{p['pinn']['eventos_no_subconjunto']} eventos", nuts(ps["rede"])),
               ("pinn", f"PINN paramétrica\n{p['pinn']['eventos_no_subconjunto']} eventos", nuts(ps["pinn"]))]
    fig, axs = plt.subplots(4, len(paineis), figsize=(13.2, 6.6), layout="constrained", sharey="row")
    for q, (k, tit, cad) in enumerate(paineis):
        for j in range(4):
            ax = axs[j, q]
            for i in list(range(1, len(cad))) + [0]:                             # a cadeia 1, na cor do motor, por cima das demais
                sns.lineplot(x=np.arange(cad[i].shape[0]), y=cad[i][:, j], ax=ax, color=cor[k] if i == 0 else estilo.CINZA, lw=0.5, alpha=0.9, errorbar=None)
            ax.set_xlim(0, cad.shape[1]); ax.grid(axis="x", visible=False)
            ax.set_ylabel(nomes[j].split(" (fator")[0] if q == 0 else ""); ax.set_xlabel("Amostra após o aquecimento" if j == 3 else "")   # rótulo curto: cabe na altura do painel
            if j < 3:
                ax.set_xticklabels([])
        axs[0, q].set_title(tit, fontsize=9)
    fig.suptitle(f"{MUNICIPIO}: traços das cadeias por motor (cadeia 1 na cor do motor, as demais em cinza)", fontsize=10, x=0.01, ha="left", color=estilo.TINTA2)
    fig.savefig(b.saida / "cadeias_por_motor.png"); plt.close(fig)

    pj, em, ex = b.carregar_npz("projeto"), b.carregar_npz("emulador"), b.carregar_npz("pinn_exatidao")
    n_te = len(pj["X"]) // 5
    fig, axs = plt.subplots(1, 3, figsize=(12.4, 3.7), layout="constrained")
    for ax, (ref, est, k, tit) in zip(axs[:2], ((pj["S"][:n_te].ravel(), np.asarray(eb.emular(em, pj["X"][:n_te])).ravel(), "rede", "Rede neural (pontos de teste)"),
                                                  (ex["S_ref"].ravel(), ex["S_pinn"].ravel(), "pinn", "PINN paramétrica (sem dados do solucionador)"))):
        lim = [min(ref.min(), est.min()) - 0.1, max(ref.max(), est.max()) + 0.1]
        ax.plot(lim, lim, color=estilo.EIXO, lw=1)
        ax.scatter(ref, est, s=5, color=cor[k], alpha=0.4, linewidths=0)
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
        ax.set_xlabel("Tensão de sucção máxima, solucionador (kPa)"); ax.set_ylabel("Substituto (kPa)"); ax.set_title(tit)
    c = p["comparacao"]
    itens = [("Solucionador\n(completo)", c["conjunto_completo"]["tempo_s"]["puro"], "puro"), ("Rede neural\n(completo)", c["conjunto_completo"]["tempo_s"]["rede_total"], "rede"),
             ("Solucionador\n(subconjunto)", c["subconjunto"]["tempo_s"]["puro"], "puro"), ("PINN\n(subconjunto)", c["subconjunto"]["tempo_s"]["pinn_total"], "pinn")]
    barras = axs[2].bar([i[0] for i in itens], [i[1] / 60 for i in itens], color=[cor[i[2]] for i in itens], width=0.6)
    axs[2].bar_label(barras, fmt="%.1f", fontsize=8, padding=2, color=estilo.TINTA)
    axs[2].grid(axis="x", visible=False); axs[2].set_ylabel("Tempo total (min)"); axs[2].set_title("Custo da inferência")
    axs[2].tick_params(axis="x", labelsize=7)
    fig.savefig(b.saida / "substitutos_e_custo.png"); plt.close(fig)

    pr2, e = b.carregar_npz("preditiva"), b.carregar_npz("eventos")
    ordem = np.argsort(e["r3"])
    fig, ax = plt.subplots(figsize=(8.4, 3.4), layout="constrained")
    ax.scatter(e["r3"][ordem], pr2["prob"][ordem], s=22, c=[estilo.VERMELHO if v else estilo.CINZA for v in pr2["y"][ordem]], linewidths=0, zorder=3)
    ax.scatter([], [], s=22, color=estilo.VERMELHO, label="Evento com desastre registrado"); ax.scatter([], [], s=22, color=estilo.CINZA, label="Sem registro")
    ax.set_xlabel("Chuva de 3 dias no pluviômetro (mm)"); ax.set_ylabel("Probabilidade de desastre (posteriori)")
    ax.set_title(f"{MUNICIPIO}, 1991-2025: modelo calibrado"); ax.legend(fontsize=7, loc="upper left")
    fig.savefig(b.saida / "modelo_calibrado.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/real/inferencia_acelerada/resumo.json."""
    out = {"aviso": "DADOS REAIS (pluviômetro do BR-DWGD e Atlas de Desastres). Resistência, espessura e prioris de valores publicados para Nova Friburgo; curva de retenção e declividade hipotéticas; "
                    "calibra-se uma encosta representativa contra o registro de desastres do município.",
           "fixos": {"H_m": eb.H, "beta_graus": round(float(np.degrees(eb.BETA)), 1), "phi_graus": round(float(np.degrees(eb.PHI)), 1), "gama_kN_m3": eb.GAMA, "solo": "franco (van Genuchten: theta_r 0,08; theta_s 0,43; alpha 2; n 1,6)"},
           **b.partes()}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    b.executar()
