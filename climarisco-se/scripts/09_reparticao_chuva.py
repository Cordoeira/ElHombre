"""O dia da chuva como incerteza: quanto a estabilidade da encosta depende de uma informação que o
produto de chuva não tem?

No CHIRPS o total de cinco dias (pêntada) é o dado; a repartição entre os dias é emprestada de outro
produto. Aqui o total de cada pêntada do evento de janeiro de 2011 em Nova Friburgo é mantido, e a
repartição é sorteada de três bibliotecas de repartições observadas em pêntadas chuvosas de novembro
a março no RJ: as do CHIRPS rnl, as do CHIRPS sat e as dos pluviômetros (BR-DWGD, 1961-2025). O
pluviômetro mais próximo do centro do município dá a chuva medida no evento, como referência. Cada repartição vira uma chuva diária, a equação de Richards é
resolvida e o fator de segurança mínimo é guardado.

O solo e a encosta são os da calibração bayesiana contra o registro de desastres (script 19): geometria e
resistência de valores publicados para Nova Friburgo, e (Ks, psi0, c, s) da posteriori. Para cada chuva,
    S    = max_t gamma_w Se(psi) psi  na profundidade H      (equação de Richards, climarisco/encosta_bayes.py)
    FS   = tan(phi)/tan(beta) + 2c/(gamma H sin 2beta) - S (tan beta + cot beta) tan(phi)/(gamma H)
    p    = E_posteriori[ Phi((1 - FS)/s) ]                    probabilidade de desastre do modelo calibrado

Três perguntas:
  A  Só a repartição, com o solo na mediana da posteriori: qual é a distribuição do fator de segurança, e
     onde caem as séries diárias publicadas dentro dela?
  B  Repartição contra solo: quanto da variância do fator de segurança vem do dia da chuva e quanto do solo,
     com o solo sorteado da posteriori? E como a probabilidade de desastre varia com a repartição?
  C  Aceleração: um substituto treinado nas simulações repõe o solucionador? Com que erro?

EXPERIMENTO NUMÉRICO: totais de pêntada reais (CHIRPS v3), repartição sorteada, solo da posteriori calibrada.

Etapas: biblioteca -> conjunto_a -> conjunto_b -> grade -> analise -> substituto -> figuras -> resumo
Uso:    python scripts/09_reparticao_chuva.py [--n-a 1000] [--n-b 3000] [--processos 8] [--n-grade 150] [--sorteios 48]
                                              [--listar | --etapas a,b | --a-partir-de a | --forcar]
Requer: scripts/19_inferencia_acelerada.py (posteriori), scripts/11_chuva_rj.py (rnl e sat) e os recortes do BR-DWGD
        (python -m climarisco.download br_dwgd; dados_reais.processar_br_dwgd())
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
from climarisco import dados_reais as dr, encosta_bayes as eb, pinn_richards as pr  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

b = Bloco("reparticao_chuva", "simulacao", __doc__)
b.argumento("--n-a", type=int, default=1000, help="repartições sorteadas com o solo fixo")
b.argumento("--n-b", type=int, default=3000, help="simulações com repartição e solo sorteados")
b.argumento("--processos", type=int, default=8)
b.argumento("--n-grade", type=int, default=150, help="repartições de cada biblioteca na grade repartição x solo")
b.argumento("--sorteios", type=int, default=48, help="sorteios da posteriori na grade repartição x solo")
COD, MUNICIPIO = 3303401, "Nova Friburgo"
CENTRO = (-22.28, -42.53)            # centro urbano de Nova Friburgo (lat, lon)
PENTADAS = [("2011-01-06", "2011-01-10"), ("2011-01-11", "2011-01-15"), ("2011-01-16", "2011-01-20")]
MIN_PENTADA = 20.0                   # mm: só pêntadas chuvosas entram na biblioteca de repartições
POSTERIORI = RAIZ / "cache" / "inferencia_acelerada" / "post_rede.npz"   # (Ks, psi0, c, s), motor de rede neural


def _pentada(datas):
    return datas.year * 1000 + datas.month * 10 + np.minimum((datas.day - 1) // 5, 5)


def _posteriori():
    return np.load(POSTERIORI)["amostras"]


def _s_inicial(psi0):
    """Tensão de sucção antes da chuva, kPa."""
    return float(eb.GW * pr.Se(np.array(psi0), eb.SOLO, xp=np) * psi0)


def _rodar(b, casos):
    """Tensão de sucção máxima de cada caso (chuva diária em mm, Ks, psi0), pelo solucionador, em processos separados."""
    t0 = time.monotonic()
    with get_context("spawn").Pool(b.opcoes.processos) as pool:
        out = pool.map(eb.succao_maxima, [(list(map(float, c)), float(k), float(q)) for c, k, q in casos], chunksize=8)
    return np.array(out), time.monotonic() - t0


def _sortear(rng, totais, bib, n):
    """n chuvas diárias: em cada pêntada, o total observado vezes uma repartição sorteada da biblioteca."""
    idx = rng.integers(0, len(bib), (n, len(totais)))
    return (bib[idx] * np.asarray(totais)[None, :, None]).reshape(n, -1)


def _fracoes(tabela: "pd.DataFrame", maximo: int = 20000, seed: int = 0) -> np.ndarray:
    """Repartições observadas: pêntadas de cinco dias, de novembro a março, completas e com pelo menos
    MIN_PENTADA mm, em todas as colunas da tabela (dias x locais). Devolve (n, 5), cada linha somando 1."""
    chuvosa = tabela[tabela.index.month.isin([11, 12, 1, 2, 3])]
    fracoes = []
    for _, g in chuvosa.groupby(_pentada(chuvosa.index)):
        if len(g) != 5:                                     # a última pêntada do mês pode ter 3 a 6 dias
            continue
        v = g.to_numpy().T                                  # (locais, 5 dias)
        ok = np.isfinite(v).all(1) & (np.nansum(v, 1) >= MIN_PENTADA)
        fracoes.append(v[ok] / v[ok].sum(1, keepdims=True))
    f = np.concatenate(fracoes)
    if len(f) > maximo:
        f = f[np.random.default_rng(seed).choice(len(f), maximo, replace=False)]
    return f


@b.etapa
def biblioteca(b):
    """Totais de pêntada do evento em Nova Friburgo e três bibliotecas de repartições observadas no RJ:
    CHIRPS rnl, CHIRPS sat e pluviômetros (BR-DWGD). Mais o pluviômetro mais próximo do centro do município."""
    t = {p: dr.ler_chuva_rj(p) for p in ("rnl", "sat")}
    nf = {p: t[p][COD] for p in t}
    diaria = {p: np.concatenate([nf[p].loc[a:c].to_numpy() for a, c in PENTADAS]) for p in t}
    totais = [float(nf["rnl"].loc[a:c].sum()) for a, c in PENTADAS]
    postos = dr.ler_br_dwgd("postos")
    tab_postos = pd.DataFrame(postos["chuva"], index=postos["datas"])
    bib = {"rnl": _fracoes(t["rnl"]), "sat": _fracoes(t["sat"]), "postos": _fracoes(tab_postos)}
    # pluviômetro mais próximo do centro de Nova Friburgo com os 15 dias do evento
    dist = 111.32 * np.hypot((postos["lon"] - CENTRO[1]) * np.cos(np.radians(CENTRO[0])), postos["lat"] - CENTRO[0])
    evento = tab_postos.loc[PENTADAS[0][0]:PENTADAS[-1][1]]
    completos = np.flatnonzero(np.isfinite(evento.to_numpy()).all(0))
    k = int(completos[np.argmin(dist[completos])])
    posto = evento[k].to_numpy()
    b.salvar_npz("biblioteca", totais=np.array(totais), diaria_rnl=diaria["rnl"], diaria_sat=diaria["sat"], diaria_posto=posto,
                 **{f"fracoes_{n}": v for n, v in bib.items()})
    maior = lambda f: {"mediana": float(np.median(f.max(1))), "p10": float(np.quantile(f.max(1), 0.1)), "p90": float(np.quantile(f.max(1), 0.9))}  # noqa: E731
    b.parte("biblioteca", {
        "municipio": MUNICIPIO, "pentadas": [f"{a} a {c}" for a, c in PENTADAS], "totais_chirps_mm": [round(v, 1) for v in totais],
        "bibliotecas": {n: {"reparticoes": int(len(v)), "maior_fracao_em_um_dia": maior(v)} for n, v in bib.items()},
        "anos": {"rnl": [int(t["rnl"].index.year.min()), int(t["rnl"].index.year.max())], "sat": [int(t["sat"].index.year.min()), int(t["sat"].index.year.max())],
                 "postos": [int(postos["datas"].year.min()), int(postos["datas"].year.max())]},
        "evento_mm_por_dia": {"rnl": diaria["rnl"].round(1).tolist(), "sat": diaria["sat"].round(1).tolist(), "posto": posto.round(1).tolist()},
        "posto": {"distancia_km": round(float(dist[k]), 1), "lat": float(postos["lat"][k]), "lon": float(postos["lon"][k]), "alt_m": float(postos["alt"][k]),
                  "totais_por_pentada_mm": [round(float(posto[i:i + 5].sum()), 1) for i in (0, 5, 10)], "maior_dia_mm": float(posto.max())},
        "maior_fracao_em_um_dia_no_evento": {n: [round(float(v[i:i + 5].max() / v[i:i + 5].sum()), 2) for i in (0, 5, 10)]
                                             for n, v in (("rnl", diaria["rnl"]), ("sat", diaria["sat"]), ("posto", posto))}})


CASOS = {"rnl": "CHIRPS rnl (publicada)", "sat": "CHIRPS sat (publicada)", "uniforme": "Total repartido por igual",
         "concentrada": "Total em um só dia", "posto_fracoes": "Repartição do pluviômetro, total do CHIRPS",
         "posto_medido": "Chuva medida no pluviômetro"}


@b.etapa
def conjunto_a(b):
    """Solo na mediana da posteriori, repartição sorteada de cada biblioteca (N por biblioteca), mais seis casos de referência."""
    bb = b.carregar_npz("biblioteca")
    tot = bb["totais"]
    uniforme = np.repeat(tot / 5, 5)
    concentrada, posto_fr = np.zeros(15), np.zeros(15)
    for k in range(3):
        concentrada[5 * k + int(np.argmax(bb["diaria_posto"][5 * k:5 * k + 5]))] = tot[k]      # no dia em que o posto registrou o pico
        trecho = bb["diaria_posto"][5 * k:5 * k + 5]
        posto_fr[5 * k:5 * k + 5] = tot[k] * trecho / trecho.sum()
    nomeados = {"rnl": bb["diaria_rnl"], "sat": bb["diaria_sat"], "uniforme": uniforme, "concentrada": concentrada,
                "posto_fracoes": posto_fr, "posto_medido": bb["diaria_posto"]}
    assert list(nomeados) == list(CASOS)
    ks, psi0, c, _ = np.median(_posteriori(), axis=0)
    libs = ["rnl", "sat", "postos"]
    chuvas = {n: _sortear(np.random.default_rng(10 + i), tot, bb[f"fracoes_{n}"], b.opcoes.n_a) for i, n in enumerate(libs)}
    casos = [(ch, ks, psi0) for ch in list(nomeados.values()) + [ch for n in libs for ch in chuvas[n]]]
    S, dt = _rodar(b, casos)
    fs = eb.fs_de(S, c)
    nn, na = len(nomeados), b.opcoes.n_a
    b.salvar_npz("conjunto_a", nomeados=np.array(list(nomeados.values())), S_nomeados=S[:nn], fs_nomeados=fs[:nn],
                 **{f"chuvas_{n}": chuvas[n] for n in libs},
                 **{f"S_{n}": S[nn + i * na: nn + (i + 1) * na] for i, n in enumerate(libs)},
                 **{f"fs_{n}": fs[nn + i * na: nn + (i + 1) * na] for i, n in enumerate(libs)})
    b.parte("conjunto_a", {"simulacoes": int(len(casos)), "tempo_s": round(dt, 1), "s_por_simulacao_por_processo": round(dt * b.opcoes.processos / len(casos), 2),
                           "solo_mediana_da_posteriori": {"Ks_m_dia": float(ks), "psi0_m": float(psi0), "c_kPa": float(c)},
                           "fs_inicial": float(eb.fs_de(_s_inicial(psi0), c)), "fs_saturado": float(eb.fs_de(0.0, c))})


@b.etapa
def conjunto_b(b):
    """Repartição (das três bibliotecas) e solo (da posteriori) sorteados juntos: base do substituto."""
    bb = b.carregar_npz("biblioteca")
    rng = np.random.default_rng(2)
    n = b.opcoes.n_b
    libs = ["rnl", "sat", "postos"]
    chuvas = np.concatenate([_sortear(rng, bb["totais"], bb[f"fracoes_{m}"], n // 3 + (i < n % 3)) for i, m in enumerate(libs)])
    post = _posteriori()
    am = post[rng.integers(0, len(post), n)]
    S, dt = _rodar(b, list(zip(chuvas, am[:, 0], am[:, 1])))
    b.salvar_npz("conjunto_b", chuvas=chuvas, ks=am[:, 0], psi0=am[:, 1], S=S)
    b.parte("conjunto_b", {"simulacoes": int(n), "tempo_s": round(dt, 1), "s_por_simulacao_por_processo": round(dt * b.opcoes.processos / n, 2),
                           "solo": "Ks e psi0 sorteados da posteriori da calibração (script 19, motor de rede neural)",
                           "Ks_m_dia_p05_p95": [float(v) for v in np.quantile(am[:, 0], [0.05, 0.95])],
                           "psi0_m_p05_p95": [float(v) for v in np.quantile(am[:, 1], [0.05, 0.95])]})


@b.etapa
def grade(b):
    """Grade cruzada repartição x solo, resolvida pelo solucionador: as primeiras repartições de cada biblioteca e os
    casos de referência contra K sorteios conjuntos da posteriori. É a base da pergunta B, sem erro de substituto."""
    a = b.carregar_npz("conjunto_a")
    post = _posteriori()
    am = post[np.random.default_rng(4).choice(len(post), b.opcoes.sorteios, replace=False)]
    libs = ["rnl", "sat", "postos"]
    chuvas = [a["nomeados"]] + [a[f"chuvas_{n}"][:b.opcoes.n_grade] for n in libs]
    casos = [(ch, ks, psi0) for bloco in chuvas for ch in bloco for ks, psi0 in am[:, :2]]
    S, dt = _rodar(b, casos)
    S = S.reshape(-1, len(am))
    cortes = np.cumsum([0] + [len(c) for c in chuvas])
    b.salvar_npz("grade", amostras=am, **{f"S_{n}": S[cortes[i]:cortes[i + 1]] for i, n in enumerate(["casos"] + libs)})
    b.parte("grade", {"simulacoes": int(len(casos)), "tempo_s": round(dt, 1), "reparticoes_por_biblioteca": int(b.opcoes.n_grade), "sorteios_da_posteriori": int(len(am))})


@b.etapa
def analise(b):
    """A: distribuição do fator de segurança só pela repartição (solo na mediana da posteriori), por biblioteca, e os casos de referência."""
    a = b.carregar_npz("conjunto_a")
    fs0 = b.partes()["conjunto_a"]["fs_inicial"]
    por_bib = {}
    for n in ("rnl", "sat", "postos"):
        fs, ch = a[f"fs_{n}"], a[f"chuvas_{n}"]
        q = lambda p: float(np.quantile(fs, p))  # noqa: E731
        maior = ch.max(1)
        por_bib[n] = {"fs_min": {"p05": q(0.05), "mediana": q(0.5), "p95": q(0.95), "min": float(fs.min()), "max": float(fs.max()), "dp": float(fs.std())},
                      "amplitude_p05_p95_em_fracao_da_queda_mediana": float((q(0.95) - q(0.05)) / (fs0 - q(0.5))),
                      "maior_dia_mm": {"p05": float(np.quantile(maior, 0.05)), "mediana": float(np.median(maior)), "p95": float(np.quantile(maior, 0.95))},
                      "correlacao_do_fs_min_com_o_maior_dia": float(np.corrcoef(fs, maior)[0, 1])}
    ref = a["fs_postos"]
    b.parte("analise", {"fs_inicial": fs0, "por_biblioteca": por_bib,
                        "casos": {n: {"descricao": CASOS[n], "fs_min": float(a["fs_nomeados"][i]),
                                      "maior_dia_mm": float(a["nomeados"][i].max()), "total_mm": float(a["nomeados"][i].sum()),
                                      "percentil_entre_as_reparticoes_dos_postos": float((ref < a["fs_nomeados"][i]).mean())}
                                  for i, n in enumerate(CASOS)}})


@b.etapa
def substituto(b):
    """C: rede neural e gradient boosting treinados nas simulações para prever a tensão de sucção máxima; e B, na grade
    resolvida pelo solucionador: decomposição da variância entre repartição e solo, e probabilidade de desastre por repartição."""
    import lightgbm as lgb
    from scipy.stats import norm
    from sklearn.metrics import r2_score
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    d, gr = b.carregar_npz("conjunto_b"), b.carregar_npz("grade")
    X = np.column_stack([d["chuvas"], np.log(d["ks"]), d["psi0"]])
    y = d["S"]
    rng = np.random.default_rng(3)
    perm = rng.permutation(len(y))
    n_te = len(y) // 5
    te, tr = perm[:n_te], perm[n_te:]
    rede = lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(128, 128), max_iter=3000, early_stopping=True,  # noqa: E731
                                                                n_iter_no_change=40, random_state=0))
    modelos = {"Rede neural (MLP 2x128)": rede(),
               "Gradient boosting": lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=10, verbose=-1)}
    out, pred = {}, {}
    por_sim = b.partes()["conjunto_b"]["s_por_simulacao_por_processo"]
    for nome, m in modelos.items():
        t0 = time.monotonic(); m.fit(X[tr], y[tr]); t_fit = time.monotonic() - t0
        grande = np.repeat(X[te], max(1, 20000 // len(te)), axis=0)
        t0 = time.monotonic(); m.predict(grande); t_pred = (time.monotonic() - t0) / len(grande)
        q = m.predict(X[te]); pred[nome] = q
        rmse = float(np.sqrt(np.mean((q - y[te]) ** 2)))
        out[nome] = {"rmse_S_kPa": rmse, "rmse_fs": rmse * eb.FS_SUCCAO, "erro_abs_max_fs": float(np.abs(q - y[te]).max()) * eb.FS_SUCCAO,
                     "r2": float(r2_score(y[te], q)), "tempo_de_treino_s": round(t_fit, 1), "s_por_avaliacao": t_pred,
                     "aceleracao_contra_o_solucionador": float(por_sim / t_pred)}
    curva = []
    for n in (100, 200, 400, 800, 1600, len(tr)):
        m = rede(); m.fit(X[tr[:n]], y[tr[:n]])
        curva.append({"simulacoes_de_treino": int(n), "rmse_fs": float(np.sqrt(np.mean((m.predict(X[te]) - y[te]) ** 2))) * eb.FS_SUCCAO})
    melhor = min(out, key=lambda n: out[n]["rmse_fs"])
    am = gr["amostras"]

    def grade(nome):
        fs = eb.fs_de(gr[f"S_{nome}"], am[None, :, 2])
        return fs, norm.cdf((1 - fs) / am[None, :, 3])                                    # [repartição, sorteio]

    def decompor(G):
        v = G.var()
        return {"reparticao_diaria": float(G.mean(1).var() / v), "solo": float(G.mean(0).var() / v),
                "interacao": float(1 - (G.mean(1).var() + G.mean(0).var()) / v),
                "dp_por_reparticao_com_solo_fixo": float(np.sqrt(G.var(0).mean())), "dp_por_solo_com_reparticao_fixa": float(np.sqrt(G.var(1).mean()))}

    prob, decomp, campos = {}, {}, {}
    for n in ("rnl", "sat", "postos"):
        fs, pr_ = grade(n)
        pm = pr_.mean(1)                                                                  # probabilidade a posteriori por repartição
        prob[n] = {"p05": float(np.quantile(pm, 0.05)), "mediana": float(np.median(pm)), "p95": float(np.quantile(pm, 0.95)),
                   "min": float(pm.min()), "max": float(pm.max()), "media": float(pm.mean()),
                   "razao_p95_sobre_p05": float(np.quantile(pm, 0.95) / np.quantile(pm, 0.05)),
                   "fracao_de_fs_abaixo_de_1_na_grade": float((fs < 1).mean())}
        decomp[n] = {"fator_de_seguranca": decompor(fs), "probabilidade": decompor(pr_)}
        if n == "postos":
            G, pm_postos = fs, pm
        campos[f"prob_{n}"] = pm
    fs_c, pr_c = grade("casos")
    casos = {n: {"descricao": CASOS[n], "prob_de_desastre": float(pr_c[i].mean()), "fs_medio_na_posteriori": float(fs_c[i].mean()),
                 "percentil_entre_as_reparticoes_dos_postos": float((pm_postos < pr_c[i].mean()).mean())} for i, n in enumerate(CASOS)}
    b.salvar_npz("substituto", y=y[te], **{("p_rede" if "Rede" in n else "p_gbm"): q for n, q in pred.items()}, grade=G,
                 prob_casos=pr_c.mean(1), **campos)
    b.parte("substituto", {"treino": int(len(tr)), "teste": int(len(te)), "dp_do_fs_no_teste": float(y[te].std()) * eb.FS_SUCCAO, "modelos": out,
                           "curva_de_aprendizado_da_rede": curva, "melhor_substituto": melhor, "grade": "solucionador", "sorteios_da_posteriori": int(len(am)),
                           "probabilidade_de_desastre_por_reparticao": prob, "casos": casos,
                           "decomposicao_da_variancia": decomp,
                           "nota": "O solo vem da posteriori da calibração; a parcela do solo reflete o que o registro de desastres deixa em aberto."})


@b.etapa
def figuras(b):
    """Chuva do evento nas três fontes e repartições sorteadas; distribuição do FS mínimo por biblioteca; origem da incerteza."""
    import matplotlib.pyplot as plt
    from climarisco import estilo
    estilo.aplicar()
    bb, a, s, p = b.carregar_npz("biblioteca"), b.carregar_npz("conjunto_a"), b.carregar_npz("substituto"), b.partes()
    cor = {"rnl": estilo.AZUL, "sat": estilo.LARANJA, "postos": estilo.TINTA}
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 3.7), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1.25, 0.8]})
    for c in a["chuvas_postos"][:40]:
        axs[0].step(np.arange(16), np.append(c, c[-1]), where="post", color=estilo.CINZA, lw=0.5, alpha=0.45)
    axs[0].plot([], [], color=estilo.CINZA, lw=0.8, label="40 repartições sorteadas (pluviômetros)")
    for n, rot, serie in (("rnl", "CHIRPS rnl", bb["diaria_rnl"]), ("sat", "CHIRPS sat", bb["diaria_sat"]), ("postos", "Pluviômetro mais próximo", bb["diaria_posto"])):
        axs[0].step(np.arange(16), np.append(serie, serie[-1]), where="post", color=cor[n], lw=1.8, label=rot)
    for k in (5, 10):
        axs[0].axvline(k, color=estilo.EIXO, lw=0.8, ls=":")
    axs[0].set_xticks(np.arange(15) + 0.5, [str(d) for d in range(6, 21)], fontsize=7); axs[0].grid(axis="x", visible=False)
    axs[0].set_xlabel("Dia de janeiro de 2011"); axs[0].set_ylabel("mm no dia")
    axs[0].set_title("Evento em Nova Friburgo: três fontes"); axs[0].legend(fontsize=6.5, loc="upper right")
    faixa = (0.0, max(s[f"prob_{n}"].max() for n in cor) * 1.02)
    for n, rot in (("rnl", "Repartições do CHIRPS rnl"), ("sat", "Repartições do CHIRPS sat"), ("postos", "Repartições dos pluviômetros")):
        axs[1].hist(s[f"prob_{n}"], bins=18, range=(0.06, faixa[1]), histtype="step", color=cor[n], lw=1.6, label=rot)
    marcas = {"rnl": (estilo.AZUL, "--"), "sat": (estilo.LARANJA, "--"), "posto_fracoes": (estilo.VERDE, "-"), "posto_medido": (estilo.VERMELHO, "-")}
    for i, n in enumerate(CASOS):
        if n in marcas:
            axs[1].axvline(s["prob_casos"][i], color=marcas[n][0], lw=1.6, ls=marcas[n][1], label=CASOS[n])
    axs[1].set_xlabel("Probabilidade de desastre do modelo calibrado"); axs[1].set_ylabel("Repartições")
    axs[1].set_title("Mesmos totais de pêntada, dias sorteados")
    axs[1].legend(fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    dv = p["substituto"]["decomposicao_da_variancia"]["postos"]
    comps = [("Dia da chuva", "reparticao_diaria", estilo.AZUL), ("Solo", "solo", estilo.AMARELO), ("Interação", "interacao", estilo.CINZA)]
    for k, (rot, chave, cor_) in enumerate(comps):
        v = [100 * dv["fator_de_seguranca"][chave], 100 * dv["probabilidade"][chave]]
        barras = axs[2].bar(np.arange(2) + (k - 1) * 0.27, v, width=0.25, color=cor_, label=rot)
        axs[2].bar_label(barras, fmt="%.0f%%", fontsize=7.5, padding=2, color=estilo.TINTA)
    axs[2].set_xticks(range(2), ["Fator de\nsegurança", "Probabilidade\nde desastre"], fontsize=8)
    axs[2].set_ylim(0, 110); axs[2].legend(fontsize=7, loc="upper right")
    axs[2].grid(axis="x", visible=False); axs[2].set_ylabel("Parcela da variância (%)"); axs[2].set_title("De onde vem a incerteza")
    estilo.marca_simulacao(fig); fig.savefig(b.saida / "reparticao_fs.png"); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(9.6, 3.6), layout="constrained")
    lim = [min(s["y"].min(), s["p_rede"].min()) - 0.01, max(s["y"].max(), s["p_rede"].max()) + 0.01]
    axs[0].plot(lim, lim, color=estilo.EIXO, lw=1)
    axs[0].scatter(s["y"], s["p_rede"], s=7, color=estilo.AZUL, alpha=0.5, linewidths=0)
    axs[0].set_xlim(lim); axs[0].set_ylim(lim); axs[0].set_aspect("equal")
    axs[0].set_xlabel("Tensão de sucção máxima, solucionador (kPa)"); axs[0].set_ylabel("Tensão de sucção máxima, rede neural (kPa)")
    axs[0].set_title("Rede substituta em simulações não vistas")
    c = p["substituto"]["curva_de_aprendizado_da_rede"]
    axs[1].plot([x["simulacoes_de_treino"] for x in c], [x["rmse_fs"] for x in c], "o-", color=estilo.AZUL, ms=4)
    axs[1].set_xscale("log"); axs[1].set_yscale("log")
    axs[1].set_xlabel("Simulações usadas no treino"); axs[1].set_ylabel("Erro no fator de segurança (RMSE)")
    axs[1].set_title("Quantas simulações a rede precisa")
    estilo.marca_simulacao(fig); fig.savefig(b.saida / "substituto.png"); plt.close(fig)


@b.etapa
def resumo(b):
    """Junta os resultados parciais em saidas/simulacao/reparticao_chuva/resumo.json."""
    out = {"aviso": "EXPERIMENTO NUMERICO: totais de pentada reais (CHIRPS v3, Nova Friburgo, janeiro de 2011), reparticao diaria sorteada "
                    "de pentadas observadas no RJ, solo e encosta da calibracao bayesiana (script 19).",
           "fixos": {"H_m": eb.H, "beta_graus": round(float(np.degrees(eb.BETA)), 1), "phi_graus": round(float(np.degrees(eb.PHI)), 1), "gama_kN_m3": eb.GAMA},
           **b.partes()}
    (b.saida / "resumo.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    b.executar()
