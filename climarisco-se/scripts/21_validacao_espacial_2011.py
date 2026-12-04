"""Validação espacial do modelo de encosta em janeiro de 2011: o modelo acerta ONDE rompeu, e com qual chuva?

PERGUNTA. Com a declividade real de cada célula e a chuva de cada produto, a probabilidade de ruptura do
modelo separa as células que romperam das que não romperam? Separa melhor do que a declividade sozinha, e
melhor do que o total de chuva sozinho?

MODELO, por célula i de 30 m (as equações são as de climarisco/encosta_bayes.py):

    S_i(Ks, psi0)  = max_t gamma_w Se(psi) psi  em z = L - H,  com psi de Richards 1D forçado pela chuva diária
                     r_k(i)(t) da célula k(i) do produto de chuva que contém i, de 06 a 15/01/2011
    FS_i           = tan(phi)/tan(beta_i) + 2c/(gamma H sin 2beta_i) - S_i (tan beta_i + cot beta_i) tan(phi)/(gamma H)
    p_i            = E_posteriori[ Phi((1 - FS_i)/s) ]

beta_i vem do relevo Copernicus de 30 m; (Ks, psi0, c, s) são sorteados da posteriori da calibração contra o
registro de desastres (script 19, motor de rede neural). A infiltração é vertical e não há fluxo lateral
entre células: o que varia no espaço é a declividade e a chuva.

PRODUTOS DE CHUVA: BR-DWGD (grade de pluviômetros, 0,1 grau), MERGE (satélite e estações, 0,1 grau),
CHIRPS v3 rnl e sat (0,05 grau). E uma chuva "uniforme": a do pluviômetro usado na calibração, igual em
todas as células, caso em que p_i só depende da declividade.

VALIDAÇÃO. Positivas são as células de perda de vegetação confirmada do script 20. O domínio são as células
do município vistas pelo Landsat e com vegetação em 2010 (as únicas em que o detector pode acusar perda),
em dois recortes: declividade >= 30 graus, onde o inventário é limpo, e >= 15 graus. A medida é a área sob
a curva ROC (AUC), com intervalo por reamostragem de blocos de 0,1 grau, porque células vizinhas não são
independentes e a chuva tem poucas células distintas.

ESPESSURA VARIÁVEL (etapa `espessura`). O talude infinito com a mesma espessura H em toda célula ignora que
encosta íngreme guarda pouco solo. A variante testada faz
    h_i = h_max - (h_max - h_min) clip((tan beta_i - tan 15)/(tan 45 - tan 15), 0, 1),   h_max = 2,0 m, h_min = 0,5 m
e avalia S_i e FS_i na profundidade h_i (a equação é resolvida num perfil de 2,25 m e lida em sete
profundidades, com interpolação linear entre elas). Para separar os efeitos, a mesma solução é lida também
na espessura constante de 1,25 m.

CONTROLES (etapa `controles`). Três conferências de que a AUC da chuva mede a chuva e não a geografia:
  (a) a latitude sozinha como preditor, e o total de dez dias de cada produto ao lado da maior chuva de 3 dias;
  (b) placebo no tempo: os mesmos preditores contra a perda de vegetação do par de controle 2008 -> 2010, em
      que não houve o evento. AUC acima de 0,5 aí é gradiente de fundo (uso do solo, viés do detector);
  (c) AUC dentro de faixas de latitude: só se comparam células da mesma faixa, o que retira o gradiente norte-sul.

Etapas: chuva -> parametros -> solucoes -> mapa -> validacao -> espessura -> controles -> figuras -> resumo
Uso:    python scripts/21_validacao_espacial_2011.py [--amostras 32] [--processos 4] [--reamostras 200]
Requer: scripts 19 (posteriori) e 20 (inventário e relevo)
"""
import json
import sys
from multiprocessing import get_context
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import dados_reais as dr  # noqa: E402
from climarisco import encosta_bayes as eb  # noqa: E402
from climarisco import raster  # noqa: E402
from climarisco.etapas import Bloco  # noqa: E402

b = Bloco("validacao_espacial_2011", "real", "Nova Friburgo, janeiro de 2011: fator de segurança por célula contra as cicatrizes mapeadas")
b.argumento("--amostras", type=int, default=32, help="sorteios da posteriori")
b.argumento("--processos", type=int, default=4)
b.argumento("--reamostras", type=int, default=200, help="reamostragens de blocos para o intervalo da AUC")

MUNICIPIO, EPSG = "Nova Friburgo", 32623
JANELA = ("2011-01-06", "2011-01-15")                       # a mesma janela de 10 dias do evento na calibração (pico em 13/01)
CAIXA = (-42.80, -22.53, -42.13, -22.08)
PRODUTOS = {"br_dwgd": "BR-DWGD (pluviômetros)", "merge": "MERGE", "rnl": "CHIRPS v3 rnl", "sat": "CHIRPS v3 sat"}
NDVI_VEG, BETA_MIN = 0.60, np.radians(3.0)
RECORTES = (30.0, 15.0)
FAIXAS = 4                                                  # faixas de latitude de igual largura, para a AUC estratificada
PROFUNDIDADES, L_PERFIL = (0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0), 2.25
CICATRIZES, CALIBRACAO = RAIZ / "cache" / "cicatrizes_2011", RAIZ / "cache" / "inferencia_acelerada"


def _ler(produto):
    return {"br_dwgd": lambda: dr.ler_br_dwgd("grade"), "merge": dr.ler_merge,
            "rnl": lambda: dr.ler_chirps3("rnl"), "sat": lambda: dr.ler_chirps3("sat")}[produto]()


@b.etapa
def chuva(b):
    """Chuva diária de cada produto na janela do evento, e a célula de cada produto que contém cada célula de 30 m."""
    g = np.load(CICATRIZES / "grade.npz")
    campos, resumo = {}, {}
    for nome in PRODUTOS:
        d = _ler(nome)
        t = (d["datas"] >= JANELA[0]) & (d["datas"] <= JANELA[1])
        il = np.flatnonzero((d["lat"] > CAIXA[1]) & (d["lat"] < CAIXA[3]))
        jl = np.flatnonzero((d["lon"] > CAIXA[0]) & (d["lon"] < CAIXA[2]))
        serie = d["chuva"][t][:, il][:, :, jl]                                   # (dias, lat, lon)
        assert serie.shape[0] == 10 and np.isfinite(serie).all(), (nome, serie.shape)
        indice = np.arange(len(il) * len(jl), dtype="float32").reshape(len(il), len(jl))
        mapa = raster.reamostrar(indice, d["lon"][jl], d["lat"][il], 4326, g["x"], g["y"], EPSG, "nearest", -1.0)
        campos[f"serie_{nome}"] = serie.reshape(10, -1).T                        # (células do produto, dias)
        campos[f"indice_{nome}"] = mapa.astype("int16")
        usadas = np.unique(mapa[g["dentro"]]).astype(int)
        campos[f"usadas_{nome}"] = usadas
        tot, r3 = serie.sum(0).ravel(), np.max([serie[k:k + 3].sum(0) for k in range(8)], axis=0).ravel()
        resumo[nome] = {"rotulo": PRODUTOS[nome], "celulas_no_municipio": int(len(usadas)), "passo_graus": round(float(abs(d["lat"][1] - d["lat"][0])), 3),
                        "total_10_dias_mm": {"min": float(tot[usadas].min()), "max": float(tot[usadas].max())},
                        "maior_chuva_de_3_dias_mm": {"min": float(r3[usadas].min()), "max": float(r3[usadas].max())},
                        "dia_mais_chuvoso_da_celula_mais_chuvosa": str(d["datas"][t][int(serie.reshape(10, -1)[:, int(np.argmax(tot))].argmax())].date())}
    b.salvar_npz("chuva", **campos)
    b.parte("chuva", {"janela": list(JANELA), "produtos": resumo})


@b.etapa
def parametros(b):
    """Sorteios da posteriori da calibração (motor de rede neural) e a chuva do pluviômetro para o caso uniforme."""
    post = np.load(CALIBRACAO / "post_rede.npz")["amostras"]
    rng = np.random.default_rng(0)
    am = post[rng.choice(len(post), b.opcoes.amostras, replace=False)]
    ev = np.load(CALIBRACAO / "eventos.npz")
    k = int(np.flatnonzero((ev["pico"] >= "2011-01-11") & (ev["pico"] <= "2011-01-15"))[0])
    b.salvar_npz("parametros", amostras=am, chuva_pluviometro=ev["chuvas"][k])
    b.parte("parametros", {"amostras": int(len(am)), "origem": "posteriori da calibração com prioris de valores publicados (script 19, rede neural + NUTS)",
                           "prioris": {"log_Ks": [eb.LKS_MU, eb.LKS_DP], "log_menos_psi0": [eb.ETA_MU, eb.ETA_DP], "log_F0": [eb.F0_MU, eb.F0_DP],
                                       "caixa_Ks_m_dia": [round(float(np.exp(v)), 4) for v in eb.LIM_LKS], "caixa_psi0_m": [round(v, 3) for v in eb.LIM_PSI0]},
                           "fixos": {"H_m": eb.H, "phi_graus": round(float(np.degrees(eb.PHI)), 1), "gama_kN_m3": eb.GAMA},
                           "mediana": {p: float(np.median(am[:, i])) for i, p in enumerate(eb.PARAMETROS)},
                           "pico_do_evento_na_calibracao": str(ev["pico"][k]), "chuva_do_pluviometro_mm": [round(float(v), 1) for v in ev["chuvas"][k]]})


@b.etapa
def solucoes(b):
    """Tensão de sucção máxima S para cada célula de cada produto e cada sorteio (a equação de Richards resolvida)."""
    import time
    ch, pm = b.carregar_npz("chuva"), b.carregar_npz("parametros")
    am = pm["amostras"]
    series = {n: ch[f"serie_{n}"] for n in PRODUTOS} | {"uniforme": pm["chuva_pluviometro"][None, :]}
    usadas = {n: ch[f"usadas_{n}"] for n in PRODUTOS} | {"uniforme": np.array([0])}      # só as células de chuva que tocam o município
    tarefas = [(list(map(float, series[n][k])), float(a[0]), float(a[1])) for n in series for k in usadas[n] for a in am]
    t0 = time.monotonic()
    with get_context("spawn").Pool(b.opcoes.processos) as pool:
        S = np.array(pool.map(eb.succao_maxima, tarefas, chunksize=16))
    saida, pos = {}, 0
    for n in series:
        saida[n] = np.full((len(series[n]), len(am)), np.nan)
        saida[n][usadas[n]] = S[pos:pos + len(usadas[n]) * len(am)].reshape(len(usadas[n]), len(am))
        pos += len(usadas[n]) * len(am)
    b.salvar_npz("solucoes", **saida)
    b.parte("solucoes", {"solucoes_da_equacao": len(tarefas), "tempo_s": round(time.monotonic() - t0, 1),
                         "S_kPa": {n: {"min": float(np.nanmin(v)), "mediana": float(np.nanmedian(v)), "max": float(np.nanmax(v))} for n, v in saida.items()}})


@b.etapa
def mapa(b):
    """Probabilidade de ruptura e fator de segurança mediano por célula, para cada chuva."""
    from scipy.stats import norm
    g, rv = np.load(CICATRIZES / "grade.npz"), np.load(CICATRIZES / "relevo.npz")
    ch, pm, sol = b.carregar_npz("chuva"), b.carregar_npz("parametros"), b.carregar_npz("solucoes")
    s = pm["amostras"][:, 3]
    c, phi = eb.resistencia_de_f0(eb.FS_BASE + eb.FS_COESAO * pm["amostras"][:, 2])        # coesão >= 0 e atrito equivalente
    dentro = g["dentro"] & np.isfinite(rv["declividade"])
    beta = np.maximum(np.radians(rv["declividade"]), BETA_MIN)
    saida, resumo = {}, {}
    for n in list(PRODUTOS) + ["uniforme"]:
        idx = ch[f"indice_{n}"] if n in PRODUTOS else np.zeros(dentro.shape, dtype="int16")
        prob, fs_med = np.full(dentro.shape, np.nan, dtype="float32"), np.full(dentro.shape, np.nan, dtype="float32")
        for k in np.unique(idx[dentro]):
            m = dentro & (idx == k)
            fs = eb.fs_em(sol[n][k][None, :], c[None, :], beta[m][:, None], phi=phi[None, :])   # (células, sorteios)
            prob[m], fs_med[m] = norm.cdf((1 - fs) / s[None, :]).mean(1), np.median(fs, 1)
        saida[f"prob_{n}"], saida[f"fs_{n}"] = prob, fs_med
        if n in PRODUTOS:
            serie = ch[f"serie_{n}"]
            r3 = np.max([serie[:, k:k + 3].sum(1) for k in range(8)], axis=0)
            saida[f"r3_{n}"] = np.where(dentro, r3[np.clip(idx, 0, None)], np.nan).astype("float32")
            # só a parte de infiltração do modelo, sem a declividade: tensão de sucção máxima, média dos sorteios
            saida[f"suc_{n}"] = np.where(dentro, np.nanmean(sol[n], axis=1)[np.clip(idx, 0, None)], np.nan).astype("float32")
        resumo[n] = {"prob_media": float(np.nanmean(prob)), "fracao_com_fs_mediano_menor_que_1": float(np.nanmean(fs_med[dentro] < 1)),
                     "fs_mediano_p10_p50_p90": [float(v) for v in np.nanpercentile(fs_med, [10, 50, 90])]}
    b.salvar_npz("mapa", dentro=dentro, **saida)
    b.parte("mapa", resumo)


def _auc(y, x):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, x))


@b.etapa
def validacao(b):
    """AUC de cada preditor contra as células de cicatriz, com intervalo por reamostragem de blocos de 0,1 grau."""
    g, rv, dt = np.load(CICATRIZES / "grade.npz"), np.load(CICATRIZES / "relevo.npz"), np.load(CICATRIZES / "deteccao.npz")
    mp, ch = b.carregar_npz("mapa"), b.carregar_npz("chuva")
    with np.errstate(invalid="ignore"):
        veg = np.fmax(g["ndvi_oeste_antes"], g["ndvi_leste_antes"]) >= NDVI_VEG
    dominio = mp["dentro"] & dt["vista_evento"] & veg
    y_todo, decl, bloco = dt["evento"], rv["declividade"], ch["indice_br_dwgd"]
    preditores = {"declividade": ("Declividade", decl)} | {f"r3_{n}": (f"Chuva de 3 dias, {PRODUTOS[n]}", mp[f"r3_{n}"]) for n in PRODUTOS} \
        | {f"suc_{n}": (f"Infiltração (tensão de sucção), {PRODUTOS[n]}", mp[f"suc_{n}"]) for n in PRODUTOS} \
        | {"prob_uniforme": ("Modelo, chuva uniforme (pluviômetro)", mp["prob_uniforme"])} \
        | {f"prob_{n}": (f"Modelo, {PRODUTOS[n]}", mp[f"prob_{n}"]) for n in PRODUTOS}
    rng = np.random.default_rng(0)
    resultado = {}
    for corte in RECORTES:
        m = dominio & (decl >= corte)
        y, bl = y_todo[m], bloco[m]
        blocos = np.unique(bl)
        onde = {k: np.flatnonzero(bl == k) for k in blocos}
        sorteios = [np.concatenate([onde[k] for k in rng.choice(blocos, len(blocos))]) for _ in range(b.opcoes.reamostras)]
        sorteios = [i for i in sorteios if 0 < y[i].sum() < len(i)]
        linhas, boot = {}, {}
        for chave, (rot, campo) in preditores.items():
            x = campo[m]
            boot[chave] = np.array([_auc(y[i], x[i]) for i in sorteios])
            linhas[chave] = {"rotulo": rot, "auc": round(_auc(y, x), 4), "ic90": [round(float(v), 4) for v in np.percentile(boot[chave], [5, 95])]}
        # diferença pareada contra a declividade sozinha, nas mesmas reamostras
        for chave in preditores:
            d = boot[chave] - boot["declividade"]
            linhas[chave]["ganho_sobre_declividade"] = {"media": round(float(d.mean()), 4), "ic90": [round(float(v), 4) for v in np.percentile(d, [5, 95])],
                                                        "fracao_das_reamostras_com_ganho": round(float((d > 0).mean()), 3)}
        resultado[f"declividade_minima_{corte:.0f}"] = {
            "celulas": int(m.sum()), "area_km2": round(float(m.sum()) * 9e-4, 1), "positivas": int(y.sum()), "fracao_positiva": round(float(y.mean()), 5),
            "blocos": int(len(blocos)), "reamostras_validas": len(sorteios), "preditores": linhas}
    b.salvar_npz("validacao", dominio=dominio)
    b.parte("validacao", {**resultado, "nota": "Positivas: perda de vegetação confirmada do script 20, que tem até um terço de falsos em encosta. "
                                               "A AUC mede ordenação dentro do município em um único evento."})


@b.etapa
def espessura(b):
    """Variante com espessura de solo decrescente com a declividade: soluções, mapa e AUC, contra a espessura constante."""
    import time
    from scipy.stats import norm
    g, rv, dt = np.load(CICATRIZES / "grade.npz"), np.load(CICATRIZES / "relevo.npz"), np.load(CICATRIZES / "deteccao.npz")
    ch, pm, mp, vl = b.carregar_npz("chuva"), b.carregar_npz("parametros"), b.carregar_npz("mapa"), b.carregar_npz("validacao")
    am = pm["amostras"]
    s = am[:, 3]
    c, phi = eb.resistencia_de_f0(eb.FS_BASE + eb.FS_COESAO * am[:, 2])
    series = {n: ch[f"serie_{n}"] for n in PRODUTOS} | {"uniforme": pm["chuva_pluviometro"][None, :]}
    usadas = {n: ch[f"usadas_{n}"] for n in PRODUTOS} | {"uniforme": np.array([0])}
    tarefas = [(list(map(float, series[n][k])), float(a[0]), float(a[1]), PROFUNDIDADES, L_PERFIL) for n in series for k in usadas[n] for a in am]
    t0 = time.monotonic()
    with get_context("spawn").Pool(b.opcoes.processos) as pool:
        S = np.array(pool.map(eb.succao_em_profundidades, tarefas, chunksize=16))      # (tarefas, profundidades)
    t_sol = time.monotonic() - t0
    dentro, decl = mp["dentro"], rv["declividade"]
    beta = np.maximum(np.radians(decl), BETA_MIN)
    h = eb.espessura_por_declividade(beta)
    profs = np.array(PROFUNDIDADES)
    campos, pos = {}, 0
    for n in series:
        Sn = np.full((len(series[n]), len(am), len(profs)), np.nan)
        Sn[usadas[n]] = S[pos:pos + len(usadas[n]) * len(am)].reshape(len(usadas[n]), len(am), len(profs)); pos += len(usadas[n]) * len(am)
        idx = ch[f"indice_{n}"] if n in PRODUTOS else np.zeros(dentro.shape, dtype="int16")
        var, con = np.full(dentro.shape, np.nan, dtype="float32"), np.full(dentro.shape, np.nan, dtype="float32")
        k_con = int(np.argmin(np.abs(profs - eb.H)))
        for k in np.unique(idx[dentro]):
            m = dentro & (idx == k)
            hm = h[m]
            j = np.clip(np.searchsorted(profs, hm) - 1, 0, len(profs) - 2)
            w = ((hm - profs[j]) / (profs[j + 1] - profs[j]))[:, None]
            Sv = (1 - w) * Sn[k][:, j].T + w * Sn[k][:, j + 1].T                         # (células, sorteios), S em h_i
            var[m] = norm.cdf((1 - eb.fs_em(Sv, c[None, :], beta[m][:, None], h=hm[:, None], phi=phi[None, :])) / s[None, :]).mean(1)
            con[m] = norm.cdf((1 - eb.fs_em(Sn[k][None, :, k_con], c[None, :], beta[m][:, None], phi=phi[None, :])) / s[None, :]).mean(1)
        campos[f"prob_var_{n}"], campos[f"prob_con_{n}"] = var, con
    b.salvar_npz("espessura", h=np.where(dentro, h, np.nan).astype("float32"), **campos)

    dominio, y_todo, bloco = vl["dominio"], dt["evento"], ch["indice_br_dwgd"]
    nomes = list(PRODUTOS) + ["uniforme"]
    rot = lambda n: PRODUTOS.get(n, "chuva uniforme")                                 # noqa: E731
    preditores = {"declividade": ("Declividade", decl)} \
        | {f"r3_{n}": (f"Chuva de 3 dias, {PRODUTOS[n]}", mp[f"r3_{n}"]) for n in PRODUTOS} \
        | {f"con_{n}": (f"Modelo, espessura constante, {rot(n)}", campos[f"prob_con_{n}"]) for n in nomes} \
        | {f"var_{n}": (f"Modelo, espessura variável, {rot(n)}", campos[f"prob_var_{n}"]) for n in nomes}
    rng = np.random.default_rng(0)
    resultado = {}
    for corte in RECORTES:
        m = dominio & (decl >= corte)
        y, bl = y_todo[m], bloco[m]
        blocos = np.unique(bl)
        onde = {k: np.flatnonzero(bl == k) for k in blocos}
        sorteios = [np.concatenate([onde[k] for k in rng.choice(blocos, len(blocos))]) for _ in range(b.opcoes.reamostras)]
        sorteios = [i for i in sorteios if 0 < y[i].sum() < len(i)]
        linhas, boot = {}, {}
        for chave, (rotulo, campo) in preditores.items():
            x = campo[m]
            boot[chave] = np.array([_auc(y[i], x[i]) for i in sorteios])
            linhas[chave] = {"rotulo": rotulo, "auc": round(_auc(y, x), 4), "ic90": [round(float(v), 4) for v in np.percentile(boot[chave], [5, 95])]}
        dif = lambda a, r: {"media": round(float((boot[a] - boot[r]).mean()), 4),          # noqa: E731
                            "ic90": [round(float(v), 4) for v in np.percentile(boot[a] - boot[r], [5, 95])],
                            "fracao_das_reamostras_com_ganho": round(float((boot[a] > boot[r]).mean()), 3)}
        for n in nomes:
            linhas[f"var_{n}"]["ganho_sobre_espessura_constante"] = dif(f"var_{n}", f"con_{n}")
            if n in PRODUTOS:
                linhas[f"var_{n}"]["ganho_sobre_a_chuva_de_3_dias"] = dif(f"var_{n}", f"r3_{n}")
        resultado[f"declividade_minima_{corte:.0f}"] = {"celulas": int(m.sum()), "positivas": int(y.sum()), "preditores": linhas}
    md = dentro & np.isfinite(h)
    b.parte("espessura", {
        "regra": "h = 2,0 - 1,5 clip((tan beta - tan 15)/(tan 45 - tan 15), 0, 1) m", "profundidades_resolvidas_m": list(PROFUNDIDADES), "perfil_m": L_PERFIL,
        "espessura_no_municipio_m": {"p10": float(np.percentile(h[md], 10)), "mediana": float(np.median(h[md])), "p90": float(np.percentile(h[md], 90))},
        "solucoes_da_equacao": len(tarefas), "tempo_s": round(t_sol, 1), **resultado,
        "nota": "A calibração dos parâmetros foi feita com espessura constante de 1,25 m num perfil de 1,5 m; aqui só a aplicação espacial muda."})


def _auc_estratificada(y, x, faixa):
    """Concordância só entre pares (positiva, negativa) da mesma faixa: soma dos U de Mann-Whitney sobre a soma dos pares."""
    num = den = 0.0
    for k in np.unique(faixa):
        m = faixa == k
        pos = float(y[m].sum()); neg = float(m.sum()) - pos
        if pos > 0 and neg > 0:
            num += _auc(y[m], x[m]) * pos * neg; den += pos * neg
    return num / den if den > 0 else np.nan


@b.etapa
def controles(b):
    """Latitude e total de dez dias como preditores, placebo no par de controle 2008-2010 e AUC dentro de faixas de latitude."""
    g, rv, dt = np.load(CICATRIZES / "grade.npz"), np.load(CICATRIZES / "relevo.npz"), np.load(CICATRIZES / "deteccao.npz")
    mp, ch, vl = b.carregar_npz("mapa"), b.carregar_npz("chuva"), b.carregar_npz("validacao")
    decl, bloco = rv["declividade"], ch["indice_br_dwgd"]
    norte = np.broadcast_to(g["y"][:, None], decl.shape)
    r10 = {n: ch[f"serie_{n}"].sum(1)[np.clip(ch[f"indice_{n}"], 0, None)] for n in PRODUTOS}
    preditores = {"latitude": ("Latitude (para o norte)", norte)} \
        | {f"r3_{n}": (f"Chuva de 3 dias, {PRODUTOS[n]}", mp[f"r3_{n}"]) for n in PRODUTOS} \
        | {f"r10_{n}": (f"Total de 10 dias, {PRODUTOS[n]}", r10[n]) for n in PRODUTOS}
    pares = [("r3_sat", "r3_rnl"), ("r3_sat", "r10_sat"), ("r3_rnl", "r10_rnl"), ("r3_br_dwgd", "r10_br_dwgd"), ("r3_br_dwgd", "latitude"), ("r3_br_dwgd", "r3_sat")]
    rng = np.random.default_rng(1)
    ic = lambda v: [round(float(q), 4) for q in np.nanpercentile(v, [5, 95])]                # noqa: E731
    dif = lambda v: {"media": round(float(np.nanmean(v)), 4), "ic90": ic(v), "fracao_positiva": round(float(np.nanmean(v > 0)), 3)}   # noqa: E731

    def reamostras(m):
        bl = bloco[m]; blocos = np.unique(bl); onde = {k: np.flatnonzero(bl == k) for k in blocos}
        return [np.concatenate([onde[k] for k in rng.choice(blocos, len(blocos))]) for _ in range(b.opcoes.reamostras)]

    resultado = {}
    for corte in RECORTES:
        # (a) e (c): domínio da validação
        m = vl["dominio"] & (decl >= corte)
        y = dt["evento"][m]
        lat = norte[m]
        faixa = np.minimum(((lat - lat.min()) / (lat.max() - lat.min()) * FAIXAS).astype(int), FAIXAS - 1)
        so = [i for i in reamostras(m) if 0 < y[i].sum() < len(i)]
        linhas, boot, boot_e = {}, {}, {}
        for chave, (rot, campo) in preditores.items():
            x = campo[m]
            boot[chave] = np.array([_auc(y[i], x[i]) for i in so])
            linhas[chave] = {"rotulo": rot, "auc": round(_auc(y, x), 4), "ic90": ic(boot[chave])}
            if chave != "latitude":
                boot_e[chave] = np.array([_auc_estratificada(y[i], x[i], faixa[i]) for i in so])
                linhas[chave]["auc_dentro_de_faixas_de_latitude"] = {"auc": round(_auc_estratificada(y, x, faixa), 4), "ic90": ic(boot_e[chave])}
        diferencas = {f"{a_} - {r_}": dif(boot[a_] - boot[r_]) for a_, r_ in pares}
        diferencas_e = {f"{a_} - {r_}": dif(boot_e[a_] - boot_e[r_]) for a_, r_ in pares if "latitude" not in (a_, r_)}
        # (b) placebo: domínio visto nos dois pares de cenas, sem exigir vegetação em 2010 (o controle a perdeu antes)
        mc = mp["dentro"] & dt["vista_evento"] & dt["vista_controle"] & (decl >= corte)
        soc = reamostras(mc)
        placebo = {}
        for alvo in ("evento", "controle"):
            yc = dt[alvo][mc]
            ok = [i for i in soc if 0 < yc[i].sum() < len(i)]
            placebo[alvo] = {"positivas": int(yc.sum()), "preditores": {}}
            for chave in ["latitude"] + [f"r3_{n}" for n in PRODUTOS]:
                x = preditores[chave][1][mc]
                bt = np.array([_auc(yc[i], x[i]) for i in ok])
                placebo[alvo]["preditores"][chave] = {"rotulo": preditores[chave][0], "auc": round(_auc(yc, x), 4), "ic90": ic(bt)}
        resultado[f"declividade_minima_{corte:.0f}"] = {
            "celulas": int(m.sum()), "positivas": int(y.sum()), "faixas_de_latitude": FAIXAS, "preditores": linhas,
            "diferencas_pareadas": diferencas, "diferencas_pareadas_dentro_de_faixas": diferencas_e,
            "placebo": {"celulas": int(mc.sum()), **placebo}}
    cc = {n: round(float(np.corrcoef(mp[f"r3_{n}"][vl["dominio"]], norte[vl["dominio"]])[0, 1]), 3) for n in PRODUTOS}
    b.parte("controles", {**resultado, "correlacao_da_chuva_de_3_dias_com_a_latitude": cc,
                          "nota": "Placebo: perda de vegetação entre 2008 e 2010, antes do evento. AUC acima de 0,5 nesse alvo mede gradiente de fundo."})


def _figura_controles(b):
    """AUC contra o evento e contra o placebo, e AUC dentro de faixas de latitude."""
    import matplotlib.pyplot as plt
    from climarisco import estilo
    estilo.aplicar()
    p = b.partes()
    if "controles" not in p:
        return
    v = p["controles"]["declividade_minima_30"]
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 4.2), layout="constrained")
    chaves = ["latitude"] + [f"r3_{n}" for n in PRODUTOS]
    pos = np.arange(len(chaves))
    for desl, alvo, cor, rot in ((-0.2, "evento", estilo.AZUL, "Cicatrizes de 2011"), (0.2, "controle", estilo.CINZA, "Placebo: perda de vegetação de 2008 a 2010")):
        r = v["placebo"][alvo]["preditores"]
        auc = np.array([r[k]["auc"] for k in chaves]); ic = np.array([r[k]["ic90"] for k in chaves])
        axs[0].bar(pos + desl, auc - 0.5, bottom=0.5, width=0.38, color=cor, label=rot)
        axs[0].errorbar(pos + desl, auc, yerr=[auc - ic[:, 0], ic[:, 1] - auc], fmt="none", ecolor=estilo.TINTA, elinewidth=1.0, capsize=2)
    axs[0].axhline(0.5, color=estilo.TINTA2, lw=0.8); axs[0].set_xticks(pos, ["Latitude"] + [PRODUTOS[n] for n in PRODUTOS], fontsize=7.5)
    axs[0].set_ylabel("Área sob a curva ROC"); axs[0].grid(axis="x", visible=False); axs[0].legend(fontsize=7.5, loc="upper right")
    axs[0].set_title("Latitude e chuva de 3 dias: evento e placebo")
    chaves = [f"r{d}_{n}" for n in PRODUTOS for d in (3, 10)]
    pos = np.arange(len(chaves))
    for desl, campo, cor, rot in ((-0.2, None, estilo.AZUL, "Município inteiro"), (0.2, "auc_dentro_de_faixas_de_latitude", estilo.LARANJA, "Dentro de faixas de latitude")):
        r = [v["preditores"][k] if campo is None else v["preditores"][k][campo] for k in chaves]
        auc = np.array([x["auc"] for x in r]); ic = np.array([x["ic90"] for x in r])
        axs[1].bar(pos + desl, auc - 0.5, bottom=0.5, width=0.38, color=cor, label=rot)
        axs[1].errorbar(pos + desl, auc, yerr=[auc - ic[:, 0], ic[:, 1] - auc], fmt="none", ecolor=estilo.TINTA, elinewidth=1.0, capsize=2)
    axs[1].axhline(0.5, color=estilo.TINTA2, lw=0.8)
    axs[1].set_xticks(pos, [f"{PRODUTOS[n].split(' (')[0].replace('CHIRPS v3 ', '')}\n{d} dias" for n in PRODUTOS for d in (3, 10)], fontsize=7.5)
    axs[1].set_ylabel("Área sob a curva ROC"); axs[1].grid(axis="x", visible=False); axs[1].legend(fontsize=7.5, loc="upper right")
    axs[1].set_title("Chuva de 3 dias e total de 10 dias, com e sem o gradiente norte-sul")
    fig.savefig(b.saida / "controles_geograficos.png"); plt.close(fig)


@b.etapa
def figuras(b):
    """Chuva por produto com as cicatrizes, probabilidade de ruptura do modelo e a AUC de cada preditor."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from climarisco import estilo, mapas
    estilo.aplicar()
    g, inv = np.load(CICATRIZES / "grade.npz"), np.load(CICATRIZES / "inventario.npz")
    mp, p = b.carregar_npz("mapa"), b.partes()
    x, y = g["x"], g["y"]
    ext = [0, (x[-1] - x[0] + 30) / 1000, (y[0] - y[-1] + 30) / 1000, 0]
    bx, by = (g["borda"][:, 0] - (x[0] - 15)) / 1000, ((y[0] + 15) - g["borda"][:, 1]) / 1000
    cic = np.ma.masked_where(inv["cicatriz"] == 0, np.ones(inv["cicatriz"].shape))
    preto = ListedColormap([estilo.TINTA])

    def base(ax, campo, titulo, **kw):
        im = ax.imshow(campo, extent=ext, **kw)
        ax.imshow(cic, cmap=preto, extent=ext, interpolation="nearest")
        ax.plot(bx, by, color=estilo.TINTA, lw=0.6); ax.grid(False); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(titulo, fontsize=9)
        for lado in ax.spines.values():
            lado.set_visible(False)
        return im

    vmax = max(float(np.nanmax(mp[f"r3_{n}"])) for n in PRODUTOS)
    fig, axs = plt.subplots(2, 2, figsize=(11.6, 7.4), layout="constrained")
    for ax, n in zip(axs.ravel(), PRODUTOS):
        im = base(ax, mp[f"r3_{n}"], PRODUTOS[n], cmap=mapas.SEQUENCIAL, vmin=0, vmax=vmax, interpolation="nearest")
    fig.colorbar(im, ax=axs, shrink=0.7, label="Maior chuva de 3 dias, 06 a 15/01/2011 (mm)")
    fig.suptitle(f"{MUNICIPIO}: chuva do evento por produto, com as cicatrizes mapeadas em preto", fontsize=10, x=0.01, ha="left", color=estilo.TINTA2)
    fig.savefig(b.saida / "chuva_por_produto.png"); plt.close(fig)

    r = p["validacao"]["declividade_minima_30"]["preditores"]
    melhor = max(PRODUTOS, key=lambda n: r[f"prob_{n}"]["auc"])
    fig, axs = plt.subplots(1, 2, figsize=(13.0, 4.6), layout="constrained")
    vp = float(np.nanpercentile(mp[f"prob_{melhor}"], 99.5))
    for ax, n, tit in ((axs[0], "uniforme", "Chuva uniforme (só a declividade varia)"), (axs[1], melhor, f"Chuva do {PRODUTOS[melhor]}")):
        im = base(ax, mp[f"prob_{n}"], tit, cmap=mapas.SEQUENCIAL, vmin=0, vmax=vp, interpolation="nearest")
    fig.colorbar(im, ax=axs, shrink=0.8, label="Probabilidade de ruptura do modelo")
    fig.suptitle(f"{MUNICIPIO}, janeiro de 2011: probabilidade de ruptura por célula, com as cicatrizes em preto", fontsize=10, x=0.01, ha="left", color=estilo.TINTA2)
    fig.savefig(b.saida / "probabilidade_de_ruptura.png"); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.4), layout="constrained", sharey=True)
    for ax, corte in zip(axs, RECORTES):
        v = p["validacao"][f"declividade_minima_{corte:.0f}"]
        chaves = list(v["preditores"])[::-1]
        auc = np.array([v["preditores"][k]["auc"] for k in chaves])
        ic = np.array([v["preditores"][k]["ic90"] for k in chaves])
        cores = [estilo.CINZA if k == "declividade" else estilo.AZUL if k.startswith("r3_") else estilo.AQUA if k.startswith("suc_") else estilo.LARANJA for k in chaves]
        ax.barh(range(len(chaves)), auc - 0.5, left=0.5, color=cores, height=0.62)
        ax.errorbar(auc, range(len(chaves)), xerr=[auc - ic[:, 0], ic[:, 1] - auc], fmt="none", ecolor=estilo.TINTA, elinewidth=1.0, capsize=2)
        ax.axvline(0.5, color=estilo.TINTA2, lw=0.8)
        ax.set_yticks(range(len(chaves)), [v["preditores"][k]["rotulo"] for k in chaves], fontsize=8)
        ax.set_xlabel("Área sob a curva ROC"); ax.grid(axis="y", visible=False)
        ax.set_title(f"Declividade de {corte:.0f} graus ou mais ({v['positivas']:,} células de cicatriz)".replace(",", "."))
    fig.savefig(b.saida / "auc_por_preditor.png"); plt.close(fig)


def _figura_espessura(b):
    """AUC da variante de espessura variável ao lado da espessura constante e da chuva sozinha."""
    import matplotlib.pyplot as plt
    from climarisco import estilo
    estilo.aplicar()
    p = b.partes()
    if "espessura" not in p:
        return
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 5.4), layout="constrained", sharey=True)
    for ax, corte in zip(axs, RECORTES):
        v = p["espessura"][f"declividade_minima_{corte:.0f}"]
        chaves = [k for k in v["preditores"] if not k.startswith("r3_") or k in ("r3_br_dwgd", "r3_sat")][::-1]
        auc = np.array([v["preditores"][k]["auc"] for k in chaves])
        ic = np.array([v["preditores"][k]["ic90"] for k in chaves])
        cores = [estilo.AZUL if k.startswith("r3_") else estilo.LARANJA if k.startswith("con_") else estilo.VIOLETA if k.startswith("var_") else estilo.CINZA for k in chaves]
        ax.barh(range(len(chaves)), auc - 0.5, left=0.5, color=cores, height=0.62)
        ax.errorbar(auc, range(len(chaves)), xerr=[auc - ic[:, 0], ic[:, 1] - auc], fmt="none", ecolor=estilo.TINTA, elinewidth=1.0, capsize=2)
        ax.axvline(0.5, color=estilo.TINTA2, lw=0.8)
        ax.set_yticks(range(len(chaves)), [v["preditores"][k]["rotulo"] for k in chaves], fontsize=8)
        ax.set_xlabel("Área sob a curva ROC"); ax.grid(axis="y", visible=False)
        ax.set_title(f"Declividade de {corte:.0f} graus ou mais")
    fig.savefig(b.saida / "auc_espessura_variavel.png"); plt.close(fig)


@b.etapa
def resumo(b):
    _figura_espessura(b)
    _figura_controles(b)
    b.saida.mkdir(parents=True, exist_ok=True)
    (b.saida / "resumo.json").write_text(json.dumps(b.partes(), indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    b.executar()
