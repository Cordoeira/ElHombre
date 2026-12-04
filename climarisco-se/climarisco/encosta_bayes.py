"""Calibração bayesiana de um modelo físico de deflagração de desastre por chuva, com três motores.

MODELO (o mesmo nos três motores). Para cada evento de chuva e, com chuva diária observada r_e(t):

  1. Infiltração (Richards 1D, van Genuchten-Mualem), z para cima, 0 na base e L na superfície:
         C(psi) dpsi/dt = d/dz [ K(psi) (dpsi/dz + 1) ],      psi(z, 0) = psi0
         topo:  K (dpsi/dz + 1) = min(r_e(t), 0,95 Ks)        (o que excede a capacidade escoa)
         base:  dpsi/dz = 0                                    (drenagem livre)
         Se = [1 + (alpha |psi|)^n]^(-m),  m = 1 - 1/n,   K = Ks Se^(1/2) [1 - (1 - Se^(1/m))^m]^2
  2. Tensão de sucção na profundidade H da superfície potencial de ruptura, e o seu valor menos
     favorável no evento:
         sigma_s(psi) = gamma_w Se(psi) psi  (psi < 0),      S_e = max_t sigma_s(psi(L - H, t))
  3. Fator de segurança do talude infinito (Lu e Godt, 2008):
         FS_e = tan(phi)/tan(beta) + 2 c / (gamma H sin(2 beta)) - S_e (tan(beta) + cot(beta)) tan(phi) / (gamma H)
  4. Observação: y_e = 1 se há desastre ligado a chuva registrado no evento,
         y_e ~ Bernoulli(p_e),      p_e = Phi((1 - FS_e) / s)
     s é a escala do erro do modelo (heterogeneidade das encostas, erro da chuva, registro incompleto).

PARÂMETROS e prioris. Nenhuma priori tem borda rígida onde a posteriori possa encostar:
    log Ks ~ Normal(log 0,27; 1,72)      m/dia; os valores publicados (0,009 a 8,4) ficam a dois desvios do centro
    log(-psi0) ~ Normal(log 0,8; 0,6)    m; 95% entre -0,25 e -2,6 m (não há medida: priori fraca, sempre negativa)
    F0 ~ LogNormal(0,334; 0,264)         fator de segurança da encosta saturada (S = 0), ver abaixo
    s ~ MeiaNormal(0,2)
  As duas primeiras são truncadas a 2,5 desvios do centro, que é a caixa em que a rede e a PINN são treinadas
  (1,2% da massa da priori fica fora).

  F0 = tan(phi)/tan(beta) + 2c/(gamma H sin 2beta) junta tudo o que o registro de desastres não separa: atrito,
  coesão, declividade e espessura só entram na verossimilhança por essa soma. Estimar a coesão com os outros
  três fixos punha uma borda em c = 0 que a posteriori empurrava. A priori de F0 é a distribuição que as faixas
  publicadas implicam: phi de 32 a 42 graus, beta de 30 a 45, c de 0 a 9 kPa (com raízes) e H de 0,5 a 2,0 m,
  sorteados de modo uniforme, dão F0 com mediana 1,40 e 90% entre 0,91 e 2,19. Relata-se também a coesão
  equivalente, c = (F0 - FS_BASE)/FS_COESAO, a que daria o mesmo F0 com phi = 37 graus, beta = 38 graus e
  H = 1,25 m; ela pode ser negativa, o que quer dizer encosta menos resistente do que a de referência.

Fixos: theta_r, theta_s, alpha, n (solo franco), L = 1,5 m, H = 1,25 m, gamma = 19,6 kN/m3 e o coeficiente da
tensão de sucção, (tan beta + cot beta) tan phi / (gamma H), com beta = 38 e phi = 37 graus.

DE ONDE VÊM OS VALORES (dados/solo/nova_friburgo_literatura.csv, medidos ou adotados em Nova Friburgo):
  Ks      0,009 a 0,09 m/dia em ensaio in situ por camada (Marques et al., 2017) e 0,5 a 8,4 m/dia implícitos nas
          transmissividades de Cardozo et al. (2019); as duas fontes discordam e a priori cobre as duas.
  c       0 a 6 kPa nos colúvios (Avelar et al.) mais cerca de 3 kPa de raízes (Cardozo et al.).
  phi     32 a 42 graus (Avelar et al.).
  H       rupturas entre 0,5 e 2,0 m (Marques et al.); 1,25 m é a espessura média adotada por Cardozo et al.
  gamma   2000 kg/m3 de densidade úmida (Cardozo et al.).
  beta    73% das cicatrizes da bacia do Córrego D'Antas entre 30 e 45 graus.
A curva de retenção (theta_r, theta_s, alpha, n) continua a de um solo franco de manual: não há medida local.

Só S_e(Ks, psi0) exige resolver a equação; c e s entram depois, em forma fechada. Os motores diferem
em como S_e é obtido dentro da inferência:
  puro      o solucionador de volumes finitos a cada passo da cadeia (Metropolis dentro de Gibbs)
  rede      uma rede neural treinada em soluções do solucionador, (log Ks, psi0) -> (S_1, ..., S_E); NUTS
  pinn      uma PINN paramétrica por evento, psi(z, t; log Ks, psi0), treinada só com a equação; NUTS
"""
from __future__ import annotations

import time

import numpy as np

from . import pinn_richards as pr

H, BETA, PHI, GAMA, GW = 1.25, np.radians(38.0), np.radians(37.0), 19.6, 9.81
LKS_MU, LKS_DP = float(np.log(0.27)), 1.72               # log Ks (m/dia)
ETA_MU, ETA_DP = float(np.log(0.8)), 0.6                  # eta = log(-psi0), psi0 em m
LARGURA = 2.5                                             # a caixa de treino e de amostragem vai a LARGURA desvios do centro
DP_NORMA = 1.0 / LARGURA                                  # desvio-padrão das prioris nas coordenadas normalizadas [-1, 1]
LIM_LKS = (LKS_MU - LARGURA * LKS_DP, LKS_MU + LARGURA * LKS_DP)
LIM_ETA = (ETA_MU - LARGURA * ETA_DP, ETA_MU + LARGURA * ETA_DP)
LIM_PSI0 = (-float(np.exp(LIM_ETA[1])), -float(np.exp(LIM_ETA[0])))
F0_MU, F0_DP, S_ESCALA = 0.334, 0.264, 0.2                # F0 lognormal; s meia-normal
CADEIAS_NUTS = 4
FS_BASE = float(np.tan(PHI) / np.tan(BETA))
FS_COESAO = float(2.0 / (GAMA * H * np.sin(2 * BETA)))                  # por kPa de coesão
FS_SUCCAO = float((np.tan(BETA) + 1 / np.tan(BETA)) * np.tan(PHI) / (GAMA * H))   # por kPa de tensão de sucção
SOLO = pr.Solo()
L_SOLO = pr.Cenario().L
PARAMETROS = ["Ks", "psi0", "c", "s"]


def _xp(v):
    """numpy para números e vetores numpy; jax.numpy para o resto (traçadores do JAX)."""
    if isinstance(v, (float, int, np.ndarray, np.floating)):
        return np
    import jax.numpy as jnp
    return jnp


def para_norma(lks, psi0):
    """(log Ks, psi0) -> coordenadas em [-1, 1]: lineares em log Ks e em eta = log(-psi0)."""
    xp = _xp(psi0)
    return (2 * (lks - LIM_LKS[0]) / (LIM_LKS[1] - LIM_LKS[0]) - 1, 2 * (xp.log(-psi0) - LIM_ETA[0]) / (LIM_ETA[1] - LIM_ETA[0]) - 1)


def de_norma(kn, pn):
    """Coordenadas em [-1, 1] -> (log Ks, psi0)."""
    xp = _xp(pn)
    return (LIM_LKS[0] + (kn + 1) / 2 * (LIM_LKS[1] - LIM_LKS[0]), -xp.exp(LIM_ETA[0] + (pn + 1) / 2 * (LIM_ETA[1] - LIM_ETA[0])))


def c_de_f0(f0):
    """Coesão equivalente (kPa) ao fator de segurança saturado F0, na encosta de referência."""
    return (f0 - FS_BASE) / FS_COESAO


def resistencia_de_f0(f0):
    """Traduz F0 em (coesão >= 0 em kPa, ângulo de atrito em rad) para aplicar o modelo a outras declividades.
    Onde F0 >= FS_BASE mantém-se phi = 37 graus e a diferença vira coesão. Onde F0 < FS_BASE a coesão é nula e o
    ângulo de atrito é o que dá F0 na encosta de referência, tan(phi) = F0 tan(beta_ref). Uma coesão negativa não
    serve fora da encosta de referência: em terreno suave o termo 2c/(gamma h sin 2beta) cresceria sem limite."""
    f0 = np.asarray(f0, dtype=float)
    return np.maximum(c_de_f0(f0), 0.0), np.where(f0 < FS_BASE, np.arctan(f0 * np.tan(BETA)), PHI)


def fs_de(S, c):
    return FS_BASE + FS_COESAO * c - FS_SUCCAO * S


def fs_em(S, c, beta, h=H, phi=PHI, gama=GAMA):
    """Fator de segurança do talude infinito para declividade `beta` (rad) qualquer; S e c em kPa. Aceita matrizes."""
    return np.tan(phi) / np.tan(beta) + 2 * c / (gama * h * np.sin(2 * beta)) - S * (np.tan(beta) + 1 / np.tan(beta)) * np.tan(phi) / (gama * h)


# ------------------------------------------------------------------ motor puro: solucionador
def succao_maxima(arg) -> float:
    """S_e pelo solucionador de volumes finitos. `arg` = (chuva diária em mm, Ks, psi0). Roda em processo separado."""
    mm, ks, psi0 = arg
    solo = pr.Solo(Ks=float(ks))
    cen = pr.Cenario(T=float(len(mm)), psi0=float(psi0), chuva_t=tuple(float(i) for i in range(len(mm) + 1)),
                     chuva_r=tuple(min(float(v) / 1000, 0.95 * float(ks)) for v in mm))
    z, _, psi = pr.referencia(solo, cen, nz=60, nt=81, max_step=0.02)
    p = psi[:, int(np.argmin(np.abs((cen.L - z) - H)))]
    return float(np.max(np.where(p < 0, pr.Se(p, solo, xp=np) * p, p) * GW))


def succao_em_profundidades(arg) -> np.ndarray:
    """Como `succao_maxima`, mas devolve S na série de profundidades pedida, num perfil de espessura `L` (m).
    `arg` = (chuva diária em mm, Ks, psi0, profundidades em m, L). Serve ao caso de espessura de solo variável."""
    mm, ks, psi0, profs, L = arg
    solo = pr.Solo(Ks=float(ks))
    cen = pr.Cenario(L=float(L), T=float(len(mm)), psi0=float(psi0), chuva_t=tuple(float(i) for i in range(len(mm) + 1)),
                     chuva_r=tuple(min(float(v) / 1000, 0.95 * float(ks)) for v in mm))
    z, _, psi = pr.referencia(solo, cen, nz=int(round(40 * L)), nt=81, max_step=0.02)
    saida = []
    for h in profs:
        q = psi[:, int(np.argmin(np.abs((cen.L - z) - h)))]
        saida.append(float(np.max(np.where(q < 0, pr.Se(q, solo, xp=np) * q, q) * GW)))
    return np.array(saida)


def espessura_por_declividade(beta, h_max: float = 2.0, h_min: float = 0.5, beta0=np.radians(15.0), beta1=np.radians(45.0)):
    """Espessura de solo decrescente com a declividade, linear em tan(beta) (forma de Saulnier et al., 1997):
        h = h_max - (h_max - h_min) clip((tan beta - tan beta0)/(tan beta1 - tan beta0), 0, 1)
    Os extremos de 0,5 e 2,0 m são a faixa de profundidade das rupturas relatada em Nova Friburgo."""
    f = np.clip((np.tan(beta) - np.tan(beta0)) / (np.tan(beta1) - np.tan(beta0)), 0.0, 1.0)
    return h_max - (h_max - h_min) * f


def _log_veross(S, y, c, ls):
    from scipy.stats import norm
    p = np.clip(norm.cdf((1 - fs_de(S, c)) / np.exp(ls)), 1e-9, 1 - 1e-9)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _log_priori_cs(c, ls):
    """Priori de (c, log s): F0 = FS_BASE + FS_COESAO c lognormal (o jacobiano de c -> F0 é constante) e s meia-normal."""
    f0 = FS_BASE + FS_COESAO * c
    if f0 <= 0:
        return -np.inf
    s = np.exp(ls)
    return -np.log(f0) - 0.5 * ((np.log(f0) - F0_MU) / F0_DP) ** 2 - 0.5 * (s / S_ESCALA) ** 2 + ls   # + ls: jacobiano de s -> log s


def _log_priori_ke(lks, eta):
    """Priori normal de (log Ks, eta), truncada na caixa de treino."""
    if not (LIM_LKS[0] < lks < LIM_LKS[1] and LIM_ETA[0] < eta < LIM_ETA[1]):
        return -np.inf
    return -0.5 * ((lks - LKS_MU) / LKS_DP) ** 2 - 0.5 * ((eta - ETA_MU) / ETA_DP) ** 2


def mcmc_puro(pool, chuvas, y, passos: int = 600, aquec: int = 200, seed: int = 0, internos: int = 10, verboso: str = ""):
    """Metropolis dentro de Gibbs com o solucionador. A cada passo: propõe (log Ks, log(-psi0)) por passeio
    aleatório gaussiano (com escala adaptada no aquecimento) e resolve a equação em todos os eventos;
    depois faz `internos` atualizações de (c, log s), que não pedem solucionador.
    Com `verboso`, mostra uma barra de progresso (tqdm) com esse rótulo e a aceitação corrente.
    Devolve dict com `amostras` (passos - aquec, 4) na ordem Ks, psi0, c, s; aceitações; soluções; tempo."""
    import sys
    from tqdm import tqdm
    rng = np.random.default_rng(seed)
    t0 = time.monotonic()                                    # relógio monotônico: não conta o tempo de máquina suspensa
    lks, eta = LKS_MU + LKS_DP * rng.uniform(-1.5, 1.5), ETA_MU + ETA_DP * rng.uniform(-1.5, 1.5)
    c, ls = c_de_f0(np.exp(F0_MU + 0.5 * F0_DP * rng.standard_normal())), np.log(0.15)
    S = np.array(pool.map(succao_maxima, [(m, np.exp(lks), -np.exp(eta)) for m in chuvas]))
    solucoes = len(chuvas)
    lv = _log_veross(S, y, c, ls)
    passo_a = np.array([0.6 * LKS_DP, 0.6 * ETA_DP])
    passo_b = np.array([0.8, 0.4])
    aceita_a, aceita_b, cadeia = 0, 0, []
    # em terminal a barra se atualiza no lugar; redirecionada para arquivo, escreve uma linha por minuto
    barra = tqdm(range(passos), desc=verboso, unit="passo", disable=not verboso, dynamic_ncols=True,
                 mininterval=0.5 if sys.stderr.isatty() else 60.0)
    for i in barra:
        prop = np.array([lks, eta]) + passo_a * rng.standard_normal(2)
        ok = False
        lp_n = _log_priori_ke(*prop)
        if np.isfinite(lp_n):
            S_n = np.array(pool.map(succao_maxima, [(m, np.exp(prop[0]), -np.exp(prop[1])) for m in chuvas]))
            solucoes += len(chuvas)
            lv_n = _log_veross(S_n, y, c, ls)
            if np.log(rng.random()) < lv_n + lp_n - lv - _log_priori_ke(lks, eta):
                (lks, eta), S, lv, ok = prop, S_n, lv_n, True
        aceita_a += ok
        if i < aquec:                                        # adapta a escala para ~30% de aceitação
            passo_a *= np.exp((float(ok) - 0.3) / np.sqrt(i + 1))
        for _ in range(internos):
            cn, lsn = c + passo_b[0] * rng.standard_normal(), ls + passo_b[1] * rng.standard_normal()
            lp_n = _log_priori_cs(cn, lsn)
            if np.isfinite(lp_n):
                lv_n = _log_veross(S, y, cn, lsn)
                if np.log(rng.random()) < lv_n + lp_n - lv - _log_priori_cs(c, ls):
                    c, ls, lv = cn, lsn, lv_n
                    aceita_b += 1
        cadeia.append((np.exp(lks), -np.exp(eta), c, np.exp(ls)))
        if verboso and (i + 1) % 10 == 0:
            barra.set_postfix(aceitacao=f"{aceita_a / (i + 1):.2f}", refresh=False)
    return {"amostras": np.array(cadeia[aquec:]), "aceitacao_pde": aceita_a / passos, "aceitacao_cs": aceita_b / (passos * internos),
            "solucoes": solucoes, "tempo_s": time.monotonic() - t0}


# ------------------------------------------------------------------ motor acelerado por rede neural (emulador)
def treinar_emulador(X, S, passos: int = 6000, seed: int = 0):
    """MLP (2 -> 64 -> 64 -> E, tanh) de (log Ks, psi0) normalizados para o vetor de S_e, treinada em soluções
    do solucionador. Saídas padronizadas por evento. Devolve os parâmetros num dict de vetores."""
    import jax
    import jax.numpy as jnp
    import optax
    med, dp = S.mean(0), S.std(0) + 1e-6
    Y = jnp.asarray((S - med) / dp)
    Xj = jnp.asarray(X)
    k = jax.random.split(jax.random.PRNGKey(seed), 3)
    dims = [2, 64, 64, S.shape[1]]
    par = [(jax.random.normal(k[i], (a, b)) * jnp.sqrt(2.0 / (a + b)), jnp.zeros(b)) for i, (a, b) in enumerate(zip(dims[:-1], dims[1:]))]

    def rede(p, x):
        h = x
        for W, b in p[:-1]:
            h = jnp.tanh(h @ W + b)
        return h @ p[-1][0] + p[-1][1]

    opt = optax.adam(optax.exponential_decay(3e-3, passos // 3, 0.3))
    est = opt.init(par)

    @jax.jit
    def rodar(par, est):
        def passo(e, _):
            par, est = e
            g = jax.grad(lambda p: jnp.mean((rede(p, Xj) - Y) ** 2))(par)
            up, est = opt.update(g, est)
            return (optax.apply_updates(par, up), est), None
        (par, est), _ = jax.lax.scan(passo, (par, est), None, length=passos)
        return par
    par = rodar(par, est)
    out = {f"W{i}": np.asarray(W) for i, (W, _) in enumerate(par)}
    out.update({f"b{i}": np.asarray(b) for i, (_, b) in enumerate(par)})
    out.update(med=med, dp=dp)
    return out


def emular(em: dict, x):
    """S_e previsto pela rede para x = (log Ks, psi0) normalizados. Funciona com numpy e com jax."""
    import jax.numpy as jnp
    h = jnp.asarray(x)
    n = sum(k.startswith("W") for k in em)
    for i in range(n - 1):
        h = jnp.tanh(h @ em[f"W{i}"] + em[f"b{i}"])
    return (h @ em[f"W{n - 1}"] + em[f"b{n - 1}"]) * em["dp"] + em["med"]


# ------------------------------------------------------------------ motor acelerado por PINN paramétrica
def _campos_p(ps, z, t, kn, pn, T):
    """psi, psi_z, psi_zz, psi_t da PINN paramétrica, com a condição inicial imposta: psi = psi0 + (t/T) N(z, t, kn, pn).
    As derivadas em z e t saem por propagação de Taylor; kn e pn (parâmetros normalizados) passam como entradas."""
    import jax.numpy as jnp
    x = jnp.stack([2 * z / L_SOLO - 1, 2 * t / T - 1, kn, pn], axis=-1)
    W, b = ps[0]
    h = x @ W + b
    hz, ht, hzz = jnp.broadcast_to(W[0] * (2 / L_SOLO), h.shape), jnp.broadcast_to(W[1] * (2 / T), h.shape), jnp.zeros_like(h)
    for W, b in ps[1:]:
        a = jnp.tanh(h)
        s1 = 1 - a * a
        az, at, azz = s1 * hz, s1 * ht, s1 * hzz - 2 * a * s1 * hz * hz
        h, hz, ht, hzz = a @ W + b, az @ W, at @ W, azz @ W
    N, Nz, Nzz, Nt = h[..., 0], hz[..., 0], hzz[..., 0], ht[..., 0]
    psi0 = de_norma(kn, pn)[1]
    tau = t / T
    return psi0 + tau * N, tau * Nz, tau * Nzz, N / T + tau * Nt


def _chuva_p(t, ks, q0, rr, rampa=0.03):
    """Fluxo no topo para cada ponto: pulsos diários suaves, limitados a 0,95 Ks; q0 = K(psi0) é o fluxo de equilíbrio."""
    import jax.numpy as jnp
    sig = lambda u: 1 / (1 + jnp.exp(-u))  # noqa: E731
    dias = jnp.arange(len(rr), dtype=t.dtype)
    r = jnp.minimum(jnp.asarray(rr, dtype=t.dtype)[None, :], 0.95 * ks[:, None])
    pulso = sig((t[:, None] - dias[None, :]) / rampa) * sig((dias[None, :] + 1 - t[:, None]) / rampa)
    return q0 + jnp.sum(jnp.maximum(r - q0[:, None], 0.0) * pulso, axis=1)


def treinar_pinn_parametrica(mm, passos: int = 6000, seed: int = 0, n_col: int = 2048, n_cont: int = 256, bloco: int = 50):
    """PINN paramétrica de um evento: psi(z, t; log Ks, psi0) em toda a faixa das prioris, treinada só com o
    resíduo da equação de Richards e as condições de contorno (nenhuma solução do solucionador). Otimizador SOAP.
    Devolve (lista de (W, b), histórico da perda)."""
    import jax
    import jax.numpy as jnp
    import optax
    from .otimizadores import soap
    T = float(len(mm))
    rr = np.asarray(mm, dtype=float) / 1000
    q_ref = max(float(rr.max()), 0.02)
    chave = jax.random.PRNGKey(seed)
    dims = [4, 64, 64, 64, 64, 64, 1]
    ps = []
    for a, b in zip(dims[:-1], dims[1:]):
        chave, k = jax.random.split(chave)
        ps.append((jax.random.normal(k, (a, b)) * jnp.sqrt(2.0 / (a + b)), jnp.zeros(b)))

    def perda(ps, zc, tc, kc, pc, tb, kb, pb):
        z = jnp.concatenate([zc, jnp.full_like(tb, L_SOLO), jnp.zeros_like(tb)])
        t = jnp.concatenate([tc, tb, tb]); kn = jnp.concatenate([kc, kb, kb]); pn = jnp.concatenate([pc, pb, pb])
        psi, psi_z, psi_zz, psi_t = _campos_p(ps, z, t, kn, pn, T)
        lks, psi0 = de_norma(kn, pn)
        ks = jnp.exp(lks)
        i1, i2 = n_col, n_col + n_cont
        k, dk = jax.jvp(lambda p: pr.K(p, SOLO, ks[:i2]), (psi[:i2],), (jnp.ones_like(psi[:i2]),))
        res = (pr.C(psi[:i1], SOLO) * psi_t[:i1] - (dk[:i1] * psi_z[:i1] * (psi_z[:i1] + 1) + k[:i1] * psi_zz[:i1])) / (q_ref / L_SOLO)
        q0 = pr.K(psi0[i1:i2], SOLO, ks[i1:i2])
        topo = (k[i1:i2] * (psi_z[i1:i2] + 1) - _chuva_p(tb, ks[i1:i2], q0, rr)) / q_ref
        return jnp.mean(res ** 2) + 10.0 * jnp.mean(topo ** 2) + jnp.mean(psi_z[i2:] ** 2)

    opt = soap(optax.exponential_decay(3e-3, max(passos // 4, 1), 0.4))
    est = opt.init(ps)

    @jax.jit
    def rodar_bloco(ps, est, chave):
        ks_ = jax.random.split(chave, 9)
        m = n_col // 2
        zc = jnp.concatenate([L_SOLO * jax.random.uniform(ks_[1], (m,)), L_SOLO * (1 - 0.5 * jax.random.uniform(ks_[2], (n_col - m,)) ** 2)])
        tc = T * jax.random.uniform(ks_[3], (n_col,))
        # parâmetros: metade uniforme na caixa, metade da priori (onde a posteriori vai estar)
        def sortear(k, n):
            k1, k2, k3 = jax.random.split(k, 3)
            return jnp.where(jax.random.uniform(k3, (n,)) < 0.5, jax.random.uniform(k1, (n,), minval=-1, maxval=1),
                             jnp.clip(DP_NORMA * jax.random.normal(k2, (n,)), -1.0, 1.0))
        kc, pc = sortear(ks_[4], n_col), sortear(ks_[5], n_col)
        tb = T * jax.random.uniform(ks_[6], (n_cont,))
        kb, pb = sortear(ks_[7], n_cont), sortear(ks_[8], n_cont)

        def passo(e, _):
            ps, est = e
            l, g = jax.value_and_grad(perda)(ps, zc, tc, kc, pc, tb, kb, pb)
            up, est = opt.update(g, est)
            return (optax.apply_updates(ps, up), est), l
        (ps, est), ls = jax.lax.scan(passo, (ps, est), None, length=bloco)
        return ps, est, ks_[0], ls[-1]

    hist = []
    for j in range(int(np.ceil(passos / bloco))):
        ps, est, chave, l = rodar_bloco(ps, est, chave)
        if (j + 1) % 10 == 0:
            hist.append(((j + 1) * bloco, float(l)))
    return [(np.asarray(W), np.asarray(b)) for W, b in ps], hist


def succao_pinn(ps, kn, pn, T: float, nt: int = 81):
    """S_e pela PINN paramétrica: o maior sigma_s na profundidade H ao longo do evento. Diferenciável em kn e pn."""
    import jax.numpy as jnp
    t = jnp.linspace(0.0, T, nt)
    um = jnp.ones_like(t)
    psi = _campos_p(ps, (L_SOLO - H) * um, t, kn * um, pn * um, T)[0]
    return jnp.max(jnp.where(psi < 0, pr.Se(psi, SOLO) * psi, psi) * GW)


# ------------------------------------------------------------------ inferência com S_e diferenciável (rede ou PINN)
def modelo_acelerado(y, f_S):
    """O mesmo modelo de observação do motor puro, com S_e = f_S(kn, pn) diferenciável. Amostrado por NUTS."""
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    kn = numpyro.sample("kn", dist.TruncatedNormal(0.0, DP_NORMA, low=-1.0, high=1.0))
    pn = numpyro.sample("pn", dist.TruncatedNormal(0.0, DP_NORMA, low=-1.0, high=1.0))
    f0 = numpyro.sample("F0", dist.LogNormal(F0_MU, F0_DP))
    s = numpyro.sample("s", dist.HalfNormal(S_ESCALA))
    lks, psi0 = de_norma(kn, pn)
    numpyro.deterministic("Ks", jnp.exp(lks)); numpyro.deterministic("psi0", psi0); numpyro.deterministic("c", c_de_f0(f0))
    fs = f0 - FS_SUCCAO * f_S(kn, pn)
    numpyro.sample("y", dist.Bernoulli(probs=jnp.clip(dist.Normal(0.0, 1.0).cdf((1 - fs) / s), 1e-9, 1 - 1e-9)), obs=y)


def nuts_acelerado(y, f_S, aquec: int = 1500, amostras: int = 2000, cadeias: int = CADEIAS_NUTS, seed: int = 0):
    """Roda NUTS e devolve (amostras na ordem Ks, psi0, c, s; diagnóstico; tempo em segundos).
    A aceitação-alvo é 0,99: com s pequeno a verossimilhança vira um degrau e a posteriori afunila em (F0, log s);
    com o alvo usual de 0,9 o integrador diverge nesse gargalo (cerca de 1% das transições), com 0,99 não."""
    import jax.numpy as jnp
    from .inferencia import diagnostico, rodar_nuts
    t0 = time.monotonic()
    mc = rodar_nuts(modelo_acelerado, jnp.asarray(y), f_S, aquec=aquec, amostras=amostras, cadeias=cadeias, seed=seed, alvo_aceite=0.99,
                    inicial=dict(kn=0.0, pn=0.0, F0=1.3, s=0.15))
    a = mc.get_samples()
    am = np.column_stack([np.asarray(a[k]) for k in PARAMETROS])
    return am, diagnostico(mc, ["kn", "pn", "F0", "s"]), time.monotonic() - t0
