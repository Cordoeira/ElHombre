"""Artigo 2, núcleo físico: PINN para infiltração transiente (equação de Richards 1D)
acoplada ao fator de segurança de talude infinito com tensão de sucção.

Equação (psi = carga de pressão, m; z para cima, 0 na base do solo, L na superfície):
    C(psi) dpsi/dt = d/dz [ K(psi) (dpsi/dz + 1) ]
com van Genuchten-Mualem para theta(psi) e K(psi).
Contornos: fluxo imposto no topo, K (dpsi/dz + 1) = R(t) (chuva, sem empoçamento),
e drenagem livre na base, dpsi/dz = 0. Condição inicial psi = psi0 uniforme.

A rede impõe a condição inicial por construção: psi = psi0 + (t/T) * rede(z/L, t/T).
A solução de referência usa volumes finitos + integração implícita (BDF).
Unidades: metro e dia.

Desempenho. As derivadas psi_z, psi_zz e psi_t saem de uma única passada pela rede, por
propagação de Taylor camada a camada (`rede_derivadas`), em vez de diferenciação automática
aninhada ponto a ponto. O resíduo usa a forma expandida
    d/dz[K (psi_z + 1)] = K'(psi) psi_z (psi_z + 1) + K(psi) psi_zz.
O laço de treino roda em blocos compilados (`jax.lax.scan`), com a reamostragem dos pontos
de colocação dentro do bloco.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.integrate import solve_ivp
from scipy.sparse import diags

# Precisão: simples por padrão (cerca de 2x mais rápida em CPU); CLIMARISCO_PINN_X64=1 liga a dupla.
X64 = os.environ.get("CLIMARISCO_PINN_X64", "0") == "1"
jax.config.update("jax_enable_x64", X64)
H_MIN = 1e-4                                 # piso de sucção (m): mantém Se < 1 e gradientes finitos


@dataclass
class Solo:
    theta_r: float = 0.08
    theta_s: float = 0.43
    alpha: float = 2.0      # 1/m
    n: float = 1.6
    Ks: float = 0.5         # m/dia


@dataclass
class Cenario:
    L: float = 1.5          # espessura do solo, m
    T: float = 2.0          # dias
    psi0: float = -1.0      # m
    Rp: float = 0.30        # intensidade de pico, m/dia (12,5 mm/h)
    t1: float = 0.10        # início da chuva, dias
    t2: float = 0.90        # fim da chuva, dias
    rampa: float = 0.03     # largura das bordas suaves do pulso, dias
    # Chuva observada, no lugar do pulso único: `chuva_t` são os instantes (dias) que delimitam os
    # intervalos e `chuva_r` a intensidade (m/dia) em cada um; len(chuva_t) = len(chuva_r) + 1.
    chuva_t: tuple = ()
    chuva_r: tuple = ()


# ---------------------------------------------------------------- constitutivas (funcionam com numpy e jax)
def Se(psi, s: Solo, xp=jnp):
    m = 1 - 1 / s.n
    h = xp.maximum(-psi, H_MIN)
    return (1 + (s.alpha * h) ** s.n) ** (-m)


def K(psi, s: Solo, Ks=None, xp=jnp):
    """Mualem-van Genuchten. Como Se^(1/m) = 1/(1 + x), com x = (alpha h)^n, o termo
    1 - Se^(1/m) é calculado como x/(1 + x): sem cancelamento perto da saturação, o que
    permite treinar em precisão simples."""
    m = 1 - 1 / s.n
    x = (s.alpha * xp.maximum(-psi, H_MIN)) ** s.n
    kr = (1 + x) ** (-m / 2) * (1 - (x / (1 + x)) ** m) ** 2
    return (s.Ks if Ks is None else Ks) * kr


def C(psi, s: Solo, xp=jnp):
    """Capacidade específica d theta / d psi (analítica), com piso pequeno na saturação."""
    m = 1 - 1 / s.n
    h = xp.maximum(-psi, H_MIN)
    ah = (s.alpha * h) ** s.n
    c = (s.theta_s - s.theta_r) * m * s.n * s.alpha * (s.alpha * h) ** (s.n - 1) * (1 + ah) ** (-m - 1)
    return xp.where(psi < 0, c, 0.0) + 1e-5


def chuva(t, c: Cenario, q0, xp=jnp):
    sig = lambda u: 1 / (1 + xp.exp(-u))  # noqa: E731
    if c.chuva_r:                                  # série observada: um pulso suave por intervalo
        r = q0 + 0.0 * t
        for a, b, v in zip(c.chuva_t[:-1], c.chuva_t[1:], c.chuva_r):
            r = r + xp.maximum(v - q0, 0.0) * sig((t - a) / c.rampa) * sig((b - t) / c.rampa)
        return r
    return q0 + (c.Rp - q0) * sig((t - c.t1) / c.rampa) * sig((c.t2 - t) / c.rampa)


# ---------------------------------------------------------------- referência numérica
def referencia(s: Solo, c: Cenario, nz: int = 200, nt: int = 201, max_step: float = 0.005):
    """Volumes finitos centrados na célula + BDF. O jacobiano é tridiagonal e o integrador
    é avisado disso (`jac_sparsity`), o que evita montar a matriz densa por diferenças finitas."""
    dz = c.L / nz
    zc = (np.arange(nz) + 0.5) * dz
    q0 = float(K(np.array(c.psi0), s, xp=np))

    def rhs(t, psi):
        k = K(psi, s, xp=np)
        ki = 0.5 * (k[1:] + k[:-1])
        F = np.empty(nz + 1)
        F[1:-1] = ki * ((psi[1:] - psi[:-1]) / dz + 1)
        F[0] = k[0]                      # drenagem livre (gradiente unitário)
        F[-1] = chuva(t, c, q0, xp=np)   # fluxo de chuva no topo
        return (F[1:] - F[:-1]) / dz / C(psi, s, xp=np)

    t_eval = np.linspace(0, c.T, nt)
    tri = diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(nz, nz))
    sol = solve_ivp(rhs, (0, c.T), np.full(nz, c.psi0), method="BDF", t_eval=t_eval, rtol=1e-7, atol=1e-9,
                    max_step=max_step, jac_sparsity=tri)
    assert sol.success, sol.message
    return zc, t_eval, sol.y.T          # psi[t, z]


# ---------------------------------------------------------------- rede
def iniciar_rede(chave, camadas=(2, 48, 48, 48, 48, 48, 1)):
    ps = []
    for a, b in zip(camadas[:-1], camadas[1:]):
        chave, k = jax.random.split(chave)
        ps.append((jax.random.normal(k, (a, b)) * jnp.sqrt(2.0 / (a + b)), jnp.zeros(b)))
    return ps


def rede_derivadas(ps, z, t, c: Cenario):
    """Uma passada em lote que devolve N, dN/dz, d2N/dz2 e dN/dt da rede tanh.
    Em cada camada a = tanh(h):  a' = (1 - a^2) h'  e  a'' = (1 - a^2) h'' - 2 a (1 - a^2) h'^2."""
    x = jnp.stack([2 * z / c.L - 1, 2 * t / c.T - 1], axis=-1)
    W, b = ps[0]
    h = x @ W + b
    hz = jnp.broadcast_to(W[0] * (2 / c.L), h.shape)
    ht = jnp.broadcast_to(W[1] * (2 / c.T), h.shape)
    hzz = jnp.zeros_like(h)
    for W, b in ps[1:]:
        a = jnp.tanh(h)
        s1 = 1 - a * a
        az, at, azz = s1 * hz, s1 * ht, s1 * hzz - 2 * a * s1 * hz * hz
        h, hz, ht, hzz = a @ W + b, az @ W, at @ W, azz @ W
    return h[..., 0], hz[..., 0], hzz[..., 0], ht[..., 0]


def campos(ps, z, t, c: Cenario):
    """psi, psi_z, psi_zz, psi_t em lote, com a condição inicial imposta exatamente."""
    N, Nz, Nzz, Nt = rede_derivadas(ps, z, t, c)
    tau = t / c.T
    return c.psi0 + tau * N, tau * Nz, tau * Nzz, N / c.T + tau * Nt


def psi_rede(ps, z, t, c: Cenario):
    """psi(z, t) escalar (usado nos testes contra diferenciação automática)."""
    h = jnp.stack([2 * z / c.L - 1, 2 * t / c.T - 1])
    for W, b in ps[:-1]:
        h = jnp.tanh(h @ W + b)
    W, b = ps[-1]
    return c.psi0 + (t / c.T) * (h @ W + b)[0]


def _K_e_derivada(psi, s: Solo, Ks):
    """K(psi) e dK/dpsi elemento a elemento (modo direto)."""
    return jax.jvp(lambda p: K(p, s, Ks), (psi,), (jnp.ones_like(psi),))


# ---------------------------------------------------------------- treino
def treinar(s: Solo, c: Cenario, passos=15000, n_col=2048, n_cont=256, seed=0, lr=2e-3,
            obs=None, inferir_Ks=False, Ks_inicial=None, verboso=True, bloco=50, registrar_a_cada=500,
            adaptativa=False, n_cand=4, passos_lbfgs=0, n_col_lbfgs=4096, pesos=None, ao_registrar=None,
            otimizador="adam", lm_lambda=1e-2):
    """Treina a PINN.
    Problema direto: obs=None, parâmetros do solo conhecidos.
    Problema inverso: obs=(z, t, psi_medido) e inferir_Ks=True; log Ks vira parâmetro treinável.
    `bloco` = passos por chamada compilada (e por reamostragem dos pontos de colocação).
    `adaptativa`: metade dos pontos de colocação é sorteada com probabilidade proporcional a
    |resíduo| / média + 1 entre n_cand vezes mais candidatos (amostragem adaptativa por resíduo,
    Wu et al., 2023), o que concentra pontos na frente de umedecimento. Com False, a segunda
    metade fica concentrada perto da superfície e do período de chuva (esquema fixo anterior).
    `pesos`: peso de cada termo da perda; o padrão é pde 1, topo 10, base 1, obs 50. Com pde, topo e
    base em zero a rede vira um ajuste puro aos dados (sem física), para servir de comparação.
    `ao_registrar(passo, par, registro)`: chamada a cada registro do histórico, para acompanhar o
    treino (gravar o campo previsto, imprimir o erro contra a referência).
    `otimizador`: método da primeira fase, por `passos` passos. "adam" (padrão, com corte da norma do
    gradiente); "soap" (Adam na base do Shampoo, `climarisco.otimizadores.soap`); ou "lm"
    (Levenberg-Marquardt: a perda é uma soma de quadrados, e cada passo resolve o sistema de
    Gauss-Newton amortecido no espaço dos resíduos, (J J^T + lambda I) a = r, delta = -J^T a; o passo
    só é aceito se a perda cai, e lambda diminui a cada aceite e aumenta a cada recusa). O "lm"
    monta o jacobiano inteiro: use menos pontos de colocação (`n_col` de 512 a 1024)."""
    w = {"pde": 1.0, "topo": 10.0, "base": 1.0, "obs": 50.0, **(pesos or {})}
    chave = jax.random.PRNGKey(seed)
    par = {"rede": iniciar_rede(chave)}
    if inferir_Ks:
        par["logKs"] = jnp.log(jnp.asarray(Ks_inicial if Ks_inicial else s.Ks))
    q_ref = max(c.chuva_r) if c.chuva_r else c.Rp  # escala do fluxo
    t_chuva = c.chuva_t[-1] if c.chuva_r else c.t2 + 0.3
    n_obs = 0 if obs is None else len(obs[0])

    def Ks_de(p):
        return jnp.exp(p["logKs"]) if inferir_Ks else s.Ks

    def residuo(p, z, t):
        Ks = Ks_de(p)
        psi, psi_z, psi_zz, psi_t = campos(p["rede"], z, t, c)
        k, dk = _K_e_derivada(psi, s, Ks)
        return (C(psi, s) * psi_t - (dk * psi_z * (psi_z + 1) + k * psi_zz)) / (q_ref / c.L)

    def perda(p, zc, tc, tb):
        return perda_n(p, zc, tc, tb, n_col)

    def perda_n(p, zc, tc, tb, n_col):
        Ks = Ks_de(p)
        # um único lote: colocação | topo | base | sensores
        z = jnp.concatenate([zc, jnp.full_like(tb, c.L), jnp.zeros_like(tb)] + ([obs[0]] if n_obs else []))
        t = jnp.concatenate([tc, tb, tb] + ([obs[1]] if n_obs else []))
        psi, psi_z, psi_zz, psi_t = campos(p["rede"], z, t, c)
        i1, i2, i3 = n_col, n_col + n_cont, n_col + 2 * n_cont
        k, dk = _K_e_derivada(psi[:i2], s, Ks)
        res = (C(psi[:i1], s) * psi_t[:i1] - (dk[:i1] * psi_z[:i1] * (psi_z[:i1] + 1) + k[:i1] * psi_zz[:i1])) / (q_ref / c.L)
        q0 = K(jnp.asarray(c.psi0), s, Ks)
        topo = (k[i1:i2] * (psi_z[i1:i2] + 1) - chuva(tb, c, q0)) / q_ref
        base = psi_z[i2:i3]
        comp = {"pde": jnp.mean(res ** 2), "topo": jnp.mean(topo ** 2), "base": jnp.mean(base ** 2)}
        l = w["pde"] * comp["pde"] + w["topo"] * comp["topo"] + w["base"] * comp["base"]
        if n_obs:
            comp["obs"] = jnp.mean((psi[i3:] - obs[2]) ** 2)
            l = l + w["obs"] * comp["obs"]
        return l, comp

    def residuos(p, zc, tc, tb):
        """Os mesmos termos de `perda_n`, como vetor: a soma dos quadrados é a perda."""
        Ks = Ks_de(p)
        z = jnp.concatenate([zc, jnp.full_like(tb, c.L), jnp.zeros_like(tb)] + ([obs[0]] if n_obs else []))
        t = jnp.concatenate([tc, tb, tb] + ([obs[1]] if n_obs else []))
        psi, psi_z, psi_zz, psi_t = campos(p["rede"], z, t, c)
        i1, i2, i3 = len(zc), len(zc) + len(tb), len(zc) + 2 * len(tb)
        k, dk = _K_e_derivada(psi[:i2], s, Ks)
        res = (C(psi[:i1], s) * psi_t[:i1] - (dk[:i1] * psi_z[:i1] * (psi_z[:i1] + 1) + k[:i1] * psi_zz[:i1])) / (q_ref / c.L)
        topo = (k[i1:i2] * (psi_z[i1:i2] + 1) - chuva(tb, c, K(jnp.asarray(c.psi0), s, Ks))) / q_ref
        partes = [res * jnp.sqrt(w["pde"] / len(zc)), topo * jnp.sqrt(w["topo"] / len(tb)),
                  psi_z[i2:i3] * jnp.sqrt(w["base"] / len(tb))]
        if n_obs:
            partes.append((psi[i3:] - obs[2]) * jnp.sqrt(w["obs"] / n_obs))
        return jnp.concatenate(partes)

    agenda = optax.exponential_decay(lr, transition_steps=max(passos // 4, 1), decay_rate=0.4)
    if otimizador == "soap":
        from .otimizadores import soap
        opt = soap(agenda)
    else:
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(agenda))
    est = opt.init(par)

    def amostrar(chave, par, n_col=n_col):
        """Pontos de colocação: metade uniforme; a outra metade adaptativa ou em esquema fixo."""
        k1, k2, k3, k4, k5, k6 = jax.random.split(chave, 6)
        m = n_col // 2
        zu, tu = c.L * jax.random.uniform(k1, (m,)), c.T * jax.random.uniform(k3, (m,))
        if adaptativa:
            zk, tk = c.L * jax.random.uniform(k2, (n_cand * m,)), c.T * jax.random.uniform(k4, (n_cand * m,))
            r = jnp.abs(jax.lax.stop_gradient(residuo(par, zk, tk)))
            w = r / (jnp.mean(r) + 1e-12) + 1.0
            idx = jax.random.choice(k6, n_cand * m, (n_col - m,), p=w / jnp.sum(w))
            za, ta = zk[idx], tk[idx]
        else:
            za = c.L * (1 - 0.5 * jax.random.uniform(k2, (n_col - m,)) ** 2)
            ta = jax.random.uniform(k4, (n_col - m,)) * min(t_chuva, c.T)
        return jnp.concatenate([zu, za]), jnp.concatenate([tu, ta]), c.T * jax.random.uniform(k5, (n_cont,))

    @jax.jit
    def rodar_bloco(par, est, chave):
        chave, sub = jax.random.split(chave)
        zc, tc, tb = amostrar(sub, par)

        def passo(estado, _):
            par, est = estado
            (l, comp), g = jax.value_and_grad(perda, has_aux=True)(par, zc, tc, tb)
            up, est = opt.update(g, est)
            return (optax.apply_updates(par, up), est), (l, comp)

        (par, est), (ls, comps) = jax.lax.scan(passo, (par, est), None, length=bloco)
        return par, est, chave, ls[-1], {k: v[-1] for k, v in comps.items()}

    if otimizador == "lm":
        from jax.flatten_util import ravel_pytree
        teta0, desfaz = ravel_pytree(par)

        @jax.jit
        def passo_lm(teta, lam, zc, tc, tb):
            f = lambda th: residuos(desfaz(th), zc, tc, tb)  # noqa: E731
            r, J = f(teta), jax.jacrev(f)(teta)
            a = jnp.linalg.solve(J @ J.T + lam * jnp.eye(r.shape[0], dtype=r.dtype), r)
            novo = teta - J.T @ a
            antes, depois = jnp.sum(r ** 2), jnp.sum(f(novo) ** 2)
            aceito = depois < antes                       # NaN conta como recusa
            return (jnp.where(aceito, novo, teta), jnp.where(aceito, jnp.maximum(lam / 3, 1e-9), jnp.minimum(lam * 2, 1e6)),
                    jnp.where(aceito, depois, antes), aceito)

        @jax.jit
        def rodar_bloco(par, est, chave):
            """Um bloco de passos de Levenberg-Marquardt nos mesmos pontos; `est` guarda lambda."""
            chave, sub = jax.random.split(chave)
            zc, tc, tb = amostrar(sub, par)
            teta, _ = ravel_pytree(par)

            def passo(estado, _):
                teta, lam = estado
                teta, lam, l, _ = passo_lm(teta, lam, zc, tc, tb)
                return (teta, lam), l

            (teta, lam), ls = jax.lax.scan(passo, (teta, est), None, length=bloco)
            par = desfaz(teta)
            return par, lam, chave, ls[-1], perda(par, zc, tc, tb)[1]

        est = jnp.asarray(lm_lambda, dtype=teta0.dtype)

    hist = []
    n_blocos = int(np.ceil(passos / bloco))
    for j in range(n_blocos):
        par, est, chave, l, comp = rodar_bloco(par, est, chave)
        i = (j + 1) * bloco
        if i % registrar_a_cada == 0 or j == n_blocos - 1:
            reg = {"passo": i, "perda": float(l), **{k: float(v) for k, v in comp.items()}}
            if inferir_Ks:
                reg["Ks"] = float(jnp.exp(par["logKs"]))
            hist.append(reg)
            if ao_registrar:
                ao_registrar(i, par, reg)
            if verboso and i % (5 * registrar_a_cada) == 0:
                print(reg, flush=True)
    if passos_lbfgs:
        # polimento quase-Newton em um conjunto fixo de pontos (função objetivo determinística)
        chave, sub = jax.random.split(chave)
        zc, tc, tb = amostrar(sub, par, n_col_lbfgs)
        alvo = lambda p: perda_n(p, zc, tc, tb, n_col_lbfgs)[0]  # noqa: E731
        solver = optax.lbfgs()
        est_l = solver.init(par)
        vg = optax.value_and_grad_from_state(alvo)

        @jax.jit
        def bloco_lbfgs(par, est_l):
            def passo(estado, _):
                par, est_l = estado
                v, g = vg(par, state=est_l)
                up, est_l = solver.update(g, est_l, par, value=v, grad=g, value_fn=alvo)
                return (optax.apply_updates(par, up), est_l), v
            (par, est_l), vs = jax.lax.scan(passo, (par, est_l), None, length=bloco)
            return par, est_l, vs[-1]

        for j in range(int(np.ceil(passos_lbfgs / bloco))):
            par, est_l, v = bloco_lbfgs(par, est_l)
            i = passos + (j + 1) * bloco
            if i % registrar_a_cada == 0:
                reg = {"passo": i, "perda": float(v), "fase": "lbfgs"}
                if inferir_Ks:
                    reg["Ks"] = float(jnp.exp(par["logKs"]))
                hist.append(reg)
                if ao_registrar:
                    ao_registrar(i, par, reg)
                if verboso:
                    print(reg, flush=True)
    return par, hist


def avaliar(par, c: Cenario, z, t):
    """psi em malha (t, z) para comparar com a referência."""
    Z, Tm = np.meshgrid(z, t)
    psi = jax.jit(lambda zz, tt: campos(par["rede"], zz, tt, c)[0])(jnp.asarray(Z.ravel()), jnp.asarray(Tm.ravel()))
    return np.asarray(psi).reshape(Z.shape)


def salvar_par(caminho, par, hist=None):
    """Grava pesos (e log Ks, se houver) em .npz."""
    arr = {f"W{i}": np.asarray(W) for i, (W, _) in enumerate(par["rede"])}
    arr.update({f"b{i}": np.asarray(b) for i, (_, b) in enumerate(par["rede"])})
    if "logKs" in par:
        arr["logKs"] = np.asarray(par["logKs"])
    np.savez(caminho, **arr)


def carregar_par(caminho):
    a = np.load(caminho)
    n = sum(k.startswith("W") for k in a.files)
    par = {"rede": [(jnp.asarray(a[f"W{i}"]), jnp.asarray(a[f"b{i}"])) for i in range(n)]}
    if "logKs" in a.files:
        par["logKs"] = jnp.asarray(a["logKs"])
    return par


def verificar_derivadas(seed: int = 0, n: int = 64) -> float:
    """Maior diferença entre as derivadas por propagação de Taylor e por diferenciação automática."""
    c = Cenario()
    ps = iniciar_rede(jax.random.PRNGKey(seed))
    kz, kt = jax.random.split(jax.random.PRNGKey(seed + 1))
    z, t = c.L * jax.random.uniform(kz, (n,)), c.T * jax.random.uniform(kt, (n,))
    f = lambda zz, tt: psi_rede(ps, zz, tt, c)  # noqa: E731
    ad = (jax.vmap(f)(z, t), jax.vmap(jax.grad(f, 0))(z, t), jax.vmap(jax.grad(jax.grad(f, 0), 0))(z, t),
          jax.vmap(jax.grad(f, 1))(z, t))
    return float(max(jnp.max(jnp.abs(a - b)) for a, b in zip(ad, campos(ps, z, t, c))))


# ---------------------------------------------------------------- estabilidade
def fator_seguranca(psi, prof, s: Solo, beta_graus=38.0, phi_graus=32.0, coesao=2.0, gama=18.0):
    """Talude infinito com tensão de sucção (Lu e Godt, 2008). psi em m, prof em m (vertical),
    coesão em kPa, gama em kN/m3. Para psi >= 0 a tensão de sucção vira poropressão positiva."""
    b, f = np.radians(beta_graus), np.radians(phi_graus)
    sig_s = np.where(psi < 0, Se(psi, s, xp=np) * psi, psi) * 9.81     # kPa (negativa = sucção)
    return (np.tan(f) / np.tan(b) + 2 * coesao / (gama * prof * np.sin(2 * b))
            - sig_s * (np.tan(b) + 1 / np.tan(b)) * np.tan(f) / (gama * prof))


def descrever(s: Solo, c: Cenario) -> dict:
    if c.chuva_r:
        total = sum(v * (b - a) for a, b, v in zip(c.chuva_t[:-1], c.chuva_t[1:], c.chuva_r))
    else:
        total = c.Rp * (c.t2 - c.t1)
    return {"solo": asdict(s), "cenario": asdict(c), "chuva_total_mm": round(1000 * total, 0)}
