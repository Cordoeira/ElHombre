"""Verificações rápidas das peças numéricas (menos de um minuto). Rode depois de mexer nos módulos.

Uso: python scripts/99_testes_rapidos.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from climarisco import enso, extremos, perdas, pinn_richards as pr  # noqa: E402

falhas = []


def confere(nome, ok, detalhe=""):
    print(("ok    " if ok else "FALHA ") + nome + (f"  [{detalhe}]" if detalhe else ""))
    if not ok:
        falhas.append(nome)


# 1. PINN: derivadas por propagação de Taylor contra diferenciação automática
dif = pr.verificar_derivadas()
confere("PINN: derivadas de Taylor = diferenciação automática", dif < (1e-10 if pr.X64 else 1e-4), f"dif máx {dif:.1e}")

# 2. PINN: condutividade na forma estável contra a forma clássica (em precisão dupla, longe da saturação)
s = pr.Solo()
psi = np.linspace(-3, -1e-3, 500)
m = 1 - 1 / s.n
se = (1 + (s.alpha * -psi) ** s.n) ** (-m)
classica = s.Ks * np.sqrt(se) * (1 - (1 - se ** (1 / m)) ** m) ** 2
d = np.max(np.abs(pr.K(psi, s, xp=np) / classica - 1))
confere("PINN: K estável = K clássica", d < 1e-9, f"dif rel máx {d:.1e}")

# 3. PINN: a referência conserva massa (variação de armazenamento = entrada - saída)
c = pr.Cenario()
z, t, ref = pr.referencia(s, c)
theta = s.theta_r + (s.theta_s - s.theta_r) * pr.Se(ref, s, xp=np)
arm = theta.sum(1) * (c.L / len(z))
q0 = float(pr.K(np.array(c.psi0), s, xp=np))
entra = np.trapezoid(pr.chuva(t, c, q0, xp=np), t)
sai = np.trapezoid(pr.K(ref[:, 0], s, xp=np), t)
erro = abs((arm[-1] - arm[0]) - (entra - sai)) / entra
confere("PINN: balanço de massa da referência", erro < 0.01, f"erro {100 * erro:.2f}% da chuva")

# 4. GEV: log-densidade contra a do SciPy, inclusive no limite de Gumbel
y = np.linspace(20, 200, 50)
for xi in (0.2, -0.1, 0.0):
    lp = np.asarray(extremos.gev_logpdf(y, 60.0, 18.0, xi))
    esp = stats.genextreme.logpdf(y, c=-xi, loc=60.0, scale=18.0)
    confere(f"GEV: logpdf = SciPy (xi = {xi})", np.allclose(lp, esp, atol=1e-3), f"dif máx {np.max(np.abs(lp - esp)):.1e}")

# 5. Perdas: perda esperada em forma fechada contra a simulação
rng = np.random.default_rng(0)
expo = rng.normal(0, 1, 40)
par = {"a0": np.array([-0.9]), "a_chuva": np.array([0.55]), "a_enso": np.array([0.2]), "phi": np.array([2.5]),
       "m0": np.array([13.2]), "m_expo": np.array([0.75]), "m_chuva": np.array([0.35]), "s": np.array([1.25]),
       "u": rng.normal(0, 0.5, (1, 40))}
for x in (-1.0, 1.5):
    fechada = perdas.perda_esperada(par, expo, x)[0]
    sim = perdas.simular_agregado(par, expo, x, n_anos=60000, seed=1).mean()
    confere(f"Perdas: EAL fechada = simulação (x = {x})", abs(sim / fechada - 1) < 0.03, f"razão {sim / fechada:.3f}")

# 6. ENSO: evidência marginal fechada contra integração por Monte Carlo em um caso pequeno
cont = np.array([[3.0, 1.0, 0.0]])
p = rng.dirichlet(np.ones(3), 400000)
mc = np.log(np.mean(np.prod(p ** cont[0], axis=1)))
confere("ENSO: evidência Dirichlet-multinomial", abs(enso.log_evidencia(cont) - mc) < 0.02,
        f"{enso.log_evidencia(cont):.3f} vs {mc:.3f}")

# 7. ENSO: a distribuição estacionária é ponto fixo da matriz
P = enso.amostrar_posteriori(np.array([[60.0, 26, 0], [21, 91, 28], [1, 26, 53]]), n=50, seed=0)
pi = enso.estacionaria(P)
confere("ENSO: estacionária é ponto fixo", np.allclose(np.einsum("ni,nij->nj", pi, P), pi, atol=1e-10))

# 8. NHMM: frequência estacionária dos regimes é ponto fixo
a = np.log(np.array([[0.75, 0.20, 0.05], [0.30, 0.55, 0.15], [0.15, 0.40, 0.45]]))
bb = np.array([0.0, 0.25, 0.60])
f = extremos.frequencia_regimes(a, bb, [1.0])[0]
confere("NHMM: frequência dos regimes é ponto fixo", np.allclose(f @ extremos.matriz_nhmm(a, bb, 1.0), f, atol=1e-10))

# 9. CHIRPS v3: a janela do RJ na grade global e a atribuição de células a um município (sem rede)
from climarisco import dados_reais as dr, download as dl  # noqa: E402

ind = dict(largura=7200, altura=2400, lado=512, dx=0.05, dy=0.05, lon0=-180.0, lat0=60.0)
jan = dl.cog_janela(ind, dl.RJ)
lat, lon = dl.cog_eixos(ind, jan)
o, su, l, n = dl.RJ
confere("CHIRPS v3: a janela cobre a caixa do RJ com centros de célula dentro dela",
        lat.max() < n and lat.min() > su and lon.min() > o and lon.max() < l
        and n - lat.max() < 0.05 and lon.min() - o < 0.05, f"{len(lat)} x {len(lon)} células")
quadrado = {"features": [
    {"properties": {"codarea": "1"}, "geometry": {"type": "Polygon", "coordinates": [
        [[-43.0, -22.5], [-42.5, -22.5], [-42.5, -22.0], [-43.0, -22.0], [-43.0, -22.5]],
        [[-42.8, -22.3], [-42.7, -22.3], [-42.7, -22.2], [-42.8, -22.2], [-42.8, -22.3]]]}},
    {"properties": {"codarea": "2"}, "geometry": {"type": "Polygon", "coordinates": [
        [[-44.01, -21.01], [-44.0, -21.01], [-44.0, -21.0], [-44.01, -21.0], [-44.01, -21.01]]]}}]}
cel = dr.celulas_por_municipio(quadrado, lat, lon, np.ones((len(lat), len(lon)), dtype=bool))
confere("CHIRPS v3: células por município (100 no quadrado menos 4 do furo; a mais próxima no minúsculo)",
        len(cel[1]["celulas"]) == 96 and cel[2]["metodo"] == "mais_proxima" and len(cel[2]["celulas"]) == 1,
        f"{len(cel[1]['celulas'])} e {len(cel[2]['celulas'])}")

print(f"\n{len(falhas)} falha(s)" if falhas else "\ntudo certo")
sys.exit(1 if falhas else 0)
