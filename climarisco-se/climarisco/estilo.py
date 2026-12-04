"""Estilo único das figuras: tema do Seaborn e letras compostas em LaTeX. Paleta categórica em ordem fixa.

`aplicar()` liga `text.usetex` quando há LaTeX instalado (latex e dvipng no PATH). Para desligar,
`CLIMARISCO_LATEX=0`: as letras passam a imitar a Computer Modern pelo mathtext do matplotlib, sem
depender de instalação de TeX.

Os scripts escrevem os rótulos em texto comum ("Variação (%)", "ONI de DJF (°C)"). Com LaTeX ligado,
`%`, `&`, `#` e `_` são comandos e `°`, `−`, `≥` não existem na fonte; por isso `aplicar()` instala
um filtro em `Text.set_text` que escapa esses caracteres fora de trechos `$...$`. Quem quiser
matemática escreve `$...$` normalmente.
"""
import os
import re
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text

AZUL, LARANJA, AQUA, AMARELO, MAGENTA, VERDE, VIOLETA, VERMELHO = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
SERIES = [AZUL, LARANJA, AQUA, AMARELO, MAGENTA, VERDE, VIOLETA, VERMELHO]
CINZA = "#9c9c9c"
TINTA, TINTA2, GRADE, EIXO = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# fases do ENSO: polaridade (par divergente + neutro cinza)
COR_FASE = {"La Niña": AZUL, "Neutro": CINZA, "El Niño": LARANJA}

LATEX = os.environ.get("CLIMARISCO_LATEX", "1") != "0" and all(shutil.which(p) for p in ("latex", "dvipng"))
PREAMBULO = r"\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}\usepackage{textcomp}\usepackage{amsmath}"
_ESPECIAIS = re.compile(r"(?<!\\)([%&#_])")
_UNICODE = {"°": r"\textdegree{}", "−": "$-$", "≥": r"$\geq$", "≤": r"$\leq$", "×": r"$\times$", "±": r"$\pm$",
            "ψ": r"$\psi$", "β": r"$\beta$", "ξ": r"$\xi$", "σ": r"$\sigma$", "θ": r"$\theta$", "α": r"$\alpha$",
            "γ": r"$\gamma$", "φ": r"$\phi$", "λ": r"$\lambda$", "μ": r"$\mu$", "τ": r"$\tau$", "→": r"$\rightarrow$", "—": "---", "²": r"$^2$", "³": r"$^3$", "µ": r"$\mu$", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}
_set_text_original = Text.set_text


def tex(s: str) -> str:
    """Texto comum -> texto que o LaTeX aceita. Trechos entre `$` ficam como estão."""
    s = re.sub(r"(?<!\\)R\$", r"R\\$", s)                    # "R$" é moeda, não início de matemática
    if len(re.findall(r"(?<!\\)\$", s)) % 2:                 # cifrão sem par: também é texto
        s = re.sub(r"(?<!\\)\$", r"\\$", s)
    partes = re.split(r"(?<!\\)\$", s)
    for i in range(0, len(partes), 2):                       # índices pares estão fora de $...$
        p = _ESPECIAIS.sub(r"\\\1", partes[i])
        for a in "~^":                                       # antes dos demais, que introduzem "^" (como em "²")
            p = p.replace(a, _UNICODE[a])
        for a, b in _UNICODE.items():
            if a in "~^":
                continue
            p = p.replace(a, b)
        partes[i] = p
    return "$".join(partes)


def _set_text_com_escape(self, s):
    _set_text_original(self, tex(s) if isinstance(s, str) and plt.rcParams["text.usetex"] else s)


def aplicar():
    import seaborn as sns
    sns.set_theme(context="paper", style="whitegrid", palette=SERIES, font="serif")
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.titlesize": 10, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": TINTA2, "text.color": TINTA,
        "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.edgecolor": EIXO,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRADE, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "lines.linewidth": 2.0, "legend.frameon": False,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "font.family": "serif", "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
        "mathtext.fontset": "cm", "axes.unicode_minus": False,
        "text.usetex": LATEX, "text.latex.preamble": PREAMBULO,
    })
    Text.set_text = _set_text_com_escape if LATEX else _set_text_original


def marca_simulacao(fig):
    """Carimbo obrigatório em toda figura gerada com dados sintéticos."""
    fig.text(0.995, -0.09, "SIMULAÇÃO: dados sintéticos, não são resultados empíricos",
             ha="right", va="bottom", fontsize=7, color=VERMELHO, style="italic")
