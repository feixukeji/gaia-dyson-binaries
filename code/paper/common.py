"""Shared definitions of the paper layer (paper/dyson): paths, the allowed-temperature set, plot style, and the number registry that writes numbers.tex and numbers_list.csv.

All numbers come from the v2 analysis (scripts/dysonv2_*.py, out/sonnet/dysonv2/).  Nothing here reads large files at import time.  prep.py reduces the v2 tables to
out/sonnet/dysonv2/paper/qs_dr4.parquet, qs_dr3.parquet (quality sample with the exclusion results), read by numbers.py, fig_*.py and tab_*.py.
(The previous, v1-based layer is kept in obsolete_v1/.)"""
import os, re, sys, json
import numpy as np, pandas as pd

R = '/path/to/out'
S = '/path/to/project'
PAPER = f'{S}/paper/dyson'
FIGS = f'{PAPER}/figs'
W = os.environ.get('DYSONV2_WORK', f'{R}/sonnet/dysonv2')      # outputs of scripts/dysonv2_*.py (v2 analysis)
OUT = f'{W}/paper'                                             # reduced tables of the paper layer
PROD = os.path.abspath(W) == os.path.abspath(f'{R}/sonnet/dysonv2')      # test runs (DYSONV2_WORK) write figures / tex into OUT instead of paper/dyson
DR4 = f'{R}/sonnet/dysondr4'                                   # v1 outputs (only used for the vetting results that v2 reuses)
VET = f'{R}/sonnet/dysondr4vet'
sys.path.insert(0, f'{S}/scripts')
TEXDIR = PAPER if PROD else f'{OUT}/tex'
if not PROD:
    FIGS = f'{OUT}/figs'
os.makedirs(OUT, exist_ok=True); os.makedirs(FIGS, exist_ok=True); os.makedirs(TEXDIR, exist_ok=True)

BANDS = ['w1', 'w2', 'w3', 'w4']
# analysis temperature grid (49 values, 50-1500 K) and the subsets used in the text
TGRID = np.unique(np.r_[np.geomspace(50, 1500, 41).round(), [70, 100, 150, 200, 300, 400, 500, 700, 1000]]).astype(float)
TF = [int(T) for T in TGRID]
TT = [T for T in TF if 70 <= T <= 1000]            # consistency range (fit)
TLIST = [100, 150, 200, 300, 500, 700, 1000]      # temperatures of the limits
TSHOW = [100, 200, 300, 500, 1000]                 # temperatures of the exclusion table
EXCL = 0.8                                         # 'excluded' = f95 < 0.8
SB_, LS_, AU_ = 5.670374e-8, 3.828e26, 1.495978707e11
MBINS = [0.08, 0.2, 0.4, 0.7, 1.0, 3.0001]
MBIN_LAB = ['0.08--0.2', '0.2--0.4', '0.4--0.7', '0.7--1.0', '1.0--3.0']

# ---------------------------------------------------------------- plot style (Okabe-Ito, fixed order)
OI = {'black': '#000000', 'orange': '#E69F00', 'sky': '#56B4E9', 'green': '#009E73', 'yellow': '#F0E442',
      'blue': '#0072B2', 'vermillion': '#D55E00', 'purple': '#CC79A7'}
ORDER = [OI['blue'], OI['vermillion'], OI['green'], OI['orange'], OI['purple'], OI['sky'], OI['black']]
LSTY = ['-', '--', '-.', ':', (0, (5, 1, 1, 1, 1, 1)), (0, (3, 1, 1, 1)), (0, (1, 1))]
MARK = ['o', 's', '^', 'v', 'D', 'P', 'X']
COL1, COL2 = 3.32, 6.97                            # MNRAS single and double column width (in)


def mpl_style():
    import matplotlib as mpl
    mpl.use('Agg')
    mpl.rcParams.update({
        'font.family': 'serif', 'font.serif': ['STIXGeneral', 'DejaVu Serif', 'Times New Roman'], 'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7,
        'axes.linewidth': 0.6, 'lines.linewidth': 1.0, 'lines.markersize': 3.5, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'axes.grid': True, 'grid.color': '0.88', 'grid.linewidth': 0.4, 'axes.axisbelow': True,
        'legend.frameon': False, 'legend.handlelength': 2.4, 'figure.dpi': 150, 'savefig.dpi': 300, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
    import matplotlib.pyplot as plt
    return plt


# ---------------------------------------------------------------- physics helpers
def tmin_of(M1, M2, period, L2):
    """Roche-lobe minimum shell temperature (Eggleton lobe at the semi-major axis); same code as dark_dyson_eval.py"""
    M1, M2, period, L2 = (np.asarray(x, float) for x in (M1, M2, period, L2))
    q = np.maximum(M2 / M1, 1e-3)
    a = (M1 + M2) ** (1 / 3) * (period / 365.25) ** (2 / 3) * AU_
    RL = a * 0.49 * q ** (2 / 3) / (0.6 * q ** (2 / 3) + np.log1p(q ** (1 / 3)))
    return (L2 * LS_ / (4 * np.pi * SB_ * RL ** 2)) ** 0.25


def quality(D):
    """quality sample of dysondr4_eval.py / dark_dyson_eval.py"""
    return ((D.M2_lo >= 0.08) & ~(D.M2 > 3) & (D.plx / D.eplx > 10) & (D.significance > 10) & ~D.giant.astype(bool)).values


def gehrels_upper(n, cl=0.95):
    """exact one-sided Poisson upper limit (dysonlim_lib.gehrels_upper)"""
    from scipy.stats import chi2
    return float(chi2.ppf(cl, 2 * (n + 1)) / 2)


# ---------------------------------------------------------------- number registry
_DIG = {'0': 'Zero', '1': 'One', '2': 'Two', '3': 'Three', '4': 'Four', '5': 'Five', '6': 'Six', '7': 'Seven', '8': 'Eight', '9': 'Nine'}
TWORD = {50: 'Fifty', 70: 'Seventy', 100: 'OneHundred', 120: 'OneTwenty', 150: 'OneFifty', 200: 'TwoHundred', 250: 'TwoFifty', 300: 'ThreeHundred',
         400: 'FourHundred', 500: 'FiveHundred', 600: 'SixHundred', 700: 'SevenHundred', 1000: 'Thousand', 1500: 'FifteenHundred'}


def tw(T):
    return TWORD[int(T)]


def thin(n):
    """integer with thin spaces for 5 or more digits"""
    s = f'{abs(int(n)):d}'
    if len(s) >= 5:
        s = r'\,'.join([s[max(i - 3, 0):i] for i in range(len(s), 0, -3)][::-1])
    return ('-' if n < 0 else '') + s


def sig2(x, nsig=2):
    """x to nsig significant figures in LaTeX form: plain decimal for 0.01 <= |x| < 1e4, mantissa x 10^n otherwise"""
    x = float(x)
    if not np.isfinite(x):
        return r'\mathrm{n/a}'
    if x == 0:
        return '0'
    xr = float(f'{x:.{nsig - 1}e}')
    e = int(np.floor(np.log10(abs(xr))))
    if -2 <= e <= 3:
        return f'{xr:.{max(nsig - 1 - e, 0)}f}'
    return rf'{xr / 10 ** e:.{nsig - 1}f}\times10^{{{e}}}'


def parse_ref(s):
    """METHODS.md reference string ('1616456', '2.32e-3') -> (value, number of significant figures); None if blank"""
    if s is None or str(s).strip() == '':
        return None
    m = re.match(r'^\s*([0-9.]+)(?:[eE]([-+]?\d+))?\s*$', str(s).replace(',', ''))
    if not m:
        return None
    mant = m.group(1)
    v = float(mant) * (10 ** int(m.group(2)) if m.group(2) else 1)
    return v, max(len(mant.replace('.', '').lstrip('0')), 1)


class Registry:
    def __init__(self):
        self.rows = []
        self.names = set()

    def add(self, macro, value, kind, source, definition, ref='', note=None):
        """kind: 'int' (thin-space integer), 'sci' (2 significant figures), 'f1'/'f2'/'f3' (fixed decimals), 'pct1' (percent, 1 decimal),
        'str' (text).  value None -> placeholder macro (pending)."""
        assert re.fullmatch(r'[A-Za-z]+', macro), f'bad macro name {macro}'
        assert macro not in self.names, f'duplicate macro {macro}'
        self.names.add(macro)
        if value is None or (isinstance(value, float) and not np.isfinite(value)) and kind != 'str':
            tex = r'\textcolor{red}{[pending]}'; v = np.nan if value is None else value; status = 'pending'
        else:
            if kind == 'int':
                tex = thin(int(round(float(value)))); v = int(round(float(value)))
            elif kind == 'sci':
                tex = rf'\ensuremath{{{sig2(value)}}}' if r'\times' in sig2(value) else sig2(value); v = float(value)
            elif kind in ('f1', 'f2', 'f3', 'f4'):
                tex = f'{float(value):.{int(kind[1])}f}'; tex = (tex.lstrip('-') if float(tex) == 0 else tex).replace('-', '$-$'); v = float(value)
            elif kind == 'pct1':
                tex = f'{100 * float(value):.1f}'; v = float(value)
            elif kind == 'str':
                tex = str(value); v = str(value)
            else:
                raise ValueError(kind)
            status = ''
        pr = parse_ref(ref) if kind != 'str' else None
        if pr is not None and status == '':
            rv, ns = pr
            cmp_v = float(value) * (100 if kind == 'pct1' else 1)
            ok = (cmp_v == 0) if rv == 0 else (float(f'{cmp_v:.{ns - 1}e}') == float(f'{rv:.{ns - 1}e}'))
            status = 'agrees' if ok else 'DIFFERS'
        if note:
            status = (status + '; ' + note).strip('; ')
        self.rows.append(dict(macro=macro, value=v, source=source, definition=definition, methods_ref=ref, latex=tex, status=status))

    def write(self, tex_path, csv_path):
        with open(tex_path, 'w') as f:
            f.write('% Generated by paper/dyson/numbers.py. Do not edit.\n')
            for r in self.rows:
                f.write(f'\\newcommand{{\\{r["macro"]}}}{{{r["latex"]}}}\n')
        df = pd.DataFrame(self.rows)
        df[['macro', 'value', 'source', 'definition', 'methods_ref', 'latex', 'status']].to_csv(csv_path, index=False)
        return df


def load_json(p):
    return json.load(open(p))


def save_fig(fig, name):
    """vector PDF in paper/dyson/figs; with DYSON_PREVIEW=<dir> also a PNG there (layout check only)"""
    fig.savefig(f'{FIGS}/{name}.pdf')
    if os.environ.get('DYSON_PREVIEW'):
        os.makedirs(os.environ['DYSON_PREVIEW'], exist_ok=True)
        fig.savefig(f'{os.environ["DYSON_PREVIEW"]}/{name}.png', dpi=130)
