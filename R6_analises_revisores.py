# -*- coding: utf-8 -*-
"""
R-6 — Análises complementares pedidas pelos revisores (RQA / SDDB)
===================================================================
Seis análises que respondem, em bloco, às objeções de método do parecer:

  A) Multiplicidade      far vs near pareado por paciente, IC95% bootstrap do
                         d_z e correção de Holm/Benjamini-Hochberg sobre as 15
                         métricas de RQA (responde "você testou 15 coisas").
  B) Detector            características operacionais de um detector
                         prospectivo por paciente (sensibilidade, falsos
                         alarmes por hora, lead time) — mostra que os flags
                         pré-onset vêm de cauda pesada, não de antecipação.
  C) LOPO                seleção de hiperparâmetros sem vazamento
                         (leave-one-patient-out): limiar e configuração do
                         detector escolhidos SEM o paciente avaliado.
  D) Negativos           registros sem FV, com marca-passo e com fibrilação
                         atrial — taxa de falso alarme em ritmo não-terminal
                         (especificidade).
  E) Robustez            desloca a anotação de onset em ±3 janelas e refaz o
                         contraste far/near (a anotação de vfon é incerta).
  F) VFC                 amplitude m=1 vs. reconstrução de fase (Takens) vs.
                         HRV linear NOS MESMOS registros — separa efeito de
                         domínio de efeito de amostra.

Pré-requisitos
--------------
As seções A, B, C e E leem apenas os manifests já gravados em
`{DRIVE_TCC}/csvs/manifesto_pXX.csv` — não reprocessam sinal.

As seções D e F reprocessam sinal e precisam de:
  - os arquivos .hea/.dat/.atr da SDDB em `SDDB_DIR` (busca recursiva);
  - as funções do pipeline principal: `filtrar_ecg`, `calcular_rqa_completo`
    e `binarizar`. Rodando o script dentro do notebook (após a Parte 3) elas
    já estão em memória; rodando por fora, importe-as antes de chamar `main()`.

Uso
---
    python R6_analises_revisores.py

ou, dentro do notebook, após o processamento principal:

    exec(open('R6_analises_revisores.py').read())
    main(recs_vfc=['30','31','34','41','45','46','52'])
"""

import os
import glob
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

FEATURES = ['RR','DET','L','L_max','DIV','L_entr','LAM','TT','V_max',
            'V_entr','W','W_max','W_entr','DET_RR','LAM_DET']
TRIGGER  = ['DET','L_max','LAM']         # família determinismo/laminaridade
WIN_S    = 5.0                            # duração da janela (s)

# ---------------------------------------------------------------------------
# CONFIGURAÇÃO — reaproveita o que já estiver definido no notebook; senão, usa
# os valores abaixo. Ajuste os dois caminhos se rodar fora do Colab.
# ---------------------------------------------------------------------------
DRIVE_TCC = globals().get("DRIVE_TCC", "/content/drive/MyDrive/TCC")
SDDB_DIR  = globals().get("SDDB_DIR",  "/content/drive/MyDrive/TCC/SDDB_hrv")
FS        = globals().get("FS", 250)      # Hz (SDDB)
JANELA_S  = globals().get("JANELA_S", 5)  # janela do braço de amplitude (s)
L_MIN     = globals().get("L_MIN", 2)
V_MIN     = globals().get("V_MIN", 2)


def _pipeline_fn(nome):
    """Recupera uma função do pipeline principal (notebook) ou explica o que falta."""
    fn = globals().get(nome)
    if fn is None:
        raise NameError(
            f"`{nome}` não está definida. As seções D e F reprocessam sinal e "
            f"dependem das funções da Parte 3 do notebook "
            f"(filtrar_ecg, calcular_rqa_completo, binarizar). Rode este script "
            f"dentro do notebook após a Parte 3, ou importe-as antes."
        )
    return fn


def carregar_manifesto(p, diretorio=DRIVE_TCC):
    return pd.read_csv(os.path.join(diretorio, f'csvs/manifesto_p{p:02d}.csv'))

def _rec_path(rec):
    """Localiza {rec}.hea em qualquer subpasta de SDDB_DIR e devolve o caminho SEM extensão."""
    rec = str(rec)
    hits = glob.glob(os.path.join(SDDB_DIR, '**', f'{rec}.hea'), recursive=True)
    if not hits:
        raise FileNotFoundError(f"{rec}.hea não encontrado em {SDDB_DIR} "
                                f"(verifique se esse registro foi baixado ali).")
    return hits[0][:-4]        # remove '.hea'

def _diag_pasta():
    print("SDDB_DIR =", SDDB_DIR, "| existe?", os.path.isdir(SDDB_DIR))
    heas = glob.glob(os.path.join(SDDB_DIR, '**', '*.hea'), recursive=True)
    print(f"{len(heas)} arquivos .hea encontrados. Exemplos:",
          sorted(os.path.basename(h) for h in heas)[:15])


# =====================================================================
# A) CORREÇÃO DE MULTIPLICIDADE  —  far vs near, pareado por paciente
# =====================================================================
def teste_far_near_corrigido(p=40, n_boot=10000, seed=0):
    df = carregar_manifesto(p)
    rng = np.random.default_rng(seed)
    linhas = []
    for f in FEATURES:
        piv = df.groupby(['record','faixa'])[f].mean().unstack('faixa')
        piv = piv.dropna(subset=['longe','perto'])
        a, b = piv['longe'].values, piv['perto'].values          # far, near
        diff = b - a
        sd = diff.std(ddof=1)
        dz = diff.mean()/sd if sd > 0 else np.nan
        boots = [ (lambda d: d.mean()/d.std(ddof=1) if d.std(ddof=1)>0 else np.nan)
                  (diff[rng.integers(0, len(diff), len(diff))]) for _ in range(n_boot) ]
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        try:    _, pval = stats.wilcoxon(a, b)
        except ValueError: pval = 1.0
        linhas.append((f, dz, lo, hi, pval))
    res = pd.DataFrame(linhas, columns=['feature','dz','ic_lo','ic_hi','p'])
    res['p_holm'] = multipletests(res['p'], method='holm')[1]
    res['p_bh']   = multipletests(res['p'], method='fdr_bh')[1]
    res = res.reindex(res['dz'].abs().sort_values(ascending=False).index)
    print(f"\n=== A) far vs near (p{p:02d}, n={df.record.nunique()}) ===")
    print(res.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    top = res.iloc[0]
    print(f"\nMaior |dz|: {top.feature} = {top.dz:.3f}  IC95%[{top.ic_lo:.3f},{top.ic_hi:.3f}]"
          f"  p_holm={top.p_holm:.3f}  p_BH={top.p_bh:.3f}")
    print(f"Métricas que sobrevivem a Holm (p<0.05): {int((res['p_holm']<.05).sum())}/15")
    return res


# =====================================================================
# B) DETECTOR PROSPECTIVO POR PACIENTE  —  características operacionais
# =====================================================================
def _persistencia(fl, persist):
    if persist <= 1: return fl
    out = np.zeros_like(fl); c = 0
    for i, v in enumerate(fl):
        c = c + 1 if v else 0
        out[i] = 1 if c >= persist else 0
    return out

def _flags(g, stats_, k, consensus, persist, side='upper'):
    m = np.zeros(len(g), dtype=int)
    for f in TRIGGER:
        mu, sd = stats_[f]
        if sd == 0: continue
        x = g[f].values
        m += (x > mu + k*sd).astype(int) if side == 'upper' else (np.abs(x-mu) > k*sd).astype(int)
    return _persistencia((m >= consensus).astype(int), persist)

def detector_operacional(p=40, grid=None, onset_s=15):
    df = carregar_manifesto(p).sort_values(['record','tempo_rel_vfon_s'])
    if grid is None:
        grid = [dict(k=3,consensus=1,persist=1), dict(k=4,consensus=1,persist=1),
                dict(k=5,consensus=1,persist=1), dict(k=4,consensus=2,persist=3)]
    fr = []
    for _, g in df.groupby('record'):
        far = g[g.faixa=='longe']
        for f in TRIGGER:
            mu, sd = far[f].mean(), far[f].std(ddof=1)
            if sd > 0: fr.append((far[f] > mu + 3*sd).mean())
    print(f"\n=== B) Detector por paciente (p{p:02d}) ===")
    print(f"Cauda pesada: {np.mean(fr)*100:.2f}% das janelas basais já excedem "
          f"mu+3sigma (gauss: 0.13%)")
    linhas = []
    for cfg in grid:
        sens = tot = fp = hrs = pre = 0; leads = []
        for _, g in df.groupby('record'):
            far  = g[g.faixa=='longe']; near = g[g.faixa=='perto']; pos = g[g.faixa=='pos']
            if len(far) < 30 or len(near) < 10: continue
            tot += 1
            st = {f: (far[f].mean(), far[f].std(ddof=1)) for f in TRIGGER}
            nf = _flags(near, st, **cfg)
            fp += int(nf.sum()); hrs += len(near)*WIN_S/3600
            idx = np.where(nf == 1)[0]
            if len(idx):
                pre += 1
                leads.append(-near.iloc[idx[0]].tempo_rel_vfon_s)
            onset = pos[pos.tempo_rel_vfon_s <= onset_s]
            if _flags(onset, st, **cfg).sum() > 0: sens += 1
        linhas.append(dict(cfg=f"k{cfg['k']} cons{cfg['consensus']} pers{cfg['persist']}",
                           sens=f"{sens}/{tot}", fpr_h=round(fp/hrs, 1) if hrs else np.nan,
                           pre_onset=f"{pre}/{tot}",
                           lead_med_s=round(np.median(leads), 0) if leads else None))
    print(pd.DataFrame(linhas).to_string(index=False))
    print("Obs.: flags pré-onset em k baixo são falsos positivos de cauda pesada, "
          "não antecipação (lead time não é genuíno).")
    return linhas


# =====================================================================
# C) SELEÇÃO SEM VAZAMENTO  —  Leave-One-Patient-Out (LOPO)
# =====================================================================
def _scores_por_paciente(df, cfg, onset_s=15):
    out = {}
    for rec, g in df.groupby('record'):
        far = g[g.faixa=='longe']; near = g[g.faixa=='perto']; pos = g[g.faixa=='pos']
        if len(far) < 30 or len(near) < 10: continue
        st = {f: (far[f].mean(), far[f].std(ddof=1)) for f in TRIGGER}
        nf = _flags(near, st, **cfg)
        onset = pos[pos.tempo_rel_vfon_s <= onset_s]
        sens = int(_flags(onset, st, **cfg).sum() > 0)
        out[rec] = (sens, int(nf.sum()), len(near)*WIN_S/3600, int(nf.sum() > 0))
    return out

def lopo_selecao(percentis=(5,10,20,30,40,50), FPR_MAX=6.0, onset_s=15):
    grid = [dict(k=k, consensus=c, persist=pe)
            for k in (3,4,5,6) for c in (1,2,3) for pe in (1,2,3)]
    cache = {}
    for p in percentis:
        try: df = carregar_manifesto(p)
        except FileNotFoundError:
            print(f"  (manifesto p{p:02d} ausente, pulando)"); continue
        df = df.sort_values(['record','tempo_rel_vfon_s'])
        for j, cfg in enumerate(grid):
            cache[(p, j)] = _scores_por_paciente(df, cfg, onset_s)
    recs = sorted({r for d in cache.values() for r in d})
    oof = []
    for held in recs:
        melhor = None
        for (p, j), sc in cache.items():
            if held not in sc: continue
            dev = {r: v for r, v in sc.items() if r != held}
            sens = np.mean([v[0] for v in dev.values()])
            fprh = sum(v[1] for v in dev.values()) / max(sum(v[2] for v in dev.values()), 1e-9)
            if fprh <= FPR_MAX and (melhor is None or sens > melhor[0]):
                melhor = (sens, fprh, p, j)
        if melhor is None: continue
        _, _, p, j = melhor
        s_held = cache[(p, j)][held]
        oof.append(dict(rec=held, p=p, cfg=grid[j], sens=s_held[0],
                        fp=s_held[1], horas=s_held[2], pre_flag=s_held[3]))
    oof = pd.DataFrame(oof)
    if len(oof):
        print(f"\n=== C) LOPO (FPR_MAX={FPR_MAX}/h) ===")
        print(f"Sensibilidade out-of-fold: {oof.sens.mean()*100:.0f}% "
              f"({int(oof.sens.sum())}/{len(oof)})")
        print(f"FPR/h out-of-fold: {oof.fp.sum()/max(oof.horas.sum(),1e-9):.2f}")
        print(f"Pacientes com flag pré-onset (falso alarme): {int(oof.pre_flag.sum())}/{len(oof)}")
    return oof


# =====================================================================
# D) NEGATIVOS: registros SEM FV e com OUTRAS ARRITMIAS   (lê de SDDB_DIR)
#    sem_FV=['42']  paced=['40','49']  afib=['35','36','37','50']
# =====================================================================
def processar_controle(rec, minutos=65, p=40, L_MIN=L_MIN, V_MIN=V_MIN):
    """Extrai RQA janela a janela de um segmento inicial de `minutos` (sem onset)."""
    import wfdb
    from scipy.spatial.distance import pdist, squareform
    filtrar_ecg = _pipeline_fn('filtrar_ecg')
    calcular_rqa_completo = _pipeline_fn('calcular_rqa_completo')
    binarizar = _pipeline_fn('binarizar')
    JAN = JANELA_S * FS
    rp = _rec_path(rec)                       # <-- caminho correto
    hdr = wfdb.rdheader(rp)
    fim = min(hdr.sig_len, minutos*60*FS)
    ecg = filtrar_ecg(wfdb.rdsamp(rp, sampfrom=0, sampto=fim)[0][:, 0], fs=FS)
    linhas = []
    for w in range(len(ecg)//JAN):
        jan = ecg[w*JAN:(w+1)*JAN]
        if jan.std() == 0: continue
        mat = squareform(pdist(jan.reshape(-1,1))).astype(np.float32)
        if mat[mat > 0].size == 0: continue
        feats = calcular_rqa_completo(binarizar(mat, p), L_MIN, V_MIN)
        feats.update(record=int(rec), window=w, tempo_rel_vfon_s=w*JANELA_S)
        linhas.append(feats)
    return pd.DataFrame(linhas)

def falsos_alarmes_controle(recs, p=40, cfg=dict(k=3,consensus=1,persist=1), min_base=30):
    """Baseline nos primeiros `min_base` min; FPR/h no restante (não há evento)."""
    print(f"\n=== D) Negativos (controles) cfg={cfg} ===")
    tot_fp = tot_h = 0
    for rec in recs:
        try:
            df = processar_controle(rec, p=p).sort_values('window')
        except Exception as e:
            print(f"  {rec}: {e}"); continue
        base = df[df.tempo_rel_vfon_s <  min_base*60]
        mon  = df[df.tempo_rel_vfon_s >= min_base*60]
        if len(base) < 30 or len(mon) < 10:
            print(f"  {rec}: dados insuficientes"); continue
        st = {f: (base[f].mean(), base[f].std(ddof=1)) for f in TRIGGER}
        fl = _flags(mon, st, **cfg)
        fp = int(fl.sum()); h = len(mon)*WIN_S/3600
        tot_fp += fp; tot_h += h
        print(f"  {rec}: FPR/h={fp/h:.1f}  (falsos alarmes={fp} em {h:.2f} h)")
    if tot_h:
        print(f"  >>> FPR/h agregado (especificidade em ritmo não-terminal): {tot_fp/tot_h:.1f}")


# =====================================================================
# E) ROBUSTEZ À INCERTEZA DA ANOTAÇÃO DE ONSET
# =====================================================================
def robustez_onset(p=40, deltas_janelas=(-3,-2,-1,0,1,2,3)):
    df0 = carregar_manifesto(p)
    print(f"\n=== E) Robustez ao onset (p{p:02d}) — maior |dz| far/near por deslocamento ===")
    for d in deltas_janelas:
        shift = d * JANELA_S
        df = df0.copy()
        t = df.tempo_rel_vfon_s - shift
        df['faixa2'] = np.where(t < -30*60, 'longe', np.where(t < 0, 'perto', 'pos'))
        best = 0.0; bf = None
        for f in FEATURES:
            piv = df[df.faixa2.isin(['longe','perto'])].groupby(['record','faixa2'])[f]\
                    .mean().unstack('faixa2').dropna()
            if {'longe','perto'} - set(piv.columns): continue
            diff = (piv['perto'] - piv['longe']).values
            sd = diff.std(ddof=1)
            dz = diff.mean()/sd if sd > 0 else 0.0
            if abs(dz) > abs(best): best, bf = dz, f
        print(f"  onset {d:+d} jan ({shift:+.0f}s): maior |dz| = {best:+.3f} ({bf})")


# =====================================================================
# F) VFC: amplitude m=1 vs. RECONSTRUÇÃO DE FASE (Takens) vs. HRV LINEAR
# =====================================================================
def serie_nn(rec, ann_ext='atr'):
    """Série NN (s) e tempos (s) usando só pares de batimentos sinusais ('N')."""
    import wfdb
    ann = wfdb.rdann(_rec_path(rec), ann_ext)     # <-- caminho correto
    simb = np.array(ann.symbol); t = ann.sample / FS
    rr = np.diff(t); par = (simb[:-1] == 'N') & (simb[1:] == 'N')
    return t[1:][par], rr[par]

def hrv_linear(nn, fs_interp=4.0):
    from scipy.signal import welch
    nn_ms = nn*1000
    sdnn = np.std(nn_ms, ddof=1); rmssd = np.sqrt(np.mean(np.diff(nn_ms)**2))
    pnn50 = np.mean(np.abs(np.diff(nn_ms)) > 50)*100
    tt = np.cumsum(nn); tu = np.arange(tt[0], tt[-1], 1/fs_interp)
    xu = np.interp(tu, tt, nn_ms - nn_ms.mean())
    f, P = welch(xu, fs=fs_interp, nperseg=min(256, len(xu)))
    LF = np.trapz(P[(f>=.04)&(f<.15)], f[(f>=.04)&(f<.15)])
    HF = np.trapz(P[(f>=.15)&(f<.4)],  f[(f>=.15)&(f<.4)])
    return dict(SDNN=sdnn, RMSSD=rmssd, pNN50=pnn50, LF=LF, HF=HF,
                LF_HF=LF/HF if HF>0 else np.nan)

def imergir_takens(x, tau, m):
    x = np.asarray(x); N = len(x) - (m-1)*tau
    return np.column_stack([x[i*tau:i*tau+N] for i in range(m)]) if N > 0 else None

def rqa_serie_imersa(x, tau, m, p=40, L_MIN=L_MIN, V_MIN=V_MIN):
    from scipy.spatial.distance import pdist, squareform
    calcular_rqa_completo = _pipeline_fn('calcular_rqa_completo')
    binarizar = _pipeline_fn('binarizar')
    emb = imergir_takens(x, tau, m)
    if emb is None or len(emb) < 10: return None
    mat = squareform(pdist(emb, metric='euclidean')).astype(np.float32)
    rp = binarizar(mat, p)
    return calcular_rqa_completo(rp, L_MIN, V_MIN) if rp is not None else None

def ami_primeiro_minimo(x, max_lag=30, bins=16):
    """tau = 1º mínimo local da informação mútua média (Fraser & Swinney)."""
    x = np.asarray(x, float); ami = []
    for lag in range(1, max_lag + 1):
        a, b = x[:-lag], x[lag:]
        c, _, _ = np.histogram2d(a, b, bins=bins)
        pab = c / c.sum(); pa = pab.sum(1); pb = pab.sum(0); nz = pab > 0
        ami.append(np.sum(pab[nz] * np.log(pab[nz] / np.outer(pa, pb)[nz])))
    ami = np.array(ami)
    for i in range(1, len(ami) - 1):
        if ami[i] < ami[i-1] and ami[i] < ami[i+1]:
            return i + 1
    return int(np.argmin(ami)) + 1

def fnn_dimensao(x, tau, m_max=10, Rtol=15.0, thresh=0.01):
    """m pela fração de falsos vizinhos próximos (Kennel)."""
    from scipy.spatial import cKDTree
    x = np.asarray(x, float)
    for m in range(1, m_max + 1):
        emb, emb2 = imergir_takens(x, tau, m), imergir_takens(x, tau, m + 1)
        if emb is None or emb2 is None or len(emb2) < 10:
            return m
        n = len(emb2); emb = emb[:n]
        d, idx = cKDTree(emb).query(emb, k=2)
        nn, dist = idx[:, 1], d[:, 1]
        extra = np.abs(emb2[:, -1] - emb2[nn, -1])
        frac = (extra / np.where(dist == 0, 1e-12, dist) > Rtol).mean()
        if frac < thresh:
            return m
    return m_max

def analise_vfc(recs_elegiveis, p=40, win_beats=256, step_beats=32, ann_ext='atr'):
    """Manifesto de VFC (RQA-Takens + HRV linear) por janela deslizante de batimentos."""
    import wfdb
    linhas = []; tau = m = None
    for rec in recs_elegiveis:
        try:
            hdr = wfdb.rdheader(_rec_path(rec))       # <-- caminho correto
            ev = next((c for c in hdr.comments if 'vfon' in c.lower()), None)
            if not ev:
                print(f"  {rec}: sem vfon"); continue
            h, mm, s = map(int, ev.split(': ')[1].strip().split(':'))
            vfon_s = h*3600 + mm*60 + s
            t_nn, nn = serie_nn(rec, ann_ext)
        except Exception as e:
            print(f"  {rec}: {e}"); continue
        if len(nn) < win_beats + step_beats:
            print(f"  {rec}: NN insuficiente ({len(nn)})"); continue
        t_rel = t_nn - vfon_s
        far_vals = nn[(t_rel >= -60*60) & (t_rel < -30*60)]
        if len(far_vals) < 50:
            print(f"  {rec}: far insuficiente"); continue
        tau = ami_primeiro_minimo(far_vals); m = fnn_dimensao(far_vals, tau)
        for i in range(0, len(nn) - win_beats, step_beats):
            seg, tt = nn[i:i+win_beats], t_rel[i:i+win_beats]
            tc = np.median(tt)
            if tc < -60*60 or tc >= 0: continue
            faixa = 'longe' if tc < -30*60 else 'perto'
            rq = rqa_serie_imersa(seg, tau, m, p=p)
            if rq is None: continue
            row = {f'RQA_{k}': v for k, v in rq.items()}
            row.update({f'HRV_{k}': v for k, v in hrv_linear(seg).items()})
            row.update(record=int(rec), faixa=faixa)
            linhas.append(row)
    return pd.DataFrame(linhas), tau, m

def _dz_multiplicidade(df, feats, rotulo):
    rows = []
    for f in feats:
        piv = df.groupby(['record', 'faixa'])[f].mean().unstack('faixa')
        piv = piv.dropna(subset=['longe', 'perto'])
        if len(piv) < 2: continue
        diff = (piv['perto'] - piv['longe']).values
        sd = diff.std(ddof=1); dz = diff.mean()/sd if sd > 0 else np.nan
        try:    _, pv = stats.wilcoxon(piv['longe'], piv['perto'])
        except ValueError: pv = 1.0
        rows.append((f, dz, pv))
    r = pd.DataFrame(rows, columns=['feature', 'dz', 'p'])
    if len(r):
        r['p_holm'] = multipletests(r['p'], method='holm')[1]
        r = r.reindex(r['dz'].abs().sort_values(ascending=False).index)
        top = r.iloc[0]
        print(f"  [{rotulo}] n={df.record.nunique()}  maior|dz|={top.feature} {top.dz:+.3f}"
              f"  p_holm={top.p_holm:.3f}  sobrevivem_Holm={int((r.p_holm<.05).sum())}/{len(r)}")
    return r


# =====================================================================
#  MAIN — executa A–F
# =====================================================================
def main(percentis=(5,10,20,30,40,50), p_ref=40,
         recs_sem_fv=('42','40','49'),
         recs_afib=('35','36','37','50'),
         recs_vfc=None, ann_ext='atr'):
    def secao(t): print("\n" + "="*64 + f"\n{t}\n" + "="*64)

    secao("A) CORREÇÃO DE MULTIPLICIDADE (far vs near)")
    try: teste_far_near_corrigido(p=p_ref)
    except Exception as e: print("  falhou:", e)

    secao("B) DETECTOR PROSPECTIVO POR PACIENTE")
    try: detector_operacional(p=p_ref)
    except Exception as e: print("  falhou:", e)

    secao("C) SELEÇÃO SEM VAZAMENTO (LOPO)")
    try: lopo_selecao(percentis=percentis)
    except Exception as e: print("  falhou:", e)

    secao("E) ROBUSTEZ À ANOTAÇÃO DE ONSET")
    try: robustez_onset(p=p_ref)
    except Exception as e: print("  falhou:", e)

    secao("D) NEGATIVOS: SEM FV / OUTRAS ARRITMIAS  (lê de SDDB_DIR)")
    try:
        _diag_pasta()
        print(" sem FV / marca-passo:"); falsos_alarmes_controle(list(recs_sem_fv), p=p_ref)
        print(" fibrilação atrial:");    falsos_alarmes_controle(list(recs_afib),  p=p_ref)
    except Exception as e: print("  pulado:", e)

    secao("F) VFC: amplitude m=1 vs Takens vs HRV linear  (lê de SDDB_DIR)")
    if recs_vfc:
        try:
            df_vfc, tau, m = analise_vfc(list(recs_vfc), p=p_ref, ann_ext=ann_ext)
            print(f"  imersão (último reg.): tau~{tau} m~{m}  |  janelas={len(df_vfc)}")
            if len(df_vfc):
                _dz_multiplicidade(df_vfc, [c for c in df_vfc if c.startswith('RQA_')], "VFC RQA-Takens (m>1)")
                _dz_multiplicidade(df_vfc, [c for c in df_vfc if c.startswith('HRV_')], "VFC HRV linear")
                amp = carregar_manifesto(p_ref)
                amp = amp[amp.record.isin([int(r) for r in recs_vfc])]
                _dz_multiplicidade(amp, FEATURES, "Amplitude m=1 (MESMOS registros — controle de confundimento)")
        except Exception as e: print("  pulado:", e)
    else:
        print("  defina recs_vfc=['30','31','34','41','45','46','52'] (7 sinusais auditados).")

    secao("FIM")


if __name__ == '__main__':
    main(recs_vfc=['30','31','34','41','45','46','52'])   # ajuste à sua elegibilidade
