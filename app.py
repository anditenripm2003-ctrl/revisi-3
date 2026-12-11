"""Dashboard Streamlit: Seleksi Fitur dengan GA dan SA pada SVM-RBF (Sonar & HCC Survival).

Jalankan lokal:  streamlit run app.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ga_sa_svm as core

ROOT = Path(__file__).parent
HASIL, DATA = ROOT / "hasil", ROOT / "data"

# nama metode di file hasil -> nama tampilan
METODE = ["M1 Random search", "M2 GA-SVM", "M3 SA-SVM"]
NAMA = {"M1 Random search": "SVM", "M2 GA-SVM": "GA-SVM", "M3 SA-SVM": "SA-SVM"}
WARNA = {"M1 Random search": "#94a3b8", "M2 GA-SVM": "#ff8c42", "M3 SA-SVM": "#38bdf8"}
IKON = {"M1 Random search": "📐", "M2 GA-SVM": "🧬", "M3 SA-SVM": "🔥"}
FONT = "Inter, 'Segoe UI', Roboto, sans-serif"

st.set_page_config(page_title="GA & SA untuk Seleksi Fitur SVM", page_icon="🧬", layout="wide",
                   initial_sidebar_state="expanded")

# ---------------------------------------------------------------- tema: semi-gelap dengan gradasi oranye dari bawah
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="st-"], .stMarkdown, .stDataFrame, button, input, label {font-family: 'Inter', 'Segoe UI', Roboto, sans-serif !important;}
[data-testid="stAppViewContainer"] {
  background:
    radial-gradient(120% 55% at 50% 115%, rgba(255,140,66,.55) 0%, rgba(234,88,12,.22) 38%, rgba(22,26,43,0) 70%),
    linear-gradient(180deg, #12162a 0%, #171b2e 55%, #22202c 100%);
  background-attachment: fixed;}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: rgba(16,20,36,.88); border-right: 1px solid rgba(255,255,255,.06);}
.block-container {padding-top: 1.2rem; max-width: 1320px;}
h1, h2, h3, h4, h5 {letter-spacing: -.01em;}

/* header */
.hero {display:flex; justify-content:space-between; align-items:center; padding: 18px 24px; border-radius: 16px;
       background: linear-gradient(90deg, rgba(255,140,66,.18), rgba(56,189,248,.08) 70%, rgba(255,255,255,.02));
       border: 1px solid rgba(255,255,255,.08); margin-bottom: 14px;}
.hero h1 {font-size: 1.55rem; font-weight: 800; margin: 0; color: #fff;}
.hero p {margin: 2px 0 0 0; color: #b8bfd3; font-size: .92rem;}
.badge {padding: 6px 12px; border-radius: 999px; background: rgba(255,140,66,.18); color: #ffb37f;
        border: 1px solid rgba(255,140,66,.35); font-weight: 600; font-size: .85rem; white-space: nowrap;}

/* menu utama: radio horizontal sebagai pill (Streamlit >= 1.50) */
[data-testid="stMain"] [data-testid="stRadioGroup"] {gap: 8px; flex-wrap: wrap;}
[data-testid="stMain"] [data-testid="stRadioGroup"] > div {
  background: rgba(255,255,255,.05); border: 1px solid rgba(255,255,255,.10); padding: 7px 14px;
  border-radius: 999px; transition: all .15s ease; cursor: pointer; margin: 0;}
[data-testid="stMain"] [data-testid="stRadioGroup"] > div:hover {background: rgba(255,140,66,.16); border-color: rgba(255,140,66,.55);
  transform: translateY(-1px);}
[data-testid="stMain"] [data-testid="stRadioGroup"] > div[data-selected="true"] {
  background: linear-gradient(90deg, #ff8c42, #f97316); border-color: #ff8c42; box-shadow: 0 6px 20px rgba(255,140,66,.35);}
[data-testid="stMain"] [data-testid="stRadioGroup"] > div[data-selected="true"] p {color: #1b1b1b !important; font-weight: 700;}
[data-testid="stMain"] [data-testid="stRadioOption"] > div > div:first-child {display: none;}
[data-testid="stMain"] [data-testid="stRadioGroup"] p {font-weight: 600; font-size: .9rem; white-space: nowrap;}

/* kartu kaca */
.glass {background: rgba(255,255,255,.045); border: 1px solid rgba(255,255,255,.08); border-radius: 16px;
        padding: 16px 18px; backdrop-filter: blur(6px); height: 100%;}
.kpi {border-left: 4px solid var(--w); min-height: 120px;}
.kpi .lbl {color: #9aa3ba; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; font-weight: 600;}
.kpi .val {color: #fff; font-size: 1.9rem; font-weight: 800; line-height: 1.15; font-variant-numeric: tabular-nums;}
.kpi .sub {color: var(--w); font-size: .85rem; font-weight: 600;}
.mcard {border-top: 4px solid var(--w);}
.mcard h3 {margin: 0 0 8px 0; font-size: 1.1rem; color: #fff; font-weight: 700;}
.mcard .baris {display:flex; justify-content:space-between; padding: 6px 0; border-bottom: 1px dashed rgba(255,255,255,.08);
               color: #c9cfdd; font-size: .92rem;}
.mcard .baris:last-child {border-bottom: none;}
.mcard .nilai {color: #fff; font-weight: 700; font-variant-numeric: tabular-nums;}
.mcard .sd {color: #8b93a8; font-size: .78rem; font-weight: 500;}
.big {font-size: 2.1rem; font-weight: 800; color: var(--w); line-height: 1.1;}
.muted {color: #9aa3ba; font-size: .82rem;}
.panel-title {font-weight: 700; color: #fff; font-size: 1rem; margin: 2px 0 6px 0; display:flex; gap:8px; align-items:center;}
.panel-title:before {content: ""; width: 4px; height: 16px; border-radius: 2px; background: #ff8c42; display:inline-block;}
.chip {display:inline-block; padding: 3px 10px; border-radius: 999px; background: rgba(255,255,255,.07);
       border: 1px solid rgba(255,255,255,.08); color: #dbe1ee; font-size: .78rem; margin: 2px 3px;}
.chip.on {background: color-mix(in srgb, var(--w) 25%, transparent); border-color: var(--w); color: #fff;}
.mhead {padding: 10px 16px; border-radius: 12px; margin: 4px 0 10px 0;
        background: linear-gradient(90deg, color-mix(in srgb, var(--w) 35%, transparent), rgba(255,255,255,.02));
        border: 1px solid color-mix(in srgb, var(--w) 45%, transparent);}
.mhead h2 {margin: 0; font-size: 1.3rem; color: #fff; font-weight: 800;}
.mhead p {margin: 2px 0 0 0; color: #c9cfdd; font-size: .9rem;}
.bitbox {font-family: 'JetBrains Mono', ui-monospace, Menlo, monospace; line-height: 1.9; word-break: break-all;}
.b {display:inline-block; width: 15px; text-align:center; margin: 1px; border-radius: 3px; font-size: 12px;}
.bf1 {background:#ff8c42; color:#1b1b1b;} .bf0 {background:rgba(255,255,255,.10); color:#cbd5e1;}
.bc {background:#38bdf8; color:#0b1220;} .bg {background:#a78bfa; color:#0b1220;}
.bx {outline: 2px solid #facc15;} .bm {background:#ef4444 !important; color:#fff !important;}
[data-testid="stVerticalBlockBorderWrapper"] {background: rgba(255,255,255,.03); border-radius: 14px;}
.katex-display {padding: 10px 0 6px 0; overflow-x: auto; overflow-y: visible;}
.katex {font-size: 1.12em;}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data dan hasil
@st.cache_data
def muat_hasil():
    return dict(uji=pd.read_csv(HASIL / "hasil_uji_per_seed.csv"), cv=pd.read_csv(HASIL / "hasil_cv_per_seed.csv"),
                tuning=pd.read_csv(HASIL / "tuning_parameter.csv"), konv=pd.read_csv(HASIL / "konvergensi.csv"),
                akhir=pd.read_csv(HASIL / "model_akhir_cv_terbaik.csv"))


@st.cache_resource
def muat_data(nama):
    return core.load_dataset(nama, DATA)


@st.cache_data(show_spinner="Menghitung ilustrasi…")
def cache_ilustrasi(nama, jenis, **kw):
    d = muat_data(nama)
    return {"rs": core.ilustrasi_rs, "ga": core.ilustrasi_ga, "sa": core.ilustrasi_sa}[jenis](d, **kw)


H = muat_hasil()


def hp_terbaik(ds):
    t = H["tuning"][(H["tuning"].dataset == ds) & H["tuning"].terpilih]
    return {m: dict(zip(g.parameter, g.value)) for m, g in t.groupby("method")}


def kandidat(meth, p):
    return sorted(H["tuning"][(H["tuning"].method == meth) & (H["tuning"].parameter == p)].value.unique())


def koma(x, f="{:.3f}"):
    return f.format(x).replace(".", "{,}")


def gaya(fig, h=360, legend=True):
    """Gaya Plotly seragam untuk latar gelap."""
    fig.update_layout(height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, color="#d7dbe7", size=13), margin=dict(l=10, r=10, t=30, b=10),
                      hoverlabel=dict(font_family=FONT, bgcolor="#1f2438"),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, bgcolor="rgba(0,0,0,0)")
                      if legend else None, showlegend=legend)
    fig.update_xaxes(gridcolor="rgba(255,255,255,.07)", zerolinecolor="rgba(255,255,255,.12)", linecolor="rgba(255,255,255,.15)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.07)", zerolinecolor="rgba(255,255,255,.12)", linecolor="rgba(255,255,255,.15)")
    return fig


def panel(judul):
    st.markdown(f"<div class='panel-title'>{judul}</div>", unsafe_allow_html=True)


def mcard(m, baris, extra=""):
    isi = "".join(f"<div class='baris'><span>{k}</span><span class='nilai'>{v}</span></div>" for k, v in baris)
    return (f"<div class='glass mcard' style='--w:{WARNA[m]}'><h3>{IKON[m]} {NAMA[m]}</h3>{isi}{extra}</div>")


def kpi(lbl, val, sub, w="#ff8c42"):
    return (f"<div class='glass kpi' style='--w:{w}'><div class='lbl'>{lbl}</div><div class='val'>{val}</div>"
            f"<div class='sub'>{sub}</div></div>")


def mhead(m_or_title, sub="", w=None):
    w = w or WARNA.get(m_or_title, "#ff8c42")
    t = f"{IKON[m_or_title]} {NAMA[m_or_title]}" if m_or_title in NAMA else m_or_title
    st.markdown(f"<div class='mhead' style='--w:{w}'><h2>{t}</h2><p>{sub}</p></div>", unsafe_allow_html=True)


def fig_cm(r, d, warna):
    z = np.array([[r["TP"], r["FN"]], [r["FP"], r["TN"]]], float)
    pct = z / z.sum(1, keepdims=True)
    lab = [["TP", "FN"], ["FP", "TN"]]
    teks = [[f"<b>{int(z[i, j])}</b><br>{lab[i][j]} · {pct[i, j]:.0%}" for j in range(2)] for i in range(2)]
    fig = go.Figure(go.Heatmap(z=pct, x=[f"Prediksi {d['pos']}", f"Prediksi {d['neg']}"],
                               y=[f"Aktual {d['pos']}", f"Aktual {d['neg']}"], text=teks, texttemplate="%{text}",
                               textfont=dict(size=17, color="#fff"),
                               colorscale=[[0, "rgba(255,255,255,0.04)"], [1, warna]], zmin=0, zmax=1,
                               showscale=False, hovertemplate="%{y} · %{x}<extra></extra>", xgap=5, ygap=5))
    gaya(fig, 280, legend=False)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False, side="bottom")
    return fig


def bits_html(ch, n, swap=None, flips=()):
    out = []
    for p, v in enumerate(ch):
        cls = ("bf1" if v else "bf0") if p < n else ("bc" if p < n + core.NBITS else "bg")
        if swap and swap[0] <= p < swap[1]:
            cls += " bx"
        if p in flips:
            cls += " bm"
        out.append(f"<span class='b {cls}'>{int(v)}</span>")
    return "<div class='bitbox'>" + "".join(out) + "</div>"


def fitur_inti(cvr, m, batas=4):
    sub = cvr[cvr.metode == m].fitur.str.split(";")
    cnt = pd.Series([f for fs in sub for f in fs]).value_counts()
    return cnt[cnt >= batas]


# ---------------------------------------------------------------- sidebar: filter
with st.sidebar:
    st.markdown("### 🧬 GA & SA · SVM-RBF")
    st.caption("Filter dashboard")
    ds = st.radio("Dataset", ["Sonar", "HCC"], horizontal=True,
                  format_func=lambda x: {"Sonar": "🔊 Sonar", "HCC": "🏥 HCC"}[x])
    pilih = st.multiselect("Metode yang ditampilkan", METODE, default=METODE, format_func=lambda m: NAMA[m])
    pilih = [m for m in METODE if m in pilih] or METODE
    st.divider()
    D0 = muat_data(ds)
    n_pos = int(D0["y"].sum())
    st.markdown(f"**{ds}** · {len(D0['y'])} sampel · {D0['n_feat']} fitur")
    fig = go.Figure(go.Pie(labels=[D0["pos"], D0["neg"]], values=[n_pos, len(D0["y"]) - n_pos], hole=.65,
                           marker=dict(colors=["#ff8c42", "#38bdf8"]), textinfo="percent", sort=False))
    st.plotly_chart(gaya(fig, 170, legend=True), width="stretch", config={"displayModeBar": False})
    st.caption(f"Latih {len(D0['ytr'])} · uji {len(D0['yte'])} (stratified 80:20) · fitness = akurasi 5-fold CV · "
               "200 evaluasi per run · 5 seed")

D = D0
uji = H["uji"][H["uji"].dataset == ds]
cvr = H["cv"][H["cv"].dataset == ds]
akhir = H["akhir"][H["akhir"].dataset == ds].set_index("metode")
HP = hp_terbaik(ds)

st.markdown(f"<div class='hero'><div><h1>Seleksi Fitur dengan GA &amp; SA pada SVM-RBF</h1>"
            f"<p>Perbandingan SVM, GA-SVM dan SA-SVM · fitur dan (C, γ) dicari bersamaan</p></div>"
            f"<span class='badge'>Dataset: {ds}</span></div>", unsafe_allow_html=True)

MENU = ["🏠 Ringkasan", "📈 Konvergensi", "🏆 Model terbaik", "⚙️ Hyperparameter", "▶️ Coba sendiri",
        "📚 Tentang metode"]
halaman = st.radio("Menu", MENU, horizontal=True, label_visibility="collapsed", key="menu")
st.write("")

# ================================================================ RINGKASAN
if halaman == MENU[0]:
    agg = uji.groupby("metode").agg(F_cv=("F_cv", "mean"), F_cv_sd=("F_cv", "std"), k=("n_fitur", "mean"),
                                    red=("reduksi_pct", "mean"), acc=("akurasi", "mean"), acc_sd=("akurasi", "std"),
                                    f1=("F1", "mean"), rec=("recall", "mean"), prec=("precision", "mean"),
                                    t=("waktu_s", "mean")).reindex(METODE)
    a = agg.loc[pilih]
    bcv, bacc, bred = a.F_cv.idxmax(), a.acc.idxmax(), a.red.idxmax()
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(kpi("Akurasi CV tertinggi", f"{a.F_cv.max():.3f}", f"{IKON[bcv]} {NAMA[bcv]}", WARNA[bcv]),
                unsafe_allow_html=True)
    k2.markdown(kpi("Akurasi uji tertinggi", f"{a.acc.max():.3f}", f"{IKON[bacc]} {NAMA[bacc]}", WARNA[bacc]),
                unsafe_allow_html=True)
    k3.markdown(kpi("Reduksi fitur terbesar", f"{a.red.max():.0f}%", f"{IKON[bred]} {NAMA[bred]} · "
                    f"{a.loc[bred, 'k']:.1f}/{D['n_feat']} fitur", WARNA[bred]), unsafe_allow_html=True)
    k4.markdown(kpi("Run per metode", "5 × 200", "seed × evaluasi fitness", "#a78bfa"), unsafe_allow_html=True)
    st.write("")

    cols = st.columns(len(pilih))
    for c, m in zip(cols, pilih):
        r = agg.loc[m]
        c.markdown(mcard(m, [
            ("Akurasi CV (latih)", f"{r.F_cv:.3f} <span class='sd'>± {r.F_cv_sd:.3f}</span>"),
            ("Akurasi uji", f"{r.acc:.3f} <span class='sd'>± {r.acc_sd:.3f}</span>"),
            ("F1 uji", f"{r.f1:.3f}"), ("Recall uji", f"{r.rec:.3f}"),
            ("Jumlah fitur", f"{r.k:.1f} / {D['n_feat']}"), ("Waktu per run", f"{r.t:.1f} s")]),
            unsafe_allow_html=True)
    st.caption("Nilai = rata-rata ± sd dari 5 seed.")

    c1, c2 = st.columns([3, 2])
    with c1, st.container(border=True):
        panel("Akurasi rata-rata 5 seed: CV (latih) vs data uji")
        fig = go.Figure()
        for nama, kol, op in [("Akurasi CV (latih)", "F_cv", 1.0), ("Akurasi uji", "acc", .45)]:
            fig.add_bar(name=nama, x=[NAMA[m] for m in pilih], y=a[kol], marker=dict(
                color=[WARNA[m] for m in pilih], opacity=op, line=dict(color=[WARNA[m] for m in pilih], width=2)),
                text=[f"{v:.3f}" for v in a[kol]], textposition="outside", textfont=dict(color="#fff"))
        fig.update_layout(barmode="group", yaxis=dict(range=[min(.5, a[["F_cv", "acc"]].min().min() - .1), 1.0],
                                                      title="Akurasi"))
        st.plotly_chart(gaya(fig, 360), width="stretch")
        st.caption("Batang penuh = akurasi CV · batang transparan = akurasi uji")
    with c2, st.container(border=True):
        panel("Trade-off: akurasi CV vs jumlah fitur (tiap run)")
        fig = go.Figure()
        for m in pilih:
            s_ = uji[uji.metode == m]
            fig.add_trace(go.Scatter(x=s_.n_fitur, y=s_.F_cv, mode="markers", name=NAMA[m],
                                     marker=dict(size=13, color=WARNA[m], line=dict(color="#161a2b", width=1.5)),
                                     customdata=np.c_[s_.seed, s_.akurasi],
                                     hovertemplate=NAMA[m] + " seed %{customdata[0]}<br>fitur %{x}<br>akurasi CV %{y:.3f}"
                                                   "<br>akurasi uji %{customdata[1]:.3f}<extra></extra>"))
        gaya(fig, 360)
        fig.update_layout(margin=dict(b=50), xaxis=dict(title="Jumlah fitur terpilih", range=[0, D["n_feat"] + 3]),
                          yaxis_title="Akurasi CV")
        st.plotly_chart(fig, width="stretch")
        st.caption("Kiri-atas = akurasi tinggi dengan fitur sedikit.")

# ================================================================ KONVERGENSI
elif halaman == MENU[1]:
    k = H["konv"][H["konv"].dataset == ds]
    P = {m: k[k.metode == m].pivot(index="seed", columns="evaluasi", values="F_terbaik") for m in METODE}
    cols = st.columns(len(pilih))
    for c, m in zip(cols, pilih):
        A = P[m].to_numpy()
        c.markdown(kpi(f"{IKON[m]} {NAMA[m]} · akurasi CV akhir", f"{A[:, -1].mean():.3f}",
                       f"rentang 5 seed {A[:, -1].min():.3f} – {A[:, -1].max():.3f}", WARNA[m]), unsafe_allow_html=True)
    st.write("")
    with st.container(border=True):
        panel("Akurasi CV terbaik sejauh ini · garis = rata-rata 5 seed · pita = rentang min–maks")
        tampil_seed = st.toggle("Tampilkan garis tiap seed", value=False)
        fig = go.Figure()
        akhir_y = {}
        for m in pilih:
            A = P[m].to_numpy()
            x = np.arange(1, A.shape[1] + 1)
            mu, lo, hi = A.mean(0), A.min(0), A.max(0)
            fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[hi, lo[::-1]], fill="toself", fillcolor=WARNA[m],
                                     opacity=.15, line=dict(width=0), hoverinfo="skip", showlegend=False))
            if tampil_seed:
                for s, row in P[m].iterrows():
                    fig.add_trace(go.Scatter(x=x, y=row.values, line=dict(color=WARNA[m], width=1), opacity=.45,
                                             showlegend=False, hovertemplate=f"{NAMA[m]} seed {s}: %{{y:.4f}}<extra></extra>"))
            fig.add_trace(go.Scatter(x=x, y=mu, name=NAMA[m], line=dict(color=WARNA[m], width=3.5),
                                     hovertemplate=f"{NAMA[m]}: %{{y:.4f}}<extra></extra>"))
            akhir_y[m] = mu[-1]
        # label nilai akhir di kanan, digeser agar tidak bertumpuk
        urut = sorted(akhir_y, key=akhir_y.get)
        rentang = max(akhir_y.values()) - min(akhir_y.values()) if len(akhir_y) > 1 else 1
        posisi, last = {}, None
        jarak = 0.022
        for m in urut:
            y = akhir_y[m] if last is None else max(akhir_y[m], last + jarak)
            posisi[m] = last = y
        for m in urut:
            fig.add_annotation(x=200, y=posisi[m], text=f"<b>{akhir_y[m]:.3f}</b>", showarrow=False, xanchor="left",
                               xshift=6, font=dict(color=WARNA[m], size=13))
        gaya(fig, 470)
        fig.update_layout(hovermode="x unified", margin=dict(t=40, b=55),
                          xaxis=dict(title=dict(text="Jumlah evaluasi fitness", standoff=12), range=[0, 218]),
                          yaxis_title="Akurasi CV terbaik sejauh ini")
        st.plotly_chart(fig, width="stretch")
    tbl = pd.DataFrame({f"Evaluasi ke-{e}": [P[m].to_numpy()[:, e - 1].mean() for m in pilih] for e in [25, 50, 100, 200]},
                       index=pd.Index([NAMA[m] for m in pilih], name="Akurasi CV terbaik (rata-rata 5 seed)"))
    st.dataframe(tbl.style.format("{:.3f}"), width="stretch")

# ================================================================ MODEL TERBAIK
elif halaman == MENU[2]:
    st.caption("Model akhir tiap metode = run dengan akurasi CV tertinggi, dilatih ulang di seluruh data latih lalu "
               "diuji sekali di data uji.")
    cols = st.columns(len(pilih))
    for c, m in zip(cols, pilih):
        r = akhir.loc[m]
        rc = cvr[(cvr.metode == m) & (cvr.seed == r.seed)].iloc[0]
        with c:
            mhead(m, f"seed {int(r.seed)} · C = {rc.C:.3g} · γ = {rc.gamma:.3g}")
            with st.container(border=True):
                panel("Confusion matrix data uji")
                st.plotly_chart(fig_cm(r, D, WARNA[m]), width="stretch", config={"displayModeBar": False})
                st.markdown(f"<span class='chip'>akurasi <b>{r.akurasi:.3f}</b></span>"
                            f"<span class='chip'>precision <b>{r.precision:.3f}</b></span>"
                            f"<span class='chip'>recall <b>{r.recall:.3f}</b></span>"
                            f"<span class='chip'>F1 <b>{r.F1:.3f}</b></span>"
                            f"<span class='chip'>akurasi CV <b>{r.F_cv:.3f}</b></span>", unsafe_allow_html=True)
            with st.container(border=True):
                if m == METODE[0]:
                    panel(f"Fitur: semua {D['n_feat']}")
                    st.markdown("<span class='muted'>SVM tidak melakukan seleksi fitur.</span>", unsafe_allow_html=True)
                else:
                    inti = fitur_inti(cvr, m)
                    panel(f"Fitur model ini: {int(r.n_fitur)} dari {D['n_feat']}")
                    st.markdown("".join(f"<span class='chip {'on' if f in inti.index else ''}' style='--w:{WARNA[m]}'>{f}</span>"
                                        for f in rc.fitur.split(";")), unsafe_allow_html=True)
                    st.markdown(f"<div class='muted' style='margin-top:6px'>Berwarna = fitur inti (dipilih ≥ 4 dari 5 "
                                f"seed): {len(inti)} fitur</div>", unsafe_allow_html=True)
    if all(m in pilih for m in METODE[1:]):
        sama = sorted(set(fitur_inti(cvr, METODE[1]).index) & set(fitur_inti(cvr, METODE[2]).index))
        with st.container(border=True):
            panel("Fitur inti yang dipilih GA-SVM dan SA-SVM sekaligus")
            st.markdown("".join(f"<span class='chip on' style='--w:#facc15'>{f}</span>" for f in sama) or "–",
                        unsafe_allow_html=True)

# ================================================================ HYPERPARAMETER
elif halaman == MENU[3]:
    cvagg = cvr.groupby("metode").F_cv.agg(["mean", "std"])
    best_svm = cvr[(cvr.metode == METODE[0]) & (cvr.seed == akhir.loc[METODE[0], "seed"])].iloc[0]
    nama_p = {"Pc": "Pc (peluang crossover)", "Pm": "Pm (peluang mutasi per bit)", "T0": "T₀ (suhu awal)",
              "alpha": "α (laju pendinginan)", "step": "Langkah log₁₀C / log₁₀γ"}
    isi = {
        METODE[0]: [("C", "200 nilai acak log-uniform di [0,01 ; 128]", f"{best_svm.C:.4g}"),
                    ("γ", "200 nilai acak log-uniform di [0,001 ; 5]", f"{best_svm.gamma:.4g}")],
        METODE[1]: [(nama_p[p], " · ".join(f"{v:g}" for v in kandidat("GA", p)), f"{HP['GA'][p]:g}") for p in ["Pc", "Pm"]],
        METODE[2]: [(nama_p[p], " · ".join(f"{v:g}" for v in kandidat("SA", p)), f"{HP['SA'][p]:g}")
                    for p in ["T0", "alpha", "step"]],
    }
    for i, m in enumerate(pilih):
        if i:
            st.write("")
        mhead(m, "Parameter yang diuji, nilai terbaik, dan akurasi CV dengan parameter terbaik")
        a, b = st.columns([3, 1])
        with a:
            st.dataframe(pd.DataFrame(isi[m], columns=["Parameter", "Nilai yang diuji", "Terbaik"]),
                         hide_index=True, width="stretch")
            if m == METODE[0]:
                st.caption("C dan γ terbaik diambil dari run SVM dengan akurasi CV tertinggi.")
        b.markdown(f"<div class='glass kpi' style='--w:{WARNA[m]}'><div class='lbl'>Akurasi CV · parameter terbaik</div>"
                   f"<div class='big'>{cvagg.loc[m, 'mean']:.3f}</div><div class='muted'>± {cvagg.loc[m, 'std']:.3f}"
                   f" (5 seed)</div></div>", unsafe_allow_html=True)

# ================================================================ COBA SENDIRI
elif halaman == MENU[4]:
    with st.container(border=True):
        panel("Jalankan satu run dengan parameter pilihan Anda")
        st.caption("200 evaluasi ≈ 5–20 detik. Nilai awal = hyperparameter terbaik untuk dataset ini.")
        c1, c2, c3 = st.columns(3)
        metode = c1.selectbox("Metode", METODE, index=1, format_func=lambda m: NAMA[m])
        seed = c2.number_input("Seed", 0, 9999, 0)
        budget = c3.slider("Anggaran evaluasi", 50, 200, 200, step=10)
        params = {}
        if metode == "M2 GA-SVM":
            a, b, c = st.columns(3)
            params["Pc"] = a.select_slider("Pc", [0.6, 0.7, 0.8, 0.9, 0.95], HP["GA"]["Pc"])
            params["Pm"] = b.select_slider("Pm", [0.001, 0.005, 0.01, 0.02, 0.05], HP["GA"]["Pm"])
            params["pop_size"] = c.select_slider("Populasi", [10, 20, 30, 40], 20)
        elif metode == "M3 SA-SVM":
            a, b, c = st.columns(3)
            params["T0"] = a.select_slider("T₀", [0.005, 0.01, 0.05, 0.1, 0.2], HP["SA"]["T0"])
            params["alpha"] = b.select_slider("α", [0.80, 0.85, 0.90, 0.95, 0.99], HP["SA"]["alpha"])
            params["step"] = c.select_slider("Langkah", [0.1, 0.25, 0.5, 1.0], HP["SA"]["step"])
        jalan = st.button("🚀 Jalankan", type="primary")

    if jalan:
        bar = st.progress(0.0, text="Mulai…")

        def cb(i, total, best):
            bar.progress(i / total, text=f"Evaluasi {i}/{total} · akurasi CV terbaik {best:.4f}")

        fn = {"M1 Random search": core.run_rs, "M2 GA-SVM": core.run_ga, "M3 SA-SVM": core.run_sa}[metode]
        hasil = fn(D, int(seed), budget=budget, callback=cb, **params)
        ev = core.evaluate_test(D, hasil["best"])
        b_ = hasil["best"]
        bar.empty()
        w = WARNA[metode]
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi("Akurasi CV", f"{b_['F']:.4f}", f"{hasil['time']:.1f} s", w), unsafe_allow_html=True)
        k2.markdown(kpi("Akurasi uji", f"{ev['akurasi']:.3f}", f"F1 {ev['F1']:.3f}", w), unsafe_allow_html=True)
        k3.markdown(kpi("Jumlah fitur", f"{b_['k']} / {D['n_feat']}", f"reduksi {(1 - b_['k'] / D['n_feat']) * 100:.0f}%", w),
                    unsafe_allow_html=True)
        k4.markdown(kpi("C · γ", f"{10 ** b_['logC']:.3g}", f"γ = {10 ** b_['logG']:.3g}", w), unsafe_allow_html=True)
        st.write("")
        a, b = st.columns([3, 2])
        with a, st.container(border=True):
            panel("Akurasi CV terbaik sejauh ini")
            fig = go.Figure(go.Scatter(x=np.arange(1, len(hasil["hist"]) + 1), y=hasil["hist"], mode="lines",
                                       line=dict(color=w, width=3), fill="tozeroy",
                                       fillcolor="rgba(255,140,66,0.08)"))
            gaya(fig, 300, legend=False)
            fig.update_layout(margin=dict(b=50), xaxis_title="Jumlah evaluasi fitness",
                              yaxis=dict(range=[min(hasil["hist"]) - .02, max(hasil["hist"]) + .02]))
            st.plotly_chart(fig, width="stretch")
        with b, st.container(border=True):
            panel("Confusion matrix data uji")
            st.plotly_chart(fig_cm(ev, D, w), width="stretch", config={"displayModeBar": False})
        if metode != "M1 Random search":
            st.markdown("".join(f"<span class='chip'>{f}</span>" for f in np.array(D["names"])[b_["mask"]]),
                        unsafe_allow_html=True)

# ================================================================ TENTANG METODE
else:
    with st.container(border=True):
        panel("Alur penelitian")
        st.graphviz_chart("""
digraph { rankdir=LR; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#ff8c42", fontcolor="#e6e8ef",
        fillcolor="#232842"]; edge [color="#9aa3ba"];
  data [label="Data UCI\\nSonar / HCC"]; split [label="Split stratified 80:20\\n+ 5-fold CV di data latih"];
  rs [label="SVM\\nsemua fitur", color="#94a3b8"]; ga [label="GA-SVM\\nfitur + (C, γ)", color="#ff8c42"];
  sa [label="SA-SVM\\nfitur + (C, γ)", color="#38bdf8"];
  fit [label="Fitness = rata-rata\\nakurasi 5-fold CV\\n(200 evaluasi)"];
  akhir [label="Latih ulang solusi terbaik\\nuji sekali di data uji"];
  data -> split; split -> rs; split -> ga; split -> sa; rs -> fit; ga -> fit; sa -> fit; fit -> akhir; }
""")
        st.markdown("**Fungsi objektif** (dimaksimalkan; bila dua kandidat berselisih kurang dari 0,001, dipilih yang "
                    "fiturnya lebih sedikit):")
        st.latex(r"\max_{S,\,C,\,\gamma}\; F(S,C,\gamma)=\frac{1}{5}\sum_{k=1}^{5}\mathrm{Akurasi}_k(S,C,\gamma)")
    tab_svm, tab_ga, tab_sa = st.tabs(["📐 SVM", "🧬 GA-SVM", "🔥 SA-SVM"])

    # ------------------------------------------------------------ SVM
    with tab_svm:
        mhead(METODE[0], "Semua fitur dipakai; C dan γ dicari dengan random search (200 sampel).")
        with st.container(border=True):
            st.markdown("Setiap sampel mengambil dua bilangan acak, lalu memetakannya ke skala log:")
            st.latex(r"u_1,u_2\sim\mathcal{U}(0,1),\qquad \log_{10}C=-2+4{,}107\,u_1,\qquad "
                     r"\log_{10}\gamma=-3+3{,}699\,u_2")
            seed_rs = st.number_input("Seed ilustrasi", 0, 999, 0, key="seed_rs")
            rs = pd.DataFrame(cache_ilustrasi(ds, "rs", seed=int(seed_rs)))
            st.dataframe(rs.rename(columns={"sampel": "Sampel", "log10C": "log₁₀C", "log10g": "log₁₀γ", "gamma": "γ",
                                            "F": "Akurasi CV"})
                         .style.format({"log₁₀C": "{:.3f}", "C": "{:.4g}", "log₁₀γ": "{:.3f}", "γ": "{:.4g}",
                                        "Akurasi CV": "{:.4f}"}), hide_index=True, width="stretch")
            st.caption("Empat sampel pertama. Diulang 200 kali; pasangan (C, γ) dengan akurasi CV tertinggi dipilih.")

    # ------------------------------------------------------------ GA
    with tab_ga:
        mhead(METODE[1], "Populasi 20 · seleksi roulette · crossover dua titik · mutasi bit · elitism 1 individu")
        with st.container(border=True):
            panel("Coba ubah parameter (nilai awal = terbaik untuk dataset ini)")
            a, b, c = st.columns(3)
            Pc = a.select_slider("Pc", [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0], float(HP["GA"]["Pc"]), key="ga_pc")
            Pm = b.select_slider("Pm", [0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1], float(HP["GA"]["Pm"]), key="ga_pm")
            seed_ga = c.number_input("Seed ilustrasi", 0, 999, 0, key="seed_ga")
        g = cache_ilustrasi(ds, "ga", seed=int(seed_ga), Pc=float(Pc), Pm=float(Pm))
        n, p0 = g["n"], g["pop"][0]
        with st.container(border=True):
            panel("1 · Kromosom dan dekode")
            st.markdown(f"{n} bit fitur (<span class='b bf1'>1</span> dipakai, <span class='b bf0'>0</span> tidak) · "
                        f"12 bit C <span class='b bc'>·</span> · 12 bit γ <span class='b bg'>·</span> — contoh "
                        f"individu 1:", unsafe_allow_html=True)
            st.markdown(bits_html(p0["chrom"], n), unsafe_allow_html=True)
            st.latex(rf"v_C={g['vC']}\;\Rightarrow\;\log_{{10}}C=-2+\frac{{{g['vC']}}}{{4095}}\times4{{,}}107="
                     rf"{koma(p0['logC'])}\;\Rightarrow\;C={koma(10 ** p0['logC'], '{:.4g}')}")
            st.latex(rf"v_\gamma={g['vG']}\;\Rightarrow\;\log_{{10}}\gamma=-3+\frac{{{g['vG']}}}{{4095}}\times3{{,}}699="
                     rf"{koma(p0['logG'])}\;\Rightarrow\;\gamma={koma(10 ** p0['logG'], '{:.4g}')}")
            st.markdown(f"Bit fitur bernilai 1: **{p0['k']} fitur** dipakai.")
        with st.container(border=True):
            panel("2 · Fitness")
            st.latex(r"F=\frac{" + "+".join(koma(v) for v in p0["folds"]) + r"}{5}=" + koma(np.mean(p0["folds"]), "{:.4f}"))
        with st.container(border=True):
            panel("3 · Seleksi roulette")
            st.latex(r"p_i=\frac{F_i}{\sum_{j}F_j}\qquad\text{induk} = \text{individu pertama dengan }"
                     r"\sum_{j\le i}p_j\ge r,\; r\sim\mathcal{U}(0,1)")
            st.caption("Populasi diperkecil menjadi 6 individu agar mudah dilihat (run sebenarnya 20).")
            pop = pd.DataFrame({"Individu": range(1, 7), "Fitur": [p["k"] for p in g["pop"]],
                                "F": [p["F"] for p in g["pop"]], "pᵢ": g["prob"], "Kumulatif": g["cum"]})
            a, b = st.columns([3, 2])
            a.dataframe(pop.style.format({"F": "{:.4f}", "pᵢ": "{:.3f}", "Kumulatif": "{:.3f}"}), hide_index=True,
                        width="stretch")
            fig = go.Figure(go.Pie(labels=[f"Ind. {i}" for i in range(1, 7)], values=g["prob"], hole=.5, sort=False,
                                   direction="clockwise", textinfo="label+percent",
                                   marker=dict(colors=["#ff8c42", "#f97316", "#facc15", "#38bdf8", "#a78bfa", "#94a3b8"],
                                               line=dict(color="#161a2b", width=2))))
            b.plotly_chart(gaya(fig, 240, legend=False), width="stretch", config={"displayModeBar": False})
            st.latex(rf"r_1={koma(g['r'][0])}\Rightarrow\text{{induk A = individu {g['a'] + 1}}},\qquad "
                     rf"r_2={koma(g['r'][1])}\Rightarrow\text{{induk B = individu {g['b'] + 1}}}")
        with st.container(border=True):
            i, j = g["cut"]
            panel("4 · Crossover dua titik")
            tanda = "<" if g["crossed"] else r"\ge"
            status = "dilakukan" if g["crossed"] else "tidak dilakukan"
            st.latex(rf"u={koma(g['u_c'])}\;{tanda}\;P_c={koma(g['Pc'], '{:g}')}"
                     rf"\;\Rightarrow\;\text{{crossover {status}}}")
            st.markdown(f"Titik potong bit {i} dan {j}; segmen berbingkai kuning ditukar.")
            st.markdown("Induk A")
            st.markdown(bits_html(g["pop"][g["a"]]["chrom"], n, swap=(i, j)), unsafe_allow_html=True)
            st.markdown("Induk B")
            st.markdown(bits_html(g["pop"][g["b"]]["chrom"], n, swap=(i, j)), unsafe_allow_html=True)
            st.markdown("Anak 1 sebelum mutasi")
            st.markdown(bits_html(g["before_mut"][0], n, swap=(i, j) if g["crossed"] else None), unsafe_allow_html=True)
        with st.container(border=True):
            panel("5 · Mutasi bit")
            st.latex(rf"P(\text{{bit dibalik}})=P_m={koma(g['Pm'], '{:g}')}\quad\Rightarrow\quad"
                     rf"\text{{rata-rata }}{koma(g['Pm'] * g['L'], '{:.2f}')}\text{{ bit per anak}}")
            for q in range(2):
                fl_ = g["flips"][q]
                st.markdown(f"Anak {q + 1}: {len(fl_)} bit berubah (merah)")
                st.markdown(bits_html(g["kids"][q]["chrom"], n, flips=set(fl_)), unsafe_allow_html=True)
            st.dataframe(pd.DataFrame({"Anak": [1, 2], "Fitur": [k_["k"] for k_ in g["kids"]],
                                       "C": [10 ** k_["logC"] for k_ in g["kids"]],
                                       "γ": [10 ** k_["logG"] for k_ in g["kids"]], "F": [k_["F"] for k_ in g["kids"]]})
                         .style.format({"C": "{:.3g}", "γ": "{:.3g}", "F": "{:.4f}"}), hide_index=True)
        with st.container(border=True):
            panel("6 · Elitism")
            e = g["pop"][g["elite"]]
            st.markdown(f"Individu terbaik, **individu {g['elite'] + 1}** (F = {e['F']:.4f}, {e['k']} fitur), disalin "
                        f"utuh ke generasi berikutnya; sisanya diisi anak hasil langkah 3–5. Diulang sampai 200 evaluasi.")

    # ------------------------------------------------------------ SA
    with tab_sa:
        mhead(METODE[2], "Multi-start 10 titik · 5 kandidat per suhu · kriteria Metropolis · pendinginan geometrik · "
                         "restart setelah 8 tingkat tanpa perbaikan")
        with st.container(border=True):
            panel("Coba ubah parameter (nilai awal = terbaik untuk dataset ini)")
            a, b, c, d_ = st.columns(4)
            T0 = a.select_slider("T₀", [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2], float(HP["SA"]["T0"]), key="sa_t0")
            alpha = b.select_slider("α", [0.80, 0.85, 0.90, 0.95, 0.99], float(HP["SA"]["alpha"]), key="sa_a")
            step = c.select_slider("Langkah", [0.1, 0.25, 0.5, 1.0], float(HP["SA"]["step"]), key="sa_s")
            seed_sa = d_.number_input("Seed ilustrasi", 0, 999, 0, key="seed_sa")
        s_ = cache_ilustrasi(ds, "sa", seed=int(seed_sa), T0=float(T0), alpha=float(alpha), step=float(step))
        with st.container(border=True):
            panel("1 · Multi-start: 10 titik acak, mulai dari yang terbaik")
            F0 = [x["F"] for x in s_["starts"]]
            fig = go.Figure(go.Bar(x=[str(q) for q in range(1, 11)], y=F0,
                                   marker_color=[WARNA[METODE[2]] if q == s_["best_start"] else "rgba(255,255,255,.18)"
                                                 for q in range(10)], text=[f"{v:.3f}" for v in F0],
                                   textposition="outside", textfont=dict(color="#fff")))
            gaya(fig, 250, legend=False)
            fig.update_layout(margin=dict(b=45), xaxis_title="Titik awal",
                              yaxis=dict(title="Akurasi CV", range=[max(0, min(F0) - .1), 1]))
            st.plotly_chart(fig, width="stretch")
            st.caption(f"Titik {s_['best_start'] + 1} (berwarna) menjadi solusi awal.")
        with st.container(border=True):
            panel("2 · Tetangga dan kriteria Metropolis")
            st.markdown("Tetangga: 50% balik 1 bit fitur, 25% geser log₁₀C, 25% geser log₁₀γ sebesar ± langkah.")
            st.latex(r"\Delta F=F_\text{baru}-F_\text{lama},\qquad P(\text{terima})=\min\left\{1,\;e^{\Delta F/T}\right\}"
                     r",\qquad\text{diterima bila } u<P,\; u\sim\mathcal{U}(0,1)")
            stp = pd.DataFrame(s_["steps"])
            st.dataframe(pd.DataFrame({"Langkah": stp.langkah, "T": stp["T"], "Gerakan": stp.gerak,
                                       "F lama": stp.F_lama, "F baru": stp.F_baru, "ΔF": stp.dF, "P": stp.P,
                                       "u": ["–" if pd.isna(v) else f"{v:.3f}" for v in stp.u],
                                       "Keputusan": np.where(stp.diterima, "✅ diterima", "❌ ditolak")})
                         .style.format({"T": "{:.4g}", "F lama": "{:.4f}", "F baru": "{:.4f}", "ΔF": "{:+.4f}",
                                        "P": "{:.3f}"}), hide_index=True, width="stretch")
            st.caption("10 langkah pertama. Bila ΔF ≥ 0 langsung diterima tanpa bilangan acak u.")
        with st.container(border=True):
            panel("3 · Pendinginan dan restart")
            st.latex(rf"T_\ell=T_0\,\alpha^\ell={koma(T0, '{:g}')}\times{koma(alpha, '{:g}')}^\ell"
                     r"\qquad(\text{5 kandidat per tingkat }\ell)")
            lv = np.arange(0, 40)
            a, b = st.columns(2)
            with a:
                fig = go.Figure(go.Scatter(x=lv, y=T0 * alpha ** lv, mode="lines+markers",
                                           line=dict(color=WARNA[METODE[2]], width=3)))
                gaya(fig, 260, legend=False)
                fig.update_layout(margin=dict(b=45), xaxis_title="Tingkat suhu ℓ", yaxis_title="T")
                st.plotly_chart(fig, width="stretch")
            with b:
                dFs = [-0.001, -0.005, -0.01, -0.02]
                Ts = {"awal (ℓ=0)": T0, "ℓ = 10": T0 * alpha ** 10, "ℓ = 30": T0 * alpha ** 30}
                st.markdown("Peluang menerima solusi lebih buruk, e<sup>ΔF/T</sup>", unsafe_allow_html=True)
                st.dataframe(pd.DataFrame({"ΔF": dFs, **{k_: [np.exp(x / t_) for x in dFs] for k_, t_ in Ts.items()}})
                             .style.format("{:.3f}"), hide_index=True, width="stretch")
            st.markdown("**Restart:** bila solusi terbaik tidak membaik selama 8 tingkat suhu (40 evaluasi), SA kembali "
                        "ke solusi terbaik dan suhu dinaikkan lagi ke T₀.")
