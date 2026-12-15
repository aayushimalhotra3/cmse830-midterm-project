import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

st.set_page_config(page_title="Why does this song feel like that?", page_icon="🎵", layout="wide")

# some css to make it look nicer
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600&display=swap');

.stApp {
  background: #FBF7F1;
  color: #2E2824;
}
html, body, [class*="css"] { font-family: 'Inter', sans-serif; color: #2E2824; }
h1, h2, h3 { font-family: 'Fraunces', serif !important; color: #3A2A2E; letter-spacing: -0.3px; }

/* block width + top spacing */
.block-container { padding-top: 2.2rem; max-width: 1500px; padding-left: 3rem; padding-right: 3rem; }

/* tabs as pills */
.stTabs [data-baseweb="tab-list"] { gap: 10px; border-bottom: none; margin-bottom: 6px; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab"] {
  background: #EFE7DA; border-radius: 999px; padding: 10px 26px !important; height: auto;
  color: #6F5E52; font-weight: 500; line-height: 1.4; white-space: nowrap;
}
.stTabs [data-baseweb="tab"] p { font-size: 15px; margin: 0; white-space: nowrap; }
.stTabs [aria-selected="true"] { background: #7A2E3A !important; color: #FBF7F1 !important; }
.stTabs [aria-selected="true"] p { color: #FBF7F1 !important; }

/* metric cards */
[data-testid="stMetric"] {
  background: #FFFFFF; border: 1px solid #E6DCCD; border-radius: 14px;
  padding: 14px 16px; box-shadow: 0 2px 10px rgba(90,60,40,0.05);
}
[data-testid="stMetricValue"] { color: #7A2E3A; font-family: 'Fraunces', serif; }

/* notifications + expanders + tables */
[data-testid="stNotification"] { border-radius: 14px; }
[data-testid="stExpander"] { border-radius: 14px; border: 1px solid #E6DCCD; background: #FFFFFF; }
div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; border: 1px solid #E6DCCD; }

/* inputs */
[data-baseweb="select"] > div, .stMultiSelect [data-baseweb="select"] > div {
  background: #FFFFFF !important; border-color: #E6DCCD !important; border-radius: 12px !important;
}
[data-baseweb="tag"] { background: #6B7149 !important; color: #FBF7F1 !important; border-radius: 8px !important; }
.stSlider [data-baseweb="slider"] div[role="slider"] { background: #7A2E3A; }
</style>
""", unsafe_allow_html=True)

FEATS = ["valence", "energy", "danceability", "acousticness", "loudness",
         "tempo", "speechiness", "instrumentalness", "liveness"]

# loading the data and keeping each song once
@st.cache_data
def load_data():
    df = pd.read_csv("spotify_dataset/spotify_songs.csv")
    df = df.drop_duplicates("track_id")

    # splitting into 4 moods by valence and energy
    def get_mood(row):
        if row["valence"] >= 0.5 and row["energy"] >= 0.5:
            return "Happy / Energetic"
        elif row["valence"] >= 0.5:
            return "Chill / Content"
        elif row["energy"] >= 0.5:
            return "Angry / Tense"
        else:
            return "Sad / Mellow"

    df["mood"] = df.apply(get_mood, axis=1)
    # grabbing the 4 digit year so year only dates dont get dropped
    df["year"] = df["track_album_release_date"].astype(str).str.extract(r"(\d{4})").astype(float)
    return df.reset_index(drop=True)

df = load_data()

# scaling the feel features so one big one doesnt take over
@st.cache_data
def feel_matrix(data):
    feats = ["valence", "energy", "danceability", "acousticness", "loudness", "tempo", "speechiness"]
    x = data[feats]
    return (x - x.mean()) / x.std()

feel = feel_matrix(df)

# scaled features for the analysis tab
@st.cache_data
def scaled_full(data):
    return StandardScaler().fit_transform(data[FEATS])

# running pca once
@st.cache_data
def run_pca(data):
    X = scaled_full(data)
    pca = PCA().fit(X)
    loadings = pd.DataFrame(pca.components_[:2].T, index=FEATS, columns=["PC1", "PC2"])
    return pca.explained_variance_ratio_, loadings

# trying a few k values then fitting 4 to compare with my boxes
@st.cache_data
def run_kmeans(data):
    X = scaled_full(data)
    Z = PCA(n_components=6, random_state=0).fit_transform(X)
    rows = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        rows.append((k, silhouette_score(Z, km.labels_, sample_size=5000, random_state=0)))
    sweep = pd.DataFrame(rows, columns=["k", "silhouette"])
    labels4 = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(Z)
    ari = adjusted_rand_score(data["mood"], labels4)
    prof = data.assign(cluster=labels4).groupby("cluster")[FEATS].mean().round(2)
    return sweep, ari, prof, labels4

# a simple word for each feature when its high or low
TRAIT_WORDS = {
    "valence": ("happy", "moody"),
    "energy": ("high-energy", "calm"),
    "danceability": ("danceable", "not very danceable"),
    "acousticness": ("acoustic", "electric / produced"),
    "loudness": ("loud", "quiet"),
    "speechiness": ("wordy / rap-like", "not wordy"),
    "instrumentalness": ("mostly instrumental", "vocal-driven"),
    "tempo": ("fast", "slow"),
}

# finding the traits that stand out most for a song
@st.cache_data
def feature_stats(data):
    f = list(TRAIT_WORDS)
    return data[f].mean(), data[f].std()

def why_it_feels(row):
    mean, std = feature_stats(df)
    z = {f: (row[f] - mean[f]) / std[f] for f in TRAIT_WORDS}
    top = sorted(z, key=lambda f: abs(z[f]), reverse=True)[:3]
    parts = [TRAIT_WORDS[f][0 if z[f] > 0 else 1] for f in top]
    return parts


# naming the 4 groups from their own features
@st.cache_data
def data_moods(data):
    X = scaled_full(data)
    Z = PCA(n_components=6, random_state=0).fit_transform(X)
    lab = KMeans(n_clusters=4, n_init=10, random_state=42).fit_predict(Z)
    out = data.copy()
    out["cluster"] = lab
    prof = out.groupby("cluster")[FEATS].mean()
    left = list(prof.index)
    names = {}
    c = prof.loc[left, "instrumentalness"].idxmax(); names[c] = "Instrumental / Electronic"; left.remove(c)
    c = (prof.loc[left, "acousticness"] - prof.loc[left, "energy"]).idxmax(); names[c] = "Mellow / Acoustic"; left.remove(c)
    c = prof.loc[left, "valence"].idxmax(); names[c] = "Bright / Danceable"; left.remove(c)
    names[left[0]] = "Loud / Intense"
    out["data_mood"] = out["cluster"].map(names)
    genre_mix = pd.crosstab(out["data_mood"], out["playlist_genre"], normalize="index").round(2)
    return out, prof.round(2), genre_mix, names


# predicting valence and adding predictors one block at a time
@st.cache_data
def run_regression(data):
    other = ["energy", "danceability", "acousticness", "loudness", "tempo",
             "speechiness", "instrumentalness", "liveness"]
    d = data.dropna(subset=["year"]).reset_index(drop=True)
    y = d["valence"].values
    Xnum = d[other].astype(float)
    genre = pd.get_dummies(d["playlist_genre"], prefix="g").astype(float)
    tr, tmp = train_test_split(np.arange(len(y)), test_size=0.3, random_state=42)
    va, te = train_test_split(tmp, test_size=0.5, random_state=42)

    def fit(Xmat):
        Xv = np.asarray(Xmat, dtype=float)
        m = LinearRegression().fit(Xv[tr], y[tr])
        return (r2_score(y[va], m.predict(Xv[va])),
                r2_score(y[te], m.predict(Xv[te])),
                mean_absolute_error(y[te], m.predict(Xv[te])))

    base = r2_score(y[te], np.full(te.shape, y[tr].mean()))
    r_sound = fit(Xnum)
    r_sg = fit(pd.concat([Xnum, genre], axis=1))
    r_all = fit(pd.concat([Xnum, genre, d[["year"]].astype(float)], axis=1))
    out = pd.DataFrame(
        {"model": ["baseline (mean)", "audio only", "audio + genre", "audio + genre + year"],
         "val R2": [np.nan, r_sound[0], r_sg[0], r_all[0]],
         "test R2": [base, r_sound[1], r_sg[1], r_all[1]],
         "test MAE": [np.nan, r_sound[2], r_sg[2], r_all[2]]}
    )
    return out.round(3)

# finding the closest songs by their audio features
def similar_songs(i, k=8, same_genre=False):
    dist = (((feel - feel.loc[i]) ** 2).sum(axis=1)) ** 0.5
    out = df.loc[dist.sort_values().index].copy()
    out["distance"] = dist.sort_values().values
    out = out[out["track_name"] != df.loc[i, "track_name"]]  # dropping other copies of the same song
    if same_genre:
        out = out[out["playlist_genre"] == df.loc[i, "playlist_genre"]]
    # turning the distance into a match score out of 100
    scale = dist.median()
    out["match %"] = (100 * scale / (scale + out["distance"])).round().astype(int)
    return out.head(k)

mood_colors = {
    "Happy / Energetic": "#C77D3B",
    "Chill / Content": "#6B7149",
    "Angry / Tense": "#7A2E3A",
    "Sad / Mellow": "#9A6B74",
}

# making the charts match the page
def prettify(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#3A2A2E"),
        margin=dict(l=10, r=10, t=55, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="#E6DCCD")
    fig.update_yaxes(gridcolor="#E6DCCD")
    return fig

st.title("Why does this song feel like that?")
st.write("Find music by how it feels, not by genre or popularity. Made for listeners and playlist-makers who search by vibe, and for anyone curious whether 'mood' is even real in the data.")
st.write("")

with st.expander("how are moods defined?"):
    st.write(
        "spotify scores each song on valence (0 = sad, 1 = happy) and energy (0 = calm, 1 = intense). "
        "i split both at 0.5 to get four moods: happy/energetic, chill/content, angry/tense, sad/mellow. "
        "the last tab digs into whether those four boxes actually hold up in the data."
    )

tab1, tab_pl, tab2, tab3, tab4 = st.tabs(
    ["Find your vibe", "Build a playlist", "How mood changed over time", "Find similar songs", "Is mood even real?"]
)

# building a playlist
with tab_pl:
    st.subheader("Build a playlist by vibe")
    st.caption("Pick a mood or a song you like, and get a playlist of songs that feel the same.")

    pdm, _, _, _ = data_moods(df)
    how = st.radio("Start from", ["a mood", "a song I like"], horizontal=True)

    c1, c2 = st.columns(2)
    length = c1.slider("How many songs", 10, 40, 20)
    maxpop = c2.slider("Max popularity (lower = more hidden gems)", 0, 100, 100, key="pl_pop")

    pool = pdm[pdm["track_popularity"] <= maxpop]

    if how == "a mood":
        pick = st.selectbox("Mood", ["Bright / Danceable", "Loud / Intense", "Mellow / Acoustic", "Instrumental / Electronic"])
        picked = pool[pool["data_mood"] == pick]
        # closest to the center so the playlist feels tight
        center = feel.loc[picked.index].mean()
        dist = (((feel.loc[picked.index] - center) ** 2).sum(axis=1)) ** 0.5
        playlist = picked.loc[dist.sort_values().index].head(length)
        st.caption(f"{len(picked):,} songs are in {pick}, here are the {length} most central.")
    else:
        pool2 = pool[pool["track_popularity"] >= 40]
        art = st.selectbox("Artist", sorted(pool2["track_artist"].dropna().unique()))
        sng = st.selectbox("Song", sorted(pool2[pool2["track_artist"] == art]["track_name"].unique()))
        seed = pool2[(pool2["track_artist"] == art) & (pool2["track_name"] == sng)].iloc[0]
        dist = (((feel - feel.loc[seed.name]) ** 2).sum(axis=1)) ** 0.5
        order = pool.loc[dist.loc[pool.index].sort_values().index]
        playlist = order[order["track_name"] != sng].head(length)
        st.caption(f"Songs that feel like **{sng}** by {art}.")

    show = playlist[["track_name", "track_artist", "playlist_genre", "data_mood", "track_popularity"]].reset_index(drop=True)
    show.index = show.index + 1
    st.dataframe(show, use_container_width=True)

    # letting people download the playlist
    csv = show.to_csv(index=False).encode("utf-8")
    st.download_button("Download this playlist (CSV)", csv, "my_playlist.csv", "text/csv")

# exploring the mood map
with tab1:
    c1, c2 = st.columns([1, 2])
    mood = c1.selectbox("Mood", ["Any"] + list(mood_colors.keys()))
    genres = c2.multiselect(
        "Genre",
        sorted(df["playlist_genre"].unique()),
        default=sorted(df["playlist_genre"].unique()),
    )
    max_pop = st.slider("Max popularity (lower = more hidden gems)", 0, 100, 100)

    # filtering on what they picked
    picked = df[df["playlist_genre"].isin(genres)]
    if mood != "Any":
        picked = picked[picked["mood"] == mood]
    picked = picked[picked["track_popularity"] <= max_pop]

    st.subheader(f"{len(picked)} songs match your vibe")

    if len(picked) == 0:
        st.warning("No songs match. Try widening the genres or raising the popularity.")
    else:
        # sampling so the plot isnt slow
        plot_df = picked.sample(min(len(picked), 2500), random_state=1)
        fig = px.scatter(
            plot_df,
            x="valence",
            y="energy",
            color="mood",
            color_discrete_map=mood_colors,
            hover_data=["track_name", "track_artist", "playlist_genre"],
            title="Mood map of your songs",
        )
        fig.update_traces(marker=dict(size=6, opacity=0.65))
        fig.add_hline(y=0.5, line_dash="dash", line_color="gray")
        fig.add_vline(x=0.5, line_dash="dash", line_color="gray")

        # shading the four mood corners, labels in the legend
        quads = [
            (0.5, 1, 0.5, 1, "#C77D3B"),
            (0, 0.5, 0.5, 1, "#7A2E3A"),
            (0.5, 1, 0, 0.5, "#6B7149"),
            (0, 0.5, 0, 0.5, "#9A6B74"),
        ]
        for x0, x1, y0, y1, color in quads:
            fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1,
                          fillcolor=color, opacity=0.10, line_width=0, layer="below")

        fig.update_layout(
            xaxis_title="valence (sad → happy)",
            yaxis_title="energy (calm → intense)",
            xaxis_range=[0, 1],
            yaxis_range=[0, 1],
        )
        st.plotly_chart(prettify(fig), use_container_width=True)
        st.caption("popularity barely tracks any audio feature, so lower the max popularity to find hidden gems that feel just like the hits")

        # matching songs as a playlist
        st.subheader("Your playlist")
        playlist = (
            picked[["track_name", "track_artist", "playlist_genre", "mood", "track_popularity"]]
            .sort_values("track_popularity", ascending=False)
            .head(50)
            .reset_index(drop=True)
        )
        st.dataframe(playlist, use_container_width=True)

# looking at mood over time
with tab2:
    st.subheader("Music got sadder after ~2013, but stayed just as energetic")

    timed = df.dropna(subset=["year"])
    timed = timed[(timed["year"] >= 1990) & (timed["year"] <= 2020)]

    yr = st.slider("Year range", 1990, 2020, (1990, 2020))
    timed = timed[(timed["year"] >= yr[0]) & (timed["year"] <= yr[1])]

    by_year = (
        timed.groupby("year")
        .agg(valence=("valence", "mean"), energy=("energy", "mean"), songs=("track_id", "size"))
        .reset_index()
    )
    # only years with enough songs
    by_year = by_year[by_year["songs"] >= 100]

    line = px.line(
        by_year,
        x="year",
        y=["valence", "energy"],
        markers=True,
        color_discrete_map={"valence": "#C77D3B", "energy": "#7A2E3A"},
        title="Average valence and energy by release year",
    )
    line.update_layout(yaxis_title="average (0-1)", xaxis_title="release year", yaxis_range=[0.3, 0.85])
    st.plotly_chart(prettify(line), use_container_width=True)
    st.caption("only years with at least 100 songs are shown, the data is heaviest in the 2010s")
    st.caption("the last tab tests this trend with a regression: the drop is real but small once you account for how the songs actually sound")

# finding similar songs
with tab3:
    st.subheader("Find songs that feel like another song")
    st.caption("Pick a song and get the closest matches by how they actually sound, genre aside.")

    with st.expander("how this works"):
        st.write(
            "each song is compared on valence, energy, danceability, acousticness, loudness, tempo and "
            "speechiness. it ignores genre on purpose, and unlike a normal song radio it shows you why: "
            "the match % and the feature bars tell you how close each one really is."
        )

    # only well known songs so the lists arent huge
    pool = df[df["track_popularity"] >= 60].dropna(subset=["track_name", "track_artist"]).copy()

    # picking an artist first then one of their songs
    artist = st.selectbox("Artist", sorted(pool["track_artist"].unique()))
    their_songs = pool[pool["track_artist"] == artist]
    song = st.selectbox("Song", sorted(their_songs["track_name"].unique()))
    same_genre = st.checkbox("only show songs from the same genre")
    seed = their_songs[their_songs["track_name"] == song].iloc[0]

    st.write(f"**{seed['track_name']}** by {seed['track_artist']} ({seed['playlist_genre']}) is {seed['mood']}.")
    st.caption(f"valence {seed['valence']:.2f} · energy {seed['energy']:.2f} · danceability {seed['danceability']:.2f}")

    # why this song feels like that
    dm_all, _, _, _ = data_moods(df)
    this_mood = dm_all.loc[seed.name, "data_mood"]
    reasons = why_it_feels(seed)
    st.success(
        f"**Why it feels like that:** its three standout traits are **{reasons[0]}**, **{reasons[1]}**, "
        f"and **{reasons[2]}**. By its overall sound it sits in the **{this_mood}** group."
    )

    near = similar_songs(seed.name, same_genre=same_genre)

    # plotting the picked song and its matches, fading the rest
    bg = df.sample(1500, random_state=1).assign(role="all songs", size=4)
    nb = near.assign(role="similar", size=9)
    sd = df.loc[[seed.name]].assign(role="your song", size=16)
    plot = pd.concat([bg, nb, sd])
    fig = px.scatter(
        plot,
        x="valence",
        y="energy",
        color="role",
        size="size",
        size_max=16,
        color_discrete_map={"all songs": "#D9CFC0", "similar": "#6B7149", "your song": "#7A2E3A"},
        hover_data=["track_name", "track_artist", "playlist_genre"],
        title="your song and its closest matches on the mood map",
    )
    fig.update_layout(xaxis_title="valence (sad → happy)", yaxis_title="energy (calm → intense)",
                      xaxis_range=[0, 1], yaxis_range=[0, 1])
    st.plotly_chart(prettify(fig), use_container_width=True)

    st.write("songs that feel the closest:")
    cols = ["match %", "track_name", "track_artist", "playlist_genre", "mood", "valence", "energy", "danceability"]
    st.dataframe(near[cols].reset_index(drop=True), use_container_width=True)

    # why the top match lines up feature by feature
    top = near.iloc[0]
    show = ["valence", "energy", "danceability", "acousticness"]
    comp = pd.DataFrame({
        "feature": show + show,
        "song": ["your song"] * 4 + ["top match"] * 4,
        "score": [seed[f] for f in show] + [top[f] for f in show],
    })
    why = px.bar(
        comp,
        x="feature",
        y="score",
        color="song",
        barmode="group",
        color_discrete_map={"your song": "#7A2E3A", "top match": "#C77D3B"},
        title=f"why '{top['track_name']}' is the closest match",
    )
    why.update_layout(yaxis_range=[0, 1])
    st.plotly_chart(prettify(why), use_container_width=True)

# testing if mood is even real
with tab4:
    st.subheader("Is mood even real?")
    st.caption(
        "the whole app leans on valence and energy split at 0.5. this tab stress-tests that: "
        "do two features really capture a song's feel, and do the four boxes match where songs actually sit?"
    )

    # the cutoff problem up front
    near_val = ((df["valence"] - 0.5).abs() < 0.1).mean()
    near_en = ((df["energy"] - 0.5).abs() < 0.1).mean()
    m1, m2 = st.columns(2)
    m1.metric("songs within 0.1 of the valence cutoff", f"{near_val:.0%}")
    m2.metric("songs within 0.1 of the energy cutoff", f"{near_en:.0%}")
    st.caption("so a lot of songs sit right on the fence, where a tiny score change flips their whole mood label. that is the weakness this tab digs into.")

    st.markdown("---")

    # pca
    st.markdown("#### 1. PCA: is 'feel' really just two numbers?")
    evr, loadings = run_pca(df)
    cum = np.cumsum(evr)
    scree = go.Figure()
    scree.add_bar(x=[f"PC{i+1}" for i in range(len(evr))], y=evr, marker_color="#6B7149", name="each")
    scree.add_scatter(x=[f"PC{i+1}" for i in range(len(evr))], y=cum, mode="lines+markers",
                      line=dict(color="#7A2E3A"), name="cumulative")
    scree.add_hline(y=0.8, line_dash="dash", line_color="gray")
    scree.update_layout(title="variance explained by each component", yaxis_title="share of variance")
    cL, cR = st.columns(2)
    cL.plotly_chart(prettify(scree), use_container_width=True)

    bip = go.Figure()
    for f in FEATS:
        bip.add_scatter(x=[0, loadings.loc[f, "PC1"]], y=[0, loadings.loc[f, "PC2"]],
                        mode="lines+text", text=["", f], textposition="top center",
                        line=dict(color="#9C6B43"), showlegend=False)
    bip.update_layout(title="which features point where (PC1 vs PC2)",
                      xaxis_title=f"PC1 ({evr[0]:.0%}) intensity", yaxis_title=f"PC2 ({evr[1]:.0%}) positivity",
                      xaxis_range=[-0.7, 0.7], yaxis_range=[-0.7, 0.7])
    cR.plotly_chart(prettify(bip), use_container_width=True)
    st.caption(
        f"valence and energy point in different directions (energy on PC1, valence on PC2), so they aren't redundant. "
        f"but PC1 + PC2 together are only {evr[:2].sum():.0%} of the variance and it takes 6 components to reach 80%, "
        "so a song's feel is genuinely more than two numbers."
    )

    st.markdown("---")

    # kmeans
    st.markdown("#### 2. k-means: do the four boxes match where songs cluster?")
    sweep, ari, prof, _ = run_kmeans(df)
    sil = px.line(sweep, x="k", y="silhouette", markers=True, title="silhouette by number of clusters")
    sil.update_traces(line_color="#7A2E3A")
    cL2, cR2 = st.columns(2)
    cL2.plotly_chart(prettify(sil), use_container_width=True)
    cR2.metric("agreement with the fixed 4 quadrants (ARI)", f"{ari:.2f}")
    cR2.caption("1.0 = identical, 0 = random. 0.25 means the data-driven groups barely line up with the four boxes.")
    cR2.write("what k-means actually separates on (feature means per cluster):")
    cR2.dataframe(prof, use_container_width=True)
    st.caption(
        "silhouette stays low (~0.2) at every k, so songs are really one big continuum, not clean separate mood blobs. "
        "when forced into 4 clusters they split more on production (one cluster is almost all instrumental EDM) than on the happy/sad grid."
    )

    st.markdown("---")

    # regression
    st.markdown("#### 3. regression: can we predict how positive a song is, and does the year matter?")
    reg = run_regression(df)
    rfig = px.bar(reg, x="model", y="test R2", title="predicting valence: test R² by what the model knows",
                  color="model",
                  color_discrete_map={"baseline (mean)": "#C9BBA8", "audio only": "#9C6B43",
                                      "audio + genre": "#C77D3B", "audio + genre + year": "#7A2E3A"})
    rfig.update_layout(showlegend=False, yaxis_range=[0, 0.36])
    st.plotly_chart(prettify(rfig), use_container_width=True)
    st.dataframe(reg, use_container_width=True)
    year_add = reg.loc[3, "test R2"] - reg.loc[2, "test R2"]
    st.caption(
        f"sound alone predicts valence at R² {reg.loc[1,'test R2']:.2f}, genre pushes it to {reg.loc[2,'test R2']:.2f}, "
        f"and the release year adds only +{year_add:.2f} on top. so the 'music got sadder' trend from tab 2 is real but small "
        "once you know how a song actually sounds. train/validation/test split, compared against a mean baseline."
    )

    st.markdown("---")

    # finding the data moods
    st.markdown("#### 4. the fix: moods the data actually has")
    st.caption(
        "instead of my hand-drawn 0.5 boxes, here are the four groups k-means finds on its own, "
        "named by their strongest traits. these are about how a song sounds, not just happy vs sad."
    )
    dm, dprof, gmix, dnames = data_moods(df)
    traits = {
        "Bright / Danceable": "high valence + danceable",
        "Loud / Intense": "high energy, low acoustic",
        "Mellow / Acoustic": "acoustic, lower energy",
        "Instrumental / Electronic": "almost all instrumental",
    }
    cols = st.columns(4)
    for col, nm in zip(cols, ["Bright / Danceable", "Loud / Intense", "Mellow / Acoustic", "Instrumental / Electronic"]):
        col.metric(nm, f"{(dm['data_mood'] == nm).sum():,} songs")
        col.caption(traits[nm])

    gleft, gright = st.columns([3, 2])
    dmap = {"Bright / Danceable": "#C77D3B", "Loud / Intense": "#7A2E3A",
            "Mellow / Acoustic": "#6B7149", "Instrumental / Electronic": "#9A6B74"}
    samp = dm.sample(min(len(dm), 3000), random_state=1)
    dmfig = px.scatter(samp, x="valence", y="energy", color="data_mood",
                       color_discrete_map=dmap, hover_data=["track_name", "track_artist"],
                       title="the data's own moods on the same valence/energy map")
    dmfig.update_traces(marker=dict(size=6, opacity=0.6))
    dmfig.add_hline(y=0.5, line_dash="dash", line_color="gray")
    dmfig.add_vline(x=0.5, line_dash="dash", line_color="gray")
    dmfig.update_layout(xaxis_range=[0, 1], yaxis_range=[0, 1],
                        xaxis_title="valence", yaxis_title="energy")
    gleft.plotly_chart(prettify(dmfig), use_container_width=True)
    gleft.caption("notice they cut across the four boxes instead of filling them, the groups aren't the happy/sad grid.")

    gright.write("how each data-mood maps to genre:")
    gright.dataframe(gmix, use_container_width=True)
    gright.caption("instrumental/electronic is mostly edm, mellow/acoustic leans r&b and rock, so the groups track how a song is made.")

# limitations
with st.expander("Limitations"):
    st.write(
        "- mood is inferred from valence and energy, not how people actually feel about a song\n"
        "- about a quarter of songs sit right on the 0.5 cutoff, so their mood label is shaky\n"
        "- genre comes from the playlist a song was on, not an official label\n"
        "- the same song can show up in multiple playlists so i use unique songs\n"
        "- the data is mostly 2010s so older years are less reliable\n"
        "- the similar songs are just the closest ones by audio features, not a trained recommender\n"
        "- linear regression only captures straight-line relationships, so R² is a floor not a ceiling"
    )