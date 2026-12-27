import streamlit as st
import pandas as pd
from src import coach
from src import api
from src import difficulty
from src import recommender as rec

st.set_page_config(page_title="CodeClimb | Codeforces Practice")


@st.cache_resource
def setup():
    data = difficulty.load()
    features = data.tags.str.join(";").str.get_dummies(";")
    return data, features


problems, features = setup()
st.title("CodeClimb")
st.caption("Choose a practice goal and get up to five Codeforces problems within 200 rating points.")
mode = st.selectbox("Practice goal", ["Improve weaknesses", "Rating push", "Revision", "Explore topics"])
handle = st.text_input("Codeforces handle").strip()
official = st.checkbox("Only official ratings", value=True)


@st.cache_data(ttl=300, max_entries=64)
def load_user(handle):
    rating, submissions = api.user_data(handle)
    return rating, coach.history(submissions)


if st.button("Recommend"):
    if not handle:
        st.warning("Enter a handle.")
        st.stop()
    try:
        rating, events = load_user(handle)
    except api.ApiError as error:
        st.error(str(error))
        st.stop()
    if rating is None:
        st.warning("Unrated handle. Using 800.")
        rating = 800
    events = events.sort_values("time")
    solved = events.loc[events.accepted, "problemId"].unique()
    pool = problems[problems.ratingSource == "official"] if official else problems
    stats = coach.proficiency(events, pool, rating)
    st.subheader(f"Practice plan for {handle}")
    st.caption(f"Target rating {rating} | {len(solved)} distinct solves in submission history")
    if not len(solved):
        st.info("No solves yet. Starting with difficulty and topic variety.")
    if not official:
        st.caption("Predicted ratings are estimates. Recent holdout mean error was 204 points.")
    picks = rec.recommend(solved, rating, pool, features.loc[pool.index], stats,
                          mode=mode, attempted=events.problemId)
    if picks.empty:
        st.info("No eligible problems for this goal. Try a different practice goal.")
    for item in picks.itertuples():
        with st.container(border=True):
            st.markdown(f"**{item.problemId}** - {item.problemName}")
            st.caption(f"{item.rating:.0f} ({item.ratingSource}) | " + ", ".join(item.tags))
            if mode == "Revision":
                reason = "You attempted this problem without an accepted submission."
            elif mode == "Rating push":
                reason = f"Stretch problem, {item.rating-rating:.0f} points above target."
            elif mode == "Explore topics":
                reason = f"Topic similarity to your solved profile is {item.similarity:.0%}."
            elif item.need > 0:
                tag = stats.weakness.reindex(item.tags).idxmax()
                row = stats.loc[tag]
                reason = f"Practice {tag}. You solved {int(row.solved)} of {int(row.attempted)} nearby attempts."
            else:
                reason = f"Difficulty match, {abs(item.rating-rating):.0f} points from target."
            st.write(reason)
            st.link_button("Open problem", item.url)

    if not stats.empty:
        st.subheader("Topic performance")
        st.caption("Unique attempted problems within 300 points of your target. Sparse histories carry less weight.")
        stats["last"] = pd.to_datetime(stats["last"], unit="s", utc=True)
        st.bar_chart(stats.success.head(12), horizontal=True)
        st.dataframe(stats)
        recent = problems[problems.problemId.isin(solved[-30:]) &
                          problems.ratingSource.eq("official")].rating
        if len(recent) >= 5:
            band = round(recent.median()/200)*200
            peers = pd.read_csv(difficulty.ROOT / "artifacts/peers.csv")
            comparable = coach.proficiency(events, problems[problems.ratingSource=="official"], band)
            comparison = comparable.join(peers[peers.band==band].set_index("tags"), how="inner")
            if not comparison.empty:
                st.subheader("Practice cohort")
                st.caption(f"Recent solved difficulty near {band}. Each reference topic has at least five users with five attempts each.")
                st.bar_chart(comparison[["success","peer_success"]], stack=False)
