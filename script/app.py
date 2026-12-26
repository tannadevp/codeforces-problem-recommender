import streamlit as st
import coach
import api
import difficulty
import recommender as rec

st.set_page_config(page_title="Codeforces Practice Coach")


@st.cache_resource
def setup():
    data = difficulty.load()
    features = data.tags.str.join(";").str.get_dummies(";")
    return data, features


problems, features = setup()
st.title("Codeforces Practice Coach")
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
    stats = coach.proficiency(events, problems, rating)
    st.dataframe(stats)
    solved = events.loc[events.accepted, "problemId"]
    pool = problems[problems.ratingSource == "official"] if official else problems
    st.dataframe(rec.recommend(solved, rating, pool, features.loc[pool.index], stats))
