import streamlit as st
import coach
import recommender as rec

st.set_page_config(page_title="Codeforces Practice Coach")


@st.cache_resource
def setup():
    return rec.add_predicted_ratings(*rec.load_problems(), *rec.load_artifacts())


problems, features = setup()
st.title("Codeforces Practice Coach")
handle = st.text_input("Codeforces handle").strip()
if st.button("Recommend") and handle:
    rating, warning = rec.get_current_rating(handle)
    if warning:
        st.warning(warning)
    if rating is not None:
        events = coach.history(rec.get_submissions(handle))
        stats = coach.proficiency(events, problems, rating)
        st.dataframe(stats)
        solved = events.loc[events.accepted, "problemId"]
        st.dataframe(rec.recommend(solved, rating, problems, features, stats))

