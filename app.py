import streamlit as st
import recommender as rec

st.set_page_config(page_title="Codeforces Problem Recommender", page_icon="💻")

#load everything once
@st.cache_resource
def setup():
    train, test = rec.load_problems()
    xgb, mlb, feature_columns = rec.load_artifacts()
    problems, X = rec.add_predicted_ratings(train, test, xgb, mlb, feature_columns)
    knn_model = rec.fit_knn(X)
    return (problems, X, knn_model, xgb, mlb, feature_columns)


problems, X, knn_model, xgb, mlb, feature_columns = setup()
st.title("💻 Codeforces Problem Recommender")
st.write("Enter your Codeforces handle and get problems similar to the ones you've solved.")
handle = st.text_input("Codeforces Handle")

if st.button("Recommend"):
    if handle.strip() == "":
        st.warning("Please enter a handle.")
    else:
        with st.spinner("Fetching submissions..."):
            solved_problems, error = rec.get_solved_problems(handle)
        if error:
            st.error(error)
        elif len(solved_problems) == 0:
            st.warning("No solved problems found.")
        else:
            recommendations = rec.recommend(handle, solved_problems, problems, X, knn_model)
            if recommendations is None:
                st.warning("No recommendations found.")
            else:
                st.success(f"Found {len(recommendations)} recommendations!")
                st.dataframe(recommendations[["problemId", "rating", "ratingSource", "tags","url"]], use_container_width=True)