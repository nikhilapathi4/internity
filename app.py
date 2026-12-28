"""Internity web app. Run with: streamlit run app.py"""
from pathlib import Path

import pandas as pd
import streamlit as st

from internity.matcher import (
    EDUCATION_LEVELS,
    Candidate,
    Recommender,
    eligibility_problems,
    load_candidates,
    load_internships,
)

DATA = Path(__file__).parent / "data"

st.set_page_config(page_title="Internity", layout="wide")


@st.cache_resource
def get_recommender() -> Recommender:
    return Recommender(load_internships(DATA / "internships.csv"))


recommender = get_recommender()
jobs = recommender.internships
examples = {c.name: c for c in load_candidates(DATA / "candidates.csv")}

st.title("Internity")
st.write("Find PM Internship Scheme roles that fit your skills, education, interests and location.")
st.caption("The listings here are made-up samples. Replace data/internships.csv to use real ones.")

fields = sorted({f for row in jobs["fields"] for f in row} | {"Any"})
sectors = sorted(jobs["sector"].unique())
form_column, result_column = st.columns([2, 3], gap="large")

with form_column:
    base = examples[st.selectbox("Start from an example", list(examples))]
    # Keys include the example's name, so choosing another one refills the form.
    with st.form("profile"):
        st.subheader("Your profile")
        left, right = st.columns(2)
        age = left.number_input("Age", 14, 60, base.age, key=f"age-{base.name}")
        income = right.number_input("Family income (₹ a year)", 0, None, base.family_income, 10000,
                                    key=f"income-{base.name}")
        education = left.selectbox("Highest education", EDUCATION_LEVELS,
                                   EDUCATION_LEVELS.index(base.education), key=f"edu-{base.name}")
        study = right.selectbox("Field of study", fields, fields.index(base.field_of_study),
                                key=f"field-{base.name}")
        skills = st.multiselect(
            "Skills", sorted(set(recommender.known_skills) | set(base.skills)), base.skills,
            accept_new_options=True, help="Pick from the list or type your own", key=f"skills-{base.name}",
        )
        chosen_sectors = st.multiselect("Sectors you like", sectors, base.sectors, key=f"sec-{base.name}")
        left, right = st.columns(2)
        city = left.text_input("City", base.city, key=f"city-{base.name}")
        state = right.text_input("State", base.state, key=f"state-{base.name}")
        relocate = st.checkbox("I can move to another state", base.willing_to_relocate,
                               key=f"move-{base.name}")
        employed = st.checkbox("I have a full-time job", base.employed_full_time, key=f"job-{base.name}")
        top_n = st.slider("How many suggestions", 3, 5, 5)
        st.form_submit_button("Find internships", type="primary")

candidate = Candidate(
    name=base.name, age=int(age), education=education, field_of_study=study, skills=skills,
    sectors=chosen_sectors, city=city, state=state, willing_to_relocate=relocate,
    family_income=int(income), employed_full_time=employed,
)

with result_column:
    st.subheader("Best matches")
    if problems := eligibility_problems(candidate, recommender.rules):
        st.warning("You may not be eligible for the scheme: " + "; ".join(problems) + ".")

    matches = recommender.recommend(candidate, top_n)
    if not matches:
        st.info("Nothing fits closely enough. Try adding skills or sectors, or allow moving to another state.")

    for rank, match in enumerate(matches, 1):
        job = match.internship
        with st.container(border=True):
            title, score = st.columns([4, 1])
            title.markdown(f"**{rank}. {job['title']}**")
            title.caption(f"{job['company']} · {job['sector']} · {job['city']}, {job['state']} · {job['mode']}")
            score.metric("Match", f"{match.score:.0%}")
            for reason in match.reasons:
                st.markdown(f"- {reason}")
            if match.missing_skills:
                st.markdown(f"- Skills to learn: {', '.join(match.missing_skills)}")
            with st.expander("How this score was worked out"):
                weights = recommender.rules["weights"]
                st.table(pd.DataFrame(
                    [
                        (name.title(), f"{value:.0%}", f"{weights[name]:.0%}", f"{value * weights[name]:.1%}")
                        for name, value in match.parts.items()
                    ],
                    columns=["Criterion", "Score", "Weight", "Adds"],
                ).set_index("Criterion"))
