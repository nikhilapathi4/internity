from dataclasses import replace
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from internity.matcher import (
    Recommender,
    eligibility_problems,
    load_candidates,
    load_internships,
    load_rules,
)

ROOT = Path(__file__).parent.parent
CANDIDATES = load_candidates(ROOT / "data" / "candidates.csv")
CS = CANDIDATES[0]


@pytest.fixture(scope="module")
def recommender():
    return Recommender(load_internships(ROOT / "data" / "internships.csv"))


@pytest.mark.parametrize("candidate", CANDIDATES, ids=lambda c: c.name)
def test_every_example_gets_ranked_matches(recommender, candidate):
    matches = recommender.recommend(candidate)
    scores = [m.score for m in matches]
    assert 3 <= len(matches) <= 5
    assert scores == sorted(scores, reverse=True)
    assert all(0 < s <= 1 for s in scores)


def test_perfect_match_scores_one(recommender):
    # Remote, Computer Science, Python + Flask + SQL, IT: every criterion is met.
    best = recommender.recommend(CS)[0]
    assert best.internship["title"] == "Backend Developer Intern"
    assert best.score == 1.0


def test_education_is_a_hard_requirement(recommender):
    student = replace(CS, education="12th")
    assert all(m.internship["min_education"] in {"10th", "12th", "ITI"}
               for m in recommender.recommend(student))


def test_no_far_away_jobs_without_relocation(recommender):
    for match in recommender.recommend(replace(CS, willing_to_relocate=False)):
        job = match.internship
        assert job["mode"] == "Remote" or job["state"] == CS.state


def test_spelling_variants_match_but_different_skills_do_not(recommender):
    assert "Excel" in recommender.skills_held(["MS Excel"])
    assert "Python" in recommender.skills_held(["python 3"])
    assert recommender.skills_held(["Java"]) == {"Java"}
    assert recommender.skills_held(["Pottery"]) == set()
    assert recommender.skills_held([]) == set()


def test_eligibility_checks():
    rules = load_rules()
    assert eligibility_problems(CS, rules) == []
    assert len(eligibility_problems(replace(CS, age=30, family_income=900000, employed_full_time=True), rules)) == 3


def test_top_n_is_limited(recommender):
    with pytest.raises(ValueError):
        recommender.recommend(CS, top_n=10)


def test_weights_must_add_up(tmp_path):
    path = tmp_path / "rules.yaml"
    path.write_text("weights: {skills: 0.5, sector: 0.1}")
    with pytest.raises(ValueError, match="add up to 1"):
        load_rules(path)


def test_app_runs_and_switches_examples():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception
    assert any("Backend Developer Intern" in m.value for m in app.markdown)
    app.selectbox[0].select("Sample: ITI electrician").run()
    assert not app.exception
    assert any("Electrician Trainee Intern" in m.value for m in app.markdown)
