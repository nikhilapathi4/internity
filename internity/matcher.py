"""Rule-based matching: scores every internship for a candidate and ranks them."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).parent
EDUCATION_LEVELS = ["10th", "12th", "ITI", "Diploma", "Graduate", "Postgraduate"]
# ITI and Class 12 are treated as equal, so neither locks out the other.
LEVEL_RANK = {"10th": 0, "12th": 1, "ITI": 1, "Diploma": 2, "Graduate": 3, "Postgraduate": 4}


@dataclass
class Candidate:
    name: str
    age: int
    education: str
    field_of_study: str
    skills: list[str]
    sectors: list[str]
    city: str
    state: str
    willing_to_relocate: bool = False
    family_income: int = 0
    employed_full_time: bool = False


@dataclass
class Match:
    internship: dict
    score: float
    parts: dict[str, float]
    reasons: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)


def split_list(value) -> list[str]:
    """Split a "Python; SQL" CSV cell into a clean list."""
    if not isinstance(value, str):
        return []
    return [item.strip() for item in value.split(";") if item.strip()]


def same(a: str, b: str) -> bool:
    return a.strip().casefold() == b.strip().casefold()


def load_rules(path: Path = HERE / "rules.yaml") -> dict:
    rules = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    total = sum(rules["weights"].values())
    if abs(total - 1) > 1e-6:
        raise ValueError(f"Weights must add up to 1, got {total}")
    return rules


def load_internships(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    needed = {"id", "title", "company", "sector", "skills", "min_education", "fields", "city", "state", "mode"}
    if missing := needed - set(df.columns):
        raise ValueError(f"Internship file is missing columns: {', '.join(sorted(missing))}")
    if unknown := set(df["min_education"]) - set(LEVEL_RANK):
        raise ValueError(f"Unknown education levels: {unknown}")
    df["skills"] = df["skills"].map(split_list)
    df["fields"] = df["fields"].map(split_list)
    return df


def load_candidates(path) -> list[Candidate]:
    def yes(value) -> bool:
        return str(value).strip().lower() in {"yes", "true", "1"}

    return [
        Candidate(
            name=r.name, age=int(r.age), education=r.education, field_of_study=r.field_of_study,
            skills=split_list(r.skills), sectors=split_list(r.sectors), city=r.city, state=r.state,
            willing_to_relocate=yes(r.willing_to_relocate), family_income=int(r.family_income),
            employed_full_time=yes(r.employed_full_time),
        )
        for r in pd.read_csv(path).itertuples(index=False)
    ]


def eligibility_problems(candidate: Candidate, rules: dict) -> list[str]:
    limits = rules["eligibility"]
    problems = []
    if not limits["min_age"] <= candidate.age <= limits["max_age"]:
        problems.append(f"Age must be {limits['min_age']} to {limits['max_age']}")
    if candidate.family_income > limits["max_family_income"]:
        problems.append(f"Family income must not exceed ₹{limits['max_family_income']:,} a year")
    if candidate.employed_full_time:
        problems.append("Full-time employees cannot apply")
    return problems


class Recommender:
    def __init__(self, internships: pd.DataFrame, rules: dict | None = None):
        self.internships = internships
        self.rules = rules or load_rules()
        self.known_skills = sorted({s for skills in internships["skills"] for s in skills})
        # Compares spelling, not meaning: "MS Excel" is close to "Excel", while
        # "Java" and "JavaScript" stay below the threshold.
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3))
        if self.known_skills:
            self._skill_vectors = self._vectorizer.fit_transform(self.known_skills)

    def skills_held(self, skills: list[str]) -> set[str]:
        """Map what the candidate typed to skill names used by the internships."""
        if not skills or not self.known_skills:
            return set()
        typed = {s.casefold() for s in skills}
        held = {s for s in self.known_skills if s.casefold() in typed}
        known = {s.casefold() for s in self.known_skills}
        unknown = [s for s in skills if s.casefold() not in known]
        if unknown:
            similarity = (self._vectorizer.transform(unknown) @ self._skill_vectors.T).toarray()
            for row in similarity:
                if row.max() >= self.rules["skills"]["fuzzy_threshold"]:
                    held.add(self.known_skills[row.argmax()])
        return held

    def _education(self, candidate: Candidate, job) -> tuple[float, str]:
        points = self.rules["education"]
        if not job.fields or any(same(f, "Any") for f in job.fields):
            return points["any_field"], "Open to all fields of study"
        if any(same(f, candidate.field_of_study) for f in job.fields):
            return points["exact_field"], f"Asks for {candidate.field_of_study}"
        return points["other_field"], ""

    def _location(self, candidate: Candidate, job) -> tuple[float, str]:
        points = self.rules["location"]
        if same(job.mode, "Remote"):
            return points["remote"], "Remote"
        if same(job.city, candidate.city):
            return points["same_city"], f"In your city, {job.city}"
        if same(job.state, candidate.state):
            return points["same_state"], f"In your state, {job.state}"
        if candidate.willing_to_relocate:
            return points["relocate"], f"Needs a move to {job.city}"
        return 0.0, ""

    def score(self, candidate: Candidate, job, held: set[str]) -> Match | None:
        """Score one internship, or return None if a hard requirement fails."""
        if LEVEL_RANK[candidate.education] < LEVEL_RANK[job.min_education]:
            return None

        have = [s for s in job.skills if s in held]
        skills = len(have) / len(job.skills) if job.skills else 1.0
        education, education_reason = self._education(candidate, job)
        location, location_reason = self._location(candidate, job)
        if location == 0:
            return None  # on site, in another state, and unwilling to relocate
        sector = float(any(same(job.sector, s) for s in candidate.sectors))

        parts = {"skills": skills, "education": education, "sector": sector, "location": location}
        total = sum(self.rules["weights"][name] * value for name, value in parts.items())
        reasons = [
            f"You have {len(have)} of {len(job.skills)} skills" + (f": {', '.join(have)}" if have else ""),
            education_reason,
            f"{job.sector} is one of your sectors" if sector else "",
            location_reason,
        ]
        return Match(
            internship=job._asdict(),
            score=round(total, 4),
            parts=parts,
            reasons=[r for r in reasons if r],
            missing_skills=[s for s in job.skills if s not in held],
        )

    def recommend(self, candidate: Candidate, top_n: int = 5) -> list[Match]:
        if not 3 <= top_n <= 5:
            raise ValueError("top_n must be between 3 and 5")
        held = self.skills_held(candidate.skills)
        matches = [self.score(candidate, job, held) for job in self.internships.itertuples(index=False)]
        good = [m for m in matches if m and m.score >= self.rules["minimum_score"]]
        # Ties go to the better skill match, then to the ID, so results are stable.
        good.sort(key=lambda m: (-m.score, -m.parts["skills"], str(m.internship["id"])))
        return good[:top_n]
