# Internity

A recommendation engine for the PM Internship Scheme. It ranks the top 3 to 5 internships for a candidate by skills, education, sector interest and location, and explains every score.

**Python, Pandas, scikit-learn, Streamlit**

![A candidate profile beside ranked internship matches](docs/screenshot.png)

## Run it

Needs Python 3.10 or newer.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## How it works

An internship is ruled out if the candidate's education is below its minimum, or if it is on site in another state and the candidate cannot move. The rest are scored:

| Criterion | Weight | Full marks when |
| --- | --- | --- |
| Skills | 45% | the candidate has every skill listed |
| Education | 20% | the listing asks for their field of study |
| Sector | 20% | it is one of their chosen sectors |
| Location | 15% | it is remote or in their city |

Matches under 35% are hidden, so fewer than three may be shown.

Rules were chosen over a trained model because there is no public data on which candidates suited which internships. Rules also let a candidate see exactly why something was suggested.

Skill names are compared with character-level TF-IDF, so "MS Excel" counts as "Excel" while "Java" does not count as "JavaScript". It compares spelling, not meaning: "ML" is not recognised as "Machine Learning".

All weights and limits are in [`internity/rules.yaml`](internity/rules.yaml).

## Data

`data/internships.csv` and `data/candidates.csv` hold **made-up samples**, not real listings or people. To use real listings, keep the same columns and separate multiple skills or fields with semicolons.

## Eligibility

The app warns candidates who fall outside the scheme's limits: age 18 to 25, family income up to ₹8 lakh a year, and no full-time job. These follow reports of the 2026 revision. The rules have changed before and there are others, so check the [official portal](https://pminternship.mca.gov.in).

## Tests

```bash
pytest
```
