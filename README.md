# What Drives CGPA at Veritas University?

SEN 381 Data Science Project, Group 2. An interactive Plotly Dash dashboard built from a student survey on study habits and CGPA.

**Live dashboard:** `PASTE YOUR RENDER LINK HERE`

## Data note (please read)
The dataset has **100 rows: 30 real survey responses and 70 AI-generated (synthetic) rows**. The synthetic rows were made to reach the project target of 100 responses. They copy patterns of the real rows and add no new evidence about real students. Every row is labelled in the `data_source` column, and the dashboard has a **Data source** filter to show the real rows only. All findings show association, not cause.

## What the dashboard shows
- Filters: data source, level and department
- Summary cards: students, average CGPA, study hours, attendance, largest band
- Q1: students per CGPA band (First, 2:1, 2:2, Third)
- Q2: average study hours and attendance by band
- Q3: average CGPA by level and by department
- Q4: Spearman correlation of each factor with CGPA, plus a chart of any chosen factor against CGPA
- Q5: model results (baseline, logistic regression, decision tree, random forest) and a check of how much the synthetic data changes the answer

## Key results (100 rows)
| Model | Test accuracy | Cross-validated accuracy |
|---|---|---|
| Baseline (most common class) | 0.50 | 0.49 |
| Logistic regression | 0.83 | 0.77 |
| Decision tree | 0.70 | 0.68 |
| Random forest | 0.87 | 0.83 |

Strongest single factor: perceived course difficulty (Spearman -0.75 on 100 rows, -0.91 on the 30 real rows). Students with low CGPAs may simply report harder courses, so this is not evidence of cause.

## Files
| File | Purpose |
|---|---|
| `app.py` | The Dash app |
| `requirements.txt` | Python packages |
| `cleaned_cgpa_data.csv` | Cleaned dataset (100 rows) |
| `model_results.csv`, `honesty_check.csv` | Model results shown in the dashboard |
| `render.yaml` | Render deployment settings |
| `notebooks/` | M3 cleaning, M4 EDA and M5 model notebooks, and the raw `survey_100.xlsx` |

## Run locally
```
pip install -r requirements.txt
python app.py
```
Then open http://127.0.0.1:8050

## Deploy on Render
1. Create a new **Web Service** and connect this GitHub repository.
2. Build command: `pip install -r requirements.txt`
3. Start command: `gunicorn app:server`
4. Choose the Free instance type and deploy. The free tier sleeps when idle, so the first visit can take about a minute.

## Limitations
Only 30 real responses (mostly Computer Science and Software Engineering), self-reported answers, a small test set, and 70% synthetic rows. Results cannot be generalised to all of Veritas University.
