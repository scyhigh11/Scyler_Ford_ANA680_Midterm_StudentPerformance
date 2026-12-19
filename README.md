# ANA 680 Midterm – Student Performance Classification

This academic project trains a multiclass classifier using the math, reading, and writing scores from the assigned Students Performance in Exams dataset. Its output is one of the dataset's anonymous race/ethnicity categories (group A–E). The purpose is to demonstrate Flask inference and CI/CD, not to establish anyone's race or ethnicity.

## Dataset and results

- Original source: [Students Performance in Exams (Kaggle, spscientist)](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams).
- Download source for the supplied CSV: [public GitHub mirror](https://github.com/GauravSahani1417/Kaggle-Datasets/blob/master/StudentsPerformance.csv).
- The exact downloaded file is in `data/StudentsPerformance.csv`. Its SHA-256 is recorded in `model/metrics.json`. The mirror contains the expected headers and 1,000 records; independent byte-for-byte comparison with Kaggle was not performed.
- 1,000 valid records; no missing values or invalid scores. Five anonymous target classes: A (89), B (190), C (319), D (262), E (140).
- The ONLY predictors used are math score, reading score, and writing score (whole numbers, 0–100). Other dataset columns are excluded.
- An 80/20 grouped stratified split (800 training, 200 test) keeps identical score triples in the same partition, preventing the 22 repeated input triples from crossing splits. Five-fold grouped stratified cross-validation on the training set selects the model. Random seed = 42.

| Model | Mean CV accuracy |
|---|---:|
| Majority-class baseline | 32.00% |
| Logistic regression | **34.25%** |
| RBF SVM | 33.88% |
| KNN (k=15) | 30.75% |
| Random forest | 30.50% |
| Gradient boosting | 31.62% |

Selected model: multinomial logistic regression with standard scaling in a single saved scikit-learn pipeline.

- Held-out test accuracy: **34.50%** (69/200); majority-class baseline: **31.50%** (63/200).
- Held-out balanced accuracy: **25.98%**; baseline: **20.00%**.
- Confusion matrix (actual rows, predicted columns, in group A–E order):

| Actual / predicted | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| A | 0 | 0 | 11 | 5 | 2 |
| B | 0 | 0 | 31 | 5 | 2 |
| C | 0 | 1 | 46 | 11 | 5 |
| D | 0 | 0 | 32 | 15 | 6 |
| E | 0 | 0 | 12 | 8 | 8 |

The model only modestly beats the baseline and correctly predicts none of the held-out group A and group B examples. The classes overlap in their exam scores. Anonymous labels must not be mapped to real demographic identities; the model must not be used for real student identification, admissions, grading, or other decisions about people.

## Repository structure

- `data/StudentsPerformance.csv` – provided dataset
- `train_model.py` – commented preprocessing, grouped splits, model comparison, training and evaluation
- `schema.py` – shared feature order and target labels
- `model/student_performance_model.pkl` – fitted scaler/classifier pipeline (only load this trusted project artifact)
- `model/metrics.json` – model comparison, holdout metrics and sample predictions
- `app.py` – Flask user input validation, inference, HTML response and health endpoint
- `templates/index.html` – input form
- `static/style.css` – application styling
- `tests/test_app.py` – automated validation and functional tests
- `requirements.txt`, `.python-version` and `Procfile` – runtime and dependencies
- `.github/workflows/deploy.yml` – continuous integration and deployment

## Run locally

On Windows, open a terminal in the extracted project directory. If using Anaconda Prompt, create a Python 3.12 environment first:

```bat
conda create -n ana680-midterm python=3.12 -y
conda activate ana680-midterm
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python train_model.py
python -m unittest discover -s tests -v
python app.py
```

On Linux or macOS, use Python 3.12, create the virtual environment with `python3.12 -m venv .venv`, and activate with `source .venv/bin/activate`. Then run the pip, training, test, and app commands above.

Open http://localhost:5000. Example hypothetical score triples (math, reading, writing):

| Scores | Model prediction |
|---|---|
| 70, 75, 80 | Group D |
| 45, 50, 55 | Group C |

These are demonstration outputs rather than validated demographic identifications.

## Deploy using GitHub Actions and Render

The December 14 course announcement permits Render as a comparable alternative to Heroku. This project retains Flask, GitHub Actions CI/CD, model training, and a Procfile. Use a **separate** repository and free service from the breast cancer assignment.

1. Create the GitHub repository `ANA680-Midterm-StudentPerformance` with branch `main`. Upload the **contents of the extracted project folder** at the repository root, not the ZIP or an enclosing folder. If uploading via the browser, verify the hidden `.github/workflows/deploy.yml` file exists after upload. If missing, create it manually and paste the contents of the original workflow file.
2. On Render, create a new **Web Service** connected to this new GitHub repository. Grant access to this repository as needed.
3. Configure:
   - Runtime: Python 3; branch: main; root directory: blank
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn --workers 1 --bind 0.0.0.0:$PORT app:app`
   - Compute: Free ($0/month); do not select paid services.
   - Health check path: `/health` (in Settings).
4. After initial deployment, set Render Auto-Deploy to Off so GitHub Actions controls deployments.
5. Copy the **new service's** Deploy Hook from Render Settings → Deploy. In the new GitHub repository, create an Actions repository secret named `RENDER_DEPLOY_HOOK_URL` with that hook as its value. Do not share or commit the secret. Do not reuse the breast cancer project's hook.
6. Run the workflow from GitHub Actions on main. The test job installs dependencies, verifies the committed model and application, retrains, and verifies again. When tests pass, the deploy job requests deployment of the tested Git commit via the Render hook.
7. Confirm both GitHub jobs succeeded, then verify Render's Deploys page shows a successful **Deploy Hook** deployment for the same commit. Confirm the public site displays predictions for the two examples and the health endpoint works.
8. Verify a subsequent push automatically triggers GitHub Actions. Update this README with the actual public URLs and observed deployment results once verified.

The free service may take time to wake after inactivity. Keep it available through grading. Do not upgrade or spend money; ask the instructor first if the free plan cannot be used.

## Verification status

Development verification: local training completed and all seven automated tests passed. Gunicorn HTTP smoke tests confirmed both example predictions, the health endpoint, and rejection of an out-of-range score. GitHub Actions and remote hosting have **not yet been verified** for this midterm. The initial workflow may fail its deploy step until the repository secret is configured. If that occurs, keep the log and rerun after configuring the hook. A successful hook request does not by itself mean Render has completed its build.

## References

- Original dataset: https://www.kaggle.com/datasets/spscientist/students-performance-in-exams
- CSV mirror: https://github.com/GauravSahani1417/Kaggle-Datasets/blob/master/StudentsPerformance.csv
- Render Flask deployment: https://render.com/docs/deploy-flask
- Deploy hooks: https://render.com/docs/deploy-hooks
- GitHub Actions: https://docs.github.com/en/actions
