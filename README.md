# ANA 680 – Midterm Part 2
## Student Performance Classification Using Flask and CI/CD

**Student:** Scyler Ford  
**Instructor:** Dr. Daniel Smith  
**University:** National University

## Project Overview

This project develops and deploys a multiclass machine learning model using student math, reading, and writing scores to predict the anonymous race/ethnicity categories in the assigned dataset.

Flask was used to create the web application, and GitHub Actions was used to automate testing and deployment to Render. Render was selected as an alternative to Heroku following the instructor's December 14 announcement.

## Project Links

- GitHub: https://github.com/scyhigh11/Scyler_Ford_ANA680_Midterm_StudentPerformance
- Live application: https://scyler-ford-ana680-midterm.onrender.com

## Dataset and Methodology

The Students Performance in Exams dataset contains 1,000 records. The three input features are math, reading, and writing scores. The target variable contains five anonymous race/ethnicity categories, labeled Groups A through E.

The dataset was divided into 800 training records and 200 testing records. Identical score combinations were grouped to prevent them from appearing across training and testing partitions.

Five-fold cross-validation was used to compare classification algorithms.

| Model | Cross-validation accuracy |
|---|---:|
| Logistic Regression | 34.25% |
| SVM (RBF) | 33.88% |
| K-Nearest Neighbors | 30.75% |
| Random Forest | 30.50% |
| Gradient Boosting | 31.62% |

Logistic Regression was selected based on its cross-validation performance.

## Model Evaluation

- Test accuracy: 34.50%
- Majority-class baseline accuracy: 31.50%
- Balanced test accuracy: 25.98%

### Confusion Matrix

| Actual / Predicted | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| A | 0 | 0 | 11 | 5 | 2 |
| B | 0 | 0 | 31 | 5 | 2 |
| C | 0 | 1 | 46 | 11 | 5 |
| D | 0 | 0 | 32 | 15 | 6 |
| E | 0 | 0 | 12 | 8 | 8 |

## Application Files

- train_model.py – Model training and evaluation
- app.py – Flask application
- schema.py – Feature definitions
- templates/index.html – User input form
- static/style.css – Application styling
- model/student_performance_model.pkl – Saved model
- requirements.txt – Python dependencies
- Procfile – Application startup configuration
- tests/test_app.py – Automated tests
- .github/workflows/deploy.yml – CI/CD configuration

## Running Locally

Using Python 3.12, create a virtual environment and install the required dependencies.

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Run the following commands:

```bash
python -m pip install -r requirements.txt
python train_model.py
python -m unittest discover -s tests -v
python app.py
```

Open http://localhost:5000 in a browser.

## CI/CD Deployment

The GitHub Actions workflow automatically installs dependencies, runs application tests, retrains the model, and verifies its functionality.

After the tests pass, the workflow triggers deployment to Render using a securely stored repository secret.

## Deployment Results

The application was successfully deployed on December 19, 2026.

| Verification | Result |
|---|---|
| Automated application tests | 7/7 passed |
| GitHub Actions testing job | Successful |
| GitHub Actions deployment job | Successful |
| Total workflow duration | 46 seconds |
| Render deployment duration | 1 minute 7 seconds |
| Deployment trigger | Deploy Hook |
| Application status | Live |

### Sample Predictions

| Math | Reading | Writing | Model prediction |
|---:|---:|---:|---|
| 70 | 75 | 80 | Group D |
| 45 | 50 | 55 | Group C |

Both hypothetical examples were tested successfully using the live application.

## Limitations

The model's relatively low accuracy demonstrates that academic scores alone are insufficient to reliably predict race or ethnicity. No actual racial identities are assigned to the anonymous dataset categories. The model is intended strictly for educational demonstration and must not be used for decisions about students.

Render's free service may take additional time to load after periods of inactivity.

## References

Original dataset:
https://www.kaggle.com/datasets/spscientist/students-performance-in-exams

Dataset download mirror:
https://github.com/GauravSahani1417/Kaggle-Datasets/blob/master/StudentsPerformance.csv

Render documentation:
https://render.com/docs/deploy-flask

GitHub Actions documentation:
https://docs.github.com/en/actions
