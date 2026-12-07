# Customer Lifetime Value & Survival Analysis

A probabilistic customer retention and valuation pipeline built with **Python**, **SciPy**, **Pandas**, and **Matplotlib** to model right-censored subscription cohorts using the **Kaplan-Meier estimator** (with Greenwood 95% confidence intervals), **Log-Rank hypothesis testing**, and discounted **Customer Lifetime Value (CLV)** integration.

## Pipeline Architecture
```mermaid
flowchart LR
    A[Subscription Cohort Data<br/>Right-Censored Observations] --> B[Kaplan-Meier Estimator<br/>S(t) & Greenwood 95% CI]
    B --> C[Log-Rank Hypothesis Test<br/>Cohort Retention Divergence]
    C --> D[Discounted CLV Integration<br/>24-Month Probabilistic Valuation]
```

## Survival & CLV Diagnostic Report
![Survival Analysis & Probabilistic CLV Report](survival_clv_report.png)

## Project Structure
* `src/survival_clv.py` — Simulates right-censored SaaS customer tenures across contract cohorts, computes non-parametric Kaplan-Meier survival curves and empirical hazard rates $h(t)$, executes the Log-Rank $\chi^2$ test, integrates discounted 24-month CLV trajectories, and generates `survival_clv_report.png`.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Right-Censoring Bias Elimination:** Accounts for active subscribers who have not yet churned at study cutoff, avoiding the downward tenure bias of naive average-lifetime formulas.
* **Non-Parametric Uncertainty Bounds:** Implements Greenwood's variance formula to compute exact 95% confidence bands around step-function survival probabilities $S(t)$.
* **Unit Economics Valuation:** Integrates survival probabilities $S(t)$ with gross margin and monthly discount rates to quantify the long-term financial gap between Annual and Month-to-Month cohorts.

## How to Run Locally
```bash
git clone [https://github.com/oscarmm532-hub/customer-lifetime-value-survival-analysis.git](https://github.com/oscarmm532-hub/customer-lifetime-value-survival-analysis.git)
cd customer-lifetime-value-survival-analysis
pip install -r requirements.txt
python src/survival_clv.py
```

<img width="524" height="153" alt="image" src="https://github.com/user-attachments/assets/ed885fd7-bcd7-40f6-a4d5-af17f178f5a4" />

