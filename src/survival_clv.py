import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def generate_censored_subscription_data(n_customers: int = 3500) -> pd.DataFrame:
  """Simula una cartera SaaS con censura por la derecha (clientes activos al cierre del estudio)."""
  rng = np.random.default_rng(42)

  plan_type = rng.choice(
      ["Annual Contract", "Month-to-Month"], size=n_customers, p=[0.42, 0.58]
  )
  monthly_arpu = np.where(
      plan_type == "Annual Contract",
      rng.normal(78.0, 14.0, size=n_customers).clip(45, 130),
      rng.normal(64.0, 12.0, size=n_customers).clip(35, 110),
  )

  # Tasa base de riesgo (hazard) mensual distinta por cohorte
  base_hazard = np.where(plan_type == "Annual Contract", 0.032, 0.078)
  true_churn_month = rng.geometric(p=base_hazard).clip(1, 36)

  # Tiempo máximo de observación del estudio (censura administrativa entre mes 6 y 24)
  observation_window = rng.integers(6, 25, size=n_customers)

  observed_tenure = np.minimum(true_churn_month, observation_window)
  event_observed = (true_churn_month <= observation_window).astype(int)

  return pd.DataFrame({
      "customer_id": [f"SUB-{10001 + i}" for i in range(n_customers)],
      "plan_type": plan_type,
      "monthly_arpu": np.round(monthly_arpu, 2),
      "tenure_months": observed_tenure,
      "churned": event_observed,
  })


def kaplan_meier_estimator(durations: np.ndarray, events: np.ndarray) -> pd.DataFrame:
  """Calcula la curva de supervivencia S(t), tasa de riesgo h(t) e IC 95% de Greenwood."""
  max_t = int(np.max(durations))
  records = [{"time": 0, "at_risk": len(durations), "events": 0, "survival": 1.0, "ci_low": 1.0, "ci_high": 1.0, "hazard": 0.0}]

  survival_prob = 1.0
  greenwood_sum = 0.0

  for t in range(1, max_t + 1):
    n_risk = int(np.sum(durations >= t))
    d_events = int(np.sum((durations == t) & (events == 1)))

    if n_risk == 0:
      break

    hazard_t = d_events / n_risk
    survival_prob *= 1.0 - hazard_t

    if n_risk > d_events and d_events > 0:
      greenwood_sum += d_events / (n_risk * (n_risk - d_events))

    se_s = survival_prob * np.sqrt(greenwood_sum)
    ci_low = float(np.clip(survival_prob - 1.96 * se_s, 0.0, 1.0))
    ci_high = float(np.clip(survival_prob + 1.96 * se_s, 0.0, 1.0))

    records.append({
        "time": t,
        "at_risk": n_risk,
        "events": d_events,
        "survival": float(survival_prob),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "hazard": float(hazard_t),
    })

  return pd.DataFrame(records)


def log_rank_test(df: pd.DataFrame, group_col: str, g1: str, g2: str):
  """Ejecuta la prueba estadística Log-Rank para comparar dos curvas de supervivencia."""
  sub1 = df[df[group_col] == g1]
  sub2 = df[df[group_col] == g2]
  max_t = int(df["tenure_months"].max())

  obs_1 = 0.0
  exp_1 = 0.0
  var_1 = 0.0

  for t in range(1, max_t + 1):
    n1 = np.sum(sub1["tenure_months"] >= t)
    n2 = np.sum(sub2["tenure_months"] >= t)
    n = n1 + n2

    d1 = np.sum((sub1["tenure_months"] == t) & (sub1["churned"] == 1))
    d2 = np.sum((sub2["tenure_months"] == t) & (sub2["churned"] == 1))
    d = d1 + d2

    if n <= 1 or d == 0:
      continue

    e1 = n1 * (d / n)
    v1 = (n1 * n2 * d * (n - d)) / ((n**2) * (n - 1))

    obs_1 += d1
    exp_1 += e1
    var_1 += v1

  chi2_stat = ((obs_1 - exp_1) ** 2) / max(var_1, 1e-8)
  p_value = float(1.0 - stats.chi2.cdf(chi2_stat, df=1))
  return float(chi2_stat), p_value


def compute_discounted_clv(
    km_df: pd.DataFrame,
    avg_arpu: float,
    gross_margin: float = 0.78,
    monthly_discount_rate: float = 0.01,
    horizon_months: int = 24,
) -> pd.DataFrame:
  """Calcula el Customer Lifetime Value (CLV) acumulado descontado usando S(t)."""
  clv_rows = []
  cum_clv = 0.0

  for t in range(1, horizon_months + 1):
    s_row = km_df[km_df["time"] == t]
    s_t = float(s_row["survival"].iloc[0]) if not s_row.empty else float(km_df["survival"].iloc[-1])

    expected_profit_t = (avg_arpu * gross_margin * s_t) / ((1.0 + monthly_discount_rate) ** t)
    cum_clv += expected_profit_t
    clv_rows.append({"month": t, "survival": s_t, "cumulative_clv": cum_clv})

  return pd.DataFrame(clv_rows)


def run_survival_clv_pipeline():
  df = generate_censored_subscription_data()
  censor_rate = (1.0 - df["churned"].mean()) * 100.0

  annual_df = df[df["plan_type"] == "Annual Contract"]
  monthly_df = df[df["plan_type"] == "Month-to-Month"]

  km_annual = kaplan_meier_estimator(annual_df["tenure_months"].values, annual_df["churned"].values)
  km_monthly = kaplan_meier_estimator(monthly_df["tenure_months"].values, monthly_df["churned"].values)

  chi2_stat, p_val = log_rank_test(df, "plan_type", "Annual Contract", "Month-to-Month")

  clv_annual = compute_discounted_clv(km_annual, avg_arpu=annual_df["monthly_arpu"].mean())
  clv_monthly = compute_discounted_clv(km_monthly, avg_arpu=monthly_df["monthly_arpu"].mean())

  final_clv_annual = clv_annual["cumulative_clv"].iloc[-1]
  final_clv_monthly = clv_monthly["cumulative_clv"].iloc[-1]

  print("=== Survival Analysis & Probabilistic CLV Report ===")
  print(f"Total Customers: {len(df):,} | Right-Censored (Active): {censor_rate:.1f}%")
  print(f"Log-Rank Test Chi-Square: {chi2_stat:.2f} (p-value = {p_val:.4e})")
  print(f"24-Month Discounted CLV (Annual Contract): ${final_clv_annual:,.2f}")
  print(f"24-Month Discounted CLV (Month-to-Month):  ${final_clv_monthly:,.2f}")

  # Gráfico triple: Curvas Kaplan-Meier + Tasa de Riesgo + Trayectoria CLV
  fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)

  # Panel 1: Curvas Kaplan-Meier con IC 95%
  axes[0].step(km_annual["time"], km_annual["survival"] * 100, where="post", color="#16a34a", linewidth=2.2, label="Annual Contract")
  axes[0].fill_between(km_annual["time"], km_annual["ci_low"] * 100, km_annual["ci_high"] * 100, step="post", color="#86efac", alpha=0.35)

  axes[0].step(km_monthly["time"], km_monthly["survival"] * 100, where="post", color="#dc2626", linewidth=2.2, label="Month-to-Month")
  axes[0].fill_between(km_monthly["time"], km_monthly["ci_low"] * 100, km_monthly["ci_high"] * 100, step="post", color="#fca5a5", alpha=0.35)

  axes[0].set_xlabel("Tenure (Months)")
  axes[0].set_ylabel("Survival Probability S(t) %")
  axes[0].set_title(f"1. Kaplan-Meier Retention (Log-Rank χ²={chi2_stat:.1f})", fontsize=10.5, fontweight="bold")
  axes[0].grid(True, linestyle="--", alpha=0.35)
  axes[0].legend(fontsize=8.5)

  # Panel 2: Tasa de Riesgo Empírica h(t)
  axes[1].plot(km_annual["time"][1:], km_annual["hazard"][1:] * 100, marker="o", markersize=3.5, color="#16a34a", linewidth=1.6, label="Annual Hazard h(t)")
  axes[1].plot(km_monthly["time"][1:], km_monthly["hazard"][1:] * 100, marker="s", markersize=3.5, color="#dc2626", linewidth=1.6, label="Monthly Hazard h(t)")
  axes[1].set_xlabel("Tenure (Months)")
  axes[1].set_ylabel("Monthly Churn Hazard Rate (%)")
  axes[1].set_title("2. Empirical Churn Hazard Rate", fontsize=10.5, fontweight="bold")
  axes[1].grid(True, linestyle="--", alpha=0.35)
  axes[1].legend(fontsize=8.5)

  # Panel 3: Trayectoria CLV Acumulado Descontado
  axes[2].plot(clv_annual["month"], clv_annual["cumulative_clv"], color="#16a34a", linewidth=2.2, label=f"Annual (${final_clv_annual:,.0f})")
  axes[2].plot(clv_monthly["month"], clv_monthly["cumulative_clv"], color="#dc2626", linewidth=2.2, label=f"Monthly (${final_clv_monthly:,.0f})")
  axes[2].set_xlabel("Horizon (Months)")
  axes[2].set_ylabel("Cumulative Discounted CLV ($)")
  axes[2].set_title("3. Probabilistic 24-Month CLV Growth", fontsize=10.5, fontweight="bold")
  axes[2].grid(True, linestyle="--", alpha=0.35)
  axes[2].legend(fontsize=8.5)

  plt.tight_layout()
  plt.savefig("survival_clv_report.png")
  print("\nSurvival & CLV report saved as: survival_clv_report.png")


if __name__ == "__main__":
  run_survival_clv_pipeline()
