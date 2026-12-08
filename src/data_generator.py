"""Create a reproducible synthetic SaaS subscription dataset."""

from pathlib import Path

import numpy as np
import pandas as pd


PLANS = {
    "Starter": (249.0, 3, 12),
    "Growth": (799.0, 10, 45),
    "Business": (2199.0, 30, 120),
    "Enterprise": (5499.0, 85, 400),
}


def generate_saas_data(
    n_customers: int = 120,
    n_months: int = 15,
    random_state: int = 42,
) -> pd.DataFrame:
    """Generate monthly customer usage rows with a noisy revenue relationship."""
    if n_customers < 10:
        raise ValueError("n_customers must be at least 10.")
    if n_months < 6:
        raise ValueError("n_months must be at least 6 for chronological evaluation.")

    rng = np.random.default_rng(random_state)
    start = pd.Timestamp("2024-01-01")
    plans = list(PLANS)
    plan_probabilities = [0.34, 0.32, 0.23, 0.11]
    customers = []

    for customer_number in range(1, n_customers + 1):
        plan = rng.choice(plans, p=plan_probabilities)
        base_fee, min_users, max_users = PLANS[plan]
        total_seats = int(rng.integers(max(min_users + 2, 5), max_users + 1))
        customers.append(
            {
                "customer_id": f"CUST-{customer_number:04d}",
                "plan": plan,
                "base_fee": base_fee,
                "total_seats": total_seats,
                "previous_revenue": base_fee * rng.uniform(0.88, 1.08),
            }
        )

    records = []
    for month_number in range(n_months):
        month = (start + pd.DateOffset(months=month_number)).strftime("%Y-%m")
        for customer in customers:
            plan = customer["plan"]
            fee = customer["base_fee"] * rng.normal(1.0, 0.025)
            utilization = float(np.clip(rng.beta(5.5, 2.8) * 100, 8, 100))
            active_users = int(
                np.clip(
                    round(customer["total_seats"] * utilization / 100 + rng.normal(0, 2)),
                    1,
                    customer["total_seats"],
                )
            )
            api_calls = int(
                max(100, active_users * rng.lognormal(mean=7.15, sigma=0.55))
            )
            support_tickets = int(
                max(0, rng.poisson(1.2 + active_users * 0.045))
            )
            payment_delay_days = int(np.clip(rng.gamma(1.3, 2.2), 0, 30))
            previous_revenue = float(customer["previous_revenue"])

            usage_factor = (
                0.78
                + 0.19 * utilization / 100
                + min(api_calls / 500_000, 0.10)
                - min(support_tickets * 0.003, 0.07)
                - min(payment_delay_days * 0.0015, 0.08)
            )
            next_revenue = (
                0.63 * previous_revenue
                + 0.37 * fee * usage_factor
                + rng.normal(0, fee * 0.18)
            )
            next_revenue = float(max(0, next_revenue))

            records.append(
                {
                    "customer_id": customer["customer_id"],
                    "month": month,
                    "subscription_plan": plan,
                    "monthly_fee": round(float(fee), 2),
                    "api_calls": api_calls,
                    "active_users": active_users,
                    "total_seats": customer["total_seats"],
                    "seat_utilization": round(utilization, 2),
                    "support_tickets": support_tickets,
                    "previous_month_revenue": round(previous_revenue, 2),
                    "payment_delay_days": payment_delay_days,
                    "next_month_revenue": round(next_revenue, 2),
                }
            )
            customer["previous_revenue"] = next_revenue

    data = pd.DataFrame(records)
    missing_columns = ["subscription_plan", "api_calls", "seat_utilization", "support_tickets"]
    for column in missing_columns:
        missing_indices = rng.choice(data.index, size=max(1, int(len(data) * 0.025)), replace=False)
        data.loc[missing_indices, column] = np.nan

    return data


def write_dataset(path: str | Path, **generator_options: int) -> Path:
    """Generate the dataset and save it as CSV."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    generate_saas_data(**generator_options).to_csv(destination, index=False)
    return destination


if __name__ == "__main__":
    output_path = Path(__file__).resolve().parents[1] / "data" / "saas_subscription_data.csv"
    write_dataset(output_path)
    print(f"Synthetic dataset saved to {output_path}")
