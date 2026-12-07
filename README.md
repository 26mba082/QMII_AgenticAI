# E-Commerce Profitability & Management Decision Support

An interactive Streamlit web application for diagnosing e-commerce profitability drivers, reconciling order-level P&L, running what-if and goal-seeking simulations, and prioritizing managerial interventions.

## Features

- **In-Memory CSV Upload & Validation**: Upload any compatible order-level CSV file. Data is processed strictly in server memory per session and never written to disk or shared across users.
- **Data Quality & P&L Reconciliation**: Automatically standardizes city aliases (e.g., `Bangalore` → `Bengaluru`), validates required columns and numeric bounds, and reconciles `Contribution_Profit_INR` against `Kept Revenue - COGS - Delivery Cost - Return Handling Cost`.
- **Diagnostics & Management Insights**: Dynamic segment breakdowns by `Campaign`, `Category`, `Sales_Channel`, `City`, and `Product`, discount-band margin analysis, return reasons, and delivery SLA performance.
- **What-If & Goal-Seeking Simulator**: Interactive sensitivity levers (discount delta, discount cap, return-rate reduction, COGS reduction, delivery cost reduction, and optional volume elasticity) with joint interaction accounting and a goal-seeking solver that distinguishes *Achieved*, *Proven Unattainable*, and *No Solution Found*.
- **Managerial Decision Support**: Ranks candidate interventions dynamically by estimated contribution profit uplift.

## Python Version

Developed and tested on **Python 3.13** (`3.13.17`).

## Local Setup & Running

1. Create and activate a virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   .venv/bin/python -m pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```bash
   .venv/bin/python -m streamlit run app.py
   ```
4. Open the local URL shown in the terminal (typically `http://localhost:8501`) and upload a compatible CSV dataset in the sidebar.

## Deployment (Streamlit Community Cloud)

1. Push `app.py`, `analytics.py`, `requirements.txt`, `.gitignore`, and `README.md` to GitHub (ensure datasets such as `orders.csv` remain excluded by `.gitignore`).
2. In Streamlit Community Cloud, create a new app pointing to `app.py`, select **Python 3.13**, and deploy.
3. Users upload their CSV dataset directly through the browser UI.
