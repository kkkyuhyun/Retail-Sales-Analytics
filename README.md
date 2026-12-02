# Retail Sales Analytics Portfolio

A portfolio project exploring a retail transaction dataset with an interactive Streamlit dashboard and a static project page.
<br>👉https://retail-sales-analytics-kkkyuhyun.streamlit.app/</br>

## Project contents

- `app.py`: Streamlit dashboard and statistical tests
- `index.html`: GitHub Pages portfolio landing page
- `retail_sales_dataset.csv`: dataset used by the dashboard

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deployment outline

1. Publish this project directory as its own GitHub repository. Do not publish the parent home directory.
2. Deploy `app.py` from that repository using Streamlit Community Cloud.
3. Add the deployed Streamlit URL to the portfolio page after deployment.
4. Enable GitHub Pages for the repository and register/configure a `.dev` domain when ready.

The current data has no individual product IDs or repeated transactions per customer, so it supports category-level analysis but not a validated item-level recommender.
