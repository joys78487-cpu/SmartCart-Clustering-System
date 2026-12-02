# SmartCart Customer Segmentation

An interactive Streamlit app for exploring customer segments using the SmartCart clustering workflow.

## Run locally

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

The app loads `data.csv` by default. You can also upload another CSV with the same customer columns used by the notebook.

## Deploy on Streamlit Community Cloud

1. Push `app.py`, `data.csv`, and `requirements.txt` to a GitHub repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub.
3. Select **Create app**, choose the repository and branch, and set the main file path to `app.py`.
4. Select **Deploy**. Keep the repository public if you do not have a Streamlit Cloud plan that supports private repositories.

The app uses Agglomerative Clustering by default and also supports K-Means. CSV data uploaded by a visitor is processed for that session and is not written to the repository.
