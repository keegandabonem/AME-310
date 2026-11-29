# SRM simulator (Streamlit)

Python port of `SRM_MASTER.m` (AME 310): grain burnback, SSSF nozzle sizing, transient chamber mass balance.

- `srm_model.py` – the model (same equations and checks as the MATLAB script)
- `app.py` – Streamlit interface

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Put it online (free, like h2-fast-fill-lab)
1. Push these three files plus README to a GitHub repo.
2. Go to share.streamlit.io, sign in with GitHub, click "Create app".
3. Pick the repo, branch, and `app.py` as the main file, then choose a URL (e.g. `srm-sim`).
