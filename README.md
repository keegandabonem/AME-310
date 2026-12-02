# Solid Motor Lab (Streamlit)

AME 310 solid rocket motor game and simulator, built on a Python port of `SRM_MASTER.m`.

Sections: **Learn** (concepts, clickable motor diagram, knowledge check), **Build** (live simulator with
playback controls, explanations of every change, prediction mode, results summary), **Test** (compare
two designs side by side after predicting), **Challenges** (9 missions from beginner to advanced, points,
stars, achievements, leaderboard).

Files
- `app.py` – Streamlit interface
- `srm_model.py` – motor model (burnback, SSSF nozzle, transient chamber) + propellant presets + design checks
- `game.py` – missions, scoring, achievements, leaderboard, explanations
- `hero.py` – interactive motor animation
- `learn_content.py` – glossary, quiz and graph explanations
- `.streamlit/config.toml` – white theme

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`.
The leaderboard is stored in `leaderboard.json` next to the app and resets when the app restarts.
