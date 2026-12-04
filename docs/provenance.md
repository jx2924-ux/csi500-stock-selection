# Provenance

The supplied checkout points to https://github.com/NYUSH-ML/ml-competition-sp26 at commit `6230f53` (`update report requirement`).

- `download_data.py`, `validate_submission.py`, and `score_submission.py` match the tracked course starter files in the supplied checkout.
- `features.py` comes from the starter. The supplied working copy changes `FORWARD_HORIZON` from 5 to 10.
- `Model_building.py`, both submission scripts, `Jinglin_Model_modify.py`, and the original personal reproduction note were untracked additions in the supplied checkout. They are presented as the personal project extensions, without claiming that every line was independently authored.
- The starter's `baseline_xgboost.py` and `submission_example.csv` were absent from the supplied working copy; the main README does not instruct users to run those missing files.
- Original course instructions and the personal reproduction note are preserved alongside the new documentation.

Repository preparation with OpenAI Codex added documentation, corrected feature docstrings to describe the configured horizon, added the missing LightGBM dependency, and expanded ignore rules. It did not change model training or portfolio logic.

No project-wide license has been added: the supplied root contains no license establishing redistribution terms for the course starter. Attribution does not itself grant redistribution rights. The preserved course instructions also restrict student code sharing; confirm whether public release of completed coursework is allowed before choosing public visibility.
