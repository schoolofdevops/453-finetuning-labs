# Changelog

## v0.14.0 (2027-01-01)

- Module 14 lab: error analysis and one data fix. New commands `ft report errors`, `ft report changes`, `ft report families --labels`, `ft data count`, `ft data sample`, `ft train diff [--expect]`, `ft adapter prompts`.
- `ft data check` has a new check, `one split per file`. Score records carry `expected_cause` and `predicted_cause`. New schemas `change-log/1`, `release-candidate/1` and `adapter-prompts/1`.
- Dataset v2 in `labs/shared/datasets/v2`: 60 added training records for the cause `config.wrong-command` (660 training records with v1). The reference answers are mechanical drafts.
- Notebook `labs/gpu/notebooks/m14.ipynb`.
- Supplied results in `labs/m14/supplied`: the school's adapter v2 run, a repeat run, runs on 25 and 50 percent of the data, runs at rank 8 and rank 32, and the everyday-prompt answers.

## v0.13.0 (2026-12-30)

- Module 13 lab: a full training run with validation loss, checkpoints and a recorded pick. New commands `ft train --resume`, `ft train curve`, `ft train checkpoints`; `make train`; `make eval ... BUNDLES=<dir>`.
- `ft train` config: optional `val_records`, `eval_every`, `val_limit`, `max_steps`; `grad_accum` above 1 is supported. New schemas `checkpoint/1` and `checkpoint-pick/1`. System `F1`.
- Dataset v1 in `labs/shared/datasets/v1` (600 training and 80 validation records) and the 80 validation incidents in `labs/shared/bundles/v1/val`. The reference answers are mechanical drafts.
- Notebook `labs/gpu/notebooks/m13.ipynb`.
- Supplied results in `labs/m13/supplied`: the school's one-epoch run with six scored checkpoints, a two-epoch run and a run with a learning rate that is too high.

## v0.12.0 (2026-12-28)

- Module 12 lab: train a first LoRA adapter. New commands `ft train`, `ft train report`, `ft adapter check`; `ft predict --adapter`, `ft eval --bundles`.
- Notebook `labs/gpu/notebooks/m12.ipynb` for a free 16 GB GPU session.
- Supplied results of the school's run in `labs/m12/supplied/results`, for learners without a GPU.

## v0.11.0 (2026-12-27)

- Labs for modules 1 to 11.
