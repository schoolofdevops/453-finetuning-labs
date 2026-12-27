# Dataset card: practice

## Contents

- task: k8s-rca
- train: 19 records in 9 blueprints
- val: 6 records in 3 blueprints
- test: 0 records (the test set is sealed and is not part of this dataset)
- sha256 of the training file's sorted lines: ab7260eb2d6b498f943d715d7bf0956fcea64aab5dc436fa6638685e5d514636
- sha256 of the validation file's sorted lines: 9638e81f8067d2cbb300bff72f657fc86d432a93dcb880f54a9b698241de125a
- built from: combined.jsonl

## Sources

- seed-incidents (training): CC-BY-4.0
- practice-variants (training): CC-BY-4.0
- teacher-model (excluded): Apache-2.0

## What it is for

A practice set for learning to clean and split training data. It is made from twelve recorded incidents and holds a few dozen records, so it is for exercises and for testing the data tools.

## What it must not be used for

Do not train a model you mean to release on it, and do not quote a score from it as evidence about a model. Twelve incidents are far too few and the labels are drafts.

## Known limits

Twelve incidents, one for each scenario. The variants are made by a script that renames services and changes timestamps; they are not new recordings. Every label is a draft that no Kubernetes engineer has reviewed. There is one ask-for-more case and there is no test set.

## Owner and licence terms

The school owns the recordings and shares them under CC-BY-4.0, so anyone who uses the data must credit the school. No output of a teacher model is included. Ask the course author about any other use.
