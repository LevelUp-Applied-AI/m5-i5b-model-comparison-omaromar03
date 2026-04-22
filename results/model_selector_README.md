# ModelSelector README

## What it does

The ModelSelector class reads a JSON configuration file, builds model pipelines, runs cross-validation, saves the comparison table, generates plots, and persists the best model.

## How to add a new model family

1. Add a new entry under `models` in the JSON config.
2. Set `type` to one of the supported names: dummy, logistic, decision_tree, random_forest, gradient_boosting.
3. Add the model hyperparameters under `params`.
4. Set `use_scaler` to true only for models that require feature scaling.

## Why this is useful

This design separates experiment configuration from code, making it easier to reproduce experiments, add new models, and organize results into dedicated output folders.
