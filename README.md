# cmi-bfrb

This repo is a playground for modeling and detecting body-focused repetitive behaviors (BFRB) from sensor data, based on the CMI competition setup.

You’ll find:

- **eda/**: Real data poking. Get to know the sensor signals and sequence shapes, check class imbalance, and visualize quirks. Pure exploration.
- **features/**: Where we keep features after crunching them from raw signals. No magic, just preprocessing output.
- **models/**: Handy pickled models, mappings, and configs to skip the retrain hustle.
- **training/**: XGBoost is the core, but there are Random Forest and Logistic Regression experiments, too. Built mostly in notebooks for full transparency.
- **inference/**: End-to-end pipeline for running predictions with trained models, includes ensemble ideas and all feature engineering logic. Plug-and-play if you have proper inputs.

It’s all about: extracting engineered features from raw inertial/TOF sensor bursts (plus some demography if you want), balancing classes, and giving simple interfaces to train or infer. Score focus: combination of binary and macro F1, in true BFRB challenge spirit.
