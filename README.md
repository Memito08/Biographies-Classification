# Cambridge Biographies Career Classification

This project classifies historical Cambridge student biographies into career-choice categories using a hybrid NLP and PyTorch pipeline.

The source data consists of biographical records of Cambridge students from more than a century ago. Each biography describes one or several professional paths: clergy, law, medicine, military service, education, academia, politics, civil service, business, writing, science, arts, agriculture, sports, or related fields. The goal of the project is to assign labels to each of these historical biographies, classifying them under one or more of these career choices.

## Data Privacy

The original data was collected by the Global Talent Fund, where I did my internship last year. The raw dataset, intermediate files, trained models, and final full predictions are not included in this repository for privacy reasons.

The repository includes only one small sample output:

```text
data/predicted_career_labels_first20.csv
```

This file contains the first 20 rows of the strict final prediction output and is included only to show the expected schema.

## Technical Overview

The project uses a semi-supervised workflow:

```text
raw biographies
→ cleaned career text
→ semantic similarity scores
→ pseudo-labels
→ PyTorch multi-label classifier
→ final career predictions
```

The pipeline is designed around a small taxonomy, making the output easier to evaluate and use in downstream analysis.

## Career Taxonomy

The label taxonomy is defined in `label_taxonomy.py`. It contains 14 labels:

```text
religion_clergy
law
military
medicine
education_school
academia_research
politics_government
civil_service_administration
business_industry
writing_journalism
science_engineering
arts_culture
agriculture_land
sports
```

Each label includes a semantic description, examples, and high-precision terms. The descriptions are used for matching through embeddings, and the high-precision terms account for obvious historical phrases like `ordained`, `called to the bar`, `surgeon`, `capt`, and `assistant master`.

## Main Components

`cleaning.py` cleans the raw biography text. It expands abbreviations, which I extracted from https://venn.lib.cam.ac.uk/Documents/acad/abbreviations.html and removes irrelevant biographical sections such as death and marriage information, and extracts a cleaner `career` field.

`semantic_labeler.py` uses `sentence-transformers/all-MiniLM-L6-v2` to embed both the cleaned biography text and the career-label descriptions. Then, it computes cosine similarity scores between every biography and every label.

`pseudo_labeler.py` converts semantic scores into pseudo-labels. The code takes into account: thresholds per label, boosts from high-precision terms, and a `needs_review` flag for ambiguous entries (that we´re uncertain how to label), which I only ended up using for evaluation purposes.

`prepare_training_data.py` converts pseudo-labels into multi-hot vectors and prepares NumPy arrays for PyTorch training.

`train_career_mlp.py` trains a small multi-label MLP classifier. The model takes the 14 scores of semantic similarity as input and predicts probabilities for the 14 career labels.

`predict_with_mlp.py` applies the trained MLP to all biographies and produces the final predicted career labels.

## Modeling Approach

This is a multi-label classification problem: a single person may belong to more than one career category. For example, a biography might be labeled as both `law` and `politics_government`, or as `medicine`, `academia_research`, and `writing_journalism`.

The project uses pseudo-labeling at first: meaning that we use the high-precision terms to assign labels to a fractional part of the biographies, and then the pseudo-labeller assigns a similarity score between the biography and the label description. The PyTorch MLP then learns a smoother mapping from semantic score patterns to final label probabilities.

## Output Schema

The final prediction output contains:

```text
id
complete_name
career
mlp_predicted_labels
mlp_label_count
mlp_best_label
mlp_best_probability
mlp_best_margin
mlp_probabilities
```

`mlp_predicted_labels` is a field containing one or more labels:

```text
law|politics_government
```

`mlp_probabilities` stores the full probability distribution across all career labels as JSON.
