# Language detection for 235 languages

Course project, Applied Machine Learning, Astana IT University. A classifier that reads a paragraph
and names its language, trained and tested on the WiLI-2018 benchmark (235 languages,
117,500 training and 117,500 test paragraphs).

Logistic regression on hashed character 1-4-gram TF-IDF features reaches **96.8% test accuracy**
and 0.969 macro F1; 230 of 235 languages have F1 of 0.80 or higher.

![Pipeline](figures/pipeline.png)

## Results

Test set, 117,500 paragraphs:

| Model | Accuracy | Macro F1 | Languages with F1 >= 0.80 |
|---|---|---|---|
| Naive Bayes (tuned) | 0.9554 | 0.9595 | 226 |
| Logistic regression (SGD, log loss) | **0.9680** | **0.9693** | **230** |

Accuracy on shortened texts:

| Max characters | Naive Bayes | Logistic regression |
|---|---|---|
| 30 | 0.8467 | 0.7823 |
| 60 | 0.9165 | 0.9053 |
| 100 | 0.9389 | 0.9444 |
| Full paragraph | 0.9554 | 0.9680 |

Logistic regression is better on full paragraphs, naive Bayes on very short texts.
Most remaining errors are between closely related languages (Bosnian, Croatian, Serbian and similar)
and in mixed-language paragraphs.

![Accuracy by text length](figures/short_text.png)

## Method

- Text is lower-cased and split into character 1-4-grams inside words.
- A hashing vectorizer (262,144 features) and TF-IDF weighting turn each paragraph into a sparse vector.
- Naive Bayes, a linear SVM and logistic regression are compared on a validation split
  taken from the training set; the test set is used once, at the end.

## Files

| Path | Content |
|---|---|
| `language_detection.ipynb` | full analysis with outputs: data, tuning, comparison, error analysis, short-text test |
| `report.pdf` | written report |
| `figures/` | figures from the notebook |

## Running

Python 3.10 or newer, about 6 GB of free RAM and an internet connection
(the data are read directly from Hugging Face).

```
pip install -r requirements.txt
jupyter notebook language_detection.ipynb
```

Run all cells. A full run takes about 80 minutes on a 12-thread laptop CPU. Every random step uses seed 42.

## Data

WiLI-2018: Thoma, M. (2018). *The WiLI benchmark dataset for written language identification.*
[huggingface.co/datasets/MartinThoma/wili_2018](https://huggingface.co/datasets/MartinThoma/wili_2018)
