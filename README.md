# Amazon Review Sentiment

Finds what a product review says about delivery, price, quality, service and packaging, and whether each comment is positive or negative.

For example, "The delivery was late but the product quality is excellent" mentions two aspects: delivery and quality.

## How it works

1. The review is split into sentences with NLTK.
2. Keywords match each sentence to one or more aspects.
3. A DistilBERT model labels each matching sentence as positive or negative.

The app uses the pretrained `distilbert-base-uncased-finetuned-sst-2-english` model. Sentiment is decided per sentence, so when one sentence mixes praise and criticism, its aspects all get the same label.

## Notebook results

`SentimentAnalysis.ipynb` trains a TF-IDF and logistic regression baseline on Amazon reviews with three classes, tested on 4,211 reviews:

| Class | Precision | Recall | F1 |
| :-- | --: | --: | --: |
| Negative | 0.91 | 0.97 | 0.94 |
| Neutral | 0.25 | 0.01 | 0.01 |
| Positive | 0.88 | 0.88 | 0.88 |
| **Accuracy** | | | **0.90** |

Neutral reviews are rare in the data (177 of 4,211), and the baseline almost never identifies them. The notebook also fine-tunes DistilBERT on the same data.

## Built with

Python, Hugging Face Transformers, PyTorch, NLTK, scikit-learn, Streamlit

## Run it locally

You need Python 3.10 to 3.12.

```bash
git clone https://github.com/saadrehman04/Amazon-Sentiment-Analysis-through-NLP.git
cd Amazon-Sentiment-Analysis-through-NLP
pip install streamlit "torch<2.10" "transformers<5" nltk==3.8.1
streamlit run app.py
```

The first run downloads the model. The review dataset isn't included, so the notebook needs your own copy.
