# Fake News Detection Using NLP

Classifying news articles as real or fake. Compares two traditional machine learning models (Naive Bayes and Random Forest on TF-IDF features) with a deep learning model (LSTM).

Developed April 2026; published December 2026.

## Data

The ISOT Fake News Dataset (Ahmed, Traore and Saad, University of Victoria), downloaded from its [Kaggle mirror](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) with `kagglehub`. It has 44,898 articles: 21,417 real articles from Reuters and 23,481 fake articles from sites flagged as unreliable, mostly on US politics from 2016 to 2017. The data isn't included in this repository.

## Approach

1. **Exploratory analysis.** Checked class balance and text length, and made word clouds for each class.
2. **Preprocessing.** Lowercased the text and removed URLs, punctuation and numbers. Then tokenised it, removed stop words and lemmatised it with NLTK.
3. **Split.** Made a stratified 80/20 train/test split (35,918 / 8,980 articles). The TF-IDF vectoriser and the LSTM tokeniser were fitted on the training set only, to avoid leakage.
4. **Models.**
   - Multinomial Naive Bayes on TF-IDF features (5,000 terms).
   - Random Forest (200 trees) on the same TF-IDF features.
   - LSTM: a 10,000-word vocabulary, sequences of 300 tokens, a 128-dimensional embedding and a 128-unit LSTM with dropout. Trained for 5 epochs on a Colab T4 GPU.

## Results

Test set (8,980 articles):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Naive Bayes | 0.933 | 0.927 | 0.946 | 0.936 |
| Random Forest | 0.997 | 0.998 | 0.997 | 0.998 |
| LSTM | 0.978 | 0.978 | 0.980 | 0.979 |

Fake is the positive class. Random Forest performed best and is saved for the `predict_news()` function at the end of the notebook.

## Limitations

The scores are very high, and should be read with these points in mind:

- **Source artefacts.** Every real article comes from Reuters, and most begin with a dateline such as "WASHINGTON (Reuters) -". The word "reuters" survives preprocessing, so the models can partly learn the source rather than the content. Other studies on this dataset have reported the same problem. Removing these markers and retraining would give a fairer estimate.
- **Single dataset, single split.** There's no cross-validation and no test on news from other sources or time periods. Performance on new, real-world articles is likely to be lower.
- **Duplicates not checked.** The dataset is known to contain some repeated articles, which may appear in both the training and test sets.
- **The demo example comes from the dataset.** The sample article in `predict_news()` comes from the dataset, so it doesn't show how the model handles unseen text.

## Run it

The notebook was written for Google Colab with a GPU runtime. It mounts Google Drive to save figures and the trained model.

```bash
pip install -r requirements.txt
jupyter notebook Fake_News_Detection_Using_NLP.ipynb
```

To run it locally, remove the Google Drive cell and change the save paths in the plotting and `joblib.dump` cells.

## Reference

Ahmed, H., Traore, I. and Saad, S. (2017). Detection of online fake news using n-gram analysis and machine learning techniques. In *Intelligent, Secure, and Dependable Systems in Distributed and Cloud Environments* (ISDDC 2017), Lecture Notes in Computer Science, vol. 10618. Springer.
