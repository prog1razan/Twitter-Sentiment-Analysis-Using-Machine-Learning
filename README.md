# Twitter Sentiment Analysis Using Machine Learning

A **Natural Language Processing (NLP)** and **Machine Learning** project that analyzes Twitter text and classifies tweets as **positive** or **negative** using text preprocessing, TF-IDF, and multiple machine learning algorithms.

## 📌 Overview

This project explores a Twitter sentiment dataset and builds machine learning models to classify tweets into two sentiment categories:

* **Negative** — represented by `0`
* **Positive** — represented by `1`

The notebook demonstrates a complete sentiment analysis workflow, including data exploration, text preprocessing, exploratory analysis, word frequency analysis, word clouds, Naive Bayes classification, TF-IDF feature extraction, model training, evaluation, and hyperparameter tuning.

A key focus of this project is **keeping stop words** during preprocessing because words such as **"not"**, **"no"**, and **"never"** can be important for determining sentiment.

## 📊 Dataset

The notebook loads the dataset from `train.csv` using Pandas.

Only the following two columns are used:

* `sentiment` — the original sentiment label
* `text` — the Twitter message

Neutral tweets are removed from the dataset because the project focuses on binary sentiment classification.

The sentiment labels are converted into numerical values:

* `0` — Negative
* `1` — Positive

The notebook also checks the distribution of the sentiment classes and verifies missing values.

## 🛠️ Technologies Used

* Python
* NumPy
* Pandas
* Matplotlib
* Seaborn
* NLTK
* Scikit-learn
* WordCloud
* Jupyter Notebook / Google Colab

## 🔍 Topics Covered

The notebook demonstrates:

* Loading a Twitter sentiment dataset
* Selecting relevant columns
* Exploring the dataset
* Checking sentiment distribution
* Removing neutral tweets
* Encoding sentiment labels
* Checking missing values
* Visualizing sentiment counts
* Keeping stop words during preprocessing
* Converting text to lowercase
* Removing HTML tags
* Removing URLs
* Removing special characters and digits
* Removing extra spaces
* Lemmatizing words
* Creating a cleaned text dataset
* Exploratory data analysis
* Separating positive and negative tweets
* Generating positive and negative word clouds
* Finding frequently used words
* Visualizing common words
* Training a Naive Bayes classifier
* Extracting TF-IDF features
* Training multiple machine learning models
* Evaluating training and testing performance
* Generating confusion matrices
* Generating classification reports
* Performing Linear SVC hyperparameter tuning with GridSearchCV

## 🧹 Data Preprocessing

The project uses several text preprocessing steps.

### Stop Words Are Kept

Unlike many traditional NLP preprocessing pipelines, this project **does not remove stop words**.

Words such as:

* `not`
* `no`
* `never`

can significantly affect sentiment. For example, the meaning of **"good"** and **"not good"** is very different.

Therefore, stop words are intentionally preserved throughout the preprocessing and TF-IDF stages.

### Text Cleaning

Each tweet is processed using the following steps:

1. Convert text to lowercase
2. Remove HTML tags
3. Remove URLs
4. Remove special characters and digits
5. Remove extra spaces
6. Split text into individual words
7. Apply lemmatization
8. Rejoin the cleaned words into text

The cleaned tweets are stored separately in a new `data_cleaned` DataFrame.

## 📊 Exploratory Data Analysis

The project performs exploratory analysis on the cleaned tweets.

Positive and negative tweets are separated and analyzed independently.

### ☁️ Word Clouds

Word clouds are generated for both sentiment classes to visualize frequently occurring words.

The analysis identifies words commonly associated with each sentiment.

Examples observed in the notebook include:

**Positive words:**

* `good`
* `day`
* `thanks`
* `great`
* `happy`
* `love`
* `thank`
* `lol`
* `haha`

**Negative words:**

* `work`
* `miss`
* `sad`
* `tired`
* `suck`
* `sorry`

Some words can appear in both positive and negative tweets, demonstrating that individual words do not always determine sentiment on their own.

### 📈 Word Frequency Analysis

The notebook also counts individual words in positive and negative tweets and visualizes the **20 most frequent words** for each sentiment category.

## 🤖 Classification

The project uses two different approaches for sentiment classification.

### 1. NLTK Naive Bayes

The first approach converts tokenized tweets into dictionaries of word features and trains an NLTK **Naive Bayes Classifier**.

The dataset is shuffled and divided into:

* **80% training data**
* **20% testing data**

The notebook reports both training and testing accuracy and displays the most informative features identified by the classifier.

### 2. TF-IDF Classification

The second approach uses **TF-IDF (Term Frequency-Inverse Document Frequency)** to convert cleaned tweets into numerical features.

The dataset is split using:

* `test_size=0.33`
* `random_state=42`
* `stratify=y`

The TF-IDF configuration includes:

* Unigrams and bigrams
* Maximum of 50,000 features
* `min_df=2`
* `max_df=0.95`
* Sublinear TF scaling
* **No stop-word removal**

Using both unigrams and bigrams allows the model to capture useful phrases such as **"not good"**, which can be particularly important for sentiment analysis.

## 🧠 Machine Learning Models

Three machine learning algorithms are trained using TF-IDF features:

1. **Multinomial Naive Bayes**
2. **Linear Support Vector Classifier (Linear SVC)**
3. **Logistic Regression**

Each model is implemented inside a Scikit-learn **Pipeline**, allowing TF-IDF transformation and model training to be performed together.

This also prevents TF-IDF from being fitted on the test set before evaluation.

## 📈 Model Evaluation

The notebook evaluates each model using:

* Training accuracy
* Testing accuracy
* Confusion matrix
* Precision
* Recall
* F1-score
* Classification report

The evaluation function generates predictions for both the training and testing datasets and displays normalized confusion matrices for each.

This allows the models to be compared not only by accuracy but also by how well they distinguish positive and negative sentiment.

## ⚙️ Hyperparameter Tuning

The project also includes optional hyperparameter tuning for the **Linear SVC** model using `GridSearchCV`.

The search explores different combinations of:

* TF-IDF n-gram ranges
* Maximum number of features
* Minimum document frequency
* Maximum document frequency
* Linear SVC `C` values
* Sublinear TF scaling

The grid search uses:

* **5-fold cross-validation**
* **Accuracy** as the scoring metric
* Parallel processing with `n_jobs=-1`

The best parameters and cross-validation accuracy are reported, followed by evaluation of the best-performing model on the test set.

## 🎯 Key Insight

One of the main ideas demonstrated in this project is that **stop-word removal is not always appropriate for sentiment analysis**.

Words such as `not`, `no`, and `never` can change the meaning of a sentence. Keeping these words allows the model to preserve important sentiment information, especially when combined with **bigrams** that can capture phrases such as:

```text
not good
not happy
never liked
```

## 📁 Project Structure

```text
Twitter-Sentiment-Analysis/
│
├── sentiment_analysis_no_stopword_removal.ipynb
├── train.csv
└── README.md
```

## 👩🏻‍💻 Author

**Razan Alothaim**
