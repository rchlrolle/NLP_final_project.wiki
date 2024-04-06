# Problem to be Solved

In this digital age, social media is commonly used by millions of people. Information
can spread fast and there are no restrictions on what can be shared due to freedom of speech. Therefore these posts, whether intentional or not, spread false information resulting in a detrimental impact on the reader’s behavior. It is important for these social media platforms to rapidly detect misinformation that has been posted, yet the continuous challenge is the surplus amount of data, ambiguity of text, and unique ways a post is structured. Using a Natural Language Processing(NLP) technique called One Class SVM, the goal is to detect unreliable posts in a timely manner while being cost effective. Others have run experiments prior, but I will be applying this strategy to an imbalance dataset. The training class will be solely false tweets. While, the testing portion will have a sample of data.

## First let's load the necessary packages.

```python
import os
import sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.base import TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GridSearchCV, cross_val_score
from nltk import word_tokenize, pos_tag
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

# Pre-processing of text
import string
import re
import nltk
from nltk.tokenize import TweetTokenizer
from nltk.corpus import stopwords

import pandas as pd  # To work with csv files
import matplotlib.pyplot as plt

from sklearn import svm
from sklearn.svm import OneClassSVM
import plotly
from plotly import graph_objs
from sklearn.datasets import make_classification
from collections import Counter

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from gensim.models import Word2Vec, KeyedVectors
# Load vectors directly from the file
import gensim

```

## Now we will create a function to clean the text

In this function we are performing:
*  Tokenization: splitting the sentence into a single element so each portion 
   can be altered.
*  Lemmatization: returning word to root form. We do not want the same word in 
*  different ways. For instance, `help` vs `helping`.
*  Re: removed hashtags and urls reduce noise

(re, work tokenization, 
```python
def clean_text(str_list, lemmatize=True):
    clean_list = []

    for text in str_list:
        # Remove pound sign from hashtags
        text = re.sub(r'#', '', text)
        # Remove URLs
        text = re.sub(r"https?:\/\/t.co\/[A-Za-z0-9]*", '', text)

        words = word_tokenize(text)
        clean_words = []

        lemmatizer = WordNetLemmatizer()  # Move lemmatizer initialization outside the loop
        
        for word in words:
            # Drop words with fewer than 2 characters and drop any punctuation "words", this will also get rid of the emojis
            if len(word) > 1 and re.match(r'^\w+$', word):
                if lemmatize:
                    word = lemmatizer.lemmatize(word)  # Apply lemmatization
                clean_words.append(word)
        
        clean_text = ' '.join(clean_words)
        clean_list.append(clean_text)
    
    return clean_list

```

## Let's load the data

The `fakeNews.csv` file had other social media platform. Therefore, manipulation needed to be completed prior to text cleaning.

```python
test_tweets = pd.read_csv('COVID19_Dataset-text_labels_only.csv')


#Filter tweets for train data (false)
false_tweets = pd.read_csv('fakeNews.csv')
# Filter rows where the 'Origin' column is equal to 'Twitter'
false_tweets.query("Origin == 'Twitter'")

# Display the head of the datasets
print("COVID-19 Dataset:")
print(test_tweets.head())
print("\nFake News Dataset (Twitter Origin):")
print(false_tweets.head())

```

We want to keep the clean tweets with the labels so the wrapping method was performed. 

```python
#Clean data 
test_tweets['clean tweet'] = clean_text(test_tweets['Tweet'])
false_tweets['clean text'] = clean_text(false_tweets['Text'])

#View Data set
test_tweets.head()
print(false_tweets)

```

## Data Distribution

Now we want to see what data we are working with. The test tweets are our main focus because we want to create an imbalanced set. Used this website for a reference: [Link](https://zablo.net/blog/post/twitter-sentiment-analysis-python-scikit-word2vec-nltk-xgboost/index.html).

```python
false = len(false_tweets[false_tweets['Binary Label']== 0])
dist = [
    graph_objs.Bar(
        x=["false tweets"],
        y=[false],
)]
plotly.offline.iplot({"data":dist, "layout":graph_objs.Layout(title="Amount of False Tweets in Training Set")})

```
![image](https://github.com/rchlrolle/NLP_final_project/assets/155335768/f4833379-0365-4cdd-8ffd-b72ed9227046)

#### Original Dataset

```python
df = test_tweets
false = len(df[df["Is_Unreliable"] == 1])
true = len(df[df["Is_Unreliable"] == 0])
dist = [
    graph_objs.Bar(
        x=["false", "true"],
        y=[false, true],
)]
plotly.offline.iplot({"data":dist, "layout":graph_objs.Layout(title="Sentiment type distribution in Testing set")})

```

#### Create Imbalance

```python
def create_imbalance(df, removal_count=250):
    # Shuffle the DataFrame to ensure randomness
    df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Get the count of tweets labeled as false
    false_count = len(df_shuffled[df_shuffled['Is_Unreliable'] == 1])
    
    # Determine the number of false tweets to remove
    remove_false_count = min(removal_count, false_count)
    
    # Remove false tweets
    removed_count = 0
    indexes_to_remove = []
    for index, row in df_shuffled.iterrows():
        if row['Is_Unreliable'] == 1:
            indexes_to_remove.append(index)
            removed_count += 1
            if removed_count >= remove_false_count:
                break
    
    df_balanced = df_shuffled.drop(indexes_to_remove)
    
    return df_balanced

less_false_test_data = create_imbalance(test_tweets, removal_count=250)
```
#### After Removal of False Tweets

```python
df = less_false_test_data
false = len(df[df["Is_Unreliable"] == 1])
true = len(df[df["Is_Unreliable"] == 0])
dist = [
    graph_objs.Bar(
        x=["false", "true"],
        y=[false, true],
)]
plotly.offline.iplot({"data":dist, "layout":graph_objs.Layout(title="Sentiment type distribution in training set")})

```

![image](https://github.com/rchlrolle/NLP_final_project/assets/155335768/68132aac-e0e9-40f4-9e8b-475975da5c11)

## Feature Extraction

Since we are dealing with text, the data needs to be converted into a form, numerical, that the algorithm can understand. We will be using Word2Vec.

```python
# Load pre-trained Word2Vec model
word2vec_model = KeyedVectors.load_word2vec_format('GoogleNews-vectors-negative300.bin', binary=True)

def embedding_feats(list_of_lists):
    DIMENSION = 300
    zero_vector = np.zeros(DIMENSION)
    feats = []
    for tokens in list_of_lists:
        feat_for_this =  np.zeros(DIMENSION)
        count_for_this = 0
        for token in tokens:
            if token in word2vec_model:
                feat_for_this += word2vec_model[token]
                count_for_this +=1
        feats.append(feat_for_this/count_for_this)        
    return feats

train_feats = embedding_feats(false_tweets['clean text'])
test_feats = embedding_feats(less_false_test_data['clean tweet'])

# Convert to dense matrices
dense_train_X = np.array(train_feats)
dense_test_X = np.array(test_feats)

print("Train feature shape:", dense_train_X.shape)
print("Test feature shape:", dense_test_X.shape)

```
## Training the Model

#### Preparing Test and Training Data for Model
```python
#Now using solely false tweets
train_x = false_tweets

#Convert to Word2Vec
embed_x = embedding_feats(train_x)

#Dense
dense_X = np.array(embed_x)

trainy = false_tweets['Binary Label']

test_X = less_false_test_data['clean tweet']
test_y = less_false_test_data['Is_Unreliable']

#Convert to Word2Vec
embed_test = embedding_feats(test_X)

#Dense
dense_test_X = np.array(embed_test)

```

## Once Class SVM Model

```python
one_class_svm = OneClassSVM(nu=.01, kernel = 'rbf', gamma ='auto').fit(dense_X) #Fit only on normal instances
# nu means it allows 1% of outliers in the dataset ( we know the training data is 17% of the testing)
# maps data from a low demensional space to a high dimensional space
#gamma is a decision boundary

```
## Evaluating Model
#### Prediction by Default

```python
prediction = one_class_svm.predict(dense_test_X)

#Change the anomalies' valyes to make it consistent with the true values
prediction = [1 if i==-1 else 0 for i in prediction] #Changed from -1 to 1 and 1 to 0 for binary classification

#Performance
print(classification_report(test_y, prediction))

#Get the scores for the testing dataset
score = one_class_svm.score_samples(dense_test_X)


```

```python

#Check the score for 2% of outliers
score_threshold = np.percentile(score,2)
print(f'The customized score threshold for 2% of outliers is {score_threshold: .2f}')

#Check the model performance at 2% threshold 
customized_prediction = [1 if i < score_threshold else 0 for i in score]


#Check the prediction performance
print(classification_report(test_y, customized_prediction))
```

## Plotting results

#### Gathering Results in data frame

`PCA` is a linear dimensionality reduction technique that finds the principal components of the data and projects it onto a lower-dimensional space. It's commonly used for reducing the dimensionality of high-dimensional feature vectors.

```python
X = dense_test_X

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

df = pd.DataFrame({
    'Feature 1': X_pca[:, 0],  # Assuming you want to use the first feature of dense_test_X
    'Feature 2': X_pca[:, 1],  # Assuming you want to use the second feature of dense_test_X
    'Binary Label': test_y,
    'one_class_svm_prediction': prediction,
    'one_class_svm_prediction_customized': customized_prediction
})

# Display the DataFrame
print(df)

```
## Visual

As shown in the plot below, the One-Class SVM model has an impact on the on detecting some outliers, but the one false tweets embedded in with the reliable tweets are not detected. It appears, further research needs to be conducted and other novelty detection methods need to be performed.

```python
#Visualize the actual and predicted anomalies
fig, (ax0, ax1, ax2)= plt.subplots(1,3, sharey=True, figsize=(20,6))

#Ground truth 
ax0.set_title('Original')
ax0.scatter(df['Feature 1'], df['Feature 2'], c=df['Binary Label'], cmap='rainbow')

#One-Class SVM Predictions
ax1.set_title('One-Class SVM Predictions')
ax1.scatter(df['Feature 1'], df['Feature 2'], c=df['one_class_svm_prediction'], cmap='rainbow')

#One-Class SVM Predictions
ax2.set_title('One-Class SVM Predictions with Customized Threshold')
ax2.scatter(df['Feature 1'], df['Feature 2'], c=df['one_class_svm_prediction_customized'], cmap='rainbow')

```
![image](https://github.com/rchlrolle/NLP_final_project/assets/155335768/b88332fc-6d87-48f8-ba14-b9d2b6ea43fd)
