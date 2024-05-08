# Problem to be Solved

The objective of this study is to introduce a novel approach for accurately identifying misinformation disseminated through social media channels. Employing One-Class Support Vector Machine (OCSVM), the aim is to identify such misleading posts irrespective of the overall volume and the proportion of reliable versus unreliable content. While previous experiments have been conducted in this domain, this study endeavors to simulate real-world conditions by utilizing an imbalanced dataset. Specifically, the analysis will focus on tweets pertaining to the COVID-19 pandemic.

## First let's load the necessary packages.

```python
import os
import sys
import numpy as np
from sklearn.base import TransformerMixin

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from nltk import word_tokenize, pos_tag
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

#pre-processing of text
import string
import re
import nltk
from nltk.tokenize import TweetTokenizer, word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

import pandas as pd #to work with csv files
import matplotlib.pyplot as plt

from sklearn import svm
from sklearn.svm import OneClassSVM
import plotly
from plotly import graph_objs
from sklearn.datasets import make_classification
import pandas as pd
import numpy as np
from collections import Counter

import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import OneClassSVM
from sklearn.metrics import classification_report

from gensim.models import Word2Vec, KeyedVectors
# Load vectors directly from the file
import gensim
import numpy as np
import matplotlib.pyplot as plt

#visuals
import plotly
from plotly import graph_objs

#Word2Vec
from gensim.models import Word2Vec, KeyedVectors
# Load vectors directly from the file
import gensim

#Training OneClass SVM
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
```

## Now we will create a function to clean the text

In this function we are performing:
*  Tokenization: splitting the sentence into a single element so each portion 
   can be altered.
*  Lemmatization: returning word to root form. We do not want the same word in 
*  different ways. For instance, `help` vs `helping`.
*  Re: removed hashtags and urls reduce noise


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
        
        # Remove stop words
        stop_words = set(nltk.corpus.stopwords.words('english'))
        clean_words = [word for word in clean_words if word.lower() not in stop_words]
        
        clean_text = ' '.join(clean_words)
        clean_list.append(clean_text)
    
    return clean_list

```
## Example

```python

sentence = ["I went to a birthday party"]

clean_text(sentence)

```
## Let's load the data

The `fakeNews.csv` file had other social media platform. Therefore, manipulation needed to be completed prior to text cleaning.

```python
test_tweets = pd.read_csv('COVID19_Dataset-text_labels_only.csv')


#Filter tweets for train data (false)
false_tweets = pd.read_csv('Train.csv')
# Filter rows where the 'Origin' column is equal to 'Twitter'
false_tweets.query("label == 0")
#Changing Label to 1 to make it more consistent with the other dataset
false_tweets.loc[false_tweets['label'] == 0, 'label'] = 1

# Display the head of the datasets
print("COVID-19 Dataset:")
print(test_tweets.head())
print("\nFake News Dataset (Twitter Origin):")
print(false_tweets.head())


```

We want to keep the clean tweets with the labels, so the wrapping method was performed. 

```python
#Clean data 
test_tweets['clean tweet'] = clean_text(test_tweets['Tweet'])
false_tweets['clean text'] = clean_text(false_tweets['text'])

#View Data set
test_tweets.head()
false_tweets.head()

```

## Data Distribution

Now we want to see what data we are working with. The test tweets are our main focus because we want to create an imbalanced set. Used this website for a reference: [Link](https://zablo.net/blog/post/twitter-sentiment-analysis-python-scikit-word2vec-nltk-xgboost/index.html).

```python
false = len(false_tweets[false_tweets['label']== 1])
dist = [
    graph_objs.Bar(
        x=["false tweets"],
        y=[false],
)]
plotly.offline.iplot({"data":dist, "layout":graph_objs.Layout(title="Amount of False Tweets in Training Set")})
```
![Screenshot 2024-05-07 223131](https://github.com/rchlrolle/NLP_final_project/assets/155335768/d5be1982-d28b-444e-9a38-208189cb09bc)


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
![Balance Test Dataset](https://github.com/rchlrolle/NLP_final_project/assets/155335768/fc722d7e-9e23-4e5c-b24a-25d60f5c6603)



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
![Imbalance Test Dataset](https://github.com/rchlrolle/NLP_final_project/assets/155335768/d33fd214-a361-467c-8c52-a540a51d6cd9)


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

#Embed Train X
train_x = embedding_feats(false_tweets['clean text'])

#Embed Text X
test_X = less_false_test_data['clean tweet']
embed_test = embedding_feats(test_X)

#Ys
train_y = false_tweets['label']
test_y = less_false_test_data['Is_Unreliable']

```



## Training the Model

#### Preparing Test and Training Data for Model
```python
one_class_svm = OneClassSVM(nu=.01, kernel = 'rbf', gamma ='auto').fit(train_x)
# nu means it allows 1% of outliers in the dataset ( we know the training data is 10% of the testing)
# maps data from a low demensional space to a high dimensional space
# gamma is a decision boundary
```

#Prediction by Default Score Threshold

```python
prediction = one_class_svm.predict(dense_test_X)

#Change the anomalies' values to make it consistent with the true values
prediction = [ 1 if i==-1 else 0 for i in prediction] #Changed from -1 to 1 and 1 to 0 for binary classification

#Performance
print(classification_report(test_y, prediction))
```

![Default Threshold: Classification Report](https://github.com/rchlrolle/NLP_final_project/assets/155335768/e584f1a8-6bad-4627-83dc-94235186a335)




### Hyperparameter Tuning

We customize the score threshold... 

```python

#Get the scores for the testing dataset
score = one_class_svm.score_samples(dense_test_X)


#Check the score for 10% of outliers
score_threshold = np.percentile(score,1)
print(f'The customized score threshold for 1% of outliers is {score_threshold: .2f}')

#Check the model performance at 10% threshold 
customized_prediction = [0 if i > score_threshold else 1 for i in score]


#Check the prediction performance
print(classification_report(test_y, customized_prediction))
```
![Customized Score Threshold: Classification Report](https://github.com/rchlrolle/NLP_final_project/assets/155335768/168c12c3-ad0a-4099-8c8d-d6fb60269ab0)




## Plotting results

#### Gathering Results in data frame

`PCA` is a linear dimensionality reduction technique that finds the principal components of the data and projects it onto a lower-dimensional space. It's commonly used for reducing the dimensionality of high-dimensional feature vectors.

```python

from sklearn.decomposition import PCA

X = dense_test_X

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

df = pd.DataFrame({
    'Feature 1': X_pca[:, 0],  # the first feature of dense_test_X
    'Feature 2': X_pca[:, 1],  # the second feature of dense_test_X
    'Binary Label': test_y,
    'one_class_svm_prediction': prediction,
    'one_class_svm_prediction_customized': customized_prediction
})

# Display the DataFrame
print(df)
```








## Visual


```python
#Visualize the actual and predicted anomalies
fig, (ax0, ax1, ax2)= plt.subplots(1,3, sharey=True, figsize=(20,6) )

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
![One Class SVM Results](https://github.com/rchlrolle/NLP_final_project/assets/155335768/55e30cbf-c7d6-4b18-a4b7-458c715424dd)

