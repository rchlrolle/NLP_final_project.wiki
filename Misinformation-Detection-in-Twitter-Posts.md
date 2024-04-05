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