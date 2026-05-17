import re
import nltk
import emoji

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download('stopwords')
nltk.download('wordnet')


class TextCleaner:

    def __init__(self):

        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()

    def clean_text(self, text):

        text = str(text).lower()

        # Remove URLs
        text = re.sub(r"http\S+|www\S+", "", text)

        # Remove mentions
        text = re.sub(r"@\w+", "", text)

        # Remove hashtags symbol only
        text = re.sub(r"#", "", text)

        # Remove emojis
        text = emoji.replace_emoji(text, replace='')

        # Remove special characters
        text = re.sub(r"[^a-zA-Z\s]", "", text)

        tokens = text.split()

        tokens = [
            self.lemmatizer.lemmatize(word)
            for word in tokens
            if word not in self.stop_words
        ]

        return " ".join(tokens)