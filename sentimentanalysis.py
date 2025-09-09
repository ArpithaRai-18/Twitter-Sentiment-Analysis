import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import warnings

warnings.filterwarnings('ignore')

# Download required NLTK data
print("Downloading NLTK data...")
nltk.download('vader_lexicon', quiet=True)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)


class TwitterPreprocessor:
    """Text preprocessing class for Twitter data"""

    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()

        # Add Twitter-specific stop words
        twitter_stopwords = {'rt', 'via', 'amp', 'u', 'ur', 'n', 'dont', 'im', 'ive'}
        self.stop_words.update(twitter_stopwords)

    def clean_tweet(self, text):
        """Clean and preprocess tweet text"""
        if pd.isna(text):
            return ""

        # Convert to lowercase
        text = text.lower()

        # Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

        # Remove user mentions and hashtags (keep the text after #)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#', '', text)

        # Remove special characters but keep emoticons
        text = re.sub(r'[^\w\s:;=\)\(]', ' ', text)

        # Remove extra whitespaces
        text = ' '.join(text.split())

        return text

    def tokenize_and_lemmatize(self, text):
        """Tokenize and lemmatize text"""
        if not text:
            return ""

        tokens = word_tokenize(text)
        tokens = [self.lemmatizer.lemmatize(token.lower())
                  for token in tokens
                  if token.lower() not in self.stop_words and len(token) > 2]

        return ' '.join(tokens)

    def preprocess(self, text):
        """Complete preprocessing pipeline"""
        text = self.clean_tweet(text)
        text = self.tokenize_and_lemmatize(text)
        return text


class SentimentAnalyzer:
    """Main sentiment analysis class"""

    def __init__(self):
        self.preprocessor = TwitterPreprocessor()
        self.vader_analyzer = SentimentIntensityAnalyzer()
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )

        # Initialize models
        self.models = {
            'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
            'naive_bayes': MultinomialNB(),
            'svm': SVC(random_state=42, probability=True),
            'random_forest': RandomForestClassifier(random_state=42, n_estimators=100)
        }

        self.trained_models = {}
        self.model_scores = {}

    def textblob_sentiment(self, text):
        """TextBlob sentiment analysis"""
        try:
            blob = TextBlob(text)
            polarity = blob.sentiment.polarity

            if polarity > 0.1:
                return 'positive'
            elif polarity < -0.1:
                return 'negative'
            else:
                return 'neutral'
        except:
            return 'neutral'

    def vader_sentiment(self, text):
        """VADER sentiment analysis"""
        try:
            scores = self.vader_analyzer.polarity_scores(text)
            compound = scores['compound']

            if compound >= 0.05:
                return 'positive'
            elif compound <= -0.05:
                return 'negative'
            else:
                return 'neutral'
        except:
            return 'neutral'

    def prepare_data(self, df, text_column, label_column):
        """Prepare data for machine learning models"""
        print("Preprocessing text data...")

        # Create a copy to avoid modifying original
        data = df.copy()

        # Preprocess text
        data['processed_text'] = data[text_column].apply(self.preprocessor.preprocess)

        # Remove empty texts
        data = data[data['processed_text'].str.strip() != ''].reset_index(drop=True)

        print(f"Data shape after preprocessing: {data.shape}")

        # Vectorize text
        X = self.vectorizer.fit_transform(data['processed_text'])
        y = data[label_column]

        return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    def train_models(self, X_train, y_train):
        """Train all models with cross-validation"""
        print("\nTraining models...")

        for name, model in self.models.items():
            print(f"Training {name}...")

            # Cross-validation
            cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
            self.model_scores[name] = {
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }

            # Train on full training set
            model.fit(X_train, y_train)
            self.trained_models[name] = model

            print(f"  CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    def evaluate_models(self, X_test, y_test):
        """Evaluate all models"""
        print("\nModel Evaluation Results:")
        print("=" * 50)

        results = {}
        best_model = None
        best_score = 0

        for name, model in self.trained_models.items():
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)

            results[name] = {
                'accuracy': accuracy,
                'cv_score': self.model_scores[name]['cv_mean'],
                'classification_report': classification_report(y_test, y_pred),
                'confusion_matrix': confusion_matrix(y_test, y_pred),
                'predictions': y_pred
            }

            print(f"\n{name.upper()}:")
            print(f"  Test Accuracy: {accuracy:.4f}")
            print(f"  CV Score: {self.model_scores[name]['cv_mean']:.4f}")
            print("\n  Classification Report:")
            print(classification_report(y_test, y_pred))

            if accuracy > best_score:
                best_score = accuracy
                best_model = name

        print(f"\nBest Model: {best_model} (Accuracy: {best_score:.4f})")
        return results, best_model

    def predict_sentiment(self, text, method='ensemble'):
        """Predict sentiment using specified method"""
        if method == 'textblob':
            return self.textblob_sentiment(text)
        elif method == 'vader':
            return self.vader_sentiment(text)
        elif method in self.trained_models:
            processed_text = self.preprocessor.preprocess(text)
            if not processed_text.strip():
                return 'neutral'

            text_vector = self.vectorizer.transform([processed_text])
            return self.trained_models[method].predict(text_vector)[0]
        elif method == 'ensemble':
            # Ensemble prediction
            predictions = []

            # Rule-based methods
            predictions.append(self.textblob_sentiment(text))
            predictions.append(self.vader_sentiment(text))

            # ML method (using best performing model)
            if self.trained_models:
                processed_text = self.preprocessor.preprocess(text)
                if processed_text.strip():
                    text_vector = self.vectorizer.transform([processed_text])
                    ml_pred = self.trained_models['logistic_regression'].predict(text_vector)[0]
                    predictions.append(ml_pred)

            # Majority vote
            return max(set(predictions), key=predictions.count)
        else:
            return 'neutral'


class SentimentVisualizer:
    """Visualization class for sentiment analysis results"""

    def __init__(self):
        plt.style.use('seaborn-v0_8' if 'seaborn-v0_8' in plt.style.available else 'default')
        sns.set_palette("husl")

    def plot_sentiment_distribution(self, df, sentiment_column):
        """Plot sentiment distribution"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # Pie chart
        sentiment_counts = df[sentiment_column].value_counts()
        colors = ['#ff9999', '#66b3ff', '#99ff99']
        ax1.pie(sentiment_counts.values, labels=sentiment_counts.index,
                autopct='%1.1f%%', startangle=90, colors=colors)
        ax1.set_title('Sentiment Distribution', fontsize=14, fontweight='bold')

        # Bar plot
        sns.countplot(data=df, x=sentiment_column, ax=ax2, palette='viridis')
        ax2.set_title('Sentiment Counts', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Sentiment')
        ax2.set_ylabel('Count')

        # Add count labels on bars
        for i, v in enumerate(sentiment_counts.values):
            ax2.text(i, v + max(sentiment_counts.values) * 0.01, str(v),
                     ha='center', va='bottom', fontweight='bold')

        plt.tight_layout()
        plt.show()

    def create_wordcloud(self, df, sentiment, text_column):
        """Create word cloud for specific sentiment"""
        try:
            sentiment_text = ' '.join(df[df['sentiment'] == sentiment][text_column].astype(str))

            if len(sentiment_text.strip()) > 0:
                wordcloud = WordCloud(
                    width=800, height=400,
                    background_color='white',
                    colormap='viridis',
                    max_words=100
                ).generate(sentiment_text)

                plt.figure(figsize=(10, 5))
                plt.imshow(wordcloud, interpolation='bilinear')
                plt.title(f'Word Cloud - {sentiment.title()} Sentiment',
                          fontsize=16, fontweight='bold')
                plt.axis('off')
                plt.tight_layout()
                plt.show()
            else:
                print(f"No text found for {sentiment} sentiment")
        except Exception as e:
            print(f"Error creating wordcloud for {sentiment}: {e}")

    def plot_confusion_matrix(self, cm, labels, title="Confusion Matrix"):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=labels, yticklabels=labels,
                    cbar_kws={'shrink': 0.8})
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Predicted', fontweight='bold')
        plt.ylabel('Actual', fontweight='bold')
        plt.tight_layout()
        plt.show()

    def compare_methods(self, df, text_column, sample_size=1000):
        """Compare different sentiment analysis methods"""
        # Sample data for faster processing
        sample_df = df.sample(n=min(sample_size, len(df))).copy()

        analyzer = SentimentAnalyzer()

        print("Comparing sentiment analysis methods...")

        # Apply different methods
        sample_df['textblob_sentiment'] = sample_df[text_column].apply(analyzer.textblob_sentiment)
        sample_df['vader_sentiment'] = sample_df[text_column].apply(analyzer.vader_sentiment)

        # Create comparison plot
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        # TextBlob results
        textblob_counts = sample_df['textblob_sentiment'].value_counts()
        sns.countplot(data=sample_df, x='textblob_sentiment', ax=axes[0], palette='Set1')
        axes[0].set_title('TextBlob Sentiment Distribution', fontweight='bold')
        axes[0].set_xlabel('Sentiment')
        axes[0].set_ylabel('Count')

        # Add count labels
        for i, (label, count) in enumerate(textblob_counts.items()):
            axes[0].text(i, count + max(textblob_counts.values) * 0.01, str(count),
                         ha='center', va='bottom', fontweight='bold')

        # VADER results
        vader_counts = sample_df['vader_sentiment'].value_counts()
        sns.countplot(data=sample_df, x='vader_sentiment', ax=axes[1], palette='Set2')
        axes[1].set_title('VADER Sentiment Distribution', fontweight='bold')
        axes[1].set_xlabel('Sentiment')
        axes[1].set_ylabel('Count')

        # Add count labels
        for i, (label, count) in enumerate(vader_counts.items()):
            axes[1].text(i, count + max(vader_counts.values) * 0.01, str(count),
                         ha='center', va='bottom', fontweight='bold')

        plt.tight_layout()
        plt.show()

        return sample_df

    def plot_model_comparison(self, results):
        """Plot model comparison results"""
        models = list(results.keys())
        accuracies = [results[model]['accuracy'] for model in models]
        cv_scores = [results[model]['cv_score'] for model in models]

        x = np.arange(len(models))
        width = 0.35

        fig, ax = plt.subplots(figsize=(12, 6))

        bars1 = ax.bar(x - width / 2, accuracies, width, label='Test Accuracy', alpha=0.8)
        bars2 = ax.bar(x + width / 2, cv_scores, width, label='CV Score', alpha=0.8)

        ax.set_xlabel('Models', fontweight='bold')
        ax.set_ylabel('Accuracy Score', fontweight='bold')
        ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace('_', ' ').title() for m in models])
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Add value labels on bars
        def autolabel(rects):
            for rect in rects:
                height = rect.get_height()
                ax.annotate(f'{height:.3f}',
                            xy=(rect.get_x() + rect.get_width() / 2, height),
                            xytext=(0, 3),
                            textcoords="offset points",
                            ha='center', va='bottom', fontweight='bold')

        autolabel(bars1)
        autolabel(bars2)

        plt.tight_layout()
        plt.show()


class TwitterSentimentApp:
    """Main application class"""

    def __init__(self):
        self.analyzer = SentimentAnalyzer()
        self.visualizer = SentimentVisualizer()
        self.results = None
        self.best_model = None

    def create_sample_data(self, size=1000):
        """Create sample Twitter-like data for demonstration"""
        positive_tweets = [
            "I love this new phone! Amazing features and great battery life!",
            "Best movie ever! Highly recommend watching it.",
            "So excited about the weekend plans! Going to be awesome!",
            "Great service at this restaurant, will definitely come back!",
            "Beautiful sunset today, feeling grateful for this moment",
            "Just got promoted at work! Dreams do come true!",
            "This book is absolutely fantastic, couldn't put it down",
            "Amazing performance by the team tonight! So proud!",
            "Perfect weather for a picnic, loving this sunny day",
            "Incredible concert last night, the band was phenomenal!"
        ]

        negative_tweets = [
            "Terrible customer service, very disappointed with this company",
            "This product broke after just one day, waste of money",
            "Stuck in traffic for 2 hours, this is so frustrating",
            "Food was cold and tasteless, worst dining experience ever",
            "My flight got cancelled again, airline service is awful",
            "Device keeps crashing, totally unreliable software",
            "Waited 45 minutes for a table, terrible restaurant management",
            "This movie was boring and predictable, 2 hours wasted",
            "Rude staff and overpriced items, never shopping here again",
            "Package arrived damaged, poor packaging and handling"
        ]

        neutral_tweets = [
            "The weather is okay today, not too hot or cold",
            "Just finished reading the news, lots happening in the world",
            "Going to the store later to pick up some groceries",
            "Meeting scheduled for 3pm tomorrow, need to prepare",
            "The new update has some changes, still getting used to it",
            "Train arrived on time today, as expected on weekdays",
            "Coffee tastes the same as always, nothing special about it",
            "Took a walk in the park, saw some people jogging",
            "The presentation went as planned, covered all main points",
            "Standard procedure completed, everything according to protocol"
        ]

        # Create balanced dataset
        tweets_per_sentiment = size // 3

        tweets = []
        sentiments = []

        # Add positive tweets
        for i in range(tweets_per_sentiment):
            tweets.append(positive_tweets[i % len(positive_tweets)])
            sentiments.append('positive')

        # Add negative tweets
        for i in range(tweets_per_sentiment):
            tweets.append(negative_tweets[i % len(negative_tweets)])
            sentiments.append('negative')

        # Add neutral tweets
        for i in range(size - 2 * tweets_per_sentiment):
            tweets.append(neutral_tweets[i % len(neutral_tweets)])
            sentiments.append('neutral')

        # Create DataFrame and shuffle
        df = pd.DataFrame({'text': tweets, 'sentiment': sentiments})
        df = df.sample(frac=1).reset_index(drop=True)

        return df

    def load_sentiment140_data(self, filepath, sample_size=10000):
        """Load and prepare Sentiment140 dataset"""
        try:
            print(f"Loading Sentiment140 data from {filepath}...")
            columns = ['target', 'id', 'date', 'flag', 'user', 'text']
            df = pd.read_csv(filepath, encoding='latin-1', header=None, names=columns)

            # Sample data for faster processing
            if sample_size and sample_size < len(df):
                df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

            # Map target values to sentiment labels
            sentiment_mapping = {0: 'negative', 4: 'positive'}
            df['sentiment'] = df['target'].map(sentiment_mapping)

            # Remove rows with missing sentiment
            df = df.dropna(subset=['sentiment', 'text'])

            print(f"Loaded {len(df)} tweets")
            return df[['text', 'sentiment']]

        except FileNotFoundError:
            print(f"File {filepath} not found. Using sample data instead.")
            return self.create_sample_data(sample_size)
        except Exception as e:
            print(f"Error loading data: {e}. Using sample data instead.")
            return self.create_sample_data(sample_size)

    def run_complete_analysis(self, df):
        """Run complete sentiment analysis pipeline"""
        print("🚀 Starting Twitter Sentiment Analysis...")
        print("=" * 60)

        # 1. Data Overview
        print(f"\n📊 DATASET OVERVIEW")
        print(f"Dataset shape: {df.shape}")
        print(f"Sentiment distribution:")
        print(df['sentiment'].value_counts())
        print(f"Sample tweets:")
        for i, row in df.head(3).iterrows():
            print(f"  '{row['text'][:80]}...' -> {row['sentiment']}")

        # Visualize data distribution
        self.visualizer.plot_sentiment_distribution(df, 'sentiment')

        # 2. Rule-based Methods Comparison
        print(f"\n🔍 RULE-BASED METHODS COMPARISON")
        comparison_df = self.visualizer.compare_methods(df, 'text', sample_size=1000)

        # Calculate agreement between methods
        agreement = (comparison_df['textblob_sentiment'] == comparison_df['vader_sentiment']).mean()
        print(f"Agreement between TextBlob and VADER: {agreement:.1%}")

        # 3. Machine Learning Models
        print(f"\n🤖 MACHINE LEARNING MODELS")
        X_train, X_test, y_train, y_test = self.analyzer.prepare_data(df, 'text', 'sentiment')

        print(f"Training set size: {X_train.shape[0]}")
        print(f"Test set size: {X_test.shape[0]}")
        print(f"Feature dimensions: {X_train.shape[1]}")

        # Train models
        self.analyzer.train_models(X_train, y_train)

        # Evaluate models
        self.results, self.best_model = self.analyzer.evaluate_models(X_test, y_test)

        # Plot model comparison
        self.visualizer.plot_model_comparison(self.results)

        # Plot confusion matrix for best model
        best_result = self.results[self.best_model]
        labels = sorted(df['sentiment'].unique())
        self.visualizer.plot_confusion_matrix(
            best_result['confusion_matrix'],
            labels,
            f"Confusion Matrix - {self.best_model.replace('_', ' ').title()}"
        )

        # 4. Word Clouds
        print(f"\n☁️  GENERATING WORD CLOUDS")
        for sentiment in ['positive', 'negative', 'neutral']:
            if sentiment in df['sentiment'].values:
                print(f"Creating word cloud for {sentiment} sentiment...")
                self.visualizer.create_wordcloud(df, sentiment, 'text')

        # 5. Model Performance Summary
        print(f"\n📈 FINAL RESULTS SUMMARY")
        print("=" * 50)
        print(f"Best performing model: {self.best_model.replace('_', ' ').title()}")
        print(f"Best model accuracy: {self.results[self.best_model]['accuracy']:.4f}")

        print(f"\nAll model accuracies:")
        for model, result in self.results.items():
            print(f"  {model.replace('_', ' ').title():20}: {result['accuracy']:.4f}")

        return self.results

    def predict_single_tweet(self, tweet_text):
        """Predict sentiment for a single tweet using multiple methods"""
        methods = ['textblob', 'vader']

        # Add ML methods if models are trained
        if self.analyzer.trained_models:
            methods.extend(['logistic_regression', 'ensemble'])

        predictions = {}

        print(f"\n🔮 SENTIMENT PREDICTION")
        print(f"Tweet: '{tweet_text}'")
        print("-" * 50)

        for method in methods:
            try:
                pred = self.analyzer.predict_sentiment(tweet_text, method)
                predictions[method] = pred
                method_name = method.replace('_', ' ').title()
                print(f"{method_name:20}: {pred}")
            except Exception as e:
                predictions[method] = 'neutral'
                print(f"{method:20}: neutral (error: {e})")

        return predictions

    def interactive_prediction(self):
        """Interactive mode for predicting tweet sentiments"""
        print(f"\n🎯 INTERACTIVE PREDICTION MODE")
        print("Enter tweets to analyze (type 'quit' to exit):")
        print("-" * 50)

        while True:
            tweet = input("\nEnter tweet: ").strip()

            if tweet.lower() in ['quit', 'exit', 'q']:
                print("Goodbye! 👋")
                break

            if tweet:
                self.predict_single_tweet(tweet)
            else:
                print("Please enter a valid tweet.")

    def save_models(self, filepath_prefix="sentiment_model"):
        """Save trained models and vectorizer"""
        if self.analyzer.trained_models:
            model_path = f"{filepath_prefix}_models.pkl"
            vectorizer_path = f"{filepath_prefix}_vectorizer.pkl"

            joblib.dump(self.analyzer.trained_models, model_path)
            joblib.dump(self.analyzer.vectorizer, vectorizer_path)

            print(f"Models saved to {model_path}")
            print(f"Vectorizer saved to {vectorizer_path}")
        else:
            print("No trained models to save.")

    def load_models(self, filepath_prefix="sentiment_model"):
        """Load pre-trained models and vectorizer"""
        try:
            model_path = f"{filepath_prefix}_models.pkl"
            vectorizer_path = f"{filepath_prefix}_vectorizer.pkl"

            self.analyzer.trained_models = joblib.load(model_path)
            self.analyzer.vectorizer = joblib.load(vectorizer_path)

            print(f"Models loaded from {model_path}")
            print(f"Vectorizer loaded from {vectorizer_path}")
            return True
        except Exception as e:
            print(f"Error loading models: {e}")
            return False


def main():
    """Main function to run the sentiment analysis"""
    print("🐦 TWITTER SENTIMENT ANALYSIS TOOL")
    print("=" * 60)

    # Initialize the application
    app = TwitterSentimentApp()

    # Option to use real dataset or sample data
    print("\nDataset Options:")
    print("1. Use sample data (default)")
    print("2. Load Sentiment140 dataset")

    choice = input("Enter choice (1 or 2): ").strip()

    if choice == '2':
        # Try to load real dataset
        filepath = input("Enter path to sentiment140 dataset: ").strip()
        if not filepath:
            filepath = "sentiment140.csv"  # default filename

        df = app.load_sentiment140_data(filepath, sample_size=5000)
    else:
        # Use sample data
        print("Using sample data for demonstration...")
        df = app.create_sample_data(size=1500)

    # Run complete analysis
    results = app.run_complete_analysis(df)

    # Save models
    save_choice = input("\nSave trained models? (y/n): ").strip().lower()
    if save_choice == 'y':
        app.save_models()

    # Interactive prediction
    interactive_choice = input("\nEnter interactive prediction mode? (y/n): ").strip().lower()
    if interactive_choice == 'y':
        app.interactive_prediction()
    else:
        # Test with sample tweets
        print(f"\n🧪 TESTING WITH SAMPLE TWEETS")
        test_tweets = [
            "I love this new feature! It's amazing!",
            "This is the worst service I've ever experienced.",
            "The weather is fine today.",
            "Absolutely fantastic! Best purchase ever!",
            "I hate waiting in long lines.",
            "The meeting was scheduled for 3 PM."
        ]

        for tweet in test_tweets:
            app.predict_single_tweet(tweet)
            print()


if __name__ == "__main__":
    main()