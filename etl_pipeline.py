import pandas as pd
import sqlite3
import numpy as np
from transformers import pipeline
from datetime import datetime, timedelta
import re

df = pd.read_csv('labeled.csv').tail(3000)
df = df.rename(columns={'comment': 'text', 'toxic': 'label'})
df['label'] = df['label'].astype(int)
df['true_label'] = np.where(df['label'] == 1, 'TOXIC', 'NORMAL')

start_date = datetime.now() - timedelta(days=60)
df['date'] = [start_date + timedelta(days=np.random.randint(0, 60)) for _ in range(len(df))]

classifier = pipeline("text-classification", model="./toxic_rubert_finetuned", tokenizer="./toxic_rubert_finetuned", device=-1)
results = classifier(df['text'].tolist(), truncation=True, max_length=512)

df['pred_label'] = ['TOXIC' if res['label'] == 'LABEL_1' else 'NORMAL' for res in results]
df['pred_prob'] = [res['score'] for res in results]

df['text_len'] = df['text'].apply(len)
df['word_count'] = df['text'].apply(lambda x: len(str(x).split()))
df['uppercase_ratio'] = df['text'].apply(lambda x: len(re.findall(r'[A-ZА-Я]', str(x))) / (len(str(x)) + 1))
df['oov_proxy'] = df['text'].apply(lambda x: len(re.findall(r'[^a-zA-Zа-яА-Я0-9\s.,?!]', str(x))))

df['review_id'] = range(1, len(df) + 1)

reviews_table = df[['review_id', 'date', 'text', 'true_label']]
logs_table = df[['review_id', 'pred_label', 'pred_prob']]
quality_table = df[['review_id', 'text_len', 'word_count', 'uppercase_ratio', 'oov_proxy']]

conn = sqlite3.connect('nlp_advanced.db')
cursor = conn.cursor()

cursor.execute('''CREATE TABLE IF NOT EXISTS reviews (review_id INTEGER PRIMARY KEY, date TEXT, text TEXT, true_label TEXT)''')
cursor.execute('''CREATE TABLE IF NOT EXISTS predictions (review_id INTEGER PRIMARY KEY, pred_label TEXT, pred_prob REAL, FOREIGN KEY(review_id) REFERENCES reviews(review_id))''')
cursor.execute('''CREATE TABLE IF NOT EXISTS data_quality (review_id INTEGER PRIMARY KEY, text_len INTEGER, word_count INTEGER, uppercase_ratio REAL, oov_proxy INTEGER, FOREIGN KEY(review_id) REFERENCES reviews(review_id))''')

reviews_table.to_sql('reviews', conn, if_exists='replace', index=False)
logs_table.to_sql('predictions', conn, if_exists='replace', index=False)
quality_table.to_sql('data_quality', conn, if_exists='replace', index=False)

conn.close()