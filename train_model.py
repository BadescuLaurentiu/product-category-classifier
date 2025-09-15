from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
import pandas as pd
import pickle
import os

# 1. Încarcă datele
df = pd.read_csv("products.csv")
df.columns = df.columns.str.strip()  # elimină spațiile din numele coloanelor
df.dropna(subset=['Product Title', 'Category Label'], inplace=True)

# 2. Pregătește datele
X = df['Product Title']
y = df['Category Label'].str.lower().str.strip()

# 3. Vectorizează titlurile
vectorizer = TfidfVectorizer()
X_vec = vectorizer.fit_transform(X)

# 4. Antrenează modelul
model = LinearSVC()
model.fit(X_vec, y)

# 5. Creează folderul și salvează modelul
os.makedirs("models", exist_ok=True)
with open("models/product_classifier.pkl", "wb") as f:
    pickle.dump((vectorizer, model), f)

print("✅ Modelul a fost salvat cu succes.")
