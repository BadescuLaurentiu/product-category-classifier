import pickle

with open("models/product_classifier.pkl", "rb") as f:
    vectorizer, model = pickle.load(f)

while True:
    title = input("Introdu titlul produsului (sau 'exit' pentru a ieși): ")
    if title.lower() == 'exit':
        break
    title_vec = vectorizer.transform([title])
    prediction = model.predict(title_vec)[0]
    print(f"📦 Categoria prezisă: {prediction}")
