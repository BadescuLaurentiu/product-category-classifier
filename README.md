# Clasificator automat de produse

Acest proiect prezice categoria unui produs pe baza titlului său, folosind învățare automată.

## Structura proiectului
- `data/`: conține fișierul `products.csv`
- `notebooks/`: analiza și dezvoltarea modelului
- `scripts/`: scripturi pentru antrenare și testare
- `models/`: modelul salvat (.pkl)

## Cum rulezi proiectul
1. Instalează dependințele:
pip install -r requirements.txt
2. Rulează antrenarea:
python scripts/train_model.py
3. Testează interactiv:
python scripts/predict_category.py
## Exemple de test
- `iphone 7 32gb gold` → Mobile Phones
- `bosch serie 4 kgv39vl31g` → Fridge Freezers

requirements.txt
pandas
scikit-learn
matplotlib
seaborn



requirements.txt
pandas
scikit-learn
matplotlib
seaborn

