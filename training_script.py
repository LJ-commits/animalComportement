import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib  # Pour sauvegarder le modèle

# Remarque : La fonction analyze_meow_audio devrait être importée ou copiée ici.

# --- SIMULATION DES DONNÉES ---
# ATTENTION: Remplacer ces données simulées par des données réelles de miaulements analysés !
# Pour l'instant, on suppose que vous avez analysé 10 miaulements.

# On génère des données aléatoires de 40 caractéristiques (comme votre résultat)
# En réalité, chaque ligne serait le résultat de analyze_meow_audio('fichierX.wav')
X = np.random.rand(10, 40)  # 10 échantillons, 40 caractéristiques

# Les étiquettes (Labels) correspondent à nos 10 échantillons :
# 0 = Faim, 1 = Colère/Détresse
y = np.array([0, 1, 0, 0, 1, 1, 0, 1, 0, 1])

# --- ÉTAPE 1 : Préparation des données ---
# On divise les données pour entraîner le modèle et le tester
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# --- ÉTAPE 2 : Entraînement du Modèle ---
print("Entraînement du modèle...")
model = SVC(kernel='linear')  # Support Vector Classifier, bon pour petites données
model.fit(X_train, y_train)
print("Entraînement terminé.")

# --- ÉTAPE 3 : Évaluation (Test) ---
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Précision du modèle sur les données de test : {accuracy * 100:.2f}%")

# --- ÉTAPE 4 : Sauvegarde du Modèle ---
# Le modèle est prêt ! On le sauvegarde pour l'utiliser dans l'application web.
model_filename = 'cat_meow_model.pkl'
joblib.dump(model, model_filename)
print(f"Modèle sauvegardé sous : {model_filename}")

# --- ÉTAPE 5 : Utilisation (Prédiction) ---
# On utilise votre vecteur de miaulement réussi pour tester la prédiction !
# REMPLACER CES VALEURS par VOTRE résultat réel (l'output de votre audio_analyzer.py)
new_meow_vector = np.array([-374.5288, 117.95703, -3.6699984, -22.721046, -53.245003,  # 5 valeurs
                            # ... ajoutez 35 autres valeurs ici, pour les 40 au total ...
                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

# Assurez-vous que la forme est (1, 40) pour la prédiction
new_meow_vector = new_meow_vector.reshape(1, -1)

prediction = model.predict(new_meow_vector)
print("\n--- TEST DE PRÉDICTION ---")
if prediction[0] == 0:
    print("Prédiction : Faim (Faux si vous utilisez mes données simulées !)")
else:
    print("Prédiction : Colère/Détresse (Faux si vous utilisez mes données simulées !)")
