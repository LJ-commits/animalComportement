import librosa
import numpy as np
from pathlib import Path
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def analyze_meow_audio(file_path):
    """Charge un fichier audio, le traite et extrait des caractéristiques."""
    try:
        # 1. Charger le fichier audio
        audio_data, sr = librosa.load(file_path, sr=None)

        # 2. Extraire des caractéristiques (MFCC)
        mfccs = librosa.feature.mfcc(y=audio_data, sr=sr, n_mfcc=40)

        # 3. Calculer la moyenne pour obtenir un vecteur unique
        feature_vector = np.mean(mfccs.T, axis=0)

        # Affichage des résultats pour vérification
        print(f"Fichier chargé avec succès. Taux d'échantillonnage (sr): {sr} Hz")
        print(f"Forme du vecteur de caractéristiques (taille de l'empreinte sonore): {feature_vector.shape}")

        return feature_vector

    except Exception as e:
        print(f"Erreur lors du traitement audio : {e}")
        return None


# --- Partie test ---
if __name__ == "__main__":

    # ⚠️ 1. DÉFINITION DE LA VARIABLE MANQUANTE
    base_dir = Path(__file__).parent  # Chemin du dossier où se trouve le script
    test_file_path = base_dir / "son animal" / "chat" / "ANMLCat_Miaulement chat 2 (ID 1890)_LS.wav"

    # Analyse du son réel, le résultat est stocké dans 'result'
    result = analyze_meow_audio(str(test_file_path))

    if result is not None:
        # Afficher le vecteur pour confirmation
        print("\nRésultat du vecteur de caractéristiques :")
        print(result)

        # --- ÉTAPE A : Préparation des données (simulées) ---
        X = np.random.rand(10, 40)
        y = np.array([0, 1, 0, 0, 1, 1, 0, 1, 0, 1])
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

        # --- ÉTAPE B : Entraînement du Modèle ---
        print("\nEntraînement du modèle...")
        model = SVC(kernel='linear')
        model.fit(X_train, y_train)
        print("Entraînement terminé.")

        # --- ÉTAPE C : Utilisation (Prédiction) avec le VECTEUR RÉEL 'result' ---

        # Assurez-vous d'avoir la bonne forme (1, 40) pour la prédiction
        new_meow_vector = result.reshape(1, -1)

        prediction = model.predict(new_meow_vector)

        print("\n--- TEST DE PRÉDICTION RÉEL ---")
        if prediction[0] == 0:
            print("Prédiction : Faim (Attention, modèle entraîné sur données aléatoires)")
        else:
            print("Prédiction : Colère/Détresse (Attention, modèle entraîné sur données aléatoires)")

    else:
        print("Vérifiez que le fichier existe et que son chemin est correct.")
