# train_model.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import os

print("=== CRÉATION DU MODÈLE DE PRÉDICTION ===")

# Vérifier que le fichier existe
if not os.path.exists("fichier_global.csv"):
    print("❌ ERREUR: fichier_global.csv introuvable")
    exit(1)

print("✅ Chargement des données...")
data = pd.read_csv("fichier_global.csv", parse_dates=['date'])

def prepare_training_data(df):
    """Préparer les données pour l'entraînement du modèle"""
    print("Préparation des features...")
    
    features = []
    targets = []
    
    # Utiliser les données récentes (depuis 2000) pour de meilleures prédictions
    df_recent = df[df['year'] >= 2000].copy()
    
    for idx, match in df_recent.iterrows():
        home_team = match['home_team']
        away_team = match['away_team']
        date = match['date']
        
        # Statistiques des 5 derniers matchs - équipe domicile
        home_matches = df_recent[
            ((df_recent['home_team'] == home_team) | (df_recent['away_team'] == home_team)) & 
            (df_recent['date'] < date)
        ].tail(5)
        
        if len(home_matches) == 0:
            continue
            
        home_goals_for = 0
        home_goals_against = 0
        home_wins = 0
        
        for _, hm in home_matches.iterrows():
            if hm['home_team'] == home_team:
                home_goals_for += hm['home_score']
                home_goals_against += hm['away_score']
                if hm['home_score'] > hm['away_score']:
                    home_wins += 1
            else:
                home_goals_for += hm['away_score']
                home_goals_against += hm['home_score']
                if hm['away_score'] > hm['home_score']:
                    home_wins += 1
        
        home_avg_goals_for = home_goals_for / len(home_matches)
        home_avg_goals_against = home_goals_against / len(home_matches)
        home_win_rate = home_wins / len(home_matches)
        
        # Statistiques des 5 derniers matchs - équipe extérieur
        away_matches = df_recent[
            ((df_recent['home_team'] == away_team) | (df_recent['away_team'] == away_team)) & 
            (df_recent['date'] < date)
        ].tail(5)
        
        if len(away_matches) == 0:
            continue
            
        away_goals_for = 0
        away_goals_against = 0
        away_wins = 0
        
        for _, am in away_matches.iterrows():
            if am['home_team'] == away_team:
                away_goals_for += am['home_score']
                away_goals_against += am['away_score']
                if am['home_score'] > am['away_score']:
                    away_wins += 1
            else:
                away_goals_for += am['away_score']
                away_goals_against += am['home_score']
                if am['away_score'] > am['home_score']:
                    away_wins += 1
        
        away_avg_goals_for = away_goals_for / len(away_matches)
        away_avg_goals_against = away_goals_against / len(away_matches)
        away_win_rate = away_wins / len(away_matches)
        
        # Feature vector (mêmes features que dans app.py)
        feature_vector = [
            home_avg_goals_for,
            home_avg_goals_against,
            home_win_rate,
            away_avg_goals_for,
            away_avg_goals_against,
            away_win_rate
        ]
        
        features.append(feature_vector)
        targets.append(match['winner_result'])
    
    return np.array(features), np.array(targets)

# Préparer les données d'entraînement
X, y = prepare_training_data(data)

print(f"✅ Données préparées: {X.shape[0]} échantillons")

# if len(X) == 0:
#     print("❌ Aucune donnée valide. Création de données de démonstration...")
#     # Données de démonstration
#     X = np.array([
#         [2.1, 0.8, 0.7, 1.2, 1.5, 0.4],  # home fort
#         [1.2, 1.8, 0.3, 2.2, 0.9, 0.8],  # away fort
#         [1.6, 1.4, 0.5, 1.5, 1.6, 0.5],  # équilibré
#         [2.3, 1.1, 0.8, 1.0, 2.0, 0.2],  # home très fort
#         [1.0, 2.2, 0.2, 2.5, 0.8, 0.9],  # away très fort
#     ] * 1000)  # Multiplier pour avoir plus de données
    
#     y = np.array(['home', 'away', 'draw', 'home', 'away'] * 1000)

# print(f"Dataset final: {X.shape}")


# Diviser en train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("🎯 Entraînement du modèle Random Forest...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

model.fit(X_train, y_train)

# Évaluation
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print(f"✅ Modèle entraîné!")
print(f"   - Accuracy entraînement: {train_score:.3f}")
print(f"   - Accuracy test: {test_score:.3f}")

# Sauvegarder le modèle
model_path = "model_pred_winner.pkl"
joblib.dump(model, model_path)
print(f"💾 Modèle sauvegardé: {model_path}")

# Test de prédiction
print("\n🧪 Test de prédiction:")
test_samples = np.array([
    [2.0, 1.0, 0.7, 1.2, 1.5, 0.4],  # home devrait gagner
    [1.2, 1.8, 0.3, 2.0, 1.0, 0.7],  # away devrait gagner
    [1.5, 1.5, 0.5, 1.5, 1.5, 0.5],  # match nul probable
])

predictions = model.predict(test_samples)
probabilities = model.predict_proba(test_samples)

for i, (pred, prob) in enumerate(zip(predictions, probabilities)):
    print(f"Match {i+1}: {pred} - Probas: {dict(zip(model.classes_, np.round(prob, 3)))}")

print("\n🎉 MODÈLE CRÉÉ AVEC SUCCÈS! Vous pouvez maintenant lancer l'application.")
