import streamlit as st
import pandas as pd
import joblib
from datetime import datetime, timedelta

# Charger le modèle
model = joblib.load("model_pred_winner.pkl")

# Charger le dataset pour récupérer les noms d'équipes et calculer les stats

data = pd.read_csv("fichier_global.csv")
teams = sorted(list(set(data['home_team'].unique()) | set(data['away_team'].unique())))

# Fonction pour calculer les statistiques récentes d'une équipe
def get_team_stats(team_name, data, last_n_matches=5):
    # Filtrer les matches de l'équipe (à domicile ou à l'extérieur)
    home_matches = data[data['home_team'] == team_name].tail(last_n_matches)
    away_matches = data[data['away_team'] == team_name].tail(last_n_matches)
    
    # Combiner tous les matches récents
    all_matches = pd.concat([home_matches, away_matches]).tail(last_n_matches)
    
    if len(all_matches) == 0:
        return 0, 0, 0
    
    # Calculer les statistiques
    goals_for = 0
    goals_against = 0
    wins = 0
    
    for _, match in all_matches.iterrows():
        if match['home_team'] == team_name:
            goals_for += match['home_score']
            goals_against += match['away_score']
            if match['home_score'] > match['away_score']:
                wins += 1
        else:
            goals_for += match['away_score']
            goals_against += match['home_score']
            if match['away_score'] > match['home_score']:
                wins += 1
    
    avg_goals_for = goals_for / len(all_matches)
    avg_goals_against = goals_against / len(all_matches)
    win_rate = wins / len(all_matches)
    
    return avg_goals_for, avg_goals_against, win_rate

st.set_page_config(page_title="Prédiction de Matchs Internationaux", layout="centered")

st.image('image.png')
st.title("⚽ Prédiction de Résultat de Match")
st.markdown("Ce modèle prédit le **résultat probable d'un match international** (victoire, nul, défaite).")

# Sélecteurs d'équipes
home_team = st.selectbox("Équipe à domicile", teams, index=teams.index("France") if "France" in teams else 0)
away_team = st.selectbox("Équipe à l'extérieur", teams, index=teams.index("Brazil") if "Brazil" in teams else 1)

# Input type de tournoi
tournois = st.text_input("Tournoi (ex: Friendly, World Cup, etc.)", "Friendly")

# Bouton prédiction
if st.button("Prédire le résultat"):
    if home_team == away_team:
        st.error("Veuillez sélectionner deux équipes différentes.")
    else:
        # Calculer les statistiques réelles des équipes
        home_avg_for, home_avg_against, home_win_rate = get_team_stats(home_team, data)
        away_avg_for, away_avg_against, away_win_rate = get_team_stats(away_team, data)
        
        # Créer le DataFrame avec les vraies features
        X_new = pd.DataFrame({
            'home_avg_goals_for_last5': [home_avg_for],
            'home_avg_goals_against_last5': [home_avg_against],
            'home_win_rate_last5': [home_win_rate],
            'away_avg_goals_for_last5': [away_avg_for],
            'away_avg_goals_against_last5': [away_avg_against],
            'away_win_rate_last5': [away_win_rate],
        })
        
        
        # Prédiction
        pred = model.predict(X_new)[0]
        probs = model.predict_proba(X_new)[0]
        
        st.subheader("🧠 Résultat prédit :")
        if pred == "home":
            st.success(f"Victoire probable de {home_team}")
        elif pred == "away":
            st.success(f"Victoire probable de {away_team}")
        else:
            st.info("Match nul probable")
        
        # Afficher les probabilités
        st.write("### Probabilités :")
        prob_dict = {
            f"Victoire {home_team} (domicile)": f"{round(probs[0]*100, 2)}%",
            "Match nul": f"{round(probs[1]*100, 2)}%", 
            f"Victoire {away_team} (extérieur)": f"{round(probs[2]*100, 2)}%"
        }
        
        # Afficher les probabilités sous forme de barres
        for outcome, prob in prob_dict.items():
            st.write(f"**{outcome}** : {prob}")
        
        # Afficher aussi les statistiques utilisées
        st.write("### Statistiques utilisées pour la prédiction :")
        st.write(f"**{home_team}** (domicile):")
        st.write(f"- Moyenne de buts marqués: {home_avg_for:.2f}")
        st.write(f"- Moyenne de buts encaissés: {home_avg_against:.2f}")
        st.write(f"- Taux de victoire: {home_win_rate:.2%}")
        
        st.write(f"**{away_team}** (extérieur):")
        st.write(f"- Moyenne de buts marqués: {away_avg_for:.2f}")
        st.write(f"- Moyenne de buts encaissés: {away_avg_against:.2f}")
        st.write(f"- Taux de victoire: {away_win_rate:.2%}")
        