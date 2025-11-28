import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Load files
results = pd.read_csv('results.csv', parse_dates=['date'])
goalscorers = pd.read_csv('goalscorers.csv', parse_dates=['date'])
shootouts = pd.read_csv('shootouts.csv', parse_dates=['date'])
# Aperçu des données
print(results.head())
print("Results shape:", results.shape)
print("\n", goalscorers.head())
print("Goalscorers shape:", goalscorers.shape)
print("\n", shootouts.head())
print("Shootouts shape:", shootouts.shape)


# no need cause le fichier est déjà créé
# Créer un id unique par match
def make_match_id(df):
    return df['date'].dt.strftime('%Y-%m-%d') + "_" + df['home_team'] + "__vs__" + df['away_team']

results['match_id'] = make_match_id(results)
goalscorers['match_id'] = make_match_id(goalscorers)
shootouts['match_id'] = make_match_id(shootouts)

#Agréger les buts par match
goals_agg = goalscorers.groupby('match_id').agg(
    total_goals=('scorer','count'),
    penalties=('penalty', lambda x: x.fillna(False).sum()),
    own_goals=('own_goal', lambda x: x.fillna(False).sum()),
    scorers_list=('scorer', lambda x: ', '.join(x.dropna()))
).reset_index()

# Add les colonnes de goals à results (LEFT JOIN)
master = results.merge(goals_agg, on='match_id', how='left')

# add résults de shootouts (LEFT JOIN)

# garder seulement la colonne 'winner' et renommer
master = master.merge(shootouts[['match_id','winner']], on='match_id', how='left')
master = master.rename(columns={'winner':'winner_shootout'})

#colonnes supp
master['total_goals_match'] = master['home_score'] + master['away_score']

def get_winner(row):
    if row['home_score'] > row['away_score']:
        return 'home'
    elif row['home_score'] < row['away_score']:
        return 'away'
    else:
        return 'draw'

master['winner_result'] = master.apply(get_winner, axis=1)
master['home_win'] = (master['winner_result']=='home').astype(int)
master['away_win'] = (master['winner_result']=='away').astype(int)
master['draw'] = (master['winner_result']=='draw').astype(int)
master['year'] = master['date'].dt.year
master['month'] = master['date'].dt.month
master['decade'] = (master['year'] // 10) * 10


# # Export CSV final
# master.to_csv("fichier_global.csv", index = False) #NO NEED
# print("Master CSV créé :", "fichier_global.csv")
print("\n", master.head())
print("Shape du master CSV :", master.shape)

# -------------------------------
# WHO'S THE BEST TEAM OF ALL TIME?
# -------------------------------
print("\n" + "*"*50)
print("LES MEILLEURES EQUIPES DE TOUS LES TEMPS")
print("*"*50)

def calculate_team_rankings(df):
    # Calcul classement complet des teams
    all_teams = list(set(df['home_team'].unique()) | set(df['away_team'].unique()))
    rankings = []
    
    for team in all_teams:
        team_matches = df[(df['home_team'] == team) | (df['away_team'] == team)]
        
        if len(team_matches) < 50:  # Équipes avec au moins 50 matchs
            continue  
        wins = 0
        draws = 0
        losses = 0
        goals_for = 0
        goals_against = 0
        
        for _, match in team_matches.iterrows():
            if match['home_team'] == team:
                goals_for += match['home_score']
                goals_against += match['away_score']
                if match['home_score'] > match['away_score']:
                    wins += 1
                elif match['home_score'] == match['away_score']:
                    draws += 1
                else:
                    losses += 1
            else:
                goals_for += match['away_score']
                goals_against += match['home_score']
                if match['away_score'] > match['home_score']:
                    wins += 1
                elif match['away_score'] == match['home_score']:
                    draws += 1
                else:
                    losses += 1
        
        total_matches = wins + draws + losses
        win_rate = wins / total_matches
        points = wins * 3 + draws
        points_per_match = points / total_matches
        goal_difference = goals_for - goals_against
        
        rankings.append({
            'team': team,
            'matches': total_matches,
            'wins': wins,
            'draws': draws,
            'losses': losses,
            'win_rate': win_rate,
            'points_per_match': points_per_match,
            'goals_for': goals_for,
            'goals_against': goals_against,
            'goal_difference': goal_difference,
            'goals_per_match': goals_for / total_matches
        })   
    return pd.DataFrame(rankings)

# Calculer le classement
rankings = calculate_team_rankings(master)

# Afficher le top 10
print("\nTOP 10 EQUIPES DE TOUS LES TEMPS:")
top_teams = rankings.nlargest(10, 'points_per_match')[['team', 'points_per_match', 'win_rate', 'matches', 'goal_difference']]
print(top_teams.round(3))

# Graphique unique amélioré
plt.figure(figsize=(14, 8))
bars = plt.barh(top_teams['team'], top_teams['points_per_match'])
                # color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd',
                    #    '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf'])

# Ajouter les valeurs sur les barres
for i, bar in enumerate(bars):
    width = bar.get_width()
    plt.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
             f'{width:.3f}', ha='left', va='center', fontweight='bold')
    
plt.gca().invert_yaxis()
plt.xlabel('Points par Match', fontsize=12)
plt.ylabel('Équipes', fontsize=12)
plt.title('TOP 10 DES MEILLEURES ÉQUIPES DE FOOTBALL DE TOUS LES TEMPS\n(Classement par points par match)', 
          fontsize=14, fontweight='bold', pad=20)
plt.grid(axis='x', alpha=0.3)
plt.xlim(0, top_teams['points_per_match'].max() * 1.1)  # Marge pour le texte

# Ajouter des informations supplémentaires en légende
# plt.figtext(0.02, 0.02, f"Période analysée: {master['year'].min()}-{master['year'].max()}\nTotal matchs: {len(master):,}",
#             fontsize=9, style='italic')

plt.tight_layout()
plt.show()

# -------------------------------
# Distribution des buts par min
# -------------------------------
# Supp les buts sans minute
goals_min = master.dropna(subset=['total_goals'])

# Extract toutes les minutes depuis goalscorers
minutes = goalscorers['minute'].dropna()

print("\nLa période la plus fréquente pour les buts:", minutes.mode()[0],"e minute")
plt.figure(figsize=(12,5))
plt.hist(minutes, bins=range(0, 101), color='orange', edgecolor='black')  
plt.title("Distribution des buts par minute")
plt.xlabel("Minute du match")
plt.ylabel("Nombre de buts")

# -------------------------------
# Proportion des victoires à domicile vs extérieur
# -------------------------------
home_wins_count = master['home_win'].sum()
away_wins_count = master['away_win'].sum()

# create tableau
plt.figure(figsize=(6,6))
labels = ['Victoires à domicile', 'Victoires à l\'extérieur']
sizes = [home_wins_count, away_wins_count]
colors = ['lightblue', 'lightgreen']
explode = (0.1, 0)
plt.pie(sizes, explode=explode, labels=labels, colors=colors, autopct='%1.1f%%', shadow=True, startangle=140)
plt.title("Proportion des victoires à domicile vs extérieur")

# -------------------------------
# volume de match/tournoie par décade 
# -------------------------------
top_tournois = master['tournament'].value_counts().head(6).index
df_top = master[master['tournament'].isin(top_tournois)]

# Grouper par décennie et tournoi
pivot_decade = df_top.groupby(['decade', 'tournament']).size().unstack(fill_value=0)

# Tracer
pivot_decade.plot(kind='bar', stacked=True, figsize=(12,6))
plt.title("Volume de matchs par décennie et tournoi (Top 6 tournois)")
plt.xlabel("Décennie")
plt.ylabel("Nombre de matchs")
plt.legend(title="Tournoi", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()


# -------------------------------
# Évolution des buts moyens par match par décennie et par type de tournoi
# -------------------------------
# Calculer la moyenne des buts/match selon la décennie et le tournoi
# Sélectionner les 6 tournois les + fréquents
top_tournaments = master['tournament'].value_counts().head(6).index

# Calculer les buts moyens par décennie et par tournoi
decade_goals = (
    master.groupby(['decade', 'tournament'])
    .agg(
        total_goals=('total_goals_match', 'sum'),
        total_matches=('match_id', 'count')
    )
    .reset_index()
)
decade_goals['avg_goals_per_match'] = (
    decade_goals['total_goals'] / decade_goals['total_matches']
)

# Filtrer uniquement les tournois les plus fréquents
filtered = decade_goals[decade_goals['tournament'].isin(top_tournaments)]

# Visualisation
plt.figure(figsize=(12,6))
for tournament in top_tournaments:
    subset = filtered[filtered['tournament'] == tournament]
    plt.plot(subset['decade'], subset['avg_goals_per_match'], marker='o', label=tournament)

plt.title("Évolution des buts moyens par match par décennie et par tournoi")
plt.xlabel("Décennie")
plt.ylabel("Buts moyens par match")
plt.legend(title="Tournoi")
plt.grid(axis='y', alpha=0.3)


plt.show()
print("\nVisualisation 1: Distribution des buts par minute \nVisualisation 2: Proportion des victoires à domicile vs extérieur. \nVisualisation 3: Volume des matchs et tournois par décennies \nVisualisation 4: Évolution des buts moyens par match/tournoi par décennie.")

# -------------------------------
# PAYS HÔTES (sans participation)
# -------------------------------
print("\n" + "*"*50)
print("PAYS HÔTES SANS PARTICIPATION")
print("*"*50)
def find_host_neutre(df):
    host_neutre = df[df['neutral'] == True]
    host_countries = host_neutre['country'].value_counts().head(10)
    return host_countries

host_neutre = find_host_neutre(master)
print(f" TOP 10 PAYS HÔTES n'ayant pas participés aux tournoies:")
for country, count in host_neutre.items():
    print(f"{country}: {count} matchs")


print("\n" + "*"*50)
print("DOMINATION PAR ÉPOQUES DEPUIS 1950")
print("*"*50)
def analyze_eras(df):
    # Analyse domination par décennies
    df['decade'] = (df['year'] // 10) * 10
    decades = sorted(df['decade'].unique())
    
    era_dominance = {}
    
    for decade in decades:
        if decade < 1950:  
            continue  
        decade_master = df[df['decade'] == decade]
        decade_rankings = calculate_team_rankings(decade_master)

        if len(decade_rankings) > 0:
            top_team = decade_rankings.nlargest(1, 'points_per_match').iloc[0]
            era_dominance[decade] = {
                'top_team': top_team['team'],
                'win_rate': top_team['win_rate'],
                'points_per_match': top_team['points_per_match']
            }
    
    return era_dominance

era_results = analyze_eras(master)
print(" EQUIPES DOMINANTES PAR DECENNIE:")
for decade, info in era_results.items():
    print(f"{decade}s: {info['top_team']} (Win Rate: {info['win_rate']:.3f}, Pts/Match: {info['points_per_match']:.3f})")


print("\n" + "*"*50)
print("ANALYSE GEOPOLITIQUE")
print("*"*50)
# Évolution du nombre de pays
countries_by_year = master.groupby('year').agg({
    'home_team': 'nunique',
    'away_team': 'nunique'
}).max(axis=1)

print(f" EVOLUTION DU NOMBRE DE PAYS:")
print(f"Année avec le plus de pays participants: {countries_by_year.idxmax()} ({countries_by_year.max()} pays)")

# Paires d'équipes qui jouent le plus ensemble
def find_frequent_game(df, top_n=10):
    pairings = []
    for _, match in df.iterrows():
        pair = tuple(sorted([match['home_team'], match['away_team']]))
        pairings.append(pair)
    
    pairing_counts = pd.Series(pairings).value_counts().head(top_n)
    return pairing_counts

frequent_pairings = find_frequent_game(master)
print(f" PAIRES D'EQUIPES LES PLUS FREQUENTES:")
for pair, count in frequent_pairings.items():
    print(f"{pair[0]} vs {pair[1]}: {count} matchs")


# -------------------------------
# Carte choropleth (victoires par pays)
# -------------------------------
# Performance par pays et ville
country_performance = master.groupby('country').agg({
    'home_win': ['count', 'mean'],
    'total_goals_match': 'mean'
}).round(3)

country_performance.columns = ['nb_matchs', 'home_win_rate', 'avg_goals']
country_performance = country_performance[country_performance['nb_matchs'] > 50].sort_values('home_win_rate', ascending=False)
print(" Pays avec le meilleur taux de victoire à domicile:")
print(country_performance.head(10))

# Carte choropleth
fig = px.choropleth(country_performance.reset_index(), 
                    locations="country",
                    locationmode="country names",
                    color="home_win_rate",
                    hover_data=['nb_matchs', 'avg_goals'],
                    color_continuous_scale="RdYlGn",
                    title="Taux de victoire à domicile par pays")
fig.show()