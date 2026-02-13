import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Lecture et traitement des données
df = pd.read_excel("points.xlsx")
X = np.array(df)
n, p = X.shape
m = 3
G = np.mean(X, axis=0)
centres = np.zeros((m, p))
for k in range(m):
    centres[k, :] = G + np.random.randn(1, p)

# Visualisation du nuage des points au début
color_classe = ['g', 'r', 'b', 'y', 'c']
fig, ax = plt.subplots()
ax.scatter(X[:, 0], X[:, 1], color='y')
for k in range(m):
    ax.annotate('G'+str(k+1), (centres[k, 0], centres[k, 1]), fontsize=20, c='k')
plt.show()

# Apprentissage 
Y = np.zeros(n).reshape(n, 1)
Inertie_totale = np.sum([np.power(X[i, :] - G, 2) for i in range(n)]) / n
print("Inertie totale : ", Inertie_totale)

new_I_intra = Inertie_totale
amelioration = True

while amelioration:
    # Création d'une partition 
    for i in range(n):
        # Remplissage : distance entre le point i et le centre k
        dists = [np.linalg.norm(X[i, :] - centres[k, :]) for k in range(m)]
        # Remplissage : index du centre le plus proche
        Y[i] = np.argmin(dists)

    # Calcul des centres de gravités
    # Remplissage : concaténation sur l'axe des colonnes
    XY = np.concatenate((X, Y), axis=1)
    for k in range(m):
        Selection = XY[np.where(XY[:, p] == k)]
        Groupe_k = Selection[:, 0:p]
        if Groupe_k.shape[0] > 0:
            # Remplissage : moyenne des points du groupe k
            centres[k, :] = np.mean(Groupe_k, axis=0)

    # Calcul de l'inertie intra-classes
    old_I_intra = new_I_intra
    
    # Remplissage : calcul de la somme des carrés des distances (SSE)
    somme_intra = 0
    for i in range(n):
        # On récupère l'indice de classe (en gérant le format de Y)
        k_indice = int(Y[i, 0])
        somme_intra += np.sum(np.power(X[i, :] - centres[k_indice, :], 2))
    
    new_I_intra = somme_intra / n
    print("Nouvelle inertie intra : ", new_I_intra)
    
    # Condition d'arrêt
    amelioration = (old_I_intra > new_I_intra)
    
    # Visualisation du nuage des points
    fig, ax = plt.subplots()
    for k in range(m):
    
        points_k = X[np.where(Y == k)[0]]
        ax.scatter(points_k[:, 0], points_k[:, 1], color=color_classe[k])
        ax.scatter(centres[k, 0], centres[k, 1], color='k', marker='x', s=100)
    plt.title(f"Inertie Intra: {new_I_intra:.4f}")
    plt.show()

print("Partition finale terminée.")