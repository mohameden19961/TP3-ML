import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Lecture et traitement des données
df = pd.read_excel("points.xlsx")
X = np.array(df)
n, p = X.shape
m = 3
G = np.mean(X,axis=0)
centres = np.zeros((m,p))

for k in range(m):
    centres[k,:] = G + np.random.randn(1,p)








# Viualisation du nuage des points au début
color_classe = ['g','r','b','y','c']
fig, ax = plt.subplots()
ax.scatter(X[:,0], X[:,1], color = 'y')
for k in range(m):
    ax.annotate('G'+str(k+1), (centres[k,0], centres[k,1]), fontsize=20, c='k')
plt.show()

# Apprentissage 
Y = np.zeros(n).reshape(n,1)
Inertie_totale = np.sum([np.power(X[i,:]-G,2) for i in range(n)])/n
print("Inertie totale : ",Inertie_totale)
new_I_intra = Inertie_totale
amelioration = True  
#while amelioration :
    # Création d'une partition 
    # Calcul des centres de gravités
    # Calcul de l'inertie intra-classes
    # Viualisation du nuage des points
