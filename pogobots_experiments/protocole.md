A répéter 10 fois pour chaque valeur de D:


Expes sur anneau/hexa de 19 robots
- upload v3/main sur tout le swarm, avec les paramètres souhaités, DEBUG = 2
- connecter 3 robots en serial et enregistrer les données dans un csv : make connect TTY=/dev/ttyUSBx > data/varying_diffusivity/csv/nom_du_fichier.csv (prendre modèle sur les expes déjà réalisées)
- dans le csv il faut faire attention: la 1ère ligne doit être robot_id,concentration,timestep,effective_msg
(- lancer python3 plot_D_stripplots.py)


Expes sur essaims qui bougent
- upload v3/main sur tout le swarm, avec les paramètres souhaités, DEBUG = 2
- connecter une sonde à placer à l'extérieur de l'arène, et y upload le code data/varying_diffusivity/main
- enregistrer les données de la sonde dans un csv : make connect TTY=/dev/ttyUSBx > data/varying_diffusivity/csv/nom_du_fichier.csv (prendre modèle sur les expes déjà réalisées)
- dans le csv il faut faire attention: la 1ère ligne doit être robot_id,concentration,timestep

