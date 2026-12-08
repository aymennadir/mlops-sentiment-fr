# Application mobile (React Native + Expo)

Une application Android / iOS qui envoie un avis de film à l'API du projet et affiche le
verdict du modèle : positif ou négatif, avec sa confiance.

| Écran | Ce qu'il fait |
|---|---|
| **Analyser** | Saisir un avis (ou choisir un exemple), l'envoyer à `POST /predict`, voir le verdict : sentiment, confiance, jauge négatif → positif, temps de réponse, version du modèle |
| **Historique** | Les 50 dernières analyses, gardées sur le téléphone. Toucher une analyse pour la réutiliser |
| **Réglages** | L'adresse de l'API, et un test de connexion (`GET /health` : version servie, F1 sur le test) |

En haut de l'écran, une pastille indique si l'API est en ligne et quelle version du modèle
elle sert. Le thème clair ou sombre suit celui du téléphone.

## Lancer l'application

**Prérequis :** Node.js 20 ou plus, et l'application **Expo Go** sur le téléphone
(Play Store ou App Store).

```powershell
# 1. Sur l'ordinateur : la plateforme Docker (l'API écoute sur le port 8000)
docker compose up -d

# 2. L'adresse de l'ordinateur sur le Wi-Fi : noter l'« Adresse IPv4 »
ipconfig

# 3. Installer et lancer l'application
cd mobile
npm install
copy .env.example .env      # puis y mettre http://ADRESSE-IPV4:8000
npx expo start
```

Scanner le QR code avec Expo Go (Android) ou l'appareil photo (iOS). Le téléphone et
l'ordinateur doivent être sur le **même Wi-Fi**.

Sans fichier `.env`, l'application demande l'adresse dans l'écran **Réglages**. L'adresse
saisie là est gardée sur le téléphone et reste prioritaire sur `.env`.

**Le téléphone ne joint pas l'API ?** Le pare-feu de Windows bloque souvent les connexions
entrantes. Pour autoriser le port 8000 sur le réseau privé (PowerShell **administrateur**) :

```powershell
New-NetFirewallRule -DisplayName "API sentiment (8000)" -Direction Inbound -Protocol TCP -LocalPort 8000 -Profile Private -Action Allow
```

Le bouton **Tester** de l'écran Réglages permet de vérifier la connexion.

## Organisation du code

| Fichier | Rôle |
|---|---|
| `App.tsx` | Barre du haut (état de l'API), onglets, état partagé (adresse, historique, verdict) |
| `src/api.ts` | Appels à `/health` et `/predict`, avec délai maximal et messages d'erreur clairs |
| `src/storage.ts` | Adresse de l'API et historique, gardés sur le téléphone (AsyncStorage) |
| `src/verdict.ts` | Mise en mots du verdict : pourcentages, phrase de confiance, format français |
| `src/theme.ts` | Couleurs claires et sombres, reprises de l'interface web de l'API |
| `src/screens/` | Les trois écrans |
| `src/components/` | La carte du verdict et la pastille d'état |

## Choix et limites

- **Aucune adresse en dur** : l'adresse de l'API vient de `EXPO_PUBLIC_API_URL` (fichier
  `.env`, jamais committé) ou de l'écran Réglages.
- **Aucune modification de l'API** : une application native n'est pas soumise au CORS des
  navigateurs. La version web (`npx expo start --web`) ne peut donc pas appeler l'API sans
  configuration supplémentaire ; elle sert seulement à voir l'interface.
- **Le modèle ne connaît que deux classes** : le milieu de la jauge (« Incertain ») veut
  dire que le modèle hésite, pas que l'avis est neutre.
- **HTTP non chiffré** : convient pour un réseau local en développement avec Expo Go. Pour
  publier l'application (APK ou App Store), il faudrait servir l'API en HTTPS.

## Vérifier le code

```powershell
npx tsc --noEmit     # vérification des types TypeScript
npx expo-doctor      # cohérence des dépendances avec le SDK Expo
```
