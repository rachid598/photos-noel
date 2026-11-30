# Distribution, signature numérique et notarisation

Les versions publiées sur GitHub Releases sont compilées par GitHub Actions,
chacune sur un runner de sa plateforme : `windows-latest` pour Windows x64,
`macos-latest` (arm64) pour Apple Silicon et `macos-15-intel` pour Intel. Chaque binaire
est vérifié par un auto-test (`--self-test`) avant publication, et un fichier
`SHA256SUMS.txt` accompagne chaque version.

## Limites actuelles

Le projet ne dispose ni d'un **certificat de signature de code** Windows
(payant), ni d'un compte **Apple Developer** (payant, nécessaire à la
notarisation). En conséquence :

### Windows
- SmartScreen peut afficher « Windows a protégé votre ordinateur ».
  Cliquez sur **Informations complémentaires → Exécuter quand même**.
- L'installateur fonctionne **sans droits administrateur** (installation dans
  le profil de l'utilisateur). Dans un établissement, le service informatique
  peut le déployer pour tous (option « Installer pour tous les utilisateurs »).
- La version **portable** (.zip) ne nécessite aucune installation.

### macOS
- Les applications sont signées *ad hoc* mais **non notarisées**.
  Au premier lancement : clic droit (ou Ctrl-clic) sur l'application →
  **Ouvrir** → **Ouvrir**. Sur macOS 15 et ultérieur : Réglages Système →
  Confidentialité et sécurité → **Ouvrir quand même**.
- Le fichier `.dmg` Apple Silicon ne fonctionne pas sur Mac Intel et
  inversement : choisissez celui qui correspond à votre Mac
  ( → À propos de ce Mac → Puce « Apple M… » = Apple Silicon).

## Pour lever ces limites
- Windows : signer `PhotoStudioEcole.exe` et l'installateur avec `signtool`
  (certificat OV/EV) dans `release.yml`.
- macOS : `codesign --options runtime` avec un certificat « Developer ID
  Application », puis `xcrun notarytool submit … --wait` et `xcrun stapler`.

## Plateformes testées
Seules les plateformes ayant réellement exécuté les tests ou l'auto-test sont
considérées comme validées : voir l'onglet Actions du dépôt (tests sur
Ubuntu, Windows et macOS à chaque push ; auto-test de chaque binaire compilé).
Pendant le développement initial, la suite de tests et une compilation
PyInstaller complète (avec auto-test et interface hors écran) ont été
exécutées sous **Linux x86_64** uniquement ; Windows et macOS sont validés
par la CI.
