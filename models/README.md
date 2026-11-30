# Modèles ONNX

Ce dossier reçoit les modèles utilisés par l'application. Ils ne sont **pas**
versionnés dans Git : récupérez-les avant de développer ou de compiler.

```bash
python scripts/fetch_models.py
```

| Fichier | Rôle | Licence | SHA-256 |
|---|---|---|---|
| `modnet.onnx` | détourage de portrait (MODNet) | Apache-2.0 | `07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9` |
| `face_detection_yunet_2023mar.onnx` | position des visages pour le cadrage (YuNet) | MIT | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` |

L'application ne télécharge jamais de modèle pendant son utilisation : ils
sont intégrés aux versions compilées.
