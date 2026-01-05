# CIFAR Forge

CIFAR Forge is an academic, hands-on web app for exploring custom CNN architectures,
quantization, and live image inference. It wraps the models from the notebook into a
public-facing UI so others can test, compare, and understand how the networks are built.

project forked and cloned
# README

Ce travail présente la construction complète d’un pipeline de classification d’images à partir d’un modèle pré-entraîné. L’objectif principal était d’adapter ResNet18 au dataset Hymenoptera et d’explorer différentes formes d’optimisation, notamment la quantification post-entraînement et la quantization-aware training. L’ensemble du processus a permis de comprendre comment préparer rigoureusement des données, modifier un modèle existant, l’entraîner correctement, évaluer ses performances et analyser l’impact de la quantification sur la taille et la précision du modèle.

La première étape a consisté à organiser le jeu de données, initialement divisé en apprentissage et validation. Une partie du dossier de validation a été isolée pour constituer un véritable jeu de test, indispensable pour mesurer honnêtement la capacité de généralisation du modèle. Les transformations standard utilisées pour les modèles ImageNet ont été appliquées aux données, garantissant ainsi la compatibilité avec les poids pré-entraînés du réseau.

Le modèle ResNet18 a ensuite été chargé et ses couches convolutionnelles gelées afin de conserver les représentations apprises lors de l’entraînement initial sur ImageNet. Le classifieur final a été remplacé par deux couches linéaires séparées par une activation ReLU et un mécanisme de dropout. Cette modification avait pour but d’augmenter la capacité du classifieur tout en limitant le surapprentissage. Une phase d’entraînement a été menée sur les seuls paramètres du nouveau classifieur, avec un optimiseur SGD, un scheduler de taux d’apprentissage et une sélection du meilleur modèle sur la base de la précision de validation.

Une fonction d’évaluation a été créée afin de mesurer la performance du modèle sur les ensembles de validation et de test. Cette fonction réalise l’inférence de manière systématique et calcule la précision ainsi que la perte éventuelle. Elle permet de comparer directement les performances du modèle initial et des versions quantifiées, en garantissant un protocole d’évaluation cohérent.

La quantification post-entraînement (PTQ) a ensuite été appliquée. Cette technique convertit certaines couches en représentation INT8 après l’entraînement, sans nécessiter de nouveau passage d’apprentissage. Elle permet de réduire significativement la taille du modèle et offre une dégradation limitée de la précision. Son intérêt est d’être simple à mettre en œuvre tout en produisant des modèles plus légers.

Enfin, une quantization-aware training (QAT) a été effectuée sur le classifieur uniquement, car la quantification complète des couches convolutionnelles n’était pas supportée dans l’environnement d’exécution. Cette approche insère des opérations simulant la quantification pendant l’entraînement, ce qui permet au modèle d’apprendre à être robuste aux effets de la quantification. Après plusieurs époques d’ajustement, cette méthode a permis d’obtenir un modèle INT8 dont la précision est plus proche de celle du modèle FP32 que dans le cas de la quantification dynamique, pour une taille globalement équivalente.

Cette série d’activités a permis de mettre en pratique les principales étapes d’un projet de deep learning appliquant le transfert d’apprentissage. Elle a également illustré la nécessité d’une évaluation rigoureuse et les compromis liés aux techniques de quantification, particulièrement utiles lorsqu’il s’agit de déployer des modèles dans des environnements à ressources limitées.

## Web App (React + FastAPI)

This repo now includes a full-stack demo app built from the TD2 notebook.

### Backend (API)

```
cd backend
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### Frontend (React)

```
cd frontend
npm install
npm run dev
```

Optional: set `VITE_API_BASE` in `frontend/.env` to point to your API.

### Hymenoptera model weights

To enable the ants/bees model, download the dataset and train weights:

```
cd backend
python scripts/download_hymenoptera.py --output-dir ..
python scripts/train_hymenoptera.py --data-dir ..\hymenoptera_data --epochs 10 --quantize
```

This writes `backend/models/hymenoptera_resnet18_fp32.pt` used by the API.

### Deployment notes

- Backend (Render):
  - Build command: `pip install -r backend/requirements.txt`
  - Start command: `uvicorn app.main:app --host 0.0.0.0 --port 8000`
  - Root directory: `backend`
- Frontend (Vercel/Netlify):
  - Root directory: `frontend`
  - Build command: `npm run build`
  - Output: `dist`
  - Set `VITE_API_BASE` to the backend URL

Note: the first request will download torchvision model weights if they are not cached.

## Usage

### Backend (API)

```
cd backend
.\.venv\Scriptsctivate
uvicorn app.main:app --reload --port 8000
```

### Frontend (React)

```
cd frontend
npm run dev
```

### API environment

Set `VITE_API_BASE` in `frontend/.env` if your API is not at `http://localhost:8000`:

```
VITE_API_BASE=http://localhost:8000
```

### CIFAR10 weights

To enable the CIFAR10 CNNs, place these files in `backend/models/`:

- `model_cifar.pt`
- `model2_cifar.pt`
- `quantized_model2_cifar.pt`

These are generated by the notebook after training and quantization.
