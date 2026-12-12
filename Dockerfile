
FROM python:3.11-slim

# Installer Git
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Configuration non secrète pour Backblaze B2
ENV AWS_EC2_METADATA_DISABLED=true \
    AWS_REQUEST_CHECKSUM_CALCULATION=when_required \
    AWS_RESPONSE_CHECKSUM_VALIDATION=when_required

# Installer les dépendances Python et DVC
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code du projet
COPY . .

# DVC fonctionne sans dépôt Git dans le conteneur
RUN dvc config --local core.no_scm true

# Récupérer les données et exécuter le pipeline
CMD ["sh", "-c", "dvc pull && dvc repro"]
