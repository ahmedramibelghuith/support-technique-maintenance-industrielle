#!/usr/bin/env bash
# Crée l'application Entra ID qui lit la bibliothèque SharePoint, avec le droit le plus étroit :
# Sites.Selected ne donne accès à RIEN tant qu'un administrateur n'a pas autorisé un site précis.
#
#   az login && ./infra/azure/setup_sharepoint_app.sh contoso.sharepoint.com /sites/Maintenance
#
# Nécessite un rôle d'administrateur Entra ID. NON TESTÉ sur un vrai tenant : relire avant d'exécuter.
set -euo pipefail
HOST=${1:?hôte SharePoint, ex. contoso.sharepoint.com}
SITE=${2:?chemin du site, ex. /sites/Maintenance}
NAME=support-ai-ingestion
GRAPH=00000003-0000-0000-c000-000000000000

ROLE=$(az ad sp show --id "$GRAPH" --query "appRoles[?value=='Sites.Selected' && contains(allowedMemberTypes, 'Application')].id | [0]" -o tsv)
APP_ID=$(az ad app create --display-name "$NAME" --sign-in-audience AzureADMyOrg --query appId -o tsv)
az ad sp create --id "$APP_ID" --output none
az ad app permission add --id "$APP_ID" --api "$GRAPH" --api-permissions "$ROLE=Role" --output none
echo "Attente de la propagation dans Entra ID…" && sleep 30
az ad app permission admin-consent --id "$APP_ID"

cat <<TXT

Application créée. Dans .env :
  SHAREPOINT_TENANT_ID=$(az account show --query tenantId -o tsv)
  SHAREPOINT_CLIENT_ID=$APP_ID
  SHAREPOINT_CLIENT_SECRET=   # az ad app credential reset --id $APP_ID --years 1 --query password -o tsv

Reste à faire dans Graph Explorer, avec la permission déléguée Sites.FullControl.All :
  1. GET  https://graph.microsoft.com/v1.0/sites/$HOST:$SITE            -> noter l'id du site
  2. POST https://graph.microsoft.com/v1.0/sites/{id}/permissions
     {"roles": ["read"], "grantedToIdentities": [{"application": {"id": "$APP_ID", "displayName": "$NAME"}}]}
  3. GET  https://graph.microsoft.com/v1.0/sites/{id}/drives            -> SHAREPOINT_DRIVE_ID
TXT
