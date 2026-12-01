"""
USDZ Trigger Service

Fires an Azure Container Apps Job to convert GLB -> USDZ.
Fire-and-forget: does not wait for job completion.

Authentication:
  - Azure (production): Managed Identity (no credentials needed)
  - Local / VM:         Service Principal via AZURE_CLIENT_ID,
                        AZURE_CLIENT_SECRET, AZURE_TENANT_ID
  DefaultAzureCredential handles both automatically.
"""

import asyncio
import logging
import time
import uuid
from functools import partial
from typing import Optional

import requests

from app.core.config import settings

logger = logging.getLogger(__name__)

try:
    from azure.identity import DefaultAzureCredential
    _SDK_AVAILABLE = True
except ImportError:
    _SDK_AVAILABLE = False
    logger.warning(
        "azure-identity not installed — USDZ job triggering disabled. "
        "Add 'azure-identity' to requirements.txt."
    )

_ARM_API_VERSION = "2024-03-01"
_ARM_SCOPE = "https://management.azure.com/.default"


class USDZTriggerService:
    _MAX_RETRIES = 3
    _BASE_BACKOFF = 2  # seconds — doubles each attempt: 2s, 4s

    def _is_configured(self) -> bool:
        return bool(
            _SDK_AVAILABLE
            and settings.AZURE_SUBSCRIPTION_ID
            and settings.AZURE_RESOURCE_GROUP
            and settings.AZURE_JOB_NAME
            and settings.AZURE_JOB_IMAGE
        )

    @staticmethod
    def _job_env() -> list[dict]:
        """The converter's env. A template override REPLACES the job's env list,
        so everything the converter needs must be listed here.

        With STORAGE_BACKEND=r2 the converter writes the USDZ to R2 and reads the
        GLB from the R2 CDN, so it also gets the R2 settings and this API's CDN
        base. The two R2 keys come from job secrets ``r2accesskeyid`` and
        ``r2secretaccesskey``, which must exist on the job before switching
        (a secretRef to a missing secret fails the start). Non-secret values are
        passed inline from this API's settings so the two can't drift apart.
        """
        env: list[dict] = [
            {"name": "STORAGE_CONTAINER",          "secretRef": "storagecontainer"},
            {"name": "AZURE_BLOB_BASE_URL",        "secretRef": "azureblobbaseurl"},
            {"name": "AZURE_STORAGE_CONN_STRING",  "secretRef": "azurestoragconnectionstring"},
            {"name": "BLENDER_BIN",                "secretRef": "blenderbin"},
            {"name": "DATABASE_URL",               "secretRef": "databaseurl"},
            {"name": "BAKE_RESOLUTION",            "secretRef": "bakeresolution"},
        ]
        if settings.STORAGE_BACKEND != "r2":
            env.insert(4, {"name": "CDN_BASE_URL", "secretRef": "cdnbaseurl"})
            return env
        env += [
            {"name": "CDN_BASE_URL",          "value": settings.CDN_BASE_URL or ""},
            {"name": "CDN_LEGACY_BASE_URLS",  "value": settings.CDN_LEGACY_BASE_URLS or ""},
            {"name": "STORAGE_BACKEND",       "value": "r2"},
            {"name": "R2_ENDPOINT",           "value": settings.R2_ENDPOINT or ""},
            {"name": "R2_BUCKET",             "value": settings.R2_BUCKET or ""},
            {"name": "R2_ACCESS_KEY_ID",      "secretRef": "r2accesskeyid"},
            {"name": "R2_SECRET_ACCESS_KEY",  "secretRef": "r2secretaccesskey"},
        ]
        return env

    def _trigger_sync(
        self,
        glb_blob_url: str,
        product_id: str,
        user_id: str,
        product_name: str,
        output_blob_name: str,
        job_id: str,
        model_variant_id: Optional[str] = None,
    ) -> None:
        last_error: Optional[Exception] = None

        args = [
            f"--job-id={job_id}",
            f"--glb-blob-url={glb_blob_url}",
            f"--output-blob-name={output_blob_name}",
            f"--product-id={product_id}",
            f"--user-id={user_id}",
            f"--product-name={product_name}",
        ]
        if model_variant_id:
            # Configurator model variant (ADR-014): the job stores the USDZ on the
            # variant, with no product mapping. Needs the converter image that
            # understands this flag — an older image rejects the unknown arg.
            args.append(f"--model-variant-id={model_variant_id}")

        url = (
            f"https://management.azure.com/subscriptions/{settings.AZURE_SUBSCRIPTION_ID}"
            f"/resourceGroups/{settings.AZURE_RESOURCE_GROUP}"
            f"/providers/Microsoft.App/jobs/{settings.AZURE_JOB_NAME}"
            f"/start?api-version={_ARM_API_VERSION}"
        )

        body = {
            "containers": [
                {
                    "name": settings.AZURE_JOB_NAME,
                    "image": settings.AZURE_JOB_IMAGE,
                    # Must be set explicitly: a template override drops the job's
                    # configured resources and Azure falls back to 0.5 CPU / 1Gi,
                    # which OOM-kills the conversion. On the Consumption profile
                    # memory must be exactly 2x cpu.
                    "resources": {"cpu": 4.0, "memory": "8Gi"},
                    "args": args,
                    "env": self._job_env(),
                }
            ]
        }

        for attempt in range(1, self._MAX_RETRIES + 1):
            try:
                logger.info(
                    f"[USDZ Job {job_id}] Triggering Azure Container Apps Job "
                    f"(attempt {attempt}/{self._MAX_RETRIES})"
                )
                token = DefaultAzureCredential().get_token(_ARM_SCOPE).token
                response = requests.post(
                    url,
                    json=body,
                    headers={"Authorization": f"Bearer {token}"},
                    timeout=30,
                )
                if not response.ok:
                    logger.error(
                        f"[USDZ Job {job_id}] Azure API error {response.status_code}: {response.text}"
                    )
                response.raise_for_status()
                logger.info(f"[USDZ Job {job_id}] Azure Container Apps Job triggered successfully.")
                return
            except Exception as e:
                last_error = e
                logger.warning(f"[USDZ Job {job_id}] Trigger attempt {attempt} failed: {e}")
                if attempt < self._MAX_RETRIES:
                    backoff = self._BASE_BACKOFF ** attempt
                    logger.info(f"[USDZ Job {job_id}] Retrying in {backoff}s...")
                    time.sleep(backoff)

        logger.error(
            f"[USDZ Job {job_id}] All {self._MAX_RETRIES} trigger attempts failed. "
            f"Last error: {last_error}. USDZ will not be generated for this product."
        )

    async def trigger_conversion(
        self,
        glb_blob_url: str,
        product_id: str,
        user_id: str,
        product_name: Optional[str] = None,
        output_blob_name: str = "model.usdz",
        model_variant_id: Optional[str] = None,
    ) -> None:
        """Fire-and-forget: schedules the Azure job trigger and returns immediately."""
        if not self._is_configured():
            logger.warning(
                "USDZ trigger skipped — AZURE_SUBSCRIPTION_ID / AZURE_RESOURCE_GROUP / "
                "AZURE_JOB_NAME / AZURE_JOB_IMAGE not configured, or azure-identity not installed."
            )
            return

        job_id = str(uuid.uuid4())
        safe_name = product_name or "product"
        loop = asyncio.get_event_loop()

        sync_call = partial(
            self._trigger_sync,
            glb_blob_url=glb_blob_url,
            product_id=product_id,
            user_id=user_id,
            product_name=safe_name,
            output_blob_name=output_blob_name,
            job_id=job_id,
            model_variant_id=model_variant_id,
        )
        loop.run_in_executor(None, sync_call)
        logger.info(
            f"[USDZ Job {job_id}] Trigger scheduled (fire-and-forget). "
            f"product={product_id} glb={glb_blob_url}"
        )


usdz_trigger_service = USDZTriggerService()
