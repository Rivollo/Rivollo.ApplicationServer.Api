"""PayPal REST client — only what the subscription flow needs.

    create_subscription        POST /v1/billing/subscriptions
    get_subscription           GET  /v1/billing/subscriptions/{id}
    cancel_subscription        POST /v1/billing/subscriptions/{id}/cancel
    verify_webhook_signature   POST /v1/notifications/verify-webhook-signature

Calls authenticate with an OAuth2 client-credentials token, cached in memory
until shortly before it expires.

Raises PayPalError; callers decide what that means for their request. Nothing
here touches the database, and nothing logs a token or the client secret.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

import httpx

from app.core.config import settings

_logger = logging.getLogger("rivollo.paypal")

_TIMEOUT_SECONDS = 20.0
# Refresh a token this long before PayPal says it expires.
_TOKEN_EXPIRY_MARGIN_SECONDS = 60

# PayPal's signature headers on a webhook delivery -> the field each one fills
# in the verify-webhook-signature request.
WEBHOOK_SIGNATURE_HEADERS = {
    "paypal-auth-algo": "auth_algo",
    "paypal-cert-url": "cert_url",
    "paypal-transmission-id": "transmission_id",
    "paypal-transmission-sig": "transmission_sig",
    "paypal-transmission-time": "transmission_time",
}


class PayPalError(Exception):
    """A PayPal call failed. ``status_code`` is PayPal's HTTP status, or None
    for a network error; ``detail`` is safe to log."""

    def __init__(self, detail: str, status_code: Optional[int] = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


def is_configured() -> bool:
    return bool(
        settings.PAYPAL_BASE_URL
        and settings.PAYPAL_CLIENT_ID
        and settings.PAYPAL_CLIENT_SECRET
    )


def parse_time(value: Any) -> Optional[datetime]:
    """A PayPal timestamp ("2026-12-27T10:00:00Z") as an aware datetime."""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _error_detail(response: httpx.Response) -> str:
    """PayPal's own explanation of a failure, without echoing the request."""
    try:
        body = response.json()
    except ValueError:
        return f"HTTP {response.status_code}"
    if not isinstance(body, dict):
        return f"HTTP {response.status_code}"
    parts = [str(body.get("name") or ""), str(body.get("message") or "")]
    for item in body.get("details") or []:
        if isinstance(item, dict) and item.get("description"):
            parts.append(str(item["description"]))
    text = " — ".join(p for p in parts if p)
    return text or f"HTTP {response.status_code}"


class _TokenCache:
    def __init__(self) -> None:
        self._token: Optional[str] = None
        self._expires_at = 0.0
        self._lock = asyncio.Lock()

    def clear(self) -> None:
        self._token = None
        self._expires_at = 0.0

    async def get(self) -> str:
        if self._token and time.monotonic() < self._expires_at:
            return self._token
        async with self._lock:
            if self._token and time.monotonic() < self._expires_at:
                return self._token
            if not is_configured():
                raise PayPalError("PayPal credentials are not configured.")
            try:
                async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
                    response = await client.post(
                        f"{settings.PAYPAL_BASE_URL.rstrip('/')}/v1/oauth2/token",
                        data={"grant_type": "client_credentials"},
                        auth=(settings.PAYPAL_CLIENT_ID, settings.PAYPAL_CLIENT_SECRET),
                    )
            except httpx.HTTPError as exc:
                raise PayPalError(f"PayPal token request failed: {type(exc).__name__}") from exc
            if response.status_code != 200:
                raise PayPalError(
                    f"PayPal token request refused: {_error_detail(response)}",
                    response.status_code,
                )
            body = response.json()
            self._token = body["access_token"]
            lifetime = int(body.get("expires_in") or 0)
            self._expires_at = time.monotonic() + max(
                lifetime - _TOKEN_EXPIRY_MARGIN_SECONDS, 0
            )
            return self._token


_token_cache = _TokenCache()


async def _request(
    method: str,
    path: str,
    *,
    json_body: Optional[dict] = None,
    raw_body: Optional[bytes] = None,
    headers: Optional[Mapping[str, str]] = None,
) -> httpx.Response:
    """One authenticated call. A 401 clears the cached token and retries once
    (PayPal can revoke a token before its stated expiry)."""
    for attempt in (1, 2):
        token = await _token_cache.get()
        request_headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            **(headers or {}),
        }
        try:
            async with httpx.AsyncClient(timeout=_TIMEOUT_SECONDS) as client:
                response = await client.request(
                    method,
                    f"{settings.PAYPAL_BASE_URL.rstrip('/')}{path}",
                    headers=request_headers,
                    content=raw_body if raw_body is not None else (
                        json.dumps(json_body).encode("utf-8") if json_body is not None else None
                    ),
                )
        except httpx.HTTPError as exc:
            raise PayPalError(f"PayPal request failed: {type(exc).__name__}") from exc
        if response.status_code == 401 and attempt == 1:
            _token_cache.clear()
            continue
        return response
    return response  # pragma: no cover - loop always returns


async def create_subscription(
    *,
    plan_id: str,
    custom_id: str,
    return_url: str,
    cancel_url: str,
    request_id: str,
    brand_name: str = "Rivollo",
) -> dict[str, Any]:
    """Create a subscription awaiting the customer's approval.

    ``custom_id`` comes back on the subscription and on its payments — it is
    how a PayPal object is tied to our user. ``request_id`` makes a retried
    call return the same subscription instead of creating a second one.
    """
    response = await _request(
        "POST",
        "/v1/billing/subscriptions",
        json_body={
            "plan_id": plan_id,
            "custom_id": custom_id,
            "application_context": {
                "brand_name": brand_name,
                "user_action": "SUBSCRIBE_NOW",
                "shipping_preference": "NO_SHIPPING",
                "return_url": return_url,
                "cancel_url": cancel_url,
            },
        },
        headers={"PayPal-Request-Id": request_id, "Prefer": "return=representation"},
    )
    if response.status_code not in (200, 201):
        raise PayPalError(_error_detail(response), response.status_code)
    return response.json()


async def get_subscription(subscription_id: str) -> Optional[dict[str, Any]]:
    """The subscription as PayPal has it, or None when PayPal has no such id."""
    response = await _request("GET", f"/v1/billing/subscriptions/{subscription_id}")
    if response.status_code == 404:
        return None
    if response.status_code != 200:
        raise PayPalError(_error_detail(response), response.status_code)
    return response.json()


async def cancel_subscription(subscription_id: str, reason: str) -> None:
    """Stop future billing. PayPal cancels immediately — there is no
    cancel-at-cycle-end — so the paid period is kept on our side."""
    response = await _request(
        "POST",
        f"/v1/billing/subscriptions/{subscription_id}/cancel",
        json_body={"reason": reason[:128] or "Cancelled by customer"},
    )
    if response.status_code not in (200, 204):
        raise PayPalError(_error_detail(response), response.status_code)


def approve_url(subscription: Mapping[str, Any]) -> Optional[str]:
    """Where the customer approves the subscription."""
    for link in subscription.get("links") or []:
        if isinstance(link, dict) and link.get("rel") == "approve":
            return link.get("href")
    return None


def build_verify_body(
    *, webhook_id: str, headers: Mapping[str, str], raw_event: bytes
) -> Optional[bytes]:
    """The verify-webhook-signature request body, or None when a signature
    header is missing.

    The event is spliced in as the exact bytes PayPal sent. Parsing and
    re-serialising it changes key order and number formatting, and PayPal then
    reports a genuine event as a signature failure.
    """
    lowered = {k.lower(): v for k, v in headers.items()}
    fields: dict[str, str] = {"webhook_id": webhook_id}
    for header, field in WEBHOOK_SIGNATURE_HEADERS.items():
        value = lowered.get(header)
        if not value:
            return None
        fields[field] = value
    prefix = json.dumps(fields)[:-1]  # drop the closing brace
    return prefix.encode("utf-8") + b', "webhook_event": ' + raw_event + b"}"


async def verify_webhook_signature(
    *, headers: Mapping[str, str], raw_event: bytes
) -> bool:
    """Whether PayPal confirms it sent this event to our webhook. False when
    PAYPAL_WEBHOOK_ID is unset, a header is missing, or PayPal says no."""
    if not settings.PAYPAL_WEBHOOK_ID:
        _logger.error("PAYPAL_WEBHOOK_ID is not set; refusing the webhook.")
        return False
    body = build_verify_body(
        webhook_id=settings.PAYPAL_WEBHOOK_ID, headers=headers, raw_event=raw_event
    )
    if body is None:
        return False
    response = await _request(
        "POST", "/v1/notifications/verify-webhook-signature", raw_body=body
    )
    if response.status_code != 200:
        raise PayPalError(_error_detail(response), response.status_code)
    return response.json().get("verification_status") == "SUCCESS"
