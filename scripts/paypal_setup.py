"""Set up PayPal for subscription checkout — sandbox or live.

Creates, through PayPal's REST API, everything the PayPal checkout needs:

    1. one catalog product           ("Rivollo Subscription")
    2. one billing plan per tier and interval, priced in USD
    3. the webhook that delivers renewals, failures and cancellations

and prints the values to put in GitHub and the SQL that links each plan to its
price row. Safe to re-run: an existing product, plan or webhook with the same
name / URL is reused, never duplicated.

Credentials are read from the environment so they never land in shell history:

    export PAYPAL_CLIENT_ID=...       # Developer Dashboard -> Apps & Credentials
    export PAYPAL_CLIENT_SECRET=...

    uv run python scripts/paypal_setup.py \\
        --env sandbox \\
        --webhook-url https://<dev-api-host>/paypal-subscriptions/webhook \\
        --plan pro:monthly:29 --plan pro:yearly:290

``--plan`` is ``<plan code>:<monthly|yearly>:<whole US dollars>`` and must match
the USD row in tbl_plan_prices (``price_inr`` holds dollars on USD rows). The
printed SQL only updates a row whose price matches, so a typo updates nothing
instead of charging the wrong amount.

Nothing here touches the database; run the printed SQL yourself.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Any, Optional

import httpx

BASE_URLS = {
    "sandbox": "https://api-m.sandbox.paypal.com",
    "live": "https://api-m.paypal.com",
}

# The events app/services/paypal_webhook_service.py handles. Kept in step by
# tests/test_paypal_subscriptions.py.
WEBHOOK_EVENTS = (
    "BILLING.SUBSCRIPTION.ACTIVATED",
    "PAYMENT.SALE.COMPLETED",
    "BILLING.SUBSCRIPTION.PAYMENT.FAILED",
    "BILLING.SUBSCRIPTION.CANCELLED",
    "BILLING.SUBSCRIPTION.SUSPENDED",
    "BILLING.SUBSCRIPTION.EXPIRED",
)

PRODUCT_NAME = "Rivollo Subscription"
INTERVAL_UNITS = {"monthly": "MONTH", "yearly": "YEAR"}
# Failed renewals PayPal retries before it suspends the subscription.
PAYMENT_FAILURE_THRESHOLD = 3


@dataclass(frozen=True)
class PlanSpec:
    code: str
    interval: str
    dollars: int

    @property
    def name(self) -> str:
        return f"Rivollo {self.code.capitalize()} — {self.interval.capitalize()} (USD)"


def parse_plan(value: str) -> PlanSpec:
    try:
        code, interval, dollars = value.split(":")
        spec = PlanSpec(code.strip().lower(), interval.strip().lower(), int(dollars))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--plan {value!r}: expected <code>:<monthly|yearly>:<whole dollars>"
        ) from exc
    if spec.interval not in INTERVAL_UNITS:
        raise argparse.ArgumentTypeError(f"--plan {value!r}: interval must be monthly or yearly")
    if spec.dollars <= 0:
        raise argparse.ArgumentTypeError(f"--plan {value!r}: price must be positive")
    return spec


def plan_body(product_id: str, spec: PlanSpec) -> dict[str, Any]:
    return {
        "product_id": product_id,
        "name": spec.name,
        "status": "ACTIVE",
        "billing_cycles": [
            {
                "frequency": {"interval_unit": INTERVAL_UNITS[spec.interval], "interval_count": 1},
                "tenure_type": "REGULAR",
                "sequence": 1,
                "total_cycles": 0,  # until cancelled
                "pricing_scheme": {
                    "fixed_price": {"value": f"{spec.dollars}.00", "currency_code": "USD"}
                },
            }
        ],
        "payment_preferences": {
            "auto_bill_outstanding": True,
            "payment_failure_threshold": PAYMENT_FAILURE_THRESHOLD,
        },
    }


def update_sql(spec: PlanSpec, paypal_plan_id: str) -> str:
    return (
        f"UPDATE tbl_plan_prices pp SET paypal_plan_id = '{paypal_plan_id}'\n"
        f"  FROM tbl_mstr_plans p\n"
        f" WHERE p.id = pp.plan_id AND p.code = '{spec.code}'\n"
        f"   AND pp.currency = 'USD' AND pp.billing_interval = '{spec.interval}'\n"
        f"   AND pp.price_inr = {spec.dollars};  -- must report UPDATE 1"
    )


class PayPal:
    def __init__(self, base_url: str, client_id: str, secret: str) -> None:
        self._http = httpx.Client(base_url=base_url, timeout=30.0)
        response = self._http.post(
            "/v1/oauth2/token",
            data={"grant_type": "client_credentials"},
            auth=(client_id, secret),
        )
        if response.status_code != 200:
            sys.exit(
                f"PayPal refused the credentials (HTTP {response.status_code}). "
                "Check PAYPAL_CLIENT_ID / PAYPAL_CLIENT_SECRET and --env."
            )
        self._http.headers["Authorization"] = f"Bearer {response.json()['access_token']}"

    def call(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        response = self._http.request(method, path, **kwargs)
        if response.status_code >= 400:
            sys.exit(f"PayPal {method} {path} failed: HTTP {response.status_code} {response.text}")
        return response.json() if response.content else {}

    def _all(self, path: str, key: str, params: Optional[dict] = None) -> list[dict]:
        items: list[dict] = []
        page = 1
        while True:
            body = self.call(
                "GET", path, params={**(params or {}), "page_size": 20, "page": page}
            )
            batch = body.get(key) or []
            items.extend(batch)
            if len(batch) < 20:
                return items
            page += 1

    def product(self) -> str:
        for product in self._all("/v1/catalogs/products", "products"):
            if product.get("name") == PRODUCT_NAME:
                return product["id"]
        created = self.call(
            "POST",
            "/v1/catalogs/products",
            json={"name": PRODUCT_NAME, "type": "SERVICE", "category": "SOFTWARE"},
        )
        return created["id"]

    def plan(self, product_id: str, spec: PlanSpec) -> tuple[str, bool]:
        """(plan id, created). An existing plan of the same name is reused —
        after checking it still charges the price asked for."""
        for plan in self._all("/v1/billing/plans", "plans", {"product_id": product_id}):
            if plan.get("name") == spec.name and plan.get("status") == "ACTIVE":
                detail = self.call("GET", f"/v1/billing/plans/{plan['id']}")
                price = detail["billing_cycles"][0]["pricing_scheme"]["fixed_price"]["value"]
                if float(price) != float(spec.dollars):
                    sys.exit(
                        f"PayPal plan {plan['id']} ({spec.name}) charges ${price}, not "
                        f"${spec.dollars}. Deactivate it in PayPal or fix --plan."
                    )
                return plan["id"], False
        created = self.call("POST", "/v1/billing/plans", json=plan_body(product_id, spec))
        return created["id"], True

    def webhook(self, url: str) -> tuple[str, bool]:
        wanted = [{"name": name} for name in WEBHOOK_EVENTS]
        for hook in self._all("/v1/notifications/webhooks", "webhooks"):
            if hook.get("url") == url:
                have = {e.get("name") for e in hook.get("event_types") or []}
                if not set(WEBHOOK_EVENTS) <= have:
                    self.call(
                        "PATCH",
                        f"/v1/notifications/webhooks/{hook['id']}",
                        json=[{"op": "replace", "path": "/event_types", "value": wanted}],
                    )
                return hook["id"], False
        created = self.call(
            "POST", "/v1/notifications/webhooks", json={"url": url, "event_types": wanted}
        )
        return created["id"], True


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--env", choices=sorted(BASE_URLS), required=True)
    parser.add_argument(
        "--webhook-url",
        required=True,
        help="Public https URL of POST <API_PREFIX>/paypal-subscriptions/webhook",
    )
    parser.add_argument("--plan", type=parse_plan, action="append", required=True)
    args = parser.parse_args(argv)

    if not args.webhook_url.startswith("https://"):
        parser.error("--webhook-url must be https (PayPal will not deliver elsewhere)")
    client_id = os.environ.get("PAYPAL_CLIENT_ID", "")
    secret = os.environ.get("PAYPAL_CLIENT_SECRET", "")
    if not client_id or not secret:
        parser.error("set PAYPAL_CLIENT_ID and PAYPAL_CLIENT_SECRET in the environment")

    base_url = BASE_URLS[args.env]
    paypal = PayPal(base_url, client_id, secret)

    product_id = paypal.product()
    print(f"Product            {product_id}  ({PRODUCT_NAME})")
    plans: list[tuple[PlanSpec, str]] = []
    for spec in args.plan:
        plan_id, created = paypal.plan(product_id, spec)
        plans.append((spec, plan_id))
        print(f"Plan               {plan_id}  {spec.name}  ${spec.dollars}"
              f"  [{'created' if created else 'existing'}]")
    webhook_id, created = paypal.webhook(args.webhook_url)
    print(f"Webhook            {webhook_id}  {args.webhook_url}"
          f"  [{'created' if created else 'existing'}]")

    print("\n── GitHub (environment variables / secret for this environment) ──")
    print("USD_GATEWAY          = paypal")
    print(f"PAYPAL_BASE_URL      = {base_url}")
    print("PAYPAL_CLIENT_ID     = <the client id you exported>")
    print("PAYPAL_CLIENT_SECRET = <the secret you exported>   (a SECRET, not a variable)")
    print(f"PAYPAL_WEBHOOK_ID    = {webhook_id}")

    print("\n── SQL (after migration b6d2f8a4c1e9) ──")
    for spec, plan_id in plans:
        print(update_sql(spec, plan_id))


if __name__ == "__main__":
    main()
