# PayPal subscriptions — setup and rollout

USD subscriptions for customers outside India can be billed through PayPal
instead of Razorpay international. India always bills INR through Razorpay.
The switch is `USD_GATEWAY` (default `razorpay`): until an environment sets it
to `paypal`, the PayPal code does nothing.

Code: `app/integrations/paypal/client.py`, `app/services/paypal_*`,
`app/api/routes/paypal_subscriptions.py`, migration `b6d2f8a4c1e9`. Portal:
`hooks/usePaypalSubscriptionPayment.ts`, `app/(main)/subscription/paypal-return/`.

## Order matters

1. **Migration first.** `uv run alembic upgrade head` against the environment's
   database **before** the code is deployed: the new code selects
   `tbl_plan_prices.paypal_plan_id`, so `/pricing` fails on a database
   without it. The migration only adds two nullable columns and an index.
2. **Deploy the code** (merge to `main` deploys dev). With `USD_GATEWAY` unset
   nothing changes for anyone.
3. **PayPal setup** (below), then **link the plans** with the printed SQL.
4. **Set the GitHub variables/secret** for the environment and redeploy.
5. **Test** (below). To roll back, set `USD_GATEWAY=razorpay` and redeploy;
   existing PayPal subscribers keep renewing and can still cancel.

## PayPal setup (sandbox for dev, live for prod)

In the [PayPal Developer Dashboard](https://developer.paypal.com/dashboard/):

1. **Apps & Credentials → Sandbox → Create App** (type: Merchant). Copy the
   **Client ID** and **Secret**.
2. **Testing Tools → Sandbox Accounts**: use (or create) a **Business** account
   with country **India** — the seller, matching the real account — and a
   **Personal** account in another country (e.g. US) — the buyer you log in as
   at checkout.
3. Run the setup script. It creates the product, one plan per tier × interval
   and the webhook, reuses any that already exist, and prints the GitHub values
   and the SQL:

   ```bash
   export PAYPAL_CLIENT_ID=... PAYPAL_CLIENT_SECRET=...
   uv run python scripts/paypal_setup.py --env sandbox \
     --webhook-url https://<dev-api-host><API_PREFIX>/paypal-subscriptions/webhook \
     --plan pro:monthly:<usd> --plan pro:yearly:<usd>
   ```

   Prices are whole dollars and must equal `price_inr` on the USD rows of
   `tbl_plan_prices` (`SELECT p.code, pp.billing_interval, pp.price_inr FROM
   tbl_plan_prices pp JOIN tbl_mstr_plans p ON p.id = pp.plan_id WHERE
   pp.currency = 'USD'`). The SQL only updates a row whose price matches —
   each statement must report `UPDATE 1`.

Live (prod) is the same with **Live** credentials, `--env live` and the prod
API URL. Sandbox plan and webhook ids do not exist in live.

## GitHub environment settings

| Name | Kind | dev | prod |
|---|---|---|---|
| `USD_GATEWAY` | variable | `paypal` | `paypal` |
| `PAYPAL_BASE_URL` | variable | `https://api-m.sandbox.paypal.com` | `https://api-m.paypal.com` |
| `PAYPAL_CLIENT_ID` | variable | sandbox client id | live client id |
| `PAYPAL_CLIENT_SECRET` | **secret** | sandbox secret | live secret |
| `PAYPAL_WEBHOOK_ID` | variable | printed by the script | printed by the script |

`PAYPAL_BASE_URL` has no default on purpose — unset means PayPal is off, never
"live by accident". A wrong `PAYPAL_WEBHOOK_ID` rejects every webhook, so
renewals are never recorded.

## Testing in the sandbox

The Webhooks **Simulator** sends events PayPal cannot verify; the API rejects
them with 400 by design. Test with a real sandbox checkout:

- Use a **fresh test account** that has never paid in INR (a paid INR
  subscription locks the account to INR). The country comes from Cloudflare's
  `cf-ipcountry`; India means INR, any other country — or none, e.g. calling
  the API host directly — means USD. From India, use a VPN or the direct host.
  Sign in, pick a plan → "Subscribe with PayPal" → log in as the
  sandbox **Personal** buyer → approve → back on the portal the plan is active.
- In the API logs: `PayPal subscription verified`, then webhooks
  `BILLING.SUBSCRIPTION.ACTIVATED` and `PAYMENT.SALE.COMPLETED`.
- Cancel from the portal → access stays until the period ends;
  `BILLING.SUBSCRIPTION.CANCELLED` arrives.
- Open checkout in two tabs and approve both → the second shows "You're
  already subscribed" and is cancelled at PayPal. Its first charge is **not**
  refunded automatically: the log says `REFUND IT in PayPal`.
- Failed renewals: the sandbox buyer's card can be set to decline in the
  sandbox account settings; PayPal retries 3 times, then suspends.

## Operating notes

- PayPal has no cancel-at-period-end: cancelling stops billing at once and we
  keep access until `current_period_end`, ended by the expiry job.
- No promo codes on PayPal — the price is the PayPal plan's. Changing a price
  means a new PayPal plan and a new `paypal_plan_id`; existing subscribers stay
  on their old plan.
- Duplicate subscriptions are cancelled automatically but refunded by hand
  (search logs for `REFUND IT in PayPal`).
