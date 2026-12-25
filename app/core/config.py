from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, AliasChoices, model_validator


class Settings(BaseSettings):
	model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

	APP_NAME: str = Field(default="Rivollo API")
	DEBUG: bool = Field(default=False)
	API_PREFIX: str = Field(default="")

	# Database
	DATABASE_URL: str = Field(default="")
	# Set to True on Azure (App Service / Container App) to use Managed Identity
	# instead of a hardcoded password in DATABASE_URL.
	# The DATABASE_URL should then have NO password, e.g.:
	#   postgresql+asyncpg://your-app-name@server.postgres.database.azure.com:5432/dbname?ssl=require
	USE_MANAGED_IDENTITY: bool = Field(default=False)
	MANAGED_IDENTITY_TOKEN_SCOPE: str = Field(default="https://ossrdbms-aad.database.windows.net/.default")
	# Required for User-Assigned Managed Identity.
	MANAGED_IDENTITY_CLIENT_ID: str = Field(default="")

	@model_validator(mode="after")
	def _require_client_id_for_managed_identity(self) -> "Settings":
		if self.USE_MANAGED_IDENTITY and not self.MANAGED_IDENTITY_CLIENT_ID:
			raise ValueError(
				"MANAGED_IDENTITY_CLIENT_ID must be set when USE_MANAGED_IDENTITY is true. "
				"Find it in Azure Portal → Managed Identities → your identity → Overview → Client ID."
			)
		return self

	# Auth / JWT
	JWT_SECRET: str = Field(default="dev-change-me")
	JWT_ALGORITHM: str = Field(default="HS256")
	ACCESS_TOKEN_EXPIRES_MINUTES: int = Field(default=60)
	APP_TOKEN_EXPIRES_MINUTES: int = Field(default=1440)  # 24 hours
	APP_CLIENT_KEYS: str = Field(default="")  # comma-separated allowed client keys

	def get_allowed_client_keys(self) -> set[str]:
		return {k.strip().lower() for k in self.APP_CLIENT_KEYS.split(",") if k.strip()}

	# Password reset OTP
	PASSWORD_RESET_OTP_EXPIRES_MINUTES: int = Field(default=10)
	PASSWORD_RESET_TOKEN_EXPIRES_MINUTES: int = Field(default=15)

	# Signup email verification OTP
	SIGNUP_OTP_EXPIRES_MINUTES: int = Field(default=10)
	SIGNUP_TOKEN_EXPIRES_MINUTES: int = Field(default=15)

	# Signup email domain check (app/utils/email_domain_check.py).
	# TIMEOUT is the per-nameserver attempt; LIFETIME is the total budget
	# across retries and is what actually caps added request latency, so keep
	# it well under any upstream gateway timeout. dnspython's own defaults are
	# far too patient for a request/response cycle.
	EMAIL_DNS_TIMEOUT_SECONDS: float = Field(default=2.0)
	EMAIL_DNS_LIFETIME_SECONDS: float = Field(default=4.0)
	# Kill switch: set false to skip the MX lookup and disposable blocklist
	# entirely if DNS ever becomes a signup outage.
	EMAIL_DOMAIN_CHECK_ENABLED: bool = Field(default=True)
	# Trusted domains, checked FIRST and short-circuited straight to allowed —
	# no syntax pass, no blocklist, no DNS. Comma-separated; override to add
	# customer/enterprise domains without a code change. These are the
	# providers whose mail servers are not in question, so the only thing a
	# lookup could do is add latency or, if an upstream blocklist release ever
	# went wrong, block signups from Gmail.
	EMAIL_DOMAIN_ALLOWLIST: str = Field(
		default=(
			"gmail.com,googlemail.com,outlook.com,hotmail.com,live.com,"
			"yahoo.com,icloud.com,me.com,proton.me,protonmail.com,fastmail.com"
		)
	)

	def get_email_domain_allowlist(self) -> frozenset[str]:
		return frozenset(
			d.strip().lower() for d in self.EMAIL_DOMAIN_ALLOWLIST.split(",") if d.strip()
		)

	# Operator-maintained DENYLIST of email domains, on top of the upstream
	# `disposable-email-domains` package. The upstream list is a static
	# snapshot that lags behind new temp-mail services (koboywin.com and
	# ehwit.com were both missing from it while publishing valid MX records,
	# so they sailed through every stage of the check). Domains listed here
	# — and in app/data/email_domain_denylist.txt — are rejected at signup
	# AND at login / Google sign-in, because they are a deliberate operator
	# decision rather than an upstream guess. Comma-separated; subdomains of
	# a listed domain are blocked too.
	EMAIL_DOMAIN_DENYLIST: str = Field(default="")

	def get_email_domain_denylist(self) -> frozenset[str]:
		return frozenset(
			d.strip().lower() for d in self.EMAIL_DOMAIN_DENYLIST.split(",") if d.strip()
		)

	# Image content moderation (app/services/image_moderation_service.py).
	# Every user-supplied image is screened BEFORE it is written to blob
	# storage; a rejected image is refused with HTTP 422 and nothing is stored.
	# No strikes, no suspension — the user is simply told the image is not
	# allowed. Set ENABLED=false as a kill switch.
	IMAGE_MODERATION_ENABLED: bool = Field(default=True)
	# "azure" (Azure AI Content Safety, per-category rules below) or "fal"
	# (fal-ai/imageutils/nsfw, a single nsfw probability — no categories).
	# With "azure" configured and reachable, fal is never called; if Azure is
	# not configured the service falls back to fal automatically.
	IMAGE_MODERATION_PROVIDER: str = Field(default="azure")
	# Fail OPEN on classifier/network errors (the upload goes through and is
	# logged) so a provider outage does not take product creation down with it.
	IMAGE_MODERATION_FAIL_OPEN: bool = Field(default=True)
	IMAGE_MODERATION_TIMEOUT_SECONDS: float = Field(default=20.0)

	# --- Azure AI Content Safety ------------------------------------------
	# Create a "Content Safety" resource in Azure (Foundry / AI Services) and
	# copy Endpoint + Key. Endpoint looks like
	#   https://<name>.cognitiveservices.azure.com
	AZURE_CONTENT_SAFETY_ENDPOINT: str = Field(default="")
	AZURE_CONTENT_SAFETY_KEY: str = Field(default="")
	AZURE_CONTENT_SAFETY_API_VERSION: str = Field(default="2024-09-01")
	# Which kinds of images are NOT allowed, and from what severity.
	# Azure scores each image in four categories — Sexual, Violence, Hate,
	# SelfHarm — at severity 0 (safe), 2 (low), 4 (medium) or 6 (high).
	# Format: "Category:minSeverity,Category:minSeverity". An image is rejected
	# if ANY listed category scores at or above its threshold. Leave a category
	# out to allow it entirely. Default blocks anything sexual at all and
	# clearly violent/hateful/self-harm imagery.
	AZURE_CONTENT_SAFETY_BLOCK_RULES: str = Field(
		default="Sexual:2,Violence:4,Hate:4,SelfHarm:4"
	)

	def get_content_safety_block_rules(self) -> dict[str, int]:
		rules: dict[str, int] = {}
		for part in self.AZURE_CONTENT_SAFETY_BLOCK_RULES.split(","):
			part = part.strip()
			if not part:
				continue
			name, _, sev = part.partition(":")
			try:
				rules[name.strip().lower()] = int(sev) if sev.strip() else 2
			except ValueError:
				continue
		return rules

	# --- fal.ai fallback ----------------------------------------------------
	IMAGE_MODERATION_NSFW_THRESHOLD: float = Field(default=0.7)
	IMAGE_MODERATION_FAL_ENDPOINT_ID: str = Field(default="fal-ai/imageutils/nsfw")

	# Resend email
	RESEND_API_KEY: str = Field(default="")
	RESEND_FROM_EMAIL: str = Field(default="noreply@rivollomail.com")
	RESEND_FROM_NAME: str = Field(default="Rivollo")
	# Resend Audience new signups are added to as a contact. Requires
	# RESEND_API_KEY to have "Full access" permission — a "Sending access"
	# key can send emails but is rejected (401) on the contacts/audiences
	# endpoints. Empty skips adding contacts entirely (see EmailService).
	RESEND_AUDIENCE_ID: str = Field(default="")
	# Public HTTPS URL of the Rivollo logo image, used in the welcome/signup-OTP
	# email banner. Must be a real public URL — email clients cannot load a
	# local file path or a data: URI. Empty falls back to a text wordmark.
	RESEND_LOGO_URL: str = Field(default="")
	DISCORD_INVITE_URL: str = Field(default="https://discord.gg/cHwWTSFN5")
	SUPPORT_EMAIL: str = Field(default="")
	# Comma-separated addresses CC'd on the welcome email sent at signup.
	WELCOME_EMAIL_CC: str = Field(default="contact@rivollo.com")

	def get_welcome_email_cc(self) -> list[str]:
		return [e.strip() for e in self.WELCOME_EMAIL_CC.split(",") if e.strip()]

	# Frontend base URL (used in email links)
	FRONTEND_URL: str = Field(default="http://localhost:3000")

	# Storage / CDN — CDN_BASE_URL is the public base every stored file URL is built on
	# (no trailing slash). Azure: the Front Door hostname. R2: the bucket's custom domain.
	CDN_BASE_URL: str = Field(default="")

	# Which object store the app reads and writes: "azure" (default) or "r2".
	# Either way an object lives at "{container}/{blob_path}" behind CDN_BASE_URL, so
	# switching backend changes only the host of a file URL, never its path.
	STORAGE_BACKEND: str = Field(default="azure")
	# Cloudflare R2 (S3 API). Required only when STORAGE_BACKEND=r2. The containers
	# become key prefixes inside the one bucket: R2 key = "{container}/{blob_path}".
	R2_ENDPOINT: str = Field(default="")  # https://<account_id>.r2.cloudflarestorage.com
	R2_BUCKET: str = Field(default="")
	R2_ACCESS_KEY_ID: str = Field(default="")
	R2_SECRET_ACCESS_KEY: str = Field(default="")
	# Former CDN hosts (e.g. the Azure Front Door hostname) whose files now live behind
	# CDN_BASE_URL at the same path. Comma-separated. Response bodies have these rewritten
	# to CDN_BASE_URL, and the storage service reads/deletes files addressed by them.
	CDN_LEGACY_BASE_URLS: str = Field(default="")
	STORAGE_CONTAINER_UPLOADS: str = Field(default="uploads")
	STORAGE_CONTAINER_MEDIA: str = Field(default="")  # product/background images; falls back to STORAGE_CONTAINER_UPLOADS
	AZURE_STORAGE_ACCOUNT: str = Field(default="")
	AZURE_STORAGE_KEY: str = Field(default="")
	AZURE_STORAGE_CONN_STRING: str = Field(default="")

	# Azure Blob Storage base URL — used by CDN middleware to rewrite blob URLs in responses.
	# Supports a single URL or comma-separated list for multiple storage accounts.
	# Set explicitly in .env, or leave blank to auto-derive from AZURE_STORAGE_ACCOUNT.
	# Example (single):   https://account1.blob.core.windows.net
	# Example (multiple): https://account1.blob.core.windows.net,https://account2.blob.core.windows.net
	AZURE_BLOB_BASE_URL: str = Field(default="")

	@model_validator(mode="after")
	def _derive_blob_base_url(self) -> "Settings":
		if self.AZURE_BLOB_BASE_URL:
			return self
		if self.AZURE_STORAGE_ACCOUNT:
			self.AZURE_BLOB_BASE_URL = f"https://{self.AZURE_STORAGE_ACCOUNT}.blob.core.windows.net"
			return self
		for part in self.AZURE_STORAGE_CONN_STRING.split(";"):
			if part.startswith("AccountName="):
				account = part[len("AccountName="):]
				if account:
					self.AZURE_BLOB_BASE_URL = f"https://{account}.blob.core.windows.net"
					return self
		return self

	@model_validator(mode="after")
	def _validate_storage_backend(self) -> "Settings":
		backend = (self.STORAGE_BACKEND or "azure").strip().lower()
		if backend not in ("azure", "r2"):
			raise ValueError(f"STORAGE_BACKEND must be 'azure' or 'r2', got {self.STORAGE_BACKEND!r}")
		self.STORAGE_BACKEND = backend
		if backend == "r2":
			# Fail at startup, not on the first upload: a half-configured R2 switch
			# must never boot and start handing out URLs for files it cannot write.
			missing = [
				name for name in ("R2_ENDPOINT", "R2_BUCKET", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "CDN_BASE_URL")
				if not (getattr(self, name) or "").strip()
			]
			if missing:
				raise ValueError(f"STORAGE_BACKEND=r2 requires: {', '.join(missing)}")
		return self

	@staticmethod
	def _split_base_urls(value: str) -> list[str]:
		urls: list[str] = []
		for raw in (value or "").split(","):
			url = raw.strip().rstrip("/")
			if url and url not in urls:
				urls.append(url)
		return urls

	def legacy_cdn_base_urls(self) -> list[str]:
		"""Former CDN hosts whose files now live behind CDN_BASE_URL at the same path."""
		current = (self.CDN_BASE_URL or "").rstrip("/")
		return [u for u in self._split_base_urls(self.CDN_LEGACY_BASE_URLS) if u != current]

	def all_blob_base_urls(self) -> list[str]:
		"""Return every base URL that should be rewritten to the CDN URL.

		AZURE_BLOB_BASE_URL supports a comma-separated list for multiple storage
		accounts; CDN_LEGACY_BASE_URLS adds former CDN hosts after a storage move.
		Duplicates and empty strings are removed automatically.
		"""
		urls = self._split_base_urls(self.AZURE_BLOB_BASE_URL)
		for url in self.legacy_cdn_base_urls():
			if url not in urls:
				urls.append(url)
		return urls

	# External model service endpoint
	MODEL_SERVICE_URL: str = Field(default="mock://local")

	# 3D model generation API base URL (env key: 3D_MODEL_API_BASE_URL)
	MODEL_3D_API_BASE_URL: str = Field(
		default="",
		validation_alias=AliasChoices("MODEL_3D_API_BASE_URL", "3D_MODEL_API_BASE_URL"),
	)

	# Azure Monitor / Application Insights
	AZURE_MONITOR_CONN_STR: str = Field(default="")
	ENABLE_APP_INSIGHTS: bool = Field(default=True)
	SAMPLING_RATIO: float = Field(default=0.1)
	ENABLE_LIVE_METRICS: bool = Field(default=False)

	# Public API basic auth
	PUBLIC_API_USERNAME: str = Field(default="public")
	PUBLIC_API_PASSWORD: str = Field(default="public-secret")
	# Google OAuth
	GOOGLE_CLIENT_ID: str = Field(default="") 

	SERVICEBUS_CONNECTION_STRING: str = Field(default="")
	SERVICEBUS_QUEUE_NAME: str = Field(default="")

	# WhatsApp Business API			
	WHATSAPP_ACCESS_TOKEN: str = Field(default="")
	WHATSAPP_PHONE_NUMBER_ID: str = Field(default="")
	WHATSAPP_TEMPLATE_NAME: str = Field(default="")
	WHATSAPP_TEMPLATE_LANGUAGE: str = Field(default="en_US")
	WHATSAPP_API_VERSION: str = Field(default="v18.0")

	# Firebase Cloud Messaging
	FIREBASE_JSON_PATH: str = Field(default="")
	FIREBASE_SERVICE_ACCOUNT_JSON_B64: str = Field(default="")
	FCM_DRY_RUN: bool = Field(default=False)

	# Razorpay Payment Gateway
	RAZORPAY_BASE_URL: str = Field(default="https://api.razorpay.com/v1")
	RAZORPAY_KEY_ID: str = Field(default="")
	RAZORPAY_KEY_SECRET: str = Field(default="")
	# Webhook secret — must match the value set in Razorpay Dashboard → Settings → Webhooks
	RAZORPAY_WEBHOOK_SECRET: str = Field(default="")

	# --- PayPal (subscriptions for customers outside India) ----------------
	# Which gateway a USD checkout uses: "razorpay" (the original USD path,
	# Razorpay international) or "paypal". "razorpay" by default so nothing
	# changes until an environment has its PayPal plans and credentials in
	# place; set USD_GATEWAY=paypal there to switch. India always bills INR
	# through Razorpay, whatever this says.
	USD_GATEWAY: str = Field(default="razorpay")
	# https://api-m.sandbox.paypal.com (sandbox) or https://api-m.paypal.com
	# (live). No default on purpose: the deploy workflows skip an empty
	# variable, and a forgotten one must leave PayPal switched off rather than
	# point a dev environment at live PayPal.
	PAYPAL_BASE_URL: str = Field(default="")
	PAYPAL_CLIENT_ID: str = Field(default="")
	PAYPAL_CLIENT_SECRET: str = Field(default="")
	# The ID PayPal shows for the webhook (Developer Dashboard → the app →
	# Webhooks). Needed to verify that an event really came from PayPal;
	# empty = every webhook is refused.
	PAYPAL_WEBHOOK_ID: str = Field(default="")

	def usd_gateway(self) -> str:
		"""'paypal' or 'razorpay' — anything unrecognised is 'razorpay'."""
		return "paypal" if self.USD_GATEWAY.strip().lower() == "paypal" else "razorpay"

	# Notification thresholds
	QUOTA_NOTIFICATION_THRESHOLDS: str = Field(default="75,90,100")
	SUBSCRIPTION_EXPIRY_REMINDER_DAYS: str = Field(default="5,1,0")

	def quota_notification_thresholds(self) -> list[int]:
		return self._parse_int_list(self.QUOTA_NOTIFICATION_THRESHOLDS)

	def subscription_expiry_reminder_days(self) -> list[int]:
		return self._parse_int_list(self.SUBSCRIPTION_EXPIRY_REMINDER_DAYS)

	@staticmethod
	def _parse_int_list(raw: str) -> list[int]:
		values: list[int] = []
		for part in raw.split(","):
			part = part.strip()
			if not part:
				continue
			try:
				value = int(part)
			except ValueError:
				continue
			if value not in values:
				values.append(value)
		return values

	# WebSocket LISTEN/NOTIFY
	WS_NOTIFY_CHANNEL: str = Field(default="tbl_product_status")

	# 3D GPU cold-start duration in seconds (default 720 = 12 min).
	# Override via GPU_COLD_START_SECONDS env var per environment.
	GPU_COLD_START_SECONDS: int = Field(default=720)

	# OpenAI — GPT-4o Vision for AI suggestions
	# In Azure App Service, override via env vars: OPENAI_API_KEY, OPENAI_MODEL, OPENAI_MAX_TOKENS
	OPENAI_API_KEY: str = Field(default="")
	OPENAI_CHAT_URL: str = Field(default="https://api.openai.com/v1/chat/completions")
	OPENAI_MODEL: str = Field(default="gpt-4o")
	OPENAI_USE_AZURE: bool = Field(default=False)
	OPENAI_MAX_TOKENS: int = Field(default=200)
	# Max AI calls per user per minute before HTTP 429 is returned
	OPENAI_RATE_LIMIT_PER_MINUTE: int = Field(default=5)
	# Max retry attempts on OpenAI 429/5xx before giving up
	OPENAI_MAX_RETRIES: int = Field(default=3)
	# Per-request HTTP timeout in seconds (applies to each attempt, not the total)
	OPENAI_TIMEOUT_SECONDS: int = Field(default=30)
	# Root log level for application loggers. Also controls what reaches the
	# console: without a stream handler at this level, INFO logs land only in
	# .server.log and a developer watching the terminal sees nothing.
	LOG_LEVEL: str = Field(default="INFO")
	# Per-request HTTP client logs (httpx). Useful when debugging an outbound
	# provider call — it prints the exact URL and status — but noisy otherwise.
	LOG_HTTP_REQUESTS: bool = Field(default=True)

	# fal.ai API key for server-side model calls such as SAM2 image segmentation.
	FAL_KEY: str = Field(default="")
	# Max outbound SAM2 calls to fal.ai per minute, across ALL users. fal.ai
	# rate-limits per API key, so this mirrors the upstream constraint; the
	# per-user limit below is a separate, fairness concern. Confirm the real
	# ceiling for your fal tier before raising it.
	FAL_SEGMENT_RATE_LIMIT_PER_MINUTE: int = Field(default=5)
	# Max /ai/image-segment calls per user per minute before HTTP 429 is returned.
	# Deliberately separate from OPENAI_RATE_LIMIT_PER_MINUTE: SAM2 runs are billed
	# by fal.ai and are far slower than a GPT-4o suggestion, so the two budgets are
	# tuned independently.
	SEGMENTATION_RATE_LIMIT_PER_MINUTE: int = Field(default=5)
	# How many segmentation attempts the UI offers per uploaded image.
	#
	# Served to the portal via GET /ai/segmentation-config so the number lives in
	# one place instead of being hardcoded in both the API and the frontend.
	#
	# ENFORCED BY THE FRONTEND ONLY — the API does not count attempts per image.
	# A caller hitting /ai/image-segment directly is bounded only by
	# SEGMENTATION_RATE_LIMIT_PER_MINUTE, and the count resets whenever the user
	# reloads the page. This is a UX guardrail against over-clicking, not a spend
	# control; bounding fal.ai cost would need server-side per-image state.
	SEGMENTATION_MAX_ATTEMPTS_PER_IMAGE: int = Field(default=5)

	# Tripo's OWN API (openapi.tripo3d.ai), separate from the Tripo model we call
	# through fal. Only this direct integration exposes `generate_parts`, which
	# produces a segmented mesh — fal's wrapper has no such parameter.
	TRIPO_API_KEY: str = Field(default="", description="Bearer token for Tripo's direct API.")
	TRIPO_API_BASE_URL: str = Field(default="https://openapi.tripo3d.ai/v3")
	# Geometry and texture use different model versions on purpose: Tripo
	# documents the v3.0 texture model as the recommended pairing for BOTH v3.0
	# and v3.1 geometry — there is no v3.1 texture model.
	TRIPO_GEOMETRY_MODEL: str = Field(default="v3.1-20260211")
	TRIPO_TEXTURE_MODEL: str = Field(default="v3.0-20250812")
	# Two chained long-running tasks, so this covers both stages plus queueing.
	TRIPO_MAX_WAIT_SECONDS: float = Field(default=1800.0)

	# USDZ Azure Container Apps Job — triggers the GLB -> USDZ converter job.
	# Use the SAME values as the SAM-3D service so it hits the SAME job.
	# Auth is via DefaultAzureCredential (Managed Identity on Azure; locally set
	# AZURE_CLIENT_ID / AZURE_CLIENT_SECRET / AZURE_TENANT_ID). If any of these
	# four are empty the trigger logs a warning and no-ops.
	AZURE_SUBSCRIPTION_ID: str = Field(default="", description="Azure Subscription ID — used to trigger the USDZ converter job.")
	AZURE_RESOURCE_GROUP: str = Field(default="", description="Azure Resource Group that contains the USDZ converter job.")
	AZURE_JOB_NAME: str = Field(default="", description="Azure Container Apps Job name for GLB -> USDZ conversion.")
	AZURE_JOB_IMAGE: str = Field(default="", description="Container image used by the USDZ converter job.")

	# Draco mesh compression for fal-generated GLBs, via the glTF-Transform Node.js
	# toolchain (scripts/glb_compress). Runs after the GLB is downloaded from fal
	# and before it is uploaded to Azure. On failure the original GLB is uploaded
	# instead, so disabling this only stops compression from being attempted.
	# --- Product Configurator baking -------------------------------------
	# A bake commits bake_status='baking' and then spends tens of seconds on
	# network and CPU. If the replica is recycled in that window the row stays
	# 'baking' forever, so a sweep reclaims anything older than this.
	# 15 minutes per docs/configurator/baking.md section 4.3.
	CONFIGURATOR_BAKE_STALE_AFTER_SECONDS: int = Field(
		default=15 * 60,
		description="A bake still in `baking` after this long is treated as lost.",
	)
	# Same cadence as the subscription deactivation loop.
	CONFIGURATOR_BAKE_SWEEP_INTERVAL_SECONDS: int = Field(
		default=5 * 60,
		description="How often the stale-bake sweep runs.",
	)
	# Rows reclaimed per sweep, so one sweep cannot flood the single-slot runner.
	CONFIGURATOR_BAKE_SWEEP_BATCH: int = Field(
		default=20,
		description="Maximum stale bakes reclaimed per sweep.",
	)
	# AUTOMATIC recovery attempts only. An explicit seller-requested bake is
	# never blocked by this. 3 per docs/configurator/baking.md section 4.5.
	CONFIGURATOR_MAX_AUTOMATIC_BAKE_ATTEMPTS: int = Field(
		default=3,
		description="Automatic bake attempts before recovery gives up and fails the row.",
	)

	# --- Product Configurator model variants (ADR-014) ---------------------
	# ON by default (product decision, 2026-09-23). Every environment running
	# this build therefore needs tbl_product_model_variants and the nullable
	# tbl_product_parts.variant_id (migration e3b9c6a1d27f): with the flag on
	# and the table missing, the variant routes AND the public shopper payload
	# fail. Set ENABLE_MODEL_VARIANTS=false to hold an environment back.
	ENABLE_MODEL_VARIANTS: bool = Field(
		default=True,
		description="Enable the Configurator model-variant endpoints.",
	)
	# Per-variant USDZ for iOS AR, off by default: it needs the converter image
	# that accepts --model-variant-id, and one job run per uploaded variant.
	# While this is off, usdz_url stays null and the viewer hides AR for that
	# shape; switching it on later converts variants uploaded from then on.
	ENABLE_VARIANT_USDZ: bool = Field(
		default=False,
		description="Request a USDZ conversion after a model-variant upload.",
	)
	# The whole upload is held in memory for inspection and compression.
	MAX_VARIANT_GLB_BYTES: int = Field(
		default=150 * 1024 * 1024,
		description="Largest model-variant GLB accepted, in bytes.",
	)
	MAX_VARIANT_THUMBNAIL_BYTES: int = Field(
		default=5 * 1024 * 1024,
		description="Largest model-variant thumbnail accepted, in bytes.",
	)

	# --- Configuration dimensions (ADR-017) ---------------------------------
	# ON by default, like model variants: every environment running this build
	# needs the three tables and tbl_shopify_products.dimension_mapping
	# (migration d2f8b4c6a1e3, or the SQL script). With the flag on and the
	# tables missing, the configuration routes and the public configurator
	# payload fail. Set ENABLE_CONFIGURATION_DIMENSIONS=false to hold an
	# environment back: the routes then answer 404 and no payload reads the
	# tables. Also needs ENABLE_MODEL_VARIANTS.
	ENABLE_CONFIGURATION_DIMENSIONS: bool = Field(
		default=True,
		description="Enable configuration dimensions (Capacity x Layout) on model variants.",
	)
	CONFIGURATION_MAX_DIMENSIONS: int = Field(default=5, description="Dimensions per product.")
	CONFIGURATION_MAX_VALUES: int = Field(default=50, description="Values per dimension.")
	CONFIGURATION_MAX_MODELS: int = Field(default=500, description="Configured models per product.")

	# --- Layout from photo: model-variant generations (ADR-015) -----------
	# Rides on ENABLE_MODEL_VARIANTS; there is no separate flag.
	# Generations running at once per replica. fal does the work remotely, but
	# each finished GLB is held in memory for inspection and upload.
	GENERATION_CONCURRENCY: int = Field(
		default=2,
		description="Model-variant generations run concurrently per replica.",
	)
	# A queued/generating row older than this is presumed dead with its
	# replica and marked failed. Comfortably above fal's own poll ceiling
	# (600 s) plus download and upload.
	GENERATION_STALE_AFTER_SECONDS: int = Field(
		default=30 * 60,
		description="Age after which an in-flight generation is marked failed.",
	)
	GENERATION_SWEEP_INTERVAL_SECONDS: int = Field(
		default=5 * 60,
		description="How often the stale-generation sweep runs.",
	)
	GENERATION_SWEEP_BATCH: int = Field(
		default=50,
		description="Maximum rows the stale-generation sweep handles per pass.",
	)
	# Unaccepted candidates are discarded (blob deleted) after this many days.
	GENERATION_CANDIDATE_TTL_DAYS: int = Field(
		default=30,
		description="Days an unaccepted candidate GLB is kept.",
	)
	# Largest source photo read back to make a layout-tile thumbnail.
	GENERATION_MAX_SOURCE_IMAGE_BYTES: int = Field(
		default=25 * 1024 * 1024,
		description="Largest source image read to build a thumbnail, in bytes.",
	)

	# --- 3D Agent (AI Assistant) billing — sql/create_agent_billing.sql -----
	# A chat message is charged by the LLM tokens it actually used:
	#   credits = CEIL(cost_usd x AGENT_BILLING_MULTIPLIER / AGENT_CREDIT_USD_VALUE)
	# with cost_usd from tbl_llm_model_prices. The message runs on a credit hold
	# that grows by AGENT_HOLD_CHUNK_CREDITS at a time. A seller with any credit
	# left can send a message and it always runs to the end, so the last one may
	# take the balance below zero (by at most AGENT_MAX_CREDITS_PER_MESSAGE);
	# nothing more is allowed until credits are added, and a renewal carries
	# the overdraft forward. Each settled row records the rates
	# it was billed at, so changing these never rewrites an old bill.
	#
	# OFF by default: it needs tbl_agent_usage and tbl_llm_model_prices
	# (sql/create_agent_billing.sql). With it on and the tables missing, every
	# AI-credit check — product creation included — fails, because open holds
	# are subtracted from the available credits. Turn it on per environment
	# only after that script has been applied there.
	ENABLE_AGENT_BILLING: bool = Field(
		default=False,
		description="Enable AI Assistant credit holds and billing (needs sql/create_agent_billing.sql).",
	)
	AGENT_BILLING_MULTIPLIER: float = Field(
		default=2.0,
		description="Credits charged per unit of actual LLM cost (2.0 = twice the cost).",
	)
	AGENT_CREDIT_USD_VALUE: float = Field(
		default=0.01,
		description="Internal USD value of one AI credit.",
	)
	AGENT_MIN_CREDITS: int = Field(
		default=1,
		description="Least a settled (charged) chat message costs, in credits.",
	)
	AGENT_HOLD_CHUNK_CREDITS: int = Field(
		default=3,
		description="Credits added to a running message's hold at a time.",
	)
	AGENT_MAX_CREDITS_PER_MESSAGE: int = Field(
		default=30,
		description="Safety limit for one chat message, protecting the seller's balance.",
	)
	# A hold still open after this is presumed dead with its agent turn and is
	# released by the sweep. Comfortably above the portal proxy's 25-minute
	# upstream timeout for one agent turn.
	AGENT_HOLD_TTL_MINUTES: int = Field(
		default=30,
		description="Minutes after which an unsettled credit hold is released.",
	)
	# Free-plan sellers get this many AI Assistant messages at no charge, once
	# per account (not per month). After that a message needs credits like any
	# other, which a free plan does not include, so the seller must upgrade.
	# A free message is recorded with multiplier 0 (billed at zero). A message
	# that failed does not use one up. 0 turns the allowance off.
	AGENT_FREE_MESSAGES: int = Field(
		default=5,
		ge=0,
		description="Free AI Assistant messages per free-plan account (0 = none).",
	)
	# Shared secret the 3D Agent sends as X-Agent-Usage-Key on the internal
	# hold-extend / settle endpoints. Empty = those endpoints refuse every call.
	AGENT_USAGE_KEY: str = Field(
		default="",
		description="Service key for the 3D Agent's internal billing calls.",
	)

	# --- Shopify integration (docs/shopify-integration/spec.md, ADR-016) --
	# ON by default (product decision, 2026-09-29). Every environment running
	# this build therefore needs the Shopify tables (migration c9e5a3b1d8f6, or
	# the equivalent SQL) and tbl_api_keys (a5c1e9d4b7f2): with the flag on and
	# the tables missing, the /integrations/shopify routes and the public
	# Shopify payload fail. Set ENABLE_SHOPIFY_INTEGRATION=false to hold an
	# environment back — every Shopify route then answers 404.
	ENABLE_SHOPIFY_INTEGRATION: bool = Field(
		default=True,
		description="Enable the Shopify integration endpoints.",
	)
	# Largest Shopify image copied into Rivollo storage, in bytes.
	SHOPIFY_IMAGE_MAX_BYTES: int = Field(
		default=20 * 1024 * 1024,
		description="Largest Shopify image imported, in bytes.",
	)
	SHOPIFY_IMAGE_TIMEOUT_SECONDS: float = Field(
		default=20.0,
		description="Timeout for downloading one Shopify image.",
	)
	# The public viewer site (Rivollo.Viewer.Portal), e.g. https://view.rivollo.com.
	# The viewer link is VIEWER_BASE_URL + "/" + public_id. Empty = no link returned.
	VIEWER_BASE_URL: str = Field(
		default="",
		description="Base URL of the public product viewer.",
	)

	# --- API keys for third-party integrations (docs/api_keys.md) ---------
	# A seller may hold this many usable (not revoked, not expired) keys.
	API_KEY_MAX_ACTIVE_PER_USER: int = Field(
		default=10,
		description="Maximum active API keys per user.",
	)
	# last_used_at is written at most this often per key, so a busy
	# integration does not turn every request into a database write.
	API_KEY_LAST_USED_RESOLUTION_SECONDS: int = Field(
		default=60,
		description="Minimum seconds between last_used_at writes for one key.",
	)
	# Failed API-key authentications allowed per IP per minute before 429.
	# Per-process, like the OTP limiter; defence in depth only — a key has
	# 192 random bits, so guessing is not a practical attack.
	API_KEY_AUTH_FAILURES_PER_IP_PER_MINUTE: int = Field(
		default=30,
		description="Failed API-key authentications per IP per minute before 429.",
	)

	ENABLE_DRACO_COMPRESSION: bool = Field(default=True, description="Compress generated GLBs with Draco before upload to Azure.")

	# Draco-compressed glTF package (model.gltf + model.bin + textures) stored as
	# a SINGLE .zip, alongside — never instead of — the Draco GLB at asset id 9.
	# Produced from the ORIGINAL generated GLB in the same glTF-Transform pass as
	# the GLB, so the two describe identical geometry and share material indices.
	#
	# The client downloads the zip and unpacks it in the browser; no 3D loader
	# reads a zip natively. If you ever want a URL a viewer can consume directly,
	# that is asset 9 (GLB) — or serve the package unzipped.
	#
	# Entirely non-fatal: if this fails the product still completes with its GLB
	# exactly as before, so turning it off only stops the extra artifact being
	# built. Requires sql/add_gltf_draco_asset_type.sql to have been applied.
	ENABLE_GLTF_DRACO_PACKAGE: bool = Field(default=True, description="Also store a Draco-compressed glTF package (as a .zip) for generated meshes.")
	# tbl_asset id for the gltf_draco type. Must match the row inserted by
	# sql/add_gltf_draco_asset_type.sql (17 unless that script had to allocate
	# a different id in this environment).
	GLTF_DRACO_ASSET_ID: int = Field(default=17, description="tbl_asset id of the Draco glTF package type.")
	# Input length caps
	AI_USER_PROMPT_MAX_CHARS: int = Field(default=500)
	AI_USER_INPUT_NAME_MAX_CHARS: int = Field(default=100)
	AI_USER_INPUT_DESC_MAX_CHARS: int = Field(default=500)
	AI_LINK_URL_MAX_CHARS: int = Field(default=500)
	




settings = Settings()
