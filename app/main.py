from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import asyncio
import logging
import time
from contextlib import asynccontextmanager, suppress
from typing import Optional
from uuid import UUID
import os
import sys

from opentelemetry.trace import get_current_span

from app.core.config import settings
from app.services.image_moderation_service import ContentPolicyViolation
from app.api.routes.auth import router as auth_router
from app.api.routes.users import router as users_router
from app.api.routes.products import router as products_router, public_router as public_products_router, public_noauth_router as public_products_noauth_router, v2_router as products_v2_router
from app.api.routes.uploads import router as uploads_router
from app.api.routes.jobs import router as jobs_router
from app.api.routes.assets import router as assets_router
from app.api.routes.subscriptions import router as subscriptions_router
from app.api.routes.galleries import router as galleries_router
from app.api.routes.branding import router as branding_router
from app.api.routes.analytics import router as analytics_router
from app.api.routes.dashboard import router as dashboard_router
from app.api.routes.search import router as search_router
from app.api.routes.health import router as health_router
from app.api.routes.hotspots import router as hotspots_router
from app.api.routes.color_variants import router as color_variants_router
from app.api.routes.configurator import router as configurator_router, public_router as configurator_public_router
from app.api.routes.dimensions import router as dimensions_router
from app.api.routes.product_links import router as product_links_router
from app.api.routes.support import router as support_router
from app.api.routes.link_share import router as link_share_router
from app.api.routes.razorpay_subscriptions import router as razorpay_subscriptions_router
from app.api.routes.usd_subscriptions import router as usd_subscriptions_router
from app.api.routes.paypal_subscriptions import router as paypal_subscriptions_router
from app.api.routes.pricing import router as pricing_router
from app.api.routes.payments import router as payments_router
from app.api.routes.ai import router as ai_router
from app.api.routes.notifications import router as notifications_router
from app.api.routes.login_otp import router as login_otp_router
from app.api.routes.api_keys import router as api_keys_router
from app.api.routes.agent_billing import router as agent_billing_router
from app.api.routes.shopify import (
    portal_router as shopify_portal_router,
    public_router as shopify_public_router,
    router as shopify_router,
)
from app.utils.envelopes import api_success, api_error
from app.core.db import init_engine_and_session, token_refresh_loop, dispose_engine
from app.middleware.cdn import BlobToCdnMiddleware
from app.api.websocket.broadcaster import broadcaster
from app.api.websocket.product_status import track_product_status


# ---------------------------------------------------------------------------
# Module-level logger (used in lifespan + request middleware)
# ---------------------------------------------------------------------------
_logger = logging.getLogger("rivollo.api")

# ---------------------------------------------------------------------------
# Background task: periodic subscription deactivation
# ---------------------------------------------------------------------------
# Runs every 5 minutes.
# Marks subscriptions whose current_period_end has passed as 'canceled'
# and revokes their licenses, returning users to the free plan.
_DEACTIVATION_INTERVAL_SECONDS = 5 * 60  # 5 minutes


async def _deactivation_loop() -> None:
    """Infinite asyncio loop that runs the deactivation job periodically.

    - Waits DEACTIVATION_INTERVAL_SECONDS before the first run (gives the server
      time to fully initialise on startup).
    - Opens its own DB session for each run (independent from request sessions).
    - Never raises — any error is caught and logged inside the service.
    """
    from app.services.subscription_deactivation_service import (
        SubscriptionDeactivationService,
    )
    from app.core.db import get_db

    _bg_logger = logging.getLogger("rivollo.deactivation_loop")
    _bg_logger.info("Subscription deactivation loop started (interval=%ds).",
                    _DEACTIVATION_INTERVAL_SECONDS)
    while True:
        await asyncio.sleep(_DEACTIVATION_INTERVAL_SECONDS)
        try:
            async for db in get_db():
                await SubscriptionDeactivationService.run_deactivation_job(db)
        except Exception as exc:
            _bg_logger.exception("Deactivation loop outer error (will retry): %s", exc)


# ---------------------------------------------------------------------------
# Background task: Configurator stale-bake recovery
# ---------------------------------------------------------------------------
# A Configurator bake commits bake_status='baking' and then spends tens of
# seconds on network and CPU. If this replica is recycled in that window the row
# stays 'baking' forever and the seller sees a permanent spinner. The sweep moves
# those rows back to 'pending' and re-enqueues them, or fails them once the
# automatic attempt cap is reached.
#
# Deliberately the SAME shape as _deactivation_loop above rather than a second
# scheduler: one startup pass, then a periodic loop, each with its own session.


async def _run_configurator_bake_sweep(label: str) -> None:
    """One sweep pass. Never raises."""
    from app.core.db import get_db
    from app.services.configurator.bake_service import BakeService

    _bake_logger = logging.getLogger("rivollo.configurator_bake_sweep")
    try:
        async for db in get_db():
            report = await BakeService.recover_stale_bakes(db)
            if report.acted:
                _bake_logger.info(
                    "%s: examined=%d requeued=%d exhausted=%d skipped=%d",
                    label,
                    report.examined,
                    len(report.requeued),
                    len(report.exhausted),
                    len(report.skipped),
                )
            break
    except Exception as exc:
        _bake_logger.exception("%s failed (will retry next interval): %s", label, exc)


async def _configurator_bake_sweep_loop() -> None:
    """Periodic stale-bake recovery, mirroring _deactivation_loop's contract.

    - Waits one interval before the first run; the startup pass in lifespan has
      already handled anything left over from the previous process.
    - Opens its own DB session per run.
    - Never raises.
    """
    interval = settings.CONFIGURATOR_BAKE_SWEEP_INTERVAL_SECONDS
    _bake_logger = logging.getLogger("rivollo.configurator_bake_sweep")
    _bake_logger.info("Configurator stale-bake sweep started (interval=%ds).", interval)
    while True:
        await asyncio.sleep(interval)
        await _run_configurator_bake_sweep("periodic stale-bake sweep")


# ---------------------------------------------------------------------------
# Background task: stale model-variant generation recovery (ADR-015)
# ---------------------------------------------------------------------------
# Same shape as the bake sweep above. A generation commits status='generating'
# and then waits minutes on fal; a recycled replica would leave it there
# forever. The sweep fails such rows (no silent re-run of paid work) and
# discards unaccepted candidates past their TTL.


async def _run_generation_sweep(label: str) -> None:
    """One sweep pass. Never raises."""
    from app.core.db import get_db
    from app.services.configurator.model_variant_generation_service import (
        ModelVariantGenerationService,
    )

    _gen_logger = logging.getLogger("rivollo.generation_sweep")
    if not settings.ENABLE_MODEL_VARIANTS:
        return
    try:
        async for db in get_db():
            report = await ModelVariantGenerationService.recover_stale(db)
            if report.acted:
                _gen_logger.info(
                    "%s: interrupted=%d expired=%d",
                    label,
                    len(report.interrupted),
                    len(report.expired),
                )
            break
    except Exception as exc:
        _gen_logger.exception("%s failed (will retry next interval): %s", label, exc)


async def _generation_sweep_loop() -> None:
    interval = settings.GENERATION_SWEEP_INTERVAL_SECONDS
    logging.getLogger("rivollo.generation_sweep").info(
        "Stale-generation sweep started (interval=%ds).", interval
    )
    while True:
        await asyncio.sleep(interval)
        await _run_generation_sweep("periodic stale-generation sweep")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan — runs startup logic, yields, then shutdown logic."""
    # --- Startup ---
    init_engine_and_session()

    _token_task = None
    if settings.USE_MANAGED_IDENTITY:
        _token_task = asyncio.create_task(token_refresh_loop())
        _logger.info("Managed Identity token refresh task started.")

    await broadcaster.start()

    deactivation_task = asyncio.create_task(_deactivation_loop())
    _logger.info("Background subscription deactivation task started.")

    # Reclaim any bake the previous process abandoned mid-flight, before serving
    # traffic. Awaited rather than spawned: it is one indexed query over the
    # handful of rows in flight, and a seller polling immediately after a deploy
    # should not be told "baking" about work that died with the old replica.
    await _run_configurator_bake_sweep("startup stale-bake sweep")

    bake_sweep_task = asyncio.create_task(_configurator_bake_sweep_loop())
    _logger.info("Configurator stale-bake sweep task started.")

    await _run_generation_sweep("startup stale-generation sweep")
    generation_sweep_task = asyncio.create_task(_generation_sweep_loop())

    yield  # <-- app is live here

    generation_sweep_task.cancel()
    with suppress(asyncio.CancelledError):
        await generation_sweep_task

    # --- Shutdown ---
    deactivation_task.cancel()
    with suppress(asyncio.CancelledError):
        await deactivation_task
    _logger.info("Background subscription deactivation task stopped.")

    bake_sweep_task.cancel()
    with suppress(asyncio.CancelledError):
        await bake_sweep_task
    _logger.info("Configurator stale-bake sweep task stopped.")

    if _token_task is not None:
        _token_task.cancel()
        with suppress(asyncio.CancelledError):
            await _token_task
        _logger.info("Managed Identity token refresh task stopped.")

    await broadcaster.stop()
    await dispose_engine()


app = FastAPI(title=settings.APP_NAME, lifespan=lifespan)

# Ensure we also write logs to a local file `.server.log`
def _configure_logging() -> None:
	"""Send application logs to BOTH .server.log and the console."""
	root_logger = logging.getLogger()
	server_log_path = os.path.join(os.getcwd(), ".server.log")
	already_added = False
	for h in root_logger.handlers:
		try:
			base = getattr(h, "baseFilename", None)
			if base and os.path.abspath(base) == os.path.abspath(server_log_path):
				already_added = True
				break
		except Exception:
			continue
	if not already_added:
		fh = logging.FileHandler(server_log_path, encoding="utf-8")
		fh.setLevel(logging.INFO)
		formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
		fh.setFormatter(formatter)
		root_logger.addHandler(fh)

	# --- Console output -------------------------------------------------
	# Without this, every application log lands ONLY in .server.log and a
	# developer watching the terminal sees nothing but uvicorn's access lines.
	# Tagged with a marker attribute because --reload re-imports this module and
	# would otherwise stack a new handler on every code change, duplicating
	# every log line N times.
	_CONSOLE_MARKER = "_rivollo_console"
	has_console = any(getattr(h, _CONSOLE_MARKER, False) for h in root_logger.handlers)
	if not has_console:
		sh = logging.StreamHandler(sys.stdout)
		sh.setFormatter(
			logging.Formatter("%(asctime)s %(levelname)-7s %(name)s  %(message)s")
		)
		setattr(sh, _CONSOLE_MARKER, True)
		root_logger.addHandler(sh)

	level = getattr(logging, (settings.LOG_LEVEL or "INFO").upper(), logging.INFO)
	root_logger.setLevel(level)

	# httpx logs one line per outbound request — exactly what you want when
	# debugging a provider call (it shows the URL and status), so it is on by
	# default and can be silenced via config.
	logging.getLogger("httpx").setLevel(
		logging.INFO if settings.LOG_HTTP_REQUESTS else logging.WARNING
	)
	# These are chatty at INFO and rarely what anyone is looking for.
	logging.getLogger("httpcore").setLevel(logging.WARNING)
	logging.getLogger("azure.core.pipeline.policies.http_logging_policy").setLevel(
		logging.WARNING
	)
try:
	if settings.ENABLE_APP_INSIGHTS and settings.AZURE_MONITOR_CONN_STR:
		from azure.monitor.opentelemetry import configure_azure_monitor
		from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
		from opentelemetry.instrumentation.logging import LoggingInstrumentor

		configure_azure_monitor(
			connection_string=settings.AZURE_MONITOR_CONN_STR,
			sampling_ratio=settings.SAMPLING_RATIO,
			enable_live_metrics=settings.ENABLE_LIVE_METRICS,
			service_name="rivollo-application-server-api",
		)
		# Include trace/span ids in stdlib logging records
		LoggingInstrumentor().instrument(set_logging_format=True)
		# Instrument FastAPI — exclude health check paths to avoid noise
		FastAPIInstrumentor.instrument_app(
			app,
			excluded_urls="/health,/health/ready,/health/live",
		)
		_logger.info("Azure Monitor telemetry is enabled")
except Exception as telemetry_exc:
	# Do not block app startup if telemetry fails
	logging.getLogger(__name__).warning("Failed to initialize Azure Monitor telemetry: %s", telemetry_exc)

# Configure logging (file + console) regardless of telemetry
_configure_logging()

# CORS (adjust for real origins later)
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)

# Rewrite Azure Blob Storage URLs → CDN URLs in all JSON responses.
# No-op when AZURE_STORAGE_ACCOUNT or CDN_BASE_URL is not configured.
app.add_middleware(BlobToCdnMiddleware)

# Normalize API prefix (must not end with '/')
_api_prefix = settings.API_PREFIX.rstrip("/")

# Include routers
app.include_router(health_router, prefix=_api_prefix)
app.include_router(auth_router, prefix=_api_prefix)
app.include_router(users_router, prefix=_api_prefix)
app.include_router(subscriptions_router, prefix=_api_prefix)
app.include_router(products_router, prefix=_api_prefix)
app.include_router(public_products_router, prefix=_api_prefix)
app.include_router(public_products_noauth_router, prefix=_api_prefix)
app.include_router(products_v2_router, prefix=f"{_api_prefix}/v2")
app.include_router(galleries_router, prefix=_api_prefix)
app.include_router(branding_router, prefix=_api_prefix)
app.include_router(analytics_router, prefix=_api_prefix)
app.include_router(dashboard_router, prefix=_api_prefix)
app.include_router(search_router, prefix=_api_prefix)
app.include_router(uploads_router, prefix=_api_prefix)
app.include_router(jobs_router, prefix=_api_prefix)
app.include_router(assets_router, prefix=_api_prefix)
app.include_router(hotspots_router, prefix=_api_prefix)
app.include_router(color_variants_router, prefix=_api_prefix)
app.include_router(configurator_router, prefix=_api_prefix)
app.include_router(configurator_public_router, prefix=_api_prefix)
app.include_router(dimensions_router, prefix=_api_prefix)
app.include_router(product_links_router, prefix=_api_prefix)
app.include_router(support_router, prefix=_api_prefix)
app.include_router(link_share_router, prefix=_api_prefix)
app.include_router(razorpay_subscriptions_router, prefix=_api_prefix)
app.include_router(usd_subscriptions_router, prefix=_api_prefix)
app.include_router(paypal_subscriptions_router, prefix=_api_prefix)
app.include_router(pricing_router, prefix=_api_prefix)
app.include_router(payments_router, prefix=_api_prefix)
app.include_router(ai_router, prefix=_api_prefix)
app.include_router(notifications_router, prefix=_api_prefix)
app.include_router(login_otp_router, prefix=_api_prefix)
app.include_router(api_keys_router, prefix=_api_prefix)
app.include_router(agent_billing_router, prefix=_api_prefix)
app.include_router(shopify_router, prefix=_api_prefix)
app.include_router(shopify_portal_router, prefix=_api_prefix)
app.include_router(shopify_public_router, prefix=_api_prefix)



_HEALTH_PATHS = {"/health", "/health/ready", "/health/live"}

# Structured request logging (includes trace correlation where available)
@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
	if request.url.path in _HEALTH_PATHS:
		return await call_next(request)
	start_time = time.perf_counter()
	client_ip: Optional[str] = request.headers.get("x-forwarded-for") or request.client.host if request.client else None
	user_agent: Optional[str] = request.headers.get("user-agent")
	try:
		response = await call_next(request)
		return response
	except Exception as e:
		# Log here as well; handler below will also run
		_current_span = get_current_span()
		trace_id_int = _current_span.get_span_context().trace_id if _current_span else 0
		trace_id = f"{trace_id_int:032x}" if trace_id_int else None
		_logger.exception(
			"Unhandled exception during request",
			extra={
				"http.method": request.method,
				"http.route": request.url.path,
				"net.peer.ip": client_ip,
				"http.user_agent": user_agent,
				"trace_id": trace_id,
			},
		)
		raise
	finally:
		elapsed_ms = (time.perf_counter() - start_time) * 1000.0
		_current_span = get_current_span()
		trace_id_int = _current_span.get_span_context().trace_id if _current_span else 0
		trace_id = f"{trace_id_int:032x}" if trace_id_int else None
		try:
			status_code = response.status_code  # type: ignore[name-defined]
		except Exception:
			status_code = None
		_logger.info(
			"HTTP request",
			extra={
				"http.method": request.method,
				"http.route": request.url.path,
				"http.status_code": status_code,
				"http.duration_ms": round(elapsed_ms, 2),
				"net.peer.ip": client_ip,
				"http.user_agent": user_agent,
				"trace_id": trace_id,
			},
		)


# Startup is now handled by the lifespan context manager above.
# The legacy @app.on_event("startup") decorator is removed.


@app.exception_handler(ContentPolicyViolation)
async def content_policy_violation_handler(request: Request, exc: ContentPolicyViolation):
	# 422 for a rejected image, 403 once the account has been suspended. Uses
	# the api_error envelope so the portal can branch on error.code.
	return JSONResponse(
		status_code=exc.status_code,
		content=api_error(code=exc.code, message=exc.message, details=exc.details()),
	)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
	_current_span = get_current_span()
	trace_id_int = _current_span.get_span_context().trace_id if _current_span else 0
	trace_id = f"{trace_id_int:032x}" if trace_id_int else None
	_logger.exception(
		"Unhandled exception",
		extra={
			"http.method": request.method,
			"http.route": request.url.path,
			"trace_id": trace_id,
		},
	)
	return JSONResponse(status_code=500, content=api_error(code="INTERNAL_SERVER_ERROR", message="An unexpected error occurred"))


@app.get("/")
async def root():
	return api_success({"service": settings.APP_NAME, "status": "ok"})


# ---------------------------------------------------------------------------
# WebSocket — real-time product status tracking
# ---------------------------------------------------------------------------
# No auth required: product IDs are UUIDs (128-bit random, not guessable).
# FastAPI validates UUID format before calling the handler — malformed IDs
# return 422 automatically.
#
# Browser connects to: ws://<host>/ws/products/<uuid>/status
# ---------------------------------------------------------------------------
@app.websocket("/ws/products/{product_id}/status")
async def product_status_ws(websocket: WebSocket, product_id: UUID):
    await websocket.accept()
    await track_product_status(websocket, product_id)
