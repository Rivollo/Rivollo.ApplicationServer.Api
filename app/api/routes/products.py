"""Product management routes."""

import io
import logging
import os
import secrets
import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel
from sqlalchemy import and_, delete, desc, func, or_, select, cast, String, insert, update, text
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from app.api.deps import CurrentUser, DB, get_current_user, get_db
from app.core.config import settings
from app.models.models import (
    AssetStatic,
    Background,
    BackgroundType,
    Configurator,
    CurrencyType,
    Hotspot,
    HotspotType,
    Product,
    ProductAsset,
    ProductAssetMapping,
    ProductLink,
    ProductStatus,
    PublishLink,
)
from app.schemas.products import (
    BackgroundResponse,
    BackgroundsResponse,
    BackgroundTypeResponse,
    BackgroundTypesResponse,
    ConfiguratorSettings,
    CurrencyTypeResponse,
    CurrencyTypesResponse,
    DisableProductRequest,
    DisableProductResponse,
    HotspotPosition,
    HotspotTypeResponse,
    HotspotTypesResponse,
    ProductAssetsData,
    ProductAssetsHotspot,
    ProductAssetsResponse,
    ProductMeshItem,
    ProductCreate,
    ProductCreateWithImageUrls,
    ProductCreateWithFalImage,
    ProductCreateWithParts,
    ProductDetailsUpdate,
    ProductImageItem,
    ProductOriginalImageUploadResponse,
    ProductLinkCreate,
    ProductLinkResponse,
    ProductLinksResponse,
    ProductListResponse,
    ProductsByUserResponse,
    ProductResponse,
    ProductStatusData,
    ProductStatusResponse,
    ProductUpdate,
    ProductWithPrimaryAsset,
    PublishProductRequest,
    PublishProductResponse,
)
from app.services.activity_service import ActivityService
from app.services.background_removal_service import background_removal_service
from app.services.image_moderation_service import ContentPolicyViolation, image_moderation_service
from app.services.licensing_service import LicensingService
from app.integrations.fal import get_model_spec, list_model_specs
from app.services.generation_estimate_service import generation_estimate_service
from app.services.product_service import product_service, TRIPO_PARTS_MODEL_KEY
from app.services.dimension_service import DimensionService
from app.utils.envelopes import api_error, api_success
from app.models.models import PublishLink
from app.services.product_service import ProductService
from app.services.shopify.view_service import SOURCE_RIVOLLO, product_sources
from app.database.products_repo import ProductRepository


router = APIRouter(tags=["products"], dependencies=[Depends(get_current_user)])
public_noauth_router = APIRouter(tags=["products"])
basic_auth_scheme = HTTPBasic()

def verify_public_basic_auth(credentials: HTTPBasicCredentials = Depends(basic_auth_scheme)) -> None:
    """Verify HTTP Basic auth credentials for public endpoints."""
    correct_username = secrets.compare_digest(credentials.username, settings.PUBLIC_API_USERNAME)
    correct_password = secrets.compare_digest(credentials.password, settings.PUBLIC_API_PASSWORD)
    if not (correct_username and correct_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
            headers={"WWW-Authenticate": "Basic"},
        )


public_router = APIRouter(
    tags=["products"],
    dependencies=[Depends(verify_public_basic_auth)],
)

PRODUCT_CREATION_AI_CREDIT_COST = 10

# /createProductWithParts runs TWO chained Tripo tasks (segmented geometry, then
# texture) against Tripo's own billed account, so it costs more than the
# single-task paths.
#
# Keep in sync with AI_CREDIT_COST.multiPart in the web portal
# (lib/product/creditCosts.ts), which is only what the UI quotes; this constant
# is what actually charges.
PARTS_PRODUCT_CREATION_AI_CREDIT_COST = 200

# Seed ETA for the two-stage pipeline, superseded by real progress over the
# WebSocket once generation starts. Unmeasured — the Tripo account had no
# credit at build time, so this is a placeholder to correct with real runs.
TRIPO_PARTS_BASELINE_SECONDS = 420

# Supported thumbnail image content types → file extension.
_IMAGE_CONTENT_TYPE_EXT = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
    "image/gif": ".gif",
}
# Cap decoded base64 thumbnails so a huge data URL can't exhaust memory.
_MAX_THUMBNAIL_BYTES = 15 * 1024 * 1024


def _decode_image_data_url(data_url: str) -> tuple[bytes, str]:
    """Decode a base64 image data URL into ``(bytes, content_type)``.

    Accepts the standard ``data:image/png;base64,<payload>`` form produced by
    ``model-viewer.toDataURL()``. Raises ``ValueError`` on any malformed input.
    """
    import base64
    import binascii

    raw = data_url.strip()
    if not raw.startswith("data:"):
        raise ValueError("imageBase64 must be a data URL (e.g. 'data:image/png;base64,...').")

    try:
        header, payload = raw.split(",", 1)
    except ValueError as exc:
        raise ValueError("Malformed data URL: missing ',' separator.") from exc

    if ";base64" not in header:
        raise ValueError("Only base64-encoded data URLs are supported.")

    content_type = header[len("data:"):].split(";", 1)[0].strip().lower() or "image/png"

    try:
        image_bytes = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Invalid base64 image payload.") from exc

    if not image_bytes:
        raise ValueError("Decoded thumbnail image is empty.")
    if len(image_bytes) > _MAX_THUMBNAIL_BYTES:
        raise ValueError("Thumbnail image exceeds the 15 MB limit.")

    return image_bytes, content_type


def _slugify(text: str) -> str:
    """Convert text to URL-friendly slug."""
    import re

    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[-\s]+", "-", text)
    return text[:100]


async def _generate_unique_slug(
    db: DB, base_slug: str, exclude_id: Optional[uuid.UUID] = None
) -> str:
    pattern = f"{base_slug}%"
    res = await db.execute(
        select(Product.slug, Product.id).where(Product.slug.like(pattern))
    )
    rows = res.all()
    existing = {slug for slug, pid in rows if exclude_id is None or pid != exclude_id}
    if base_slug not in existing:
        return base_slug
    i = 2
    while True:
        cand = f"{base_slug}-{i}"
        if cand not in existing:
            return cand
        i += 1


# No org context needed; keep API org-free


@router.get("/products", response_model=dict)
async def list_products(
    current_user: CurrentUser,
    db: DB,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100, alias="pageSize"),
    q: Optional[str] = Query(None, max_length=200),
    status_filter: Optional[str] = Query(None, alias="status"),
    tags: Optional[str] = None,
    sort: str = Query("-createdAt"),
):
    """List products with filtering and pagination."""
    # Base query
    query = select(Product).where(Product.deleted_at.is_(None))

    # Apply filters (DB has no metadata column; search name only)
    if q:
        search_pattern = f"%{q}%"
        query = query.where(Product.name.ilike(search_pattern))

    if status_filter:
        query = query.where(Product.status == status_filter)

    # tags column not present in DB; ignore tags filter

    # Count total
    count_query = select(func.count()).select_from(query.subquery())
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    # Apply sorting (map friendly keys to real DB columns)
    desc_order = sort.startswith("-")
    sort_field = sort[1:] if desc_order else sort
    field_map = {
        "createdAt": Product.created_date,
        "updatedAt": Product.updated_date,
        "name": Product.name,
        "status": Product.status,
    }
    order_base = field_map.get(sort_field, Product.created_date)
    order_col = desc(order_base) if desc_order else order_base

    query = query.order_by(order_col)

    # Apply pagination
    offset = (page - 1) * page_size
    query = query.offset(offset).limit(page_size)

    # Execute
    result = await db.execute(query)
    products = result.scalars().all()

    # Build response
    items = [
        ProductResponse(
            id=str(p.id),
            name=p.name,
            description=None,
            brand=None,
            accent_color="#2563EB",
            accent_overlay=None,
            tags=[],
            status=p.status.value,
            created_at=p.created_at,
            updated_at=p.updated_at,
        )
        for p in products
    ]

    total_pages = (total + page_size - 1) // page_size

    return api_success(
        {
            "items": [item.model_dump(exclude_none=True) for item in items],
            "meta": {
                "page": page,
                "pageSize": page_size,
                "total": total,
                "totalPages": total_pages,
            },
        }
    )


@router.post("/products", response_model=dict, status_code=status.HTTP_201_CREATED)
async def create_product(
    payload: ProductCreate,
    current_user: CurrentUser,
    request: Request,
    db: DB,
):
    """Create a new product."""
    # Product creation is limited by AI credits, not product count.
    allowed, quota_info = await LicensingService.check_quota(
        db,
        current_user.id,
        "ai_credits",
        increment=PRODUCT_CREATION_AI_CREDIT_COST,
    )

    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Not enough AI credits. {PRODUCT_CREATION_AI_CREDIT_COST} credits "
                "are required to create a product."
            ),
        )

    # Generate unique slug per org
    slug = await _generate_unique_slug(db, _slugify(payload.name))

    # Create product (DB doesn't have tags/metadata columns)
    product = Product(
        name=payload.name,
        slug=slug,
        status=ProductStatus.DRAFT,
        created_by=current_user.id,
    )

    db.add(product)
    await db.flush()

    # Deduct AI credits after successful creation.
    await LicensingService.increment_usage(
        db,
        current_user.id,
        "ai_credits",
        increment=PRODUCT_CREATION_AI_CREDIT_COST,
    )

    # Log activity
    await ActivityService.log_product_action(
        db=db,
        action="product.created",
        user_id=current_user.id,
        product_id=product.id,
        request=request,
    )

    await db.commit()
    await db.refresh(product)

    response_data = ProductResponse(
        id=str(product.id),
        name=product.name,
        description=payload.description,
        brand=payload.brand,
        accent_color=payload.accent_color,
        accent_overlay=payload.accent_overlay,
        tags=payload.tags,
        status=product.status.value,
        created_at=product.created_at,
        updated_at=product.updated_at,
    )

    return api_success(response_data.model_dump(exclude_none=True))


@router.post("/createProduct", response_model=dict, status_code=status.HTTP_201_CREATED)
async def create_product_with_image(
    payload: ProductCreateWithImageUrls,
    request: Request,
    db: DB,
    background_tasks: BackgroundTasks,
):
    """Create a new product from existing original and mask image URLs.

    3D generation runs on fal.ai SAM-3 (``fal-ai/sam-3/3d-objects``) in a
    background task, so this returns while the product is still DRAFT. Poll
    ``/products/{id}/status`` or listen on the product WebSocket for
    QUEUE -> PROCESSING -> READY.
    """
    # Validate user ID
    try:
        user_uuid = uuid.UUID(payload.userId)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid userId format. Expected UUID string.",
        )

    # This path always generates via the "sam3" model (fal-ai/sam-3/3d-objects,
    # called through fal_sam3_client rather than the generic queue client —
    # that part is unchanged). Its price is *read from* the same registry row
    # the direct-image path's "sam3" entry uses, resolved once here so the
    # quota check and the deduction below can never disagree with each other.
    try:
        sam3_spec = await get_model_spec(db, "sam3")
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    credit_cost = sam3_spec.credit_cost

    # Product generation is limited by AI credits, not product count.
    allowed, quota_info = await LicensingService.check_quota(
        db,
        user_uuid,
        "ai_credits",
        increment=credit_cost,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Not enough AI credits. {credit_cost} credits "
                "are required to create a product."
            ),
        )

    # Use ProductService to create product from already-uploaded image URLs.
    try:
        product, image_url, mask_image_url = await product_service.create_product_with_image_urls(
            db=db,
            background_tasks=background_tasks,
            user_id=user_uuid,
            name=payload.name,
            mask_asset_id=2,
            mesh_asset_id=payload.mesh_asset_id,
            image_url=str(payload.imageURL),
            mask_image_url=str(payload.maskImageURL),
        )

        # Deduct AI credits after successful generation.
        await LicensingService.increment_usage(
            db,
            user_uuid,
            "ai_credits",
            increment=credit_cost,
        )

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(e),
        )
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )

    # Refresh product to pick up the status the service layer committed (DRAFT;
    # the background task moves it to QUEUE -> PROCESSING -> READY).
    await db.refresh(product)

    response_data = ProductResponse(
        id=str(product.id),
        name=product.name,
        description=None,
        brand=None,
        accent_color="#2563EB",
        accent_overlay=None,
        tags=[],
        status=product.status.value,
        created_at=product.created_at,
        updated_at=product.updated_at,
    )

    response_dict = response_data.model_dump(exclude_none=True)
    response_dict["imageURL"] = image_url
    response_dict["maskImageURL"] = mask_image_url

    return api_success(response_dict)


@router.post("/createProductFal", response_model=dict, status_code=status.HTTP_201_CREATED)
async def create_product_with_image_fal(
    payload: ProductCreateWithFalImage,
    request: Request,
    db: DB,
    background_tasks: BackgroundTasks,
):
    """Create a product from an uploaded image URL, generating 3D via fal.ai Tripo H3.1.

    Shares the same internals as ``/createProduct`` (product record, original
    image asset, GLB download + storage). fal needs only the image, so this
    endpoint takes no mask and none of the SAM tuning options.
    """
    # Validate user ID
    try:
        user_uuid = uuid.UUID(payload.userId)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid userId format. Expected UUID string.",
        )

    # Resolve the requested model up front. An unknown (or now, since the
    # registry is DB-backed, deactivated) key is a 400 — never a silent
    # fallback, or the user is charged for a model they did not pick.
    try:
        model_spec = await get_model_spec(db, payload.model)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        )

    # Solid-body (untextured) output is a per-model capability declared in the
    # registry row. Swap in the derived spec here so every step after this —
    # plan gate, credits, generation, ETA — uses it with no further changes.
    if not payload.textured:
        if not model_spec.supports_untextured:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"{model_spec.label} does not support untextured (solid) output.",
            )
        model_spec = model_spec.untextured()

    # Only paid (Pro/Enterprise) users may generate products via billed fal
    # vendors. Whichever model(s) the registry flags free_plan_eligible are
    # the exception, so Free-plan sellers can still use the direct-image
    # path with those. The upgrade message names the free alternative by
    # reading the registry rather than hardcoding "SAM 3D" — which model is
    # free-eligible is data now, and this string must not silently go stale
    # if that ever changes.
    if not model_spec.free_plan_eligible:
        plan_code = await LicensingService.get_user_plan_code(db, user_uuid)
        if plan_code not in ("pro", "enterprise"):
            free_alternative = next(
                (s for s in await list_model_specs(db) if s.free_plan_eligible),
                None,
            )
            suggestion = (
                f" or select {free_alternative.label}, which is free on every plan."
                if free_alternative
                else "."
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"{model_spec.label} requires a Pro or Enterprise plan. "
                    f"Please subscribe to continue{suggestion}"
                ),
            )

    # Product generation is limited by AI credits, not product count. Cost is
    # per model — the check and the deduction below read the same number.
    credit_cost = model_spec.credit_cost
    allowed, quota_info = await LicensingService.check_quota(
        db,
        user_uuid,
        "ai_credits",
        increment=credit_cost,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Not enough AI credits. {credit_cost} credits "
                "are required to create a product."
            ),
        )

    # Use ProductService to create the product from the uploaded image URL,
    # generating the 3D model via fal.ai instead of SAM 3D.
    try:
        product, image_url, glb_url = await product_service.create_product_with_fal_image_urls(
            db=db,
            background_tasks=background_tasks,
            user_id=user_uuid,
            name=payload.name,
            asset_id=1,
            mesh_asset_id=payload.mesh_asset_id,
            image_url=str(payload.imageURL),
            spec=model_spec,
        )

        # Deduct AI credits after successful generation.
        await LicensingService.increment_usage(
            db,
            user_uuid,
            "ai_credits",
            increment=credit_cost,
        )

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=str(e),
        )
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )

    # Refresh product to get the latest status set by the service layer.
    await db.refresh(product)

    response_data = ProductResponse(
        id=str(product.id),
        name=product.name,
        description=None,
        brand=None,
        accent_color="#2563EB",
        accent_overlay=None,
        tags=[],
        status=product.status.value,
        created_at=product.created_at,
        updated_at=product.updated_at,
    )

    response_dict = response_data.model_dump(exclude_none=True)
    response_dict["imageURL"] = image_url
    if glb_url:
        # 3D generation ran synchronously, GLB is ready now
        response_dict["glbURL"] = glb_url

    # How long this model has actually been taking lately. fal returns no ETA
    # of its own, so this is the median of recent measured runs (or the
    # registry seed until enough have accumulated). Emitted under "gpu" to
    # reuse the estimate contract the portal already renders a countdown from.
    estimate = await generation_estimate_service.estimate(
        db, model_spec.key, model_spec.baseline_estimate_seconds
    )
    response_dict["gpu"] = estimate.to_payload()

    return api_success(response_dict)


@router.post(
    "/createProductWithParts",
    response_model=dict,
    status_code=status.HTTP_201_CREATED,
)
async def create_product_with_parts(
    payload: ProductCreateWithParts,
    db: DB,
    background_tasks: BackgroundTasks,
):
    """Create a product as a SEGMENTED, textured 3D model.

    Generation runs against Tripo's direct API rather than fal, because only
    that API exposes ``generate_parts``. It is a two-stage pipeline — segmented
    geometry, then texture — since Tripo refuses to produce parts and texture in
    a single task.

    Returns immediately with the product in DRAFT/QUEUE. Progress is broadcast
    over the product-status WebSocket using Tripo's real ``progress`` value, so
    the UI can show a true progress bar rather than an estimated countdown.
    """
    try:
        user_uuid = uuid.UUID(payload.userId)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid userId format. Expected UUID string.",
        )

    # Fail fast and clearly if the provider was never configured, rather than
    # letting a background task die with an opaque error the caller never sees.
    if not (settings.TRIPO_API_KEY or "").strip():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Multi-part 3D generation is not configured on this server "
                "(TRIPO_API_KEY is missing)."
            ),
        )

    # Same plan gate as the other AI generation paths.
    plan_code = await LicensingService.get_user_plan_code(db, user_uuid)
    if plan_code not in ("pro", "enterprise"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Creating products requires a Pro or Enterprise plan. "
                "Please subscribe to continue."
            ),
        )

    credit_cost = PARTS_PRODUCT_CREATION_AI_CREDIT_COST
    allowed, quota_info = await LicensingService.check_quota(
        db, user_uuid, "ai_credits", increment=credit_cost
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Not enough AI credits. {credit_cost} credits are required to "
                "create a multi-part product."
            ),
        )

    try:
        product, image_url, glb_url = (
            await product_service.create_product_with_parts_image_urls(
                db=db,
                background_tasks=background_tasks,
                user_id=user_uuid,
                name=payload.name,
                asset_id=1,
                mesh_asset_id=payload.mesh_asset_id,
                image_url=str(payload.imageURL),
            )
        )

        await LicensingService.increment_usage(
            db, user_uuid, "ai_credits", increment=credit_cost
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e)
        )

    await db.refresh(product)

    response_data = ProductResponse(
        id=str(product.id),
        name=product.name,
        description=None,
        brand=None,
        accent_color="#2563EB",
        accent_overlay=None,
        tags=[],
        status=product.status.value,
        created_at=product.created_at,
        updated_at=product.updated_at,
    )

    response_dict = response_data.model_dump(exclude_none=True)
    response_dict["imageURL"] = image_url
    if glb_url:
        response_dict["glbURL"] = glb_url

    # Seed estimate only. Once generation starts, the WebSocket carries Tripo's
    # real progress, which supersedes any prediction made here.
    estimate = await generation_estimate_service.estimate(
        db, TRIPO_PARTS_MODEL_KEY, TRIPO_PARTS_BASELINE_SECONDS
    )
    response_dict["gpu"] = estimate.to_payload()

    return api_success(response_dict)


@router.post("/createProductFromGlb", response_model=dict, status_code=status.HTTP_201_CREATED)
async def create_product_from_glb(
    current_user: CurrentUser,
    request: Request,
    db: DB,
    name: str = Form(..., min_length=1, max_length=200),
    mesh_asset_id: int = Form(9),
    glb: UploadFile = File(..., description="Ready-made .glb 3D model file"),
    image: Optional[UploadFile] = File(None, description="Optional thumbnail image (poster) for the model"),
    image_base64: Optional[str] = Form(
        None,
        alias="imageBase64",
        description="Optional thumbnail as a base64 data URL, e.g. model-viewer.toDataURL() output",
    ),
):
    """Create a product directly from an uploaded GLB file (no AI generation).

    Unlike ``/createProduct`` / ``/createProductFal``, this does not run any AI
    model, charges no AI credits, and requires no particular plan. The GLB is
    stored as the product's mesh asset (asset 9) and the product is marked READY
    immediately.

    The thumbnail (asset 1) is optional and may be supplied in either form:
    - ``image``: a normal multipart file upload, or
    - ``imageBase64``: a base64 data URL string (e.g. the direct output of
      ``model-viewer.toDataURL()``), which avoids a client-side Blob conversion.
    When both are sent, the uploaded ``image`` file wins.
    """
    # ---- Validate the GLB file ------------------------------------------
    if not glb.filename or not glb.filename.lower().endswith(".glb"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A .glb file is required.",
        )

    glb_bytes = await glb.read()
    if not glb_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded GLB file is empty.",
        )

    # ---- Resolve the optional thumbnail (file upload OR base64 data URL) --
    allowed_extensions = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
    image_stream = None
    image_filename = None
    image_content_type = None
    image_size = None

    if image and image.filename:
        # Priority 1: a normal multipart file upload.
        img_ext = os.path.splitext(image.filename)[1].lower()
        if img_ext not in allowed_extensions:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid thumbnail format. Allowed: {', '.join(sorted(allowed_extensions))}",
            )
        image_bytes = await image.read()
        if image_bytes:
            image_content_type = image.content_type or f"image/{img_ext[1:]}"
            await image_moderation_service.screen(
                image_bytes,
                user_id=current_user.id,
                source="products.create_from_glb.thumbnail",
                filename=image.filename,
                content_type=image_content_type,
            )
            image_stream = io.BytesIO(image_bytes)
            image_filename = f"thumbnail{img_ext}"
            image_size = len(image_bytes)
    elif image_base64 and image_base64.strip():
        # Priority 2: a base64 data URL (e.g. model-viewer.toDataURL()).
        try:
            image_bytes, image_content_type = _decode_image_data_url(image_base64)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            )
        ext = _IMAGE_CONTENT_TYPE_EXT.get(image_content_type)
        if ext is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported thumbnail image type '{image_content_type}'.",
            )
        image_stream = io.BytesIO(image_bytes)
        image_filename = f"thumbnail{ext}"
        image_size = len(image_bytes)

    # ---- Create the product ---------------------------------------------
    try:
        product, glb_url, image_url = await product_service.create_product_from_glb(
            db=db,
            user_id=current_user.id,
            name=name,
            mesh_asset_id=mesh_asset_id,
            glb_stream=io.BytesIO(glb_bytes),
            glb_size_bytes=len(glb_bytes),
            glb_content_type=glb.content_type or "model/gltf-binary",
            image_stream=image_stream,
            image_filename=image_filename,
            image_content_type=image_content_type,
            image_size_bytes=image_size,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )

    await ActivityService.log_product_action(
        db=db,
        action="product.created",
        user_id=current_user.id,
        product_id=product.id,
        request=request,
    )
    await db.commit()

    response_data = ProductResponse(
        id=str(product.id),
        name=product.name,
        description=None,
        brand=None,
        accent_color="#2563EB",
        accent_overlay=None,
        tags=[],
        status=product.status.value,
        created_at=product.created_at,
        updated_at=product.updated_at,
    )
    response_dict = response_data.model_dump(exclude_none=True)
    response_dict["glbURL"] = glb_url
    if image_url:
        response_dict["imageURL"] = image_url

    return api_success(response_dict)


@public_noauth_router.post("/remove-background", response_model=dict, status_code=status.HTTP_201_CREATED)
async def remove_background(
    db: AsyncSession = Depends(get_db),
    file: UploadFile = File(...),
    product_id: str = Form(...),
):
    """Upload an image, remove its background, store blob + DB rows, and return URLs. No auth required."""
    result = await background_removal_service.process(db=db, file=file, product_id=product_id)
    return api_success(result)


@router.put("/products/{product_id}/original-image", response_model=dict)
async def upload_product_original_image(
    product_id: str,
    current_user: CurrentUser,
    request: Request,
    db: DB,
    image: UploadFile = File(..., description="Original product image file"),
):
    """Upload or replace the original image for an existing product."""
    try:
        product_uuid = uuid.UUID(product_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Product not found",
        )

    if not image.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Image file is required",
        )

    allowed_extensions = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
    file_ext = os.path.splitext(image.filename)[1].lower()
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid image format. Allowed formats: {', '.join(sorted(allowed_extensions))}",
        )

    image_bytes = await image.read()
    await image_moderation_service.screen(
        image_bytes,
        user_id=current_user.id,
        source="products.original_image",
        filename=image.filename,
        content_type=image.content_type or f"image/{file_ext[1:]}",
    )

    try:
        image_stream = io.BytesIO(image_bytes)
        image_url = await product_service.upload_original_product_image(
            db=db,
            product_id=product_uuid,
            user_id=current_user.id,
            image_stream=image_stream,
            image_filename=f"original{file_ext}",
            image_content_type=image.content_type or f"image/{file_ext[1:]}",
            image_size_bytes=len(image_bytes),
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to upload original product image: {str(exc)}",
        )

    await ActivityService.log_product_action(
        db=db,
        action="product.original_image.updated",
        user_id=current_user.id,
        product_id=product_uuid,
        request=request,
    )
    await db.commit()

    response = ProductOriginalImageUploadResponse(
        product_id=str(product_uuid),
        asset_id=1,
        image_url=image_url,
    )
    return api_success(response.model_dump())


@router.get("/products/hotspottypes", response_model=dict)
async def get_hotspot_types(db: DB):
    """Get all hotspot types."""
    query = select(HotspotType).order_by(HotspotType.id.asc())
    
    result = await db.execute(query)
    hotspot_types = result.scalars().all()

    items = [
        HotspotTypeResponse(
            id=ht.id,
            name=ht.name,
            description=ht.description,
            isactive=ht.isactive,
            created_by=str(ht.created_by) if ht.created_by else None,
            created_date=ht.created_date,
            updated_by=str(ht.updated_by) if ht.updated_by else None,
            updated_date=ht.updated_date,
        )
        for ht in hotspot_types
    ]

    return api_success(HotspotTypesResponse(items=items).model_dump())




@router.get("/products/{product_id}", response_model=dict)
async def get_product(
    product_id: str,
    current_user: CurrentUser,
    db: DB,
):
    """Get product by ID."""
    try:
        # Parse product ID
        try:
            prod_uuid = uuid.UUID(product_id)
        except ValueError:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found")

        # Fetch product with configurator and background
        result = await db.execute(
            select(Product)
            .options(joinedload(Product.configurator))
            .where(
                Product.id == prod_uuid if prod_uuid else cast(Product.id, String).like(f"{product_id}%"),
                Product.deleted_at.is_(None),
            )
        )
        product = result.scalar_one_or_none()

        if not product:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found")

        # Build configurator settings if exists
        configurator_data = None
        if product.configurator:
            import json
            cfg = json.loads(product.configurator.settings) if product.configurator.settings else {}
            configurator_data = ConfiguratorSettings(**cfg)

        # Fetch background data if background_type exists (stores background ID as integer)
        background_data = None
        if product.background_type:
            background_result = await db.execute(
                select(Background).where(Background.id == product.background_type)
            )
            background = background_result.scalar_one_or_none()
            if background:
                background_data = BackgroundResponse(
                    id=background.id,
                    background_type_id=background.background_type_id,
                    name=background.name,
                    description=background.description,
                    isactive=background.isactive,
                    image=background.image,
                    created_by=str(background.created_by) if background.created_by else None,
                    created_date=background.created_date,
                    updated_by=str(background.updated_by) if background.updated_by else None,
                    updated_date=background.updated_date,
                )

        # Fetch product links
        links_query = select(ProductLink).where(
            ProductLink.productid == str(product.id),
            ProductLink.isactive == True,
        ).order_by(ProductLink.created_date.desc())
        
        links_result = await db.execute(links_query)
        product_links = links_result.scalars().all()
        
        # Filter out None values and ensure we only process valid ProductLink instances
        valid_links = [link for link in product_links if link is not None and isinstance(link, ProductLink)]
        
        links_data = [
            ProductLinkResponse(
                id=link.id,
                productid=str(link.productid),
                name=link.name,
                link=link.link,
                description=link.description,
                isactive=link.isactive,
                created_by=str(link.created_by) if link.created_by else None,
                created_date=link.created_date,
                updated_by=str(link.updated_by) if link.updated_by else None,
                updated_date=link.updated_date,
            )
            for link in valid_links
        ]

        source = SOURCE_RIVOLLO
        if product.created_by is not None:
            sources = await product_sources(db, [product.id], product.created_by)
            source = sources.get(product.id, SOURCE_RIVOLLO)

        response_data = ProductResponse(
            id=str(product.id),
            name=product.name,
            description=None,
            brand=None,
            accent_color="#2563EB",
            accent_overlay=None,
            tags=[],
            status=product.status.value,
            created_at=product.created_at,
            updated_at=product.updated_at,
            configurator=configurator_data,
            source=source,
        )

        response_dict = response_data.model_dump(exclude_none=True)
        if background_data:
            response_dict["background"] = background_data.model_dump(exclude_none=True)
        if links_data:
            response_dict["links"] = [link.model_dump(exclude_none=True) for link in links_data]

        return api_success(response_dict)
    except HTTPException:
        raise
    except Exception as e:
        import traceback
        logger = logging.getLogger(__name__)
        error_msg = f"Error getting product: {str(e)}\n{traceback.format_exc()}"
        logger.error(error_msg)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get product: {str(e)}",
        )


async def _build_product_assets_response(product_id: str, db: DB) -> dict:
    """Shared builder for product assets response."""
    try:
        product_uuid = uuid.UUID(product_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid productId format. Expected UUID string.",
        )

    # Get product to retrieve name
    product = await db.get(Product, product_uuid)
    if not product:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Product not found.",
        )

    # tbl_asset has TWO id columns and they mean different things:
    #   `assetid` is the KIND        -> 1 = image view, 2 = 3D model
    #   `id`      is the FORMAT      -> 1 primary, 2 left, ..., 8 gltf, 9 glb,
    #                                   11 usdz, 17 gltf_draco, ...
    # `ProductAsset.asset_id` stores the FORMAT id, which is what the rest of
    # the pipeline writes (mesh_asset_id=9, USDZ_ASSET_ID=11,
    # settings.GLTF_DRACO_ASSET_ID=17) and what clients switch on.
    #
    # The mesh bucket below used to test `assetid == 9`, but `assetid` only ever
    # holds 1 or 2, so it never matched and every 3D model fell through to the
    # mask bucket. Testing the KIND for meshes fixes that and — the reason it is
    # touched here — is what lets gltf_draco (17) appear without this needing to
    # be edited again for each new 3D format.
    _IMAGE_KIND = 1
    _MESH_KIND = 2
    _MASK_FORMAT_ID = 2  # masks are written under tbl_asset.id 2 (mask_asset_id)

    # Single query for image (kind 1) and 3D model (kind 2) assets. The `9` that
    # used to be in this list matched nothing — kinds are only ever 1 or 2 — so
    # the rows returned here are unchanged.
    assets_stmt = (
        select(
            ProductAsset.asset_id,
            ProductAsset.image,
            AssetStatic.name.label("asset_name"),
            AssetStatic.assetid,
        )
        .join(ProductAssetMapping, ProductAsset.id == ProductAssetMapping.product_asset_id)
        .join(AssetStatic, ProductAsset.asset_id == AssetStatic.id)
        .where(ProductAssetMapping.productid == str(product_uuid))
        .where(ProductAssetMapping.isactive == True)
        .where(AssetStatic.assetid.in_([_IMAGE_KIND, _MESH_KIND]))
        .order_by(ProductAssetMapping.created_date.desc())
    )
    assets_result = await db.execute(assets_stmt)
    all_asset_rows = assets_result.all()

    mesh_urls: set[str] = set()
    mesh = []
    masks = []
    for row in all_asset_rows:
        if row.assetid == _MESH_KIND:
            # Every 3D format the product has: glb (9), usdz (11),
            # gltf_draco (17), ... Clients select by asset_id, never by position.
            mesh.append(ProductMeshItem(asset_id=row.asset_id, url=row.image))
            mesh_urls.add(row.image)
        elif row.asset_id == _MASK_FORMAT_ID:
            masks.append(ProductImageItem(asset_id=row.asset_id, url=row.image, type=row.asset_name))

    # Deduplicate: exclude image entries whose URL already exists in mesh.
    # Guards against corrupted mappings where mesh URLs were stored under image asset_ids.
    images = [
        ProductImageItem(asset_id=row.asset_id, url=row.image, type=row.asset_name)
        for row in all_asset_rows
        if row.assetid == 1 and row.image not in mesh_urls
    ]

    # Fetch background + background_type in one LEFT JOIN query
    background_data = None
    if product.background_type:
        bg_row = (await db.execute(
            select(Background, BackgroundType)
            .outerjoin(BackgroundType, BackgroundType.id == Background.background_type_id)
            .where(Background.id == product.background_type)
        )).first()
        if bg_row:
            background, background_type = bg_row
            background_data = {
                "id": background.id,
                "background_type_id": background.background_type_id,
                "background_type": {
                    "id": background_type.id if background_type else None,
                    "name": background_type.name if background_type else None,
                    "description": background_type.description if background_type else None,
                } if background_type else None,
                "name": background.name,
                "description": background.description,
                "isactive": background.isactive,
                "image": background.image,
                "created_by": str(background.created_by) if background.created_by else None,
                "created_date": background.created_date,
                "updated_by": str(background.updated_by) if background.updated_by else None,
                "updated_date": background.updated_date,
            }

    # Fetch product links from tbl_product_links (SQL already filters isactive = true)
    try:
        sql_query = text("""
            SELECT id, productid, "name", link, description, isactive,
                   created_by, created_date, updated_by, updated_date
            FROM public.tbl_product_links
            WHERE productid = :product_id AND isactive = true
            ORDER BY created_date DESC
        """)
        result = await db.execute(sql_query, {"product_id": str(product_uuid)})
        rows = result.fetchall()
        links_data = [
            {
                "id": row[0],
                "productid": str(row[1]) if row[1] else None,
                "name": row[2],
                "link": row[3],
                "description": row[4],
                "isactive": bool(row[5]) if row[5] is not None else False,
                "created_by": str(row[6]) if row[6] else None,
                "created_date": row[7],
                "updated_by": str(row[8]) if row[8] else None,
                "updated_date": row[9],
            }
            for row in rows
        ] or None
    except Exception as e:
        import traceback
        logger = logging.getLogger(__name__)
        logger.error(f"Error fetching product links: {str(e)}\n{traceback.format_exc()}")
        links_data = None

    # Fetch hotspots
    hotspot_stmt = (
        select(Hotspot)
        .where(Hotspot.product_id == product_uuid)
        .order_by(Hotspot.order_index)
    )
    hotspot_result = await db.execute(hotspot_stmt)
    hotspot_rows = hotspot_result.scalars().all()

    hotspots = [
        ProductAssetsHotspot(
            id=str(h.id),
            title=h.label,
            description=h.description,
            position=HotspotPosition(x=h.pos_x, y=h.pos_y, z=h.pos_z),
            hotspot_type=h.hotspot_type_id,
            order_index=h.order_index,
        ).model_dump()
        for h in hotspot_rows
    ]

    # Fetch dimension data via service
    model_data = await DimensionService.get_product_dimensions(db, product_uuid)

    # Fetch public_id if product is published
    public_id = None
    if product.status.value == "published":
        publish_link_query = select(PublishLink.public_id).where(
            PublishLink.product_id == product_uuid,  
            PublishLink.is_enabled == True 
        )
        publish_link_result = await db.execute(publish_link_query)
        public_id_row = publish_link_result.scalar_one_or_none()
        if public_id_row:
            public_id = public_id_row

    # Build response
    data = ProductAssetsData(
        id=str(product.id),
        name=product.name,
        description=product.description,
        price=float(product.price) if product.price else None,
        currency_type=product.currency_type,
        status=product.status.value,
        created_at=product.created_at,
        updated_at=product.updated_at,
        mesh=mesh,
        masks=masks,
        images=images,
        background=background_data,
        links=links_data,
        hotspots=hotspots,
        model=model_data,
        public_id=public_id,  # Include public_id for published products
    )

    return ProductAssetsResponse(data=data).model_dump()


@router.get("/products/{product_id}/assets", response_model=dict)
async def get_product_assets(
    product_id: str,
    current_user: CurrentUser,
    db: DB,
):
    """Return all assets associated with a product (authenticated)."""
    return api_success(await _build_product_assets_response(product_id, db))


@public_router.get("/public/products/{product_id}/assets", response_model=dict)
async def get_product_assets_public(
    product_id: str,
    db: DB,
):
    """Public (unauthenticated) endpoint that returns product assets."""
    return api_success(await _build_product_assets_response(product_id, db))


@router.get("/me/products", response_model=dict)
async def get_my_products(
    current_user: CurrentUser,
    db: DB,
):
    
    result = await ProductService.get_products_for_current_user(db, current_user.id)
    return api_success(result)

@router.get("/products/user/{userId}/products", response_model=dict)
async def get_products_by_user(userId: str, db: DB):
    """Get all products for a user with their primary asset (asset_id = 1)."""
    try:
        user_uuid = uuid.UUID(userId)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid userId format. Expected UUID string.",
        )

    try:
        # Fetch products for the user
        # Order by updated_date DESC (most recent first), with nulls last
        # Then by created_date DESC as secondary sort
        products_query = select(Product).where(
            Product.created_by == user_uuid,
            Product.deleted_at.is_(None),
        ).order_by(
            func.coalesce(Product.updated_date, Product.created_date).desc()
        )
        
        products_result = await db.execute(products_query)
        products = products_result.scalars().all()
        
        # Single bulk call — replaces N per-product asset queries
        asset_map = await ProductRepository.get_primary_assets_for_products(
            db, [p.id for p in products]
        )

        items: list[ProductWithPrimaryAsset] = []
        for product in products:
            asset_data = asset_map.get(product.id)

            image = None
            asset_type = None
            asset_type_id = None

            if asset_data:
                image, asset_type, asset_type_id = asset_data
            
            items.append(
                ProductWithPrimaryAsset(
                    id=str(product.id),
                    name=product.name,
                    status=product.status.value,
                    image=image,
                    asset_type=asset_type,
                    asset_type_id=asset_type_id,
                    description=product.description,
                    price=float(product.price) if product.price is not None else None,
                    currency_type=str(product.currency_type) if product.currency_type is not None else None,
                    background_type=str(product.background_type) if product.background_type is not None else None,
                    created_at=product.created_at,
                    updated_at=product.updated_at,
                )
            )

        return api_success(ProductsByUserResponse(items=items).model_dump())
    except Exception as e:
        import traceback
        logger = logging.getLogger(__name__)
        error_msg = f"Error getting products by user: {str(e)}\n{traceback.format_exc()}"
        logger.error(error_msg)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to get products: {str(e)}",
        )


@router.get("/products/{product_id}/status", response_model=dict)
async def get_product_status(product_id: str, db: DB):
    """Get product status. If status is READY, returns assets. Otherwise returns status details."""
    try:
        product_uuid = uuid.UUID(product_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid productId format. Expected UUID string.",
        )

    # Get product
    product = await db.get(Product, product_uuid)
    if not product:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Product not found.",
        )

    # If status is READY, return assets (same as get_product_assets)
    if product.status == ProductStatus.READY:
        # Use the shared builder function
        return api_success(await _build_product_assets_response(product_id, db))
    else:
        # Status is not READY, return status details with product info
        status_data = ProductStatusData(
            id=str(product.id),
            name=product.name,
            status=product.status.value,
            created_at=product.created_at,
            updated_at=product.updated_at,
        )

        return api_success(ProductStatusResponse(data=status_data).model_dump())


@router.patch("/products/{product_id}", response_model=dict)
async def update_product(
    product_id: str,
    payload: ProductUpdate,
    current_user: CurrentUser,
    request: Request,
    db: DB,
):
    """Update product fields."""
    # Parse and fetch product (same logic as get)
    try:
        prod_uuid = uuid.UUID(product_id)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found")

    result = await db.execute(
        select(Product).where(
            Product.id == prod_uuid if prod_uuid else cast(Product.id, String).like(f"{product_id}%"),
            Product.deleted_at.is_(None),
        )
    )
    product = result.scalar_one_or_none()

    if not product:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found")

    # Update fields
    if payload.name is not None:
        product.name = payload.name
        product.slug = await _generate_unique_slug(db, _slugify(payload.name), exclude_id=product.id)

    metadata = product.product_metadata or {}
    if payload.description is not None:
        metadata["description"] = payload.description
    if payload.brand is not None:
        metadata["brand"] = payload.brand
    if payload.accent_color is not None:
        metadata["accent_color"] = payload.accent_color
    if payload.accent_overlay is not None:
        metadata["accent_overlay"] = payload.accent_overlay

    # No backing column for metadata/tags, so we don't persist them

    # Log activity (no org context)
    await ActivityService.log_product_action(
        db=db,
        action="product.updated",
        user_id=current_user.id,
        product_id=product.id,
        request=request,
    )

    await db.commit()
    await db.refresh(product)

    response_data = ProductResponse(
        id=str(product.id),
        name=product.name,
        description=metadata.get("description"),
        brand=metadata.get("brand"),
        accent_color=metadata.get("accent_color", "#2563EB"),
        accent_overlay=metadata.get("accent_overlay"),
        tags=[],
        status=product.status.value,
        created_at=product.created_at,
        updated_at=product.updated_at,
    )

    return api_success(response_data.model_dump(exclude_none=True))


@router.put("/products/{product_id}", response_model=dict)
async def replace_product(
    product_id: str,
    payload: ProductCreate,
    current_user: CurrentUser,
    request: Request,
    db: DB,
):
    """Replace all mutable fields on a product."""
    try:
        prod_uuid = uuid.UUID(product_id)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found")

    result = await db.execute(
        select(Product).where(
            Product.id == prod_uuid if prod_uuid else cast(Product.id, String).like(f"{product_id}%"),
            Product.deleted_at.is_(None),
        )
    )
    product = result.scalar_one_or_none()

    if not product:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found")

    product.name = payload.name
    product.slug = await _generate_unique_slug(db, _slugify(payload.name), exclude_id=product.id)
    # No backing column for metadata/tags, so we don't persist them
    _metadata = {
        "description": payload.description,
        "brand": payload.brand,
        "accent_color": payload.accent_color,
        "accent_overlay": payload.accent_overlay,
    }

    await ActivityService.log_product_action(
        db=db,
        action="product.replaced",
        user_id=current_user.id,
        product_id=product.id,
        request=request,
    )

    await db.commit()
    await db.refresh(product)

    response_data = ProductResponse(
        id=str(product.id),
        name=product.name,
        description=_metadata.get("description"),
        brand=_metadata.get("brand"),
        accent_color=_metadata.get("accent_color"),
        accent_overlay=_metadata.get("accent_overlay"),
        tags=payload.tags,
        status=product.status.value,
        created_at=product.created_at,
        updated_at=product.updated_at,
    )

    return api_success(response_data.model_dump(exclude_none=True))


@router.delete("/products/{product_id}", response_model=dict)
async def delete_product(
    product_id: str,
    current_user: CurrentUser,
    request: Request,
    db: DB,
):
    """Delete a product (soft delete)."""
    try:
        prod_uuid = uuid.UUID(product_id)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found")

    result = await db.execute(
        select(Product).where(
            Product.id == prod_uuid if prod_uuid else cast(Product.id, String).like(f"{product_id}%"),
            Product.deleted_at.is_(None),
        )
    )
    product = result.scalar_one_or_none()

    if not product:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found")

    # Physical delete (no deleted_at column in DB snapshot)
    await db.delete(product)

    # Log activity
    await ActivityService.log_product_action(
        db=db,
        action="product.deleted",
        user_id=current_user.id,
        product_id=product.id,
        request=request,
    )

    await db.commit()

    return api_success({"message": "Product deleted"})


@router.patch("/products/{product_id}/configurator", response_model=dict)
async def update_configurator(
    product_id: str,
    payload: ConfiguratorSettings,
    current_user: CurrentUser,
    db: DB,
):
    """Update product configurator settings."""
    try:
        prod_uuid = uuid.UUID(product_id)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found")

    result = await db.execute(
        select(Product)
        .options(joinedload(Product.configurator))
        .where(
            Product.id == prod_uuid if prod_uuid else Product.id.like(f"{product_id}%"),
            Product.deleted_at.is_(None),
        )
    )
    product = result.scalar_one_or_none()

    if not product:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found")

    import json
    # Update or create configurator (store JSON as TEXT)
    if product.configurator:
        product.configurator.settings = json.dumps(payload.model_dump(exclude_none=True))
    else:
        configurator = Configurator(
            product_id=product.id,
            settings=json.dumps(payload.model_dump(exclude_none=True)),
        )
        db.add(configurator)

    await db.commit()

    return api_success(payload.model_dump())


@router.post("/products/{product_id}/publish", response_model=dict)
async def publish_product(
    product_id: str,
    payload: PublishProductRequest,
    current_user: CurrentUser,
    request: Request,
    db: DB,
):
    """Publish or unpublish a product."""
    try:
        prod_uuid = uuid.UUID(product_id)
    except ValueError:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found")

    result = await db.execute(
        select(Product).where(
            Product.id == prod_uuid if prod_uuid else cast(Product.id, String).like(f"{product_id}%"),
            Product.deleted_at.is_(None),
        )
    )
    product = result.scalar_one_or_none()

    if not product:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found")

    if payload.publish:
        # Check if product is ready
        if product.status != ProductStatus.READY and product.status != ProductStatus.PUBLISHED:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Product must have a completed 3D model before publishing",
            )

        # Update status (no published_at column in DB)
        product.status = ProductStatus.PUBLISHED
        now = datetime.utcnow()

        # Create or enable publish link
        result = await db.execute(
            select(PublishLink).where(PublishLink.product_id == product.id)
        )
        publish_link = result.scalar_one_or_none()

        if not publish_link:
            import secrets

            publish_link = PublishLink(
                product_id=product.id,
                public_id=secrets.token_urlsafe(12),
                is_enabled=True,
            )
            db.add(publish_link)
        else:
            publish_link.is_enabled = True

        # Log activity
        await ActivityService.log_product_action(
            db=db,
            action="product.published",
            user_id=current_user.id,
            product_id=product.id,
            request=request,
        )
    else:
        # Unpublish
        product.status = ProductStatus.UNPUBLISHED

        # Disable publish link
        result = await db.execute(
            select(PublishLink).where(PublishLink.product_id == product.id)
        )
        publish_link = result.scalar_one_or_none()

        if publish_link:
            publish_link.is_enabled = False

        # Log activity
        await ActivityService.log_product_action(
            db=db,
            action="product.unpublished",
            user_id=current_user.id,
            product_id=product.id,
            request=request,
        )

    await db.commit()

    response_data = PublishProductResponse(
        published=payload.publish,
        published_at=now if payload.publish else None,
    )

    return api_success(response_data.model_dump(exclude_none=True))


@router.get("/currencytypes", response_model=dict)
async def get_currency_types(db: DB):
    """Get all currency types."""
    query = select(CurrencyType).order_by(CurrencyType.created_date.desc())
    
    result = await db.execute(query)
    currency_types = result.scalars().all()

    items = [
        CurrencyTypeResponse(
            id=ct.id,
            code=ct.code,
            name=ct.name,
            symbol=ct.symbol,
            description=ct.description,
            isactive=ct.isactive,
            created_by=str(ct.created_by) if ct.created_by else None,
            created_date=ct.created_date,
            updated_by=str(ct.updated_by) if ct.updated_by else None,
            updated_date=ct.updated_date,
        )
        for ct in currency_types
    ]

    return api_success(CurrencyTypesResponse(items=items).model_dump())


@router.get("/backgroundtypes", response_model=dict)
async def get_background_types(db: DB):
    """Get all background types."""
    query = select(BackgroundType).order_by(BackgroundType.created_date.desc())
    
    result = await db.execute(query)
    background_types = result.scalars().all()

    items = [
        BackgroundTypeResponse(
            id=bt.id,
            name=bt.name,
            description=bt.description,
            isactive=bt.isactive,
            created_by=str(bt.created_by) if bt.created_by else None,
            created_date=bt.created_date,
            updated_by=str(bt.updated_by) if bt.updated_by else None,
            updated_date=bt.updated_date,
        )
        for bt in background_types
    ]

    return api_success(BackgroundTypesResponse(items=items).model_dump())


@router.get("/backgrounds/{backgroundid}", response_model=dict)
async def get_background(backgroundid: int, db: DB):
    """Get background by ID."""
    result = await db.execute(
        select(Background).where(Background.id == backgroundid)
    )
    background = result.scalar_one_or_none()

    if not background:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Background not found",
        )

    background_data = BackgroundResponse(
        id=background.id,
        background_type_id=background.background_type_id,
        name=background.name,
        description=background.description,
        isactive=background.isactive,
        image=background.image,
        created_by=str(background.created_by) if background.created_by else None,
        created_date=background.created_date,
        updated_by=str(background.updated_by) if background.updated_by else None,
        updated_date=background.updated_date,
    )

    return api_success(background_data.model_dump(exclude_none=True))


@router.put("/products/{product_id}/details", response_model=dict)
async def update_product_details(
    product_id: str,
    current_user: CurrentUser,
    request: Request,
    db: DB,
    name: Optional[str] = Form(None),
    description: Optional[str] = Form(None),
    background_type: Optional[str] = Form(None),
    background_value: Optional[str] = Form(None),
    backgroundid: Optional[int] = Form(None),
    links: Optional[str] = Form(None),
    background_image: Optional[UploadFile] = File(None),
):
    """Insert or update product details including name, description, price, currency_type, background, and links."""
    try:
        # Parse product ID
        try:
            prod_uuid = uuid.UUID(product_id)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid productId format. Expected UUID string.",
            )

        # Get product
        product = await db.get(Product, prod_uuid)
        if not product:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Product not found.",
            )

        # Update product fields
        if name is not None:
            product.name = name
            # Update slug if name changes
            product.slug = await _generate_unique_slug(db, _slugify(name), exclude_id=product.id)

        if description is not None:
            product.description = description

        # Handle background with priority system
        background_image_url = None
        
        # Priority 1: Background image file upload
        if background_image and background_image.filename:
            # Validate file extension (.jpg, .jpeg, .png, .webp, .gif)
            allowed_extensions = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
            file_ext = None
            for ext in allowed_extensions:
                if background_image.filename.lower().endswith(ext):
                    file_ext = ext
                    break
            
            if not file_ext:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid background image format. Allowed formats: {', '.join(allowed_extensions)}",
                )
            
            # Read and process image
            try:
                image_bytes = await background_image.read()
                content_type = background_image.content_type or f"image/{file_ext[1:]}"
                await image_moderation_service.screen(
                    image_bytes,
                    user_id=current_user.id,
                    source="products.background_image",
                    filename=background_image.filename,
                    content_type=content_type,
                )
                filename = f"background-{uuid.uuid4()}{file_ext}"
                image_stream = io.BytesIO(image_bytes)
                
                # Use ProductService
                background_id, background_image_url = await product_service.update_product_background_image(
                    db=db,
                    product_id=prod_uuid,
                    user_id=current_user.id,
                    image_stream=image_stream,
                    image_filename=filename,
                    image_content_type=content_type,
                )
                
                product.background_type = background_id
                
            except RuntimeError as e:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=str(e),
                )
        
        # Priority 2: Color background
        elif background_type == "color" and background_value:
            try:
                background_id = await product_service.update_product_background_color(
                    db=db,
                    user_id=current_user.id,
                    color_value=background_value,
                )
                product.background_type = background_id
            except RuntimeError as e:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=str(e),
                )
        
        # Priority 3: Legacy backgroundid
        elif backgroundid is not None:
            logger = logging.getLogger(__name__)
            logger.info(f"Attempting to set background for product {prod_uuid}: backgroundid={backgroundid}")
            
            # Verify background exists
            background_result = await db.execute(
                select(Background).where(Background.id == backgroundid)
            )
            background = background_result.scalar_one_or_none()
            if not background:
                logger.error(f"Background with ID {backgroundid} not found in database")
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Background with ID {backgroundid} not found.",
                )
            
            logger.info(f"Background found: id={background.id}, name={background.name}")
            
            # Store background ID in background_type column as integer
            product.background_type = backgroundid
            logger.info(f"Set product.background_type = {product.background_type}")

        # Get a valid user ID for audit fields (use product's created_by or current_user.id)
        audit_user_id = current_user.id
        
        # Update product updated fields
        product.updated_by = audit_user_id
        product.updated_date = datetime.utcnow()

        # Handle links - ADD new links (preserve existing ones)
        # Parse links from JSON string if provided
        if links is not None and links.strip():
            try:
                import json
                logger = logging.getLogger(__name__)
                
                # Parse JSON string to list of link objects
                links_list = json.loads(links)
                
                if not isinstance(links_list, list):
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Links must be a JSON array",
                    )
                
                logger.info(f"Adding {len(links_list)} new links to product {product_id} (existing links will be preserved)")
                
                # Create new links (existing links are NOT touched)
                for link_data in links_list:
                    if not isinstance(link_data, dict):
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail="Each link must be a JSON object",
                        )
                    
                    stmt = insert(ProductLink.__table__).values(
                        productid=str(product.id),
                        name=link_data.get("name"),
                        link=link_data.get("link"),
                        description=link_data.get("description"),
                        isactive=True,
                        created_by=audit_user_id,
                        created_date=datetime.utcnow(),
                        updated_by=audit_user_id,
                        updated_date=datetime.utcnow(),
                    )
                    await db.execute(stmt)
                
                logger.info(f"Successfully added {len(links_list)} new links to product {product_id}")
                
            except json.JSONDecodeError as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid JSON format for links: {str(e)}",
                )
            except Exception as e:
                import traceback
                logger = logging.getLogger(__name__)
                logger.error(f"Error adding product links: {str(e)}\n{traceback.format_exc()}")
                await db.rollback()
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=f"Failed to add product links: {str(e)}",
                )
        
        # Commit product changes (and new links if any)
        logger = logging.getLogger(__name__)
        logger.info(f"BEFORE COMMIT: product.background_type = {product.background_type}")
        logger.info(f"BEFORE COMMIT: product.name = {product.name}")
        
        await db.commit()
        await db.refresh(product)
        
        logger.info(f"AFTER COMMIT: product.background_type = {product.background_type}")
        logger.info(f"Product {product.id} updated successfully. background_type={product.background_type}, name={product.name}")

        # Fetch updated product with all related data (same as get_product)
        # Fetch background data if background_type exists (stores background ID as integer)
        background_data = None
        if product.background_type:
            background_result = await db.execute(
                select(Background).where(Background.id == product.background_type)
            )
            background = background_result.scalar_one_or_none()
            if background:
                background_data = BackgroundResponse(
                    id=background.id,
                    background_type_id=background.background_type_id,
                    name=background.name,
                    description=background.description,
                    isactive=background.isactive,
                    image=background.image,
                    created_by=str(background.created_by) if background.created_by else None,
                    created_date=background.created_date,
                    updated_by=str(background.updated_by) if background.updated_by else None,
                    updated_date=background.updated_date,
                )

        # Fetch product links
        product_id_for_query = str(product.id)
        links_query = select(ProductLink).where(
            ProductLink.productid == product_id_for_query,
            ProductLink.isactive == True,
        ).order_by(ProductLink.created_date.desc())
        
        links_result = await db.execute(links_query)
        product_links = links_result.scalars().all()
        
        # Filter out None values and ensure we only process valid ProductLink instances
        valid_links = [link for link in product_links if link is not None and isinstance(link, ProductLink)]
        
        links_data = [
            ProductLinkResponse(
                id=link.id,
                productid=str(link.productid),
                name=link.name,
                link=link.link,
                description=link.description,
                isactive=link.isactive,
                created_by=str(link.created_by) if link.created_by else None,
                created_date=link.created_date,
                updated_by=str(link.updated_by) if link.updated_by else None,
                updated_date=link.updated_date,
            )
            for link in valid_links
        ]
        
        response_data = {
            "id": str(product.id),
            "name": product.name,
            "description": product.description,
            "background_type": product.background_type,  # Background ID as integer
            "backgroundid": product.background_type,  # Same as background_type for backward compatibility
            "status": product.status.value,
            "created_at": product.created_at,
            "updated_at": product.updated_at,
        }

        if background_data:
            response_data["background"] = background_data.model_dump(exclude_none=True)
            logger.info(f"Background data included in response: {background_data.model_dump(exclude_none=True)}")
        else:
            logger.warning(f"No background data to include in response (product.background_type={product.background_type})")
            
        if links_data:
            response_data["links"] = [link.model_dump(exclude_none=True) for link in links_data]

        logger.info(f"Final response keys: {response_data.keys()}")
        return api_success(response_data)
    except ContentPolicyViolation:
        # Rendered by the handler in app.main (422 / 403), not a 500.
        raise
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except Exception as e:
        import traceback
        logger = logging.getLogger(__name__)
        error_msg = f"Error updating product details: {str(e)}\n{traceback.format_exc()}"
        logger.error(error_msg)
        try:
            await db.rollback()
        except:
            pass
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update product details: {str(e)}",
        )
    

    #make product deactivate


# ---------------------------------------------------------------------------
# API v2 router — versioned endpoints
# ---------------------------------------------------------------------------
v2_router = APIRouter(tags=["products v2"], dependencies=[Depends(get_current_user)])


@v2_router.get("/me/products", response_model=dict)
async def get_my_products_v2(
    current_user: CurrentUser,
    db: DB,
    page: int = Query(1, ge=1, description="Page number (1-based)"),
    page_size: int = Query(20, ge=1, le=100, alias="pageSize", description="Items per page"),
    q: Optional[str] = Query(None, max_length=200, description="Search by product name"),
    status_filter: Optional[str] = Query(None, alias="status", description="Filter by status"),
    sort_by_updated_date: bool = Query(False, alias="sortByUpdatedDate", description="Sort by updated date descending"),
):
    """List current user's products with pagination (v2).

    Query params:
    - **page** – page number, starts at 1 (default: 1)
    - **pageSize** – items per page, max 100 (default: 20)
    - **q** – optional name search
    - **status** – optional status filter (draft, ready, published, archived …)
    - **sortByUpdatedDate** – when true, sort by updated_date descending
    """
    # Base query scoped to the authenticated user
    base_query = select(Product).where(
        Product.created_by == current_user.id,
        Product.deleted_at.is_(None),
    )

    if q:
        base_query = base_query.where(Product.name.ilike(f"%{q}%"))

    if status_filter:
        base_query = base_query.where(Product.status == status_filter)

    # Total count before pagination
    count_query = select(func.count()).select_from(base_query.subquery())
    total_result = await db.execute(count_query)
    total = total_result.scalar() or 0

    # Sort
    if sort_by_updated_date:
        base_query = base_query.order_by(
            func.coalesce(Product.updated_date, Product.created_date).desc()
        )
    else:
        base_query = base_query.order_by(Product.created_date.desc())

    # Paginate
    offset = (page - 1) * page_size
    base_query = base_query.offset(offset).limit(page_size)

    result = await db.execute(base_query)
    products = list(result.scalars().all())

    all_ids = [p.id for p in products]

    # Two sequential bulk calls — replaces N per-product asset queries
    # Sequential (not gather) because both share the same AsyncSession
    asset_map = await ProductRepository.get_primary_assets_for_products(db, all_ids)
    public_id_map = await ProductRepository.get_public_ids_for_products(
        db, [p.id for p in products if p.status.value == "published"]
    )
    source_map = await product_sources(db, all_ids, current_user.id)

    items: list[ProductWithPrimaryAsset] = []
    for product in products:
        asset_data = asset_map.get(product.id)

        image = asset_type = asset_type_id = None
        if asset_data:
            image, asset_type, asset_type_id = asset_data

        public_id = public_id_map.get(product.id) if product.status.value == "published" else None

        items.append(
            ProductWithPrimaryAsset(
                id=str(product.id),
                name=product.name,
                status=product.status.value,
                image=image,
                asset_type=asset_type,
                asset_type_id=asset_type_id,
                description=product.description,
                price=float(product.price) if product.price is not None else None,
                currency_type=str(product.currency_type) if product.currency_type is not None else None,
                background_type=str(product.background_type) if product.background_type is not None else None,
                created_at=product.created_at,
                updated_at=product.updated_at,
                public_id=public_id,
                source=source_map.get(product.id, SOURCE_RIVOLLO),
            )
        )

    total_pages = (total + page_size - 1) // page_size if total > 0 else 0

    return api_success(
        {
            "items": [item.model_dump() for item in items],
            "meta": {
                "page": page,
                "pageSize": page_size,
                "total": total,
                "totalPages": total_pages,
            },
        }
    )


@router.post("/products/{product_id}/disable", response_model=dict)
async def disable_product(
    payload: DisableProductRequest,
    current_user: CurrentUser,
    request: Request,
    db: DB,
):
    """
    Disable (archive) or re-enable a product.

    | ``disable`` | Current status      | Result                                    |
    |-------------|---------------------|-------------------------------------------|
    | ``true``    | any except archived | → ``archived``; publish link deactivated  |
    | ``true``    | ``archived``        | 409 – already disabled                    |
    | ``false``   | ``archived``        | → ``ready``                               |
    | ``false``   | anything else       | 409 – product is not disabled             |

    Re-enabling always lands on ``ready``. Use ``POST /products/{id}/publish``
    to make the product public again.
    """
    # ── Validate & parse UUID from request body ───────────────────────────────
    try:
        prod_uuid = uuid.UUID(payload.product_id)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Product not found",
        )

    # ── Fetch product ─────────────────────────────────────────────────────────
    # deleted_at is a virtual NULL column (no real DB column), so we query by PK only.
    result = await db.execute(
        select(Product).where(Product.id == prod_uuid)
    )
    product = result.scalar_one_or_none()

    if not product:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Product not found",
        )

    now = datetime.utcnow()

    # ── Disable ───────────────────────────────────────────────────────────────
    if payload.disable:
        if product.status == ProductStatus.ARCHIVED:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Product is already disabled",
            )

        # Deactivate publish link if the product is currently live
        if product.status == ProductStatus.PUBLISHED:
            pub_result = await db.execute(
                select(PublishLink).where(
                    PublishLink.product_id == product.id,
                    PublishLink.is_enabled == True,
                )
            )
            publish_link = pub_result.scalar_one_or_none()
            if publish_link:
                publish_link.is_enabled = False

        product.status       = ProductStatus.ARCHIVED
        product.updated_by   = current_user.id   # AuditMixin via TimestampMixin
        product.updated_date = now

        action = "product.disabled"

    # ── Re-enable ─────────────────────────────────────────────────────────────
    else:
        if product.status != ProductStatus.ARCHIVED:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Product is not disabled (current status: {product.status.value})",
            )

        product.status       = ProductStatus.READY
        product.updated_by   = current_user.id
        product.updated_date = now

        action = "product.enabled"

    # ── Activity log ──────────────────────────────────────────────────────────
    await ActivityService.log_product_action(
        db=db,
        action=action,
        user_id=current_user.id,
        product_id=product.id,
        request=request,
    )

    await db.commit()
    await db.refresh(product)

    return api_success(
        DisableProductResponse(
            id=str(product.id),
            name=product.name,
            status=product.status.value,
            disabled_at=now if payload.disable else None,
            reason=payload.reason if payload.disable else None,
        ).model_dump(exclude_none=True))
