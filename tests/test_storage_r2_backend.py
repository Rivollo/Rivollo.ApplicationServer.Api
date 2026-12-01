"""STORAGE_BACKEND=r2 — the Cloudflare R2 side of storage_service.

What this pins down:
  * an object written as (container, path) lands at R2 key "{container}/{path}",
    so a file keeps its path across the Azure -> R2 move and only the URL host
    changes;
  * R2 hands back the public CDN URL as the "blob URL" (its S3 endpoint is
    private), and never touches the Azure SDK;
  * no-overwrite writes keep their exact semantics (idempotent textures,
    loud collision for model-variant files);
  * URLs already stored in the database (old CDN host, same-account blob URL)
    still resolve to the copied object;
  * a half-configured switch refuses to boot.
"""

import io
import json
from datetime import timedelta

import pytest
from botocore.exceptions import ClientError

from app.core.config import Settings
from app.middleware.cdn import BlobToCdnMiddleware
from app.services import storage as storage_module
from app.services.storage import storage_service

NEW_CDN = "https://cdn-dev.example.com"
OLD_CDN = "https://dev-cdn-old.z01.azurefd.net"
BUCKET = "rivollo-test"
CONTAINER = "dev"
OURS = "rivollodevwestus3"
THEIRS = "rivollodevstg"
USER = "11111111-1111-1111-1111-111111111111"
PRODUCT = "22222222-2222-2222-2222-222222222222"
VARIANT = "33333333-3333-3333-3333-333333333333"


def _client_error(code: str, status: int) -> ClientError:
    return ClientError(
        {"Error": {"Code": code, "Message": code}, "ResponseMetadata": {"HTTPStatusCode": status}},
        "PutObject",
    )


class _Body:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def read(self) -> bytes:
        return self._data


class FakeS3:
    """Records every call; stores objects in a dict keyed by (bucket, key)."""

    def __init__(self) -> None:
        self.objects: dict = {}
        self.calls: list = []
        self.put_error = None
        self.delete_error = None

    def upload_fileobj(self, fileobj, bucket, key, ExtraArgs=None):
        self.calls.append(("upload_fileobj", bucket, key, dict(ExtraArgs or {})))
        self.objects[(bucket, key)] = (fileobj.read(), (ExtraArgs or {}).get("ContentType"))

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None, **extra):
        self.calls.append(("put_object", Bucket, Key, {"IfNoneMatch": IfNoneMatch, **extra}))
        if self.put_error is not None:
            raise self.put_error
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise _client_error("PreconditionFailed", 412)
        self.objects[(Bucket, Key)] = (Body, extra.get("ContentType"))

    def get_object(self, Bucket, Key):
        self.calls.append(("get_object", Bucket, Key))
        data, content_type = self.objects[(Bucket, Key)]
        return {"Body": _Body(data), "ContentType": content_type}

    def delete_object(self, Bucket, Key):
        self.calls.append(("delete_object", Bucket, Key))
        if self.delete_error is not None:
            raise self.delete_error
        self.objects.pop((Bucket, Key), None)

    def generate_presigned_url(self, op, Params, ExpiresIn):
        self.calls.append(("presign", op, dict(Params), ExpiresIn))
        return f"https://acct.r2.cloudflarestorage.com/{Params['Bucket']}/{Params['Key']}?X-Amz-Signature=sig"


@pytest.fixture
def r2(monkeypatch):
    fake = FakeS3()
    s = storage_module.settings
    monkeypatch.setattr(s, "STORAGE_BACKEND", "r2")
    monkeypatch.setattr(s, "R2_BUCKET", BUCKET)
    monkeypatch.setattr(s, "CDN_BASE_URL", NEW_CDN)
    monkeypatch.setattr(s, "CDN_LEGACY_BASE_URLS", OLD_CDN)
    monkeypatch.setattr(s, "STORAGE_CONTAINER_UPLOADS", CONTAINER)
    monkeypatch.setattr(s, "STORAGE_CONTAINER_MEDIA", "")
    monkeypatch.setattr(s, "AZURE_STORAGE_CONN_STRING", "")
    monkeypatch.setattr(s, "AZURE_STORAGE_ACCOUNT", OURS)
    monkeypatch.setattr(storage_service, "_get_r2_client", lambda: fake)
    monkeypatch.setattr(
        storage_service,
        "_get_blob_service_client",
        lambda: pytest.fail("the Azure SDK must not be used when STORAGE_BACKEND=r2"),
    )
    return fake


# --------------------------------------------------------------------------- #
# Writes: key layout and returned URLs
# --------------------------------------------------------------------------- #
def test_upload_lands_at_container_prefixed_key_and_returns_cdn_urls(r2):
    cdn_url, blob_url = storage_service.upload_file_content(USER, "chair.png", "image/png", io.BytesIO(b"png"))

    op, bucket, key, extra = r2.calls[-1]
    assert (op, bucket) == ("upload_fileobj", BUCKET)
    assert key.startswith(f"{CONTAINER}/users/{USER}/uploads/") and key.endswith(".png")
    assert extra == {"ContentType": "image/png"}
    assert cdn_url == f"{NEW_CDN}/{key}"
    assert blob_url == cdn_url, "R2's S3 endpoint is private; the stored URL must be the public one"


def test_missing_content_type_defaults_to_octet_stream(r2):
    storage_service.upload_asset_file(USER, "a1", "glb", None, io.BytesIO(b"glTF"))
    _, _, key, extra = r2.calls[-1]
    assert key == f"{CONTAINER}/users/{USER}/models/a1.glb"
    assert extra == {"ContentType": "application/octet-stream"}


def test_raw_bytes_are_accepted_like_azure_upload_blob(r2):
    url = storage_service.upload_raw_blob("dev", "bg/removed.png", "image/png", b"\x89PNG")
    assert url == f"{NEW_CDN}/dev/bg/removed.png"
    assert r2.objects[(BUCKET, "dev/bg/removed.png")] == (b"\x89PNG", "image/png")


def test_dual_format_files_share_one_upload_folder(r2):
    cdn_urls, blob_urls, base = storage_service.upload_dual_format_files(
        USER,
        "sofa",
        [
            {"extension": "glb", "content_type": "model/gltf-binary", "stream": io.BytesIO(b"g")},
            {"extension": "usdz", "content_type": "model/vnd.usdz+zip", "stream": io.BytesIO(b"u")},
        ],
    )
    assert [u.rsplit(".", 1)[1] for u in cdn_urls] == ["glb", "usdz"]
    assert blob_urls == cdn_urls
    assert all(u.startswith(base + ".") for u in cdn_urls)


def test_variant_model_carries_immutable_cache_control(r2):
    cdn_url, _ = storage_service.upload_variant_model("p1", "abc123", ".glb", None, io.BytesIO(b"g"))
    _, _, key, extra = r2.calls[-1]
    assert key == f"{CONTAINER}/products/p1/variants/abc123.glb"
    assert extra == {"ContentType": "model/gltf-binary", "CacheControl": "public, max-age=31536000, immutable"}
    assert cdn_url == f"{NEW_CDN}/{key}"


# --------------------------------------------------------------------------- #
# No-overwrite writes
# --------------------------------------------------------------------------- #
def _texture(stream=b"png"):
    return storage_service.upload_configurator_texture(
        product_id=PRODUCT,
        glb_version="asset:abc",
        option_id=VARIANT,
        material_index=2,
        recipe_hash="deadbeef",
        content_type="image/png",
        stream=io.BytesIO(stream),
    )


def test_configurator_texture_is_a_conditional_put(r2):
    cdn_url, blob_url = _texture()
    op, _, key, extra = r2.calls[-1]
    assert op == "put_object"
    assert extra["IfNoneMatch"] == "*"
    assert key == f"{CONTAINER}/configurator/{PRODUCT}/asset-abc/{VARIANT}/2-deadbeef.png"
    assert cdn_url == blob_url == f"{NEW_CDN}/{key}"


def test_rebaking_the_same_texture_is_idempotent_and_keeps_the_first_bytes(r2):
    first = _texture(b"first")
    second = _texture(b"second")
    assert first == second
    key = first[0][len(NEW_CDN) + 1:]
    assert r2.objects[(BUCKET, key)][0] == b"first"


def test_other_put_errors_are_not_swallowed(r2):
    r2.put_error = _client_error("AccessDenied", 403)
    with pytest.raises(ClientError):
        _texture()


def test_model_variant_file_collision_raises_resource_exists(r2):
    kwargs = dict(user_id=USER, product_id=PRODUCT, variant_id=VARIANT, filename="m.glb",
                  content_type="model/gltf-binary", stream=io.BytesIO(b"g"))
    cdn_url, _ = storage_service.upload_model_variant_file(**kwargs)
    key = cdn_url[len(NEW_CDN) + 1:]
    assert key.startswith(f"{CONTAINER}/{USER}/{PRODUCT}/model-variants/{VARIANT}/")
    # Force the same key again (the random filename suffix normally prevents it).
    with pytest.raises(storage_module.ResourceExistsError):
        storage_service._put_blob(CONTAINER, key.split("/", 1)[1], b"x", None, overwrite=False)


# --------------------------------------------------------------------------- #
# Reads and deletes of URLs already stored in the database
# --------------------------------------------------------------------------- #
@pytest.fixture
def stored(r2):
    r2.objects[(BUCKET, "dev/users/u1/uploads/a1/model.glb")] = (b"glTF", "model/gltf-binary")
    return r2


@pytest.mark.parametrize(
    "url",
    [
        f"{NEW_CDN}/dev/users/u1/uploads/a1/model.glb",
        f"{OLD_CDN}/dev/users/u1/uploads/a1/model.glb",
        f"https://{OURS}.blob.core.windows.net/dev/users/u1/uploads/a1/model.glb",
    ],
    ids=["new-cdn", "old-cdn", "same-account-blob"],
)
def test_every_stored_url_form_reads_the_copied_object(stored, url):
    data, content_type, filename = storage_service.download_upload_blob_bytes(url)
    assert (data, content_type, filename) == (b"glTF", "model/gltf-binary", "model.glb")
    assert stored.calls[-1] == ("get_object", BUCKET, "dev/users/u1/uploads/a1/model.glb")


def test_a_blob_url_on_an_account_we_did_not_migrate_is_still_rejected_by_name(stored):
    with pytest.raises(RuntimeError) as exc:
        storage_service.download_upload_blob_bytes(
            f"https://{THEIRS}.blob.core.windows.net/dev/users/u1/uploads/a1/model.glb"
        )
    assert THEIRS in str(exc.value)
    assert not any(c[0] == "get_object" for c in stored.calls)


def test_delete_by_old_cdn_url_removes_the_r2_object(stored):
    assert storage_service.delete_blob_by_cdn_url(f"{OLD_CDN}/dev/users/u1/uploads/a1/model.glb") is True
    assert (BUCKET, "dev/users/u1/uploads/a1/model.glb") not in stored.objects


def test_delete_never_raises(stored):
    assert storage_service.delete_blob_by_cdn_url("https://elsewhere.example/x/y.glb") is False
    stored.delete_error = _client_error("AccessDenied", 403)
    assert storage_service.delete_blob_by_cdn_url(f"{NEW_CDN}/dev/users/u1/uploads/a1/model.glb") is False


# --------------------------------------------------------------------------- #
# Browser upload links
# --------------------------------------------------------------------------- #
def test_presigned_upload_is_an_s3_put_on_the_same_key(r2):
    upload_url, file_url = storage_service.create_presigned_upload(USER, "my photo.jpg")

    _, op, params, expires = r2.calls[-1]
    assert op == "put_object"
    assert params["Bucket"] == BUCKET
    assert params["Key"].startswith(f"{CONTAINER}/users/{USER}/uploads/")
    assert "ContentType" not in params, "the client's own Content-Type must be accepted"
    assert expires == int(timedelta(minutes=60).total_seconds())
    assert file_url == f"{NEW_CDN}/{params['Key']}"
    assert upload_url.startswith("https://acct.r2.cloudflarestorage.com/")


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
def _settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_backend_defaults_to_azure_and_needs_no_r2_settings():
    assert _settings().STORAGE_BACKEND == "azure"


def test_backend_name_is_normalised():
    s = _settings(STORAGE_BACKEND=" R2 ", R2_ENDPOINT="https://a.r2.cloudflarestorage.com", R2_BUCKET="b",
                  R2_ACCESS_KEY_ID="k", R2_SECRET_ACCESS_KEY="s", CDN_BASE_URL=NEW_CDN)
    assert s.STORAGE_BACKEND == "r2"


def test_half_configured_r2_refuses_to_boot():
    with pytest.raises(ValueError) as exc:
        _settings(STORAGE_BACKEND="r2", R2_BUCKET="b")
    for name in ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "CDN_BASE_URL"):
        assert name in str(exc.value)


def test_unknown_backend_refuses_to_boot():
    with pytest.raises(ValueError):
        _settings(STORAGE_BACKEND="s3")


def test_legacy_hosts_join_the_rewrite_list_but_never_the_current_cdn():
    s = _settings(
        CDN_BASE_URL=NEW_CDN,
        AZURE_BLOB_BASE_URL=f"https://{OURS}.blob.core.windows.net",
        CDN_LEGACY_BASE_URLS=f" {OLD_CDN}/ , {NEW_CDN}",
    )
    assert s.legacy_cdn_base_urls() == [OLD_CDN]
    assert s.all_blob_base_urls() == [f"https://{OURS}.blob.core.windows.net", OLD_CDN]


# --------------------------------------------------------------------------- #
# Response rewrite: URLs stored with the old CDN host reach clients on the new one
# --------------------------------------------------------------------------- #
async def test_middleware_rewrites_old_cdn_and_blob_hosts_to_the_new_cdn(monkeypatch):
    s = storage_module.settings
    monkeypatch.setattr(s, "CDN_BASE_URL", NEW_CDN)
    monkeypatch.setattr(s, "AZURE_BLOB_BASE_URL", f"https://{OURS}.blob.core.windows.net")
    monkeypatch.setattr(s, "CDN_LEGACY_BASE_URLS", OLD_CDN)

    payload = {
        "a": f"{OLD_CDN}/dev/x.glb",
        "b": f"https://{OURS}.blob.core.windows.net/dev/y.png",
        "c": f"{NEW_CDN}/dev/z.usdz",
    }

    async def app(scope, receive, send):
        body = json.dumps(payload).encode()
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body, "more_body": False})

    sent = []

    async def send(message):
        sent.append(message)

    await BlobToCdnMiddleware(app)({"type": "http"}, None, send)

    out = json.loads(sent[1]["body"])
    assert out == {"a": f"{NEW_CDN}/dev/x.glb", "b": f"{NEW_CDN}/dev/y.png", "c": f"{NEW_CDN}/dev/z.usdz"}
    assert dict(sent[0]["headers"])[b"content-length"] == str(len(sent[1]["body"])).encode()


# ── USDZ converter job env ───────────────────────────────────────────────────

def test_usdz_job_env_azure_is_unchanged(monkeypatch):
    from app.core.config import settings
    from app.services.usdz_trigger_service import USDZTriggerService

    monkeypatch.setattr(settings, "STORAGE_BACKEND", "azure")
    env = USDZTriggerService._job_env()
    assert env == [
        {"name": "STORAGE_CONTAINER",          "secretRef": "storagecontainer"},
        {"name": "AZURE_BLOB_BASE_URL",        "secretRef": "azureblobbaseurl"},
        {"name": "AZURE_STORAGE_CONN_STRING",  "secretRef": "azurestoragconnectionstring"},
        {"name": "BLENDER_BIN",                "secretRef": "blenderbin"},
        {"name": "CDN_BASE_URL",               "secretRef": "cdnbaseurl"},
        {"name": "DATABASE_URL",               "secretRef": "databaseurl"},
        {"name": "BAKE_RESOLUTION",            "secretRef": "bakeresolution"},
    ]


def test_usdz_job_env_r2_passes_r2_settings_and_keys_as_secret_refs(monkeypatch):
    from app.core.config import settings
    from app.services.usdz_trigger_service import USDZTriggerService

    monkeypatch.setattr(settings, "STORAGE_BACKEND", "r2")
    monkeypatch.setattr(settings, "CDN_BASE_URL", "https://cdn-dev.example.com")
    monkeypatch.setattr(settings, "CDN_LEGACY_BASE_URLS", "https://old.azurefd.net")
    monkeypatch.setattr(settings, "R2_ENDPOINT", "https://acct.r2.cloudflarestorage.com")
    monkeypatch.setattr(settings, "R2_BUCKET", "bucket-x")
    monkeypatch.setattr(settings, "R2_ACCESS_KEY_ID", "AKIA-SHOULD-NOT-APPEAR")
    monkeypatch.setattr(settings, "R2_SECRET_ACCESS_KEY", "SECRET-SHOULD-NOT-APPEAR")

    env = USDZTriggerService._job_env()
    by_name = {e["name"]: e for e in env}
    assert len(by_name) == len(env)  # no duplicate names
    assert by_name["STORAGE_BACKEND"]["value"] == "r2"
    assert by_name["CDN_BASE_URL"] == {"name": "CDN_BASE_URL", "value": "https://cdn-dev.example.com"}
    assert by_name["CDN_LEGACY_BASE_URLS"]["value"] == "https://old.azurefd.net"
    assert by_name["R2_ENDPOINT"]["value"] == "https://acct.r2.cloudflarestorage.com"
    assert by_name["R2_BUCKET"]["value"] == "bucket-x"
    assert by_name["R2_ACCESS_KEY_ID"] == {"name": "R2_ACCESS_KEY_ID", "secretRef": "r2accesskeyid"}
    assert by_name["R2_SECRET_ACCESS_KEY"] == {"name": "R2_SECRET_ACCESS_KEY", "secretRef": "r2secretaccesskey"}
    assert "SHOULD-NOT-APPEAR" not in repr(env)
    # Azure write settings still present (the converter may read old Azure URLs)
    assert "AZURE_STORAGE_CONN_STRING" in by_name
