"""Delivery of the login OTP email.

Reuses the existing Resend transport WITHOUT modifying it. The module-level
``_send`` in app/services/email_service.py already owns the HTTPS call, the
10-second timeout, the error handling and the cc/bcc de-duplication, and it is
exactly the interface this flow needs.

Importing an underscore-named function across modules is a convention
violation, and it is confined to this file on purpose so it is visible in
review rather than scattered. The alternative — adding a send_login_otp method
to EmailService — would modify the existing email service, which this feature
must not do.

The existing public method EmailService.send_otp_email is deliberately NOT
reused: its subject is "Your Password Reset OTP" and its body is password-reset
copy. Sending that for a sign-in is not a cosmetic problem — people are trained
to treat an unexpected password-reset email as a security alarm, so reusing it
would manufacture false alarms and teach them to ignore real ones.

The template below is therefore self-contained, reading only public settings so
that no further private symbols are borrowed.

Design notes:
- The code never appears in the subject or the inbox preview text, so it is not
  shown on lock screens or in notification banners.
- Layout mirrors the sign-up verification email so both look like one family.
  The header and footer below are copies of _brand_banner / _brand_footer in
  app/services/email_service.py — if you change those, change these too.
- Layout uses tables for every visible box (the only <div> is the hidden
  preview text) so Outlook renders it correctly.
"""

from datetime import datetime, timezone
from html import escape

from app.core.config import settings
from app.services.email_service import _send

_DEFAULT_BRAND = "Rivollo"
_DEFAULT_SUPPORT_EMAIL = "contact@rivollo.com"
_SITE_URL = "https://www.rivollo.com"


async def send_login_otp(to_email: str, name: str, otp: str, expires_minutes: int) -> None:
    """Email a sign-in code.

    Raises whatever _send raises (RuntimeError on timeout, network error or a
    non-200 from Resend). Callers run this through FastAPI BackgroundTasks, so
    a failure is logged by _send and never reaches the HTTP response — which is
    what keeps the timing of a request for a registered address
    indistinguishable from one for an unregistered address.
    """
    brand = settings.RESEND_FROM_NAME or _DEFAULT_BRAND
    subject = f"Your {brand} sign-in code"
    html_body = _login_otp_template(
        name=name, otp=otp, expires_minutes=expires_minutes
    )
    await _send(to_email=to_email, to_name=name, subject=subject, html_body=html_body)


def _login_otp_template(name: str, otp: str, expires_minutes: int) -> str:
    """Build the sign-in code email, styled like the sign-up verification email.

    Every interpolated value is escaped: ``name`` comes from the database and
    is user-controlled. The OTP itself is digits only, but is escaped anyway so
    no future change to the code alphabet can open an injection path.
    """
    brand = escape(settings.RESEND_FROM_NAME or _DEFAULT_BRAND)
    support_email = escape(settings.SUPPORT_EMAIL or _DEFAULT_SUPPORT_EMAIL, quote=True)
    logo_url = escape(settings.RESEND_LOGO_URL or "", quote=True)
    safe_name = escape((name or "").strip()) or "there"
    safe_otp = escape(str(otp))
    minutes = max(1, int(expires_minutes))
    minutes_text = "1 minute" if minutes == 1 else f"{minutes} minutes"
    year = datetime.now(timezone.utc).year

    if logo_url:
        logo = (
            f'<a href="{_SITE_URL}" target="_blank" style="display:inline-block;text-decoration:none;">'
            f'<img src="{logo_url}" alt="{brand}" width="190" border="0" '
            'style="display:block;width:190px;max-width:190px;height:auto;margin:0 auto;'
            'border:0;outline:none;text-decoration:none;font-family:Arial,Helvetica,sans-serif;'
            'font-size:22px;font-weight:700;color:#315BD6;" />'
            '</a>'
        )
    else:
        logo = (
            f'<a href="{_SITE_URL}" target="_blank" '
            'style="display:inline-block;font-family:Arial,Helvetica,sans-serif;font-size:28px;'
            'line-height:34px;font-weight:800;letter-spacing:1px;color:#2364c7;text-decoration:none;">'
            f'{brand}</a>'
        )

    return f"""\
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <meta name="x-apple-disable-message-reformatting" />
  <meta name="format-detection" content="telephone=no,date=no,address=no,email=no,url=no" />
  <meta name="color-scheme" content="light" />
  <meta name="supported-color-schemes" content="light" />
  <title>Your {brand} sign-in code</title>
  <!--[if mso]>
  <style>
    table {{ border-collapse:collapse; }}
    td, p, a, h1 {{ font-family:Arial,Helvetica,sans-serif !important; }}
  </style>
  <![endif]-->
</head>
<body style="margin:0;padding:0;background-color:#f4f6fb;font-family:Arial,Helvetica,sans-serif;color:#101828;">

  <!-- Inbox preview text. The code is left out on purpose so it never shows on lock screens. -->
  <div style="display:none;font-size:1px;color:#f4f6fb;line-height:1px;max-height:0;max-width:0;opacity:0;overflow:hidden;mso-hide:all;">
    Use this code to sign in to your {brand} account. It expires in {minutes_text}.
    &#847;&zwnj;&nbsp;&#847;&zwnj;&nbsp;&#847;&zwnj;&nbsp;&#847;&zwnj;&nbsp;&#847;&zwnj;&nbsp;&#847;&zwnj;&nbsp;&#847;&zwnj;&nbsp;&#847;&zwnj;&nbsp;
  </div>

  <center style="width:100%;">
  <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" bgcolor="#f4f6fb" style="width:100%;background-color:#f4f6fb;">
    <tr>
      <td align="center" style="padding:32px 16px;">
        <table role="presentation" align="center" width="620" cellpadding="0" cellspacing="0" border="0" bgcolor="#ffffff"
          style="width:100%;max-width:620px;margin:0 auto;background-color:#ffffff;border-radius:16px;overflow:hidden;">

          <!-- Header (logo) — mirrors _brand_banner in email_service.py -->
          <tr>
            <td align="center" bgcolor="#ffffff" style="padding:28px 24px;background-color:#ffffff;border-bottom:1px solid #eaecf0;text-align:center;">
              <table role="presentation" cellpadding="0" cellspacing="0" border="0" align="center" style="margin:0 auto;">
                <tr><td align="center" style="text-align:center;">{logo}</td></tr>
              </table>
            </td>
          </tr>

          <!-- Title -->
          <tr>
            <td align="center" bgcolor="#ffffff" style="padding:46px 42px 22px;background-color:#ffffff;text-align:center;">
              <table role="presentation" cellpadding="0" cellspacing="0" border="0" align="center" style="margin:0 auto 20px;">
                <tr>
                  <td align="center" bgcolor="#eef4ff" style="padding:9px 18px;background-color:#eef4ff;border-radius:999px;text-align:center;">
                    <span style="font-size:12px;line-height:16px;font-weight:700;letter-spacing:1px;color:#2459c4;text-transform:uppercase;">
                      Sign-in Request
                    </span>
                  </td>
                </tr>
              </table>
              <h1 style="margin:0 0 14px;font-size:30px;line-height:39px;font-weight:800;color:#10145f;">Your sign-in code</h1>
              <p style="margin:0 auto 8px;max-width:500px;font-size:16px;line-height:27px;color:#344054;">Hi <strong>{safe_name}</strong>,</p>
              <p style="margin:0 auto;max-width:500px;font-size:15px;line-height:26px;color:#667085;">
                Welcome back! Use the code below to sign in to your {brand} account.
              </p>
            </td>
          </tr>

          <!-- OTP -->
          <tr>
            <td align="center" bgcolor="#ffffff" style="padding:18px 42px 22px;background-color:#ffffff;text-align:center;">
              <table role="presentation" cellpadding="0" cellspacing="0" border="0" align="center" style="margin:0 auto;">
                <tr>
                  <td align="center" bgcolor="#f5f7ff" style="padding:20px 32px;background-color:#f5f7ff;border:1px solid #dfe4ff;border-radius:14px;text-align:center;">
                    <span style="font-family:'Courier New',Courier,monospace;font-size:34px;line-height:42px;font-weight:800;letter-spacing:8px;padding-left:8px;color:#315BD6;-webkit-user-select:all;user-select:all;">{safe_otp}</span>
                  </td>
                </tr>
              </table>
              <p style="margin:18px 0 0;font-size:14px;line-height:22px;color:#667085;">
                This code will expire in <strong style="color:#315BD6;">{minutes_text}</strong> and can be used only once.
              </p>
            </td>
          </tr>

          <!-- Security note -->
          <tr>
            <td bgcolor="#ffffff" style="padding:10px 42px 42px;background-color:#ffffff;">
              <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0" bgcolor="#f8f9fc"
                style="width:100%;background-color:#f8f9fc;border-radius:12px;">
                <tr>
                  <td style="padding:18px 20px;text-align:left;">
                    <p style="margin:0 0 6px;font-size:14px;line-height:22px;font-weight:700;color:#344054;">
                      Didn't try to sign in?
                    </p>
                    <p style="margin:0;font-size:13px;line-height:21px;color:#667085;">
                      You can safely ignore this email. Your account is secure and nothing has changed.
                      {brand} will never ask you to share this code with anyone, by phone, chat or email.
                    </p>
                  </td>
                </tr>
              </table>
            </td>
          </tr>

          <!-- Footer — mirrors _brand_footer in email_service.py -->
          <tr>
            <td align="center" bgcolor="#f8f9fc" style="padding:24px 36px 26px;background-color:#f8f9fc;border-top:1px solid #eaecf0;text-align:center;">
              <p style="margin:0 0 8px;font-family:Arial,Helvetica,sans-serif;font-size:13px;line-height:21px;color:#98a2b3;">
                Need help? Reach us at
                <a href="mailto:{support_email}" style="color:#315BD6;text-decoration:none;">{support_email}</a>
              </p>
              <p style="margin:0 0 7px;font-family:Arial,Helvetica,sans-serif;font-size:12px;line-height:20px;color:#b0b7c3;">
                &copy; {year} {brand}. All rights reserved.
              </p>
              <p style="margin:0;font-family:Arial,Helvetica,sans-serif;font-size:12px;line-height:20px;">
                <a href="{_SITE_URL}" target="_blank" style="color:#98a2b3;text-decoration:none;">www.rivollo.com</a>
              </p>
            </td>
          </tr>

        </table>
      </td>
    </tr>
  </table>
  </center>

</body>
</html>
"""
