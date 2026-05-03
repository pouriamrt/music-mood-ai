"""Self-signed cert for the local HTTPS Spotify OAuth callback.

Spotify (April 2025 policy) only accepts HTTPS redirect URIs. The OAuth flow
needs a local TLS-capable callback listener. We generate a long-lived self-
signed cert covering ``localhost``, ``127.0.0.1``, and ``::1`` and reuse it.

The cert is throwaway — it never authenticates anything against Spotify
itself. Only the user's browser sees it during the redirect step. Browsers
will show a "not secure" warning once on first auth; clicking through is
expected and safe (the connection is loopback).
"""

from __future__ import annotations

import ipaddress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

CERT_FILENAME: Final[str] = "cert.pem"
KEY_FILENAME: Final[str] = "key.pem"
VALIDITY_DAYS: Final[int] = 3650  # 10 years
RENEW_BEFORE_DAYS: Final[int] = 30
KEY_SIZE_BITS: Final[int] = 2048


def ensure_self_signed_cert(
    cert_dir: Path,
    *,
    hostname: str = "localhost",
) -> tuple[Path, Path]:
    """Return (cert_path, key_path), generating a fresh self-signed pair if needed.

    Idempotent: if a non-expired cert already exists at ``cert_dir`` it is
    reused. Cert is regenerated if missing, unparseable, expired, or within
    ``RENEW_BEFORE_DAYS`` of expiry.
    """
    cert_dir.mkdir(parents=True, exist_ok=True)
    cert_path = cert_dir / CERT_FILENAME
    key_path = cert_dir / KEY_FILENAME

    if _existing_cert_is_usable(cert_path, key_path):
        return cert_path, key_path

    _write_new_cert(cert_path, key_path, hostname=hostname)
    return cert_path, key_path


def _existing_cert_is_usable(cert_path: Path, key_path: Path) -> bool:
    if not cert_path.exists() or not key_path.exists():
        return False
    try:
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
    except ValueError:
        return False
    not_after = cert.not_valid_after_utc
    return not_after - datetime.now(UTC) > timedelta(days=RENEW_BEFORE_DAYS)


def _write_new_cert(cert_path: Path, key_path: Path, *, hostname: str) -> None:
    key = rsa.generate_private_key(public_exponent=65537, key_size=KEY_SIZE_BITS)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, hostname)])
    now = datetime.now(UTC)

    san = x509.SubjectAlternativeName(
        [
            x509.DNSName(hostname),
            x509.IPAddress(ipaddress.IPv4Address("127.0.0.1")),
            x509.IPAddress(ipaddress.IPv6Address("::1")),
        ]
    )

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=VALIDITY_DAYS))
        .add_extension(san, critical=False)
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .sign(key, hashes.SHA256())
    )

    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
