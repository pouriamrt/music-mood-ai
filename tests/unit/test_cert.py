from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

from music_mood_ai.spotify.cert import (
    CERT_FILENAME,
    KEY_FILENAME,
    RENEW_BEFORE_DAYS,
    ensure_self_signed_cert,
)


def _read_cert(cert_path: Path) -> x509.Certificate:
    return x509.load_pem_x509_certificate(cert_path.read_bytes())


def test_creates_cert_and_key_when_missing(tmp_path: Path) -> None:
    cert_path, key_path = ensure_self_signed_cert(tmp_path)
    assert cert_path == tmp_path / CERT_FILENAME
    assert key_path == tmp_path / KEY_FILENAME
    assert cert_path.exists()
    assert key_path.exists()


def test_cert_has_localhost_and_loopback_san(tmp_path: Path) -> None:
    cert_path, _ = ensure_self_signed_cert(tmp_path)
    cert = _read_cert(cert_path)
    san_ext = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    dns_names = san_ext.get_values_for_type(x509.DNSName)
    ip_addresses = {str(ip) for ip in san_ext.get_values_for_type(x509.IPAddress)}
    assert "localhost" in dns_names
    assert "127.0.0.1" in ip_addresses
    assert "::1" in ip_addresses


def test_cert_is_idempotent_within_validity(tmp_path: Path) -> None:
    cert_path_1, key_path_1 = ensure_self_signed_cert(tmp_path)
    serial_1 = _read_cert(cert_path_1).serial_number
    mtime_1 = cert_path_1.stat().st_mtime_ns

    cert_path_2, key_path_2 = ensure_self_signed_cert(tmp_path)
    serial_2 = _read_cert(cert_path_2).serial_number

    assert cert_path_1 == cert_path_2
    assert key_path_1 == key_path_2
    assert serial_1 == serial_2
    assert cert_path_2.stat().st_mtime_ns == mtime_1


def test_expired_cert_is_regenerated(tmp_path: Path) -> None:
    cert_path, key_path = ensure_self_signed_cert(tmp_path)
    original_serial = _read_cert(cert_path).serial_number

    _write_expired_cert(cert_path, key_path)
    expired_serial = _read_cert(cert_path).serial_number
    assert expired_serial != original_serial

    ensure_self_signed_cert(tmp_path)
    new_serial = _read_cert(cert_path).serial_number
    assert new_serial != expired_serial


def test_near_expiry_cert_is_regenerated(tmp_path: Path) -> None:
    cert_path, key_path = ensure_self_signed_cert(tmp_path)
    _write_cert_expiring_in(cert_path, key_path, days=RENEW_BEFORE_DAYS - 1)
    near_expiry_serial = _read_cert(cert_path).serial_number

    ensure_self_signed_cert(tmp_path)
    new_serial = _read_cert(cert_path).serial_number
    assert new_serial != near_expiry_serial


def test_creates_parent_dir_if_missing(tmp_path: Path) -> None:
    nested = tmp_path / "nested" / "cert"
    assert not nested.exists()
    cert_path, key_path = ensure_self_signed_cert(nested)
    assert cert_path.exists()
    assert key_path.exists()


def test_key_is_loadable_pem(tmp_path: Path) -> None:
    _, key_path = ensure_self_signed_cert(tmp_path)
    key = serialization.load_pem_private_key(key_path.read_bytes(), password=None)
    assert isinstance(key, rsa.RSAPrivateKey)


def _write_expired_cert(cert_path: Path, key_path: Path) -> None:
    _write_cert_with_validity(
        cert_path,
        key_path,
        not_before=datetime.now(UTC) - timedelta(days=400),
        not_after=datetime.now(UTC) - timedelta(days=1),
    )


def _write_cert_expiring_in(cert_path: Path, key_path: Path, *, days: int) -> None:
    _write_cert_with_validity(
        cert_path,
        key_path,
        not_before=datetime.now(UTC) - timedelta(days=1),
        not_after=datetime.now(UTC) + timedelta(days=days),
    )


def _write_cert_with_validity(
    cert_path: Path,
    key_path: Path,
    *,
    not_before: datetime,
    not_after: datetime,
) -> None:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before)
        .not_valid_after(not_after)
        .sign(key, _hash())
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )


def _hash() -> object:
    from cryptography.hazmat.primitives import hashes

    return hashes.SHA256()


@pytest.mark.parametrize("hostname", ["localhost", "music-mood-ai.local"])
def test_custom_hostname_appears_in_subject_and_san(tmp_path: Path, hostname: str) -> None:
    cert_path, _ = ensure_self_signed_cert(tmp_path, hostname=hostname)
    cert = _read_cert(cert_path)
    cn = cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value
    assert cn == hostname
    san_ext = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert hostname in san_ext.get_values_for_type(x509.DNSName)
