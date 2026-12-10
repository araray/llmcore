# tests/agents/sandbox/test_vm_private_key_loading.py
"""The VM sandbox loads a private key file with the paramiko that is installed.

The other tests of the provider replace ``paramiko`` with a mock. That mock
offered ``DSSKey``, a class paramiko removed in 4.0, so they passed while the
provider failed on every key file with ``AttributeError``. These tests use the
real library: they write a key of each supported type and load it.

No network and no SSH server: only key files in a temporary directory.
"""

from __future__ import annotations

import pytest

paramiko = pytest.importorskip("paramiko")

from cryptography.hazmat.primitives import serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ed25519  # noqa: E402

from llmcore.agents.sandbox.exceptions import SandboxInitializationError  # noqa: E402
from llmcore.agents.sandbox.vm_provider import VMSandboxProvider  # noqa: E402


def _provider(key_file) -> VMSandboxProvider:
    return VMSandboxProvider(host="vm.invalid", private_key_path=str(key_file))


def test_an_rsa_key_file_is_loaded(tmp_path):
    key_file = tmp_path / "id_rsa"
    paramiko.RSAKey.generate(2048).write_private_key_file(str(key_file))

    assert isinstance(_provider(key_file)._load_private_key(), paramiko.RSAKey)


def test_an_ecdsa_key_file_is_loaded(tmp_path):
    key_file = tmp_path / "id_ecdsa"
    paramiko.ECDSAKey.generate().write_private_key_file(str(key_file))

    assert isinstance(_provider(key_file)._load_private_key(), paramiko.ECDSAKey)


def test_an_ed25519_key_file_is_loaded(tmp_path):
    key_file = tmp_path / "id_ed25519"
    key_file.write_bytes(
        ed25519.Ed25519PrivateKey.generate().private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.OpenSSH,
            serialization.NoEncryption(),
        )
    )

    assert isinstance(_provider(key_file)._load_private_key(), paramiko.Ed25519Key)


def test_a_file_that_is_not_a_key_is_refused_with_the_supported_types(tmp_path):
    key_file = tmp_path / "not_a_key"
    key_file.write_text("this is not a private key\n")

    with pytest.raises(SandboxInitializationError) as raised:
        _provider(key_file)._load_private_key()

    message = str(raised.value)
    assert "Ed25519, RSA, ECDSA" in message
    assert "DSS" not in message


def test_a_missing_key_file_is_refused(tmp_path):
    with pytest.raises(SandboxInitializationError, match="not found"):
        _provider(tmp_path / "absent")._load_private_key()


def test_no_key_path_means_no_key():
    provider = VMSandboxProvider(host="vm.invalid", use_ssh_agent=True)

    assert provider._load_private_key() is None
