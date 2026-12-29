"""One disposable in-memory signer for a supervised, synthetic-only rehearsal."""
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from seizure_v2.development.handoff import sign_fixture


def main():
    key = Ed25519PrivateKey.generate()
    print("Paste only this disposable PUBLIC key into the probe before export")
    print(key.public_key().public_bytes_raw().hex())
    for model in ("baseline", "residual"):
        print("Expected synthetic fixture", model)
        nonce = input("Nonce displayed by the notebook > ").strip()
        digest = input("SHA-256 displayed by the notebook > ").strip()
        path = Path(input("Path to the locally downloaded fixture > ").strip())
        expected = dict(run="synthetic-probe", nonce=nonce, sha256=digest,
                        model=model, fold=1, epoch=1)
        print("Return this synthetic receipt to the matching cell")
        print(sign_fixture(path, expected, key))


if __name__ == "__main__":
    main()
