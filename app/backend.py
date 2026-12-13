"""GERÇEK backend: arayüzün çağırdığı TEK dosya (Elif Su).

Fonksiyon imzaları mock_backend.py ile birebir aynıdır ve değiştirilmez.
Her fonksiyon hazır oldukça NotImplementedError yerine gerçek kod yazılır.
"""

def list_models() -> dict:
    raise NotImplementedError

def analyze(img) -> dict:
    raise NotImplementedError

def enhance(img, mode: str = "auto", methods=None, params=None):
    raise NotImplementedError

def detect(img, model_name: str, conf: float = 0.25) -> dict:
    raise NotImplementedError

def segment(img, model_name: str, conf: float = 0.25) -> dict:
    raise NotImplementedError

def quality(reference, img):
    raise NotImplementedError

def load_results() -> dict:
    raise NotImplementedError

def failure_cases(dataset: str, k: int = 12) -> list:
    raise NotImplementedError
