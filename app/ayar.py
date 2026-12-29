# MOD: "mock" = hepsi sahte | "hibrit" = gerçek enhance/analyze/quality, kalanı sahte
#      "gercek" = hepsi gerçek (Elif Su tüm fonksiyonları bitirince)
MOD = "gercek"

from types import SimpleNamespace
from app import mock_backend as _mock

if MOD == "mock":
    backend = _mock
elif MOD == "hibrit":
    from app import backend as _real
    backend = SimpleNamespace(
        analyze=_real.analyze, enhance=_real.enhance, quality=_real.quality,
        list_models=_mock.list_models, detect=_mock.detect, segment=_mock.segment,
        load_results=_mock.load_results, failure_cases=_mock.failure_cases)
else:
    from app import backend as _real
    backend = _real

USE_MOCK = MOD != "gercek"   # sayfalardaki "sahte veri" uyarısı için