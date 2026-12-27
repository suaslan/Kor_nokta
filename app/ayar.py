# Mock/gerçek backend seçimi tek yerde. Gerçeğe geçerken sadece burayı değiştir.
USE_MOCK = True

if USE_MOCK:
    from app import mock_backend as backend
else:
    from app import backend