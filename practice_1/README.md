# Практика 1 — измерение доли светлых пикселей

Определяет долю ярких пикселей в заданной области дороги. Реализация находится в `src/analysis.py`: JPEG декодируется в цветной BGR-кадр, ROI переводится в grayscale и сглаживается фильтром Гаусса 5×5; далее применяется строгий порог `> scene.THRESHOLD`. Результат `bright_fraction` — доля от 0 до 1 без округления.

## HTTP-сервис

`src/app.py` предоставляет `GET /v1/cameras/{id}/events`. Сервис читает MJPEG-кадры по multipart `Content-Length` и выдаёт по одному NDJSON-событию на кадр (`application/x-ndjson`), включая доступные `X-Source-Frame` и `X-Timestamp-Ms` как целые числа.

## Установка и тесты

Python 3.12 рекомендуется. Из каталога `practice_1`:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

## Ручной запуск

В трёх терминалах из этого каталога:

```bash
python -m tests.camera
```

```bash
CAMERA_BASE_URL=http://127.0.0.1:8010 python -m uvicorn src.app:app --host 127.0.0.1 --port 8020
```

```bash
curl -fsSN http://127.0.0.1:8020/v1/cameras/road/events
```

Ожидаются три строки с долями примерно `0.115`, `0.0` и `0.323`. Подробный контракт функций — в [API.md](API.md); тесты преподавательской камеры запускаются отдельно через `vendor/cv_camera_service-1.0.0-py3-none-any.whl` по инструкции задания.
