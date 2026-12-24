# Face Recognition

Годовой проект 2026–2027 · Тема №62 · Трек DL / Research

## Команда

**Команда №149**

- Ситников Савелий Александрович
- Муравецкий Даниил Романович
- Геронин Егор Николаевич

**Куратор:** Данила Ляпин

## О проекте

Мы разрабатываем пайплайн распознавания лиц: на вход подаётся фотография, на выходе получается вектор-эмбеддинг лица, по которому можно определить, кто изображён на снимке.

Пример практического применения — система доступа в офис: сотрудник проходит через турникет по лицу, а не по пропуску. Ту же систему можно использовать для обеспечения безопасности в помещениях.

Проект исследовательский. Основная работа — чтение статей, разбор архитектур нейросетей и постановка экспериментов, а не только сборка готовых решений.

```
фото → detection → recognition → эмбеддинг
```

## Данные для baseline

| Набор | Фото и строки CSV | Скачать |
|---|---|---|
| `clean` | 202 380 очищенных оригиналов, 1,44 ГБ | [ZIP](https://drive.google.com/file/d/1XJqTnvKl6mwhmeLzvpdhFXcvkTrTEApp/view) · [CSV](https://drive.google.com/file/d/1Hb_pZV1avL7C7_NKaN1xAvySSaYMilzB/view) |
| `augmentation_flip` | 60 714 горизонтальных отражений, 895 МБ | [ZIP](https://drive.google.com/file/d/1HmyOtqoAqWWEtO6NnfvFXdWBvkz3i_GZ/view) · [CSV](https://drive.google.com/file/d/1J1y97pKN4HeEoecxbrT0J5-u5ZoJHBlx/view) |
| `augmentation_brightness` | 60 714 снимков с яркостью 70%, 693 МБ | [ZIP](https://drive.google.com/file/d/1V3ueWm8SpFr9r-Y-sxLGy7CXFiiec3s5/view) · [CSV](https://drive.google.com/file/d/1foKI8rmD9fweBoXN8dU8BmUUKU3ZPJc8/view) |

Во всех CSV одинаковые 66 колонок; `image_id` — имя JPG без пути (`_af` для flip, `_ab` для яркости). Координаты после flip не пересчитаны — используем наборы для recognition.

Пример загрузки одной CSV из корня репозитория:

```python
import gdown
import pandas as pd

url = "https://drive.google.com/file/d/1Hb_pZV1avL7C7_NKaN1xAvySSaYMilzB/view"
csv_path = gdown.download(url, output=".cache/data/clean/")
data = pd.read_csv(csv_path)
```

Либо запустите [augmentation.ipynb](notebooks/checkpoint_3/augmentation.ipynb) сверху вниз: он скачает исходники из [raw](https://drive.google.com/drive/folders/1KJE-qj5pjT4jK05rRbJJ2n2uupxiU7Ph), выполнит очистку и аугментации, оставит CSV и ZIP в `.cache/data/`. Распакованные папки JPG в конце удаляются.

## Запуск через Docker Compose

Запустите Docker и выполните из корня репозитория.

```bash
cd fastapi
docker compose up --build
```

При старте контейнер применит миграции Alembic и запустит API. По умолчанию `DATA_DB=data.db`, и файл создаётся в рабочей папке контейнера `/data`, подключённой к тому `sqlite_data`. Файл `.env` для запуска не нужен.

[Swagger UI](http://127.0.0.1:8000/docs):

1. Создайте пользователя через `POST /auth/register`.
2. С теми же логином и паролем вызовите `POST /auth/token`.
3. Вставьте `access_token` в **Authorize** и вызовите `GET /experiments` или `POST /forward`.

Пользователи и токены хранятся в памяти и сбрасываются при перезапуске.

### Предсказание SmallResNet по фотографии

`POST /forward` принимает JSON с `model_id: "smallresnet"` и полем `image_base64`
с содержимым JPEG или PNG. Ответ содержит исходный `identity` CelebA из списка
100 классов модели. Как и в ноутбуке, сервис переводит фото в RGB, меняет
размер до 64 × 64 билинейной интерполяцией и применяет `pixel / 127.5 - 1`.

Обученный [smallresnet_0.pt](fastapi/src/face_service/weights/smallresnet_0.pt)
входит в репозиторий и Docker-образ. Это вариант без аугментации из запуска
`20261209-155101-222416`. В чекпойнте сохранены веса и соответствие классов
исходным ID. Метрики в таблице экспериментов относятся к запуску командного
[ноутбука](notebooks/checkpoint_3/baseline_dl.ipynb) от 10 декабря.

Для запроса из корня репозитория подставьте JWT из ответа `POST /auth/token`.

```bash
TOKEN='вставьте-свой-access_token'
python3 -c '
import base64, json
from pathlib import Path
photo = Path("data_sample/037704.jpg").read_bytes()
print(json.dumps({"model_id": "smallresnet", "image_base64": base64.b64encode(photo).decode("ascii")}))
' | curl -sS http://127.0.0.1:8000/forward \
    -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' --data-binary @-
```

Ожидаемый ответ — `{"model_id":"smallresnet","identity":4035}`.
Для `data_sample/040732.jpg` ожидаемый `identity` — `2046`. Оба значения
получены в ноутбуке с тем же файлом весов. Проверка через API входит в тесты.

```bash
cd fastapi
uv run --locked pytest -q
```

## Особенности проекта

- **Исследования.** Разбираем статьи по face recognition, воспроизводим описанные подходы и проверяем их в экспериментах.
- **Специальные лосс-функции.** Сами реализуем Triplet Loss и ArcFace Loss и сравниваем, как они влияют на качество эмбеддингов. В первую очередь упор делаем именно на этап recognition.
- **Свои модели на каждом этапе.** Обучаем отдельные сети для детекции лица и получения эмбеддинга. На текущем этапе отдельное выравнивание лиц не выполняем.
- **Сравнение с готовыми решениями.** Берём существующие open-source модели, пробуем их улучшить и считаем мини-бенчмарки.
- **Данные.** Используем открытые датасеты (LFW, CASIA-WebFace, CelebA) и дополняем их собственными размеченными фотографиями.

## План

1. **Обзор литературы.** Разбираемся, как устроены современные системы распознавания лиц.
2. **Данные.** Собираем и готовим датасеты, добавляем свои фотографии.
3. **Face detection.** Обучаем модель, которая находит лица на фото.
4. **Face recognition.** Обучаем модель, которая строит эмбеддинги, и реализуем Triplet Loss и ArcFace Loss.
5. **Пайплайн.** Объединяем detection → recognition в одну систему.
6. **Бенчмарки.** Сравниваем наши модели с готовыми решениями и пробуем их улучшить.
7. **Сервис.** Делаем сервис для работы с изображениями.
8. **Дополнительно.** Адаптируем пайплайн и сервис под видео в реальном времени.
