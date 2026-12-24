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

Из корня репозитория перейдите в `fastapi`. При первом запуске создайте локальный
`.env` с двумя независимыми случайными секретами. Пример настроек находится
в [`.env.example`](fastapi/.env.example). Для команд ниже нужны Docker Compose
и Python 3.

```bash
cd fastapi
(umask 077 && python3 - <<'PYENV'
from pathlib import Path
from secrets import token_hex

with Path(".env").open("x") as env:
    print("JWT_SECRET=" + token_hex(32), file=env)
    print("POSTGRES_PASSWORD=" + token_hex(32), file=env)
PYENV
)
docker compose up -d --build
```

При последующих запусках используйте существующий `.env`. Порт по умолчанию —
8000, его можно изменить через `API_PORT`. Compose запускает PostgreSQL и API
отдельно. После готовности БД API применяет миграции и запускает Uvicorn.
Миграция `0.01` создаёт таблицу и один раз загружает 12 результатов.
Чтобы применить миграции вручную к работающей БД, выполните из `fastapi`.

```bash
docker compose exec -w /app api alembic upgrade head
```

Данные хранятся в именованном томе `postgres_data` и сохраняются при
`docker compose down` и последующем `up`. Ранее созданные базы SQLite
можно открыть при локальном запуске с `DATA_DB=/путь/к/data.db` и без
`POSTGRES_HOST`. Существующий том SQLite автоматически в PostgreSQL не переносится.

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
uv run --locked --no-editable pytest -q
```

#### Как повторить сверку с DL-ноутбуком

В [baseline_dl.ipynb](notebooks/checkpoint_3/baseline_dl.ipynb) используйте
определения `SmallResNet`, `from_jpeg`, `to_pixels` и `prepare_batch`.
В ячейке ниже `root` указывает на корень репозитория. Для сравнения загрузите
тот же файл весов, который использует API.

```python
from pathlib import Path

root = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "data_sample").is_dir())
weights = root / "fastapi/src/face_service/weights/smallresnet_0.pt"
checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
net = SmallResNet(len(checkpoint["identities"])).to(device).eval()
net.load_state_dict(checkpoint["weights"])

with torch.inference_mode():
    for filename in ("037704.jpg", "040732.jpg"):
        photo = from_jpeg((root / "data_sample" / filename).read_bytes())
        pixels = to_pixels(photo, checkpoint["image_size"])
        batch, _ = prepare_batch(torch.from_numpy(np.stack([pixels])), torch.tensor([0]))
        label = net(batch).argmax(dim=1).item()
        print(filename, checkpoint["identities"][label])
```

Ячейка выводит `037704.jpg 4035` и `040732.jpg 2046`. Эти же ID проверяет
[тест маршрута](fastapi/tests/test_smallresnet.py) при запросе с JWT.

#### Как зарегистрировать ещё одну обученную SmallResNet

Сохраните чекпойнт из ноутбука с полями `weights`, `image_size` и `identities`
в каталоге `fastapi/src/face_service/weights/`. Для варианта с аугментацией,
например, файл ноутбука называется `smallresnet_1.pt`. После добавления файла
зарегистрируйте его в [predictors.py](fastapi/src/face_service/predictors.py)
под отдельным ID.

```python
augmented = SmallResNetPredictor(Path(__file__).with_name("weights") / "smallresnet_1.pt")
augmented.id = "smallresnet-augmented"
predictor_resolver.register(augmented)
```

После пересборки API новый ID появится в `GET /info`. Передайте его в
`POST /forward` вместе с `image_base64` и сверьте результат в ноутбуке с
этим же чекпойнтом.

### Предсказание HOG + PCA + LogReg по фотографии

`POST /forward` также поддерживает классическую ML-модель из
[baseline_ml.ipynb](notebooks/checkpoint_3/baseline_ml.ipynb) с
`model_id: "hog-logreg"` и полем `image_base64` (JPEG или PNG, до 5 МиБ и
16 Мп). Как и в ноутбуке, сервис декодирует фото через OpenCV, изменяет размер
до 128 × 128 (`cv2.INTER_AREA`), переводит в градации серого, применяет
`CLAHE(clipLimit=2.0, tileGridSize=(8, 8))` и извлекает 8100 признаков HOG
(`orientations=9`, `pixels_per_cell=(8, 8)`, `cells_per_block=(2, 2)`,
`block_norm="L2-Hys"`, `transform_sqrt=True`), после чего передаёт вектор в
сохранённый `sklearn.pipeline.Pipeline` (`StandardScaler → PCA → LogisticRegression`).

Обученный пайплайн
[clf_logreg_pipeline.joblib](fastapi/src/face_service/weights/clf_logreg_pipeline.joblib)
входит в репозиторий и Docker-образ (`scikit-learn==1.6.1`).

```bash
TOKEN='вставьте-свой-access_token'
python3 -c '
import base64, json
from pathlib import Path
photo = Path("data_sample/037704.jpg").read_bytes()
print(json.dumps({"model_id": "hog-logreg", "image_base64": base64.b64encode(photo).decode("ascii")}))
' | curl -sS http://127.0.0.1:8000/forward \
    -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' --data-binary @-
```

Ожидаемый ответ — `{"model_id":"hog-logreg","identity":8944}`.
Для `data_sample/040732.jpg` ожидаемый `identity` — `2758`. Оба значения
совпадают с инференсом [clf_logreg_pipeline.joblib](fastapi/src/face_service/weights/clf_logreg_pipeline.joblib)
по функциям из `baseline_ml.ipynb` и проверяются в
[тесте маршрута](fastapi/tests/test_hog_logreg.py).

### Запись результатов и страницы экспериментов

Для `POST /experiments` передайте JWT из `POST /auth/token`. Пример содержит
тестовые значения метрик. На пустой установке с 12 начальными результатами
новая запись получит `id=13`.

```bash
curl -sS http://127.0.0.1:8000/experiments \
  -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
  -d '{"model":"demo","augmentation":"none","accuracy":0.8,"macro_f1":0.7,"roc_auc":0.9}'
```

Пример ответа с кодом `201`.

```json
{"id":13,"model":"demo","augmentation":"none","macro_f1":0.7,"accuracy":0.8,"roc_auc":0.9}
```

`router.py` принимает тело по схеме `ExperimentCreate` из `models.py`.
Через `Depends` маршрут получает логин из проверенного JWT (`auth.py`) и сессию
SQLAlchemy (`db.py`). Функция `save_result` в `experiments.py` записывает
ORM-объект в транзакции. После фиксации маршрут возвращает `ExperimentResult`
с присвоенным БД идентификатором. Отсутствующий, неверный или просроченный
токен даёт `401`, некорректные метрики — `422`.

Результат можно прочитать через `GET /experiments/{id}/metrics`. Для
отсутствующего ID сервис вернёт `404`. В списке `GET /experiments` сначала
применяется точное совпадение `model`, затем сортировка по `id` и параметры
`limit` и `offset`. Без совпадений ответ равен `[]`.

```bash
curl -sS -H "Authorization: Bearer $TOKEN" \
  'http://127.0.0.1:8000/experiments?model=SmallResNet&limit=1&offset=0'
curl -sS -H "Authorization: Bearer $TOKEN" \
  'http://127.0.0.1:8000/experiments?model=SmallResNet&limit=1&offset=1'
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
