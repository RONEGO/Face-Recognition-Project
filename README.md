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

## Локальный запуск API и базы данных

```bash
cd fastapi
uv run --locked alembic upgrade head
uv run --locked uvicorn face_service.main:app --reload
```

Локальная база SQLite хранится в `fastapi/data.db`.

[Swagger UI](http://127.0.0.1:8000/docs)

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
