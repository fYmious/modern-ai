#show link: underline

#set document(
  title: [ЛР4],
)

#set heading(numbering: "1.")

#let img(imagePath, caption, supplement: [Рисунок]) = {
  align(center)[
    #figure(image(imagePath), caption: caption, supplement: supplement)
  ]
}

#let ph(t) = highlight(fill: yellow)[#t]

#show figure.where(kind: table): set figure.caption(position: top)

#let tbl(caption, ..args) = figure(
  caption: caption,
  kind: table,
  supplement: [Таблица],
  {
    set par(first-line-indent: 0pt, justify: false)
    table(..args)
  },
)


#set page(
  paper: "a4",
  numbering: "1",
)

#set par(
  justify: true,
  first-line-indent: (
    amount: 1.25cm,
    all: true,
  ),
  spacing: 0.65em,
)

#set text(
  lang: "ru",
  font: "Times New Roman",
  size: 14pt,
)

#set page(footer: context {
  if counter(page).get().first() > 1 [
    #align(center)[
      #counter(page).display("1")
    ]
  ]
  if counter(page).get().first() == 1 [
    #align(center)[
      Санкт-Петербург \ 2026
    ]
  ]
})

#set page(header: context {
  if counter(page).get().first() == 1 [
    #align(center)[
      *Министерство науки и высшего образования Российской Федерации* \
    ]
  ]
})

#show raw: set text(font: "Consolas")
#show raw.where(block: false): box.with(
  fill: luma(240),
  inset: (x: 3pt, y: 0pt),
  outset: (y: 3pt),
  radius: 2pt,
)

#show raw.where(block: true): block.with(
  fill: luma(240),
  inset: 10pt,
  radius: 4pt,
)

// title

#align(center)[
  ФЕДЕРАЛЬНОЕ ГОСУДАРСТВЕННОЕ АВТОНОМНОЕ ОБРАЗОВАТЕЛЬНОЕ УЧРЕЖДЕНИЕ ВЫСШЕГО ОБРАЗОВАНИЯ
]

#align(center)[
  #text(size: 12pt)[
    \ *НАЦИОНАЛЬНЫЙ ИССЛЕДОВАТЕЛЬСКИЙ УНИВЕРСИТЕТ ИТМО*
  ]
]

#align(center)[
  \ *ITMO University*
]


#for _ in range(5) { linebreak() }

#align(center)[*ЛАБОРАТОРНАЯ 4*]

#table(
  stroke: white,
  columns: 1,
  inset: 10pt,

  [*По дисциплине* Современные методы искусственного интеллекта ],
  [*Тема работы* Инкапсуляция и деплой модели (MLOps)],
  [*Обучающийся* Дощенников Никита Андреевич],
  [*Факультет* Прикладной информатики],
  [*Группа* К3321],
  [*Направление подготовки* 11.03.02 Инфокоммуникационные технологии и системы связи],
  [*Образовательная программа* Программирование в инфокоммуникационных системах],
  [],
)

#table(
  stroke: white,
  columns: 4,
  inset: 10pt,

  table.cell(align: top)[*Обучающийся*],

  table(
    columns: 1,
    inset: 2pt,
    stroke: white,
    table.cell(
      align: top + center,
    )[#text(size: 10pt, fill: white)[.]],
    [#line(length: 100pt)],
  ),

  table(
    columns: 1,
    inset: 2pt,
    stroke: white,
    table.cell(
      align: top + center,
    )[#text(size: 11pt, fill: white)[.]],
    [#line(length: 100pt)],
  ),

  table(
    columns: 1,
    inset: 2pt,
    stroke: white,
    table.cell(
      align: top + center,
    )[#text(size: 10pt)[Дощенников Н.А.]],
    [#line(length: 100pt)],
  ),

  [],
  table.cell(align: center)[#text(size: 10pt)[(дата)]],
  table.cell(align: center)[#text(size: 10pt)[(подпись)]],
  table.cell(align: center)[#text(size: 10pt)[(Ф.И.О.)]],

  table.cell(align: top)[*Руководитель*],

  table(
    columns: 1,
    inset: 2pt,
    stroke: white,
    table.cell(
      align: top + center,
    )[#text(size: 10pt, fill: white)[.]],
    [#line(length: 100pt)],
  ),

  table(
    columns: 1,
    inset: 2pt,
    stroke: white,
    table.cell(
      align: top + center,
    )[#text(size: 11pt, fill: white)[.]],
    [#line(length: 100pt)],
  ),

  table(
    columns: 1,
    inset: 2pt,
    stroke: white,
    table.cell(
      align: top + center,
    )[#text(size: 10pt)[Царев Д.В.]],
    [#line(length: 100pt)],
  ),

  [],
  table.cell(align: center)[#text(size: 10pt)[(дата)]],
  table.cell(align: center)[#text(size: 10pt)[(подпись)]],
  table.cell(align: center)[#text(size: 10pt)[(Ф.И.О.)]],
)


#pagebreak()

#outline(title: [Содержание])

#pagebreak()
= Цель

Целью данной работы является формирование навыков упаковки обученной модели машинного обучения в готовый программный продукт, создания REST API для доступа к ней и контейнеризации сервиса с использованием Docker.

#pagebreak()
= Выбор модели и подготовка артефактов

В качестве модели для сервинга была выбрана модель линейной регрессии `LinearRegression` из библиотеки scikit-learn версии 1.9.1, обученная ранее в лабораторной работе №1. Модель решает задачу регрессии с одним признаком и имеет следующие обученные параметры.

#align(center)[
  #tbl(
    [Параметры обученной модели линейной регрессии],
    columns: 2,
    inset: 6pt,
    align: center,
    [*Параметр*],
    [*Значение*],
    [Коэффициент `coef_`],
    [0.6917681],
    [Свободный член `intercept_`],
    [4.0271658592125],
    [Число признаков `n_features_in_`],
    [1],
  )
]

Модель была сериализована средствами модуля `pickle` в файл `model.pkl` сразу после обучения в лабораторной работе №1. Такой способ сохранения подходит для классических моделей scikit-learn, поскольку сохраняет объект модели целиком вместе с обученными параметрами. Итоговый размер файла весов составил 483 байта, что объясняется простотой архитектуры модели.

#img("assets/1.png", [Копирование артефакта модели в структуру проекта лабораторной работы])

Корректность загрузки сохранённой модели была дополнительно проверена отдельным скриптом, воспроизводящим обученные параметры.

#img("assets/2.png", [Проверка загрузки весов модели и воспроизведения параметров `coef_` и `intercept_`])

#pagebreak()
= Структура проекта и разработка API

== Структура проекта

Проект организован в виде отдельной директории `code`, содержащей исходный код сервиса, артефакты модели и файлы сборки Docker образа.

```
lab4/
├── code/
│   ├── main.py
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── .dockerignore
│   └── client.py
└── model/
    └── model.pkl
```

== Инициализация модели и эндпоинты

Загрузка модели выполняется один раз при старте приложения через механизм `lifespan` FastAPI, модель сохраняется в глобальной области видимости и переиспользуется всеми запросами без повторной загрузки с диска.

```python
from contextlib import asynccontextmanager
import pickle
import time

from fastapi import FastAPI
from pydantic import BaseModel, Field

model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    with open("model/model.pkl", "rb") as f:
        model = pickle.load(f)
    print("Model loaded successfully")
    yield


app = FastAPI(
    title="Linear Regression API",
    description="ML model serving service",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    x: float = Field(..., ge=-6.04, le=6.04)


class PredictResponse(BaseModel):
    input: float
    prediction: float
    latency_ms: float


@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    start = time.perf_counter()
    prediction = float(model.predict([[request.x]])[0])
    latency_ms = (time.perf_counter() - start) * 1000
    return PredictResponse(
        input=request.x,
        prediction=prediction,
        latency_ms=round(latency_ms, 4),
    )
```

Входные и выходные данные описаны схемами Pydantic. Схема `PredictRequest` содержит единственное поле `x` типа `float` с ограничением диапазона допустимых значений, соответствующим диапазону признака обучающей выборки. Благодаря этому запрос со значением за пределами обученного диапазона отклоняется ещё на этапе валидации, до обращения к модели. Схема `PredictResponse` возвращает переданное значение признака, предсказание модели и время выполнения инференса в миллисекундах, измеренное внутри обработчика эндпоинта с помощью `time.perf_counter`.

Эндпоинт `GET /health` используется для проверки состояния сервиса и возвращает флаг `model_loaded`, подтверждающий успешную загрузку модели при старте контейнера. Эндпоинт `POST /predict` выполняет предобработку входных данных, прогон через модель и возвращает структурированный JSON ответ.

Локальный запуск сервиса при помощи ASGI сервера Uvicorn подтвердил корректную инициализацию модели при старте приложения.

#img("assets/3.png", [Лог запуска сервиса Uvicorn с подтверждением успешной загрузки модели])

#pagebreak()
= Зависимости и файлы сборки Docker образа

== requirements.txt

```
fastapi==0.115.6
uvicorn[standard]==0.34.0
pydantic==2.10.4
scikit-learn==1.9.1
numpy==2.2.1
```

Поскольку выбранная модель реализована средствами scikit-learn, а не глубокого обучения, зависимость от тяжёлых CPU сборок torch в данном случае не требуется, что заметно снижает размер итогового образа.

== .dockerignore

```
.venv/
venv/
__pycache__/
*.pyc
.git/
.gitignore
*.ipynb
notebooks/
datasets/
README.md
```

Из контекста сборки исключены виртуальное окружение, кэш интерпретатора Python, служебные файлы системы контроля версий и материалы обучения модели, не требующиеся для работы сервиса в продакшене.

== Dockerfile

```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py .
COPY client.py .
COPY ../model ./model

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

Образ собирается на базе лёгковесного официального образа `python:3.10-slim`. Файл зависимостей копируется и устанавливается раньше исходного кода приложения, что позволяет Docker переиспользовать закэшированный слой с установленными библиотеками при изменении только кода приложения, не пересобирая зависимости заново. Копирование исходного кода и весов модели выполняется последними слоями, после чего контейнер объявляет рабочий порт сервиса и запускает ASGI сервер Uvicorn.

#pagebreak()
= Сборка и запуск контейнера

Собранный образ получил тег `linear-regression-api:1.0`. Список локальных образов подтверждает успешную сборку и позволяет оценить его итоговый размер.

#img("assets/10.png", [Список локальных Docker образов, итоговый размер `linear-regression-api:1.0`])

Содержательный размер собранного образа составил около 141 МБ, что соответствует ожиданиям для CPU сервиса на базе scikit-learn без тяжёлых зависимостей глубокого обучения.

Контейнер был запущен в режиме сетевого пространства хоста, что позволило обращаться к сервису напрямую по адресу `127.0.0.1:8000` без дополнительного проброса портов. Команда `docker ps` подтверждает, что контейнер успешно стартовал и находится в рабочем состоянии.

#img("assets/11.png", [Запуск контейнера командой `docker run` и список работающих контейнеров `docker ps`])

Журнал контейнера воспроизводит лог запуска Uvicorn, подтверждение успешной загрузки модели и обработанные запросы к эндпоинтам сервиса.

#img("assets/13.png", [Журнал работающего контейнера, подтверждение запуска сервера и обработки запросов])

Повторный перезапуск контейнера с удалением предыдущего экземпляра также прошёл успешно и подтвердил воспроизводимость развёртывания.

#img("assets/15.png", [Повторный перезапуск контейнера и подтверждение его рабочего состояния])

#pagebreak()
= Тестирование работоспособности сервиса

== Проверка через Swagger UI

Интерактивная автодокументация FastAPI доступна по адресу `http://localhost:8000/docs` и содержит список реализованных эндпоинтов, а также описания схем запроса и ответа.

#img("assets/4.png", [Общая страница Swagger UI со списком эндпоинтов `GET /health` и `POST /predict`])

#img("assets/14.png", [Страница автодокументации в браузере])

== Проверка эндпоинта состояния сервиса

Запрос к эндпоинту `GET /health` возвращает статус сервиса и подтверждение успешной загрузки модели в память.

#img("assets/5.png", [Успешный ответ эндпоинта `GET /health`])

== Успешные запросы к эндпоинту предсказания

Было выполнено несколько запросов к эндпоинту `POST /predict` с различными значениями признака `x`, продемонстрировавших корректные ответы модели с кодом `200 OK`.

#align(center)[
  #tbl(
    [Результаты успешных запросов к эндпоинту `POST /predict`],
    columns: 3,
    inset: 6pt,
    align: center,
    [*Входное значение `x`*],
    [*Предсказание модели*],
    [*Время инференса*],
    [2.0],
    [5.410702],
    [2.0999 мс],
    [-3.0],
    [1.951862],
    [0.4895 мс],
    [5.0],
    [7.486006],
    [0.4743 мс],
  )
]

Полученные значения предсказаний полностью согласуются с обученными параметрами модели, предсказание вычисляется по формуле `y = coef_ * x + intercept_`.

#img("assets/6.png", [Успешный запрос `POST /predict` со значением `x` равным 2.0])

#img("assets/7.png", [Успешный запрос `POST /predict` со значением `x` равным -3.0])

#img("assets/8.png", [Успешный запрос `POST /predict` со значением `x` равным 5.0])

== Проверка обработки ошибок валидации

Для проверки механизма валидации Pydantic был отправлен запрос со значением `x`, выходящим за пределы диапазона признака обучающей выборки. Сервис корректно вернул код `422 Unprocessable Entity` с подробным описанием причины ошибки, не выполняя обращение к модели.

#img("assets/9.png", [Ответ `422 Unprocessable Entity` при отправке значения `x` вне допустимого диапазона])

== Проверка из командной строки

Работоспособность сервиса была дополнительно подтверждена запросами через `curl` напрямую к запущенному контейнеру.

#img("assets/12.png", [Проверка эндпоинтов `GET /health` и `POST /predict` через `curl`])

#img("assets/16.png", [Повторная проверка эндпоинтов после перезапуска контейнера])

#pagebreak()
= Клиентский скрипт и анализ времени отклика

Для автоматизированного тестирования сервиса и измерения времени отклика был разработан скрипт `client.py` на основе библиотеки `requests`. Скрипт последовательно отправляет серию запросов к эндпоинту `POST /predict` с различными значениями признака, выводит полученные предсказания и измеряет время отклика как со стороны клиента, так и время инференса, возвращаемое самим сервисом.

```python
import time

import requests

URL = "http://127.0.0.1:8000/predict"
VALUES = [-5.0, -2.0, 0.0, 2.0, 5.0]
REPEATS = 4


def main():
    latencies = []
    total = len(VALUES) * REPEATS
    print(f"Sending {total} requests to {URL}")
    for _ in range(REPEATS):
        for x in VALUES:
            start = time.perf_counter()
            response = requests.post(URL, json={"x": x})
            client_latency_ms = (time.perf_counter() - start) * 1000
            latencies.append(client_latency_ms)
            data = response.json()
            print(
                f"x={x:6.1f} | prediction={data['prediction']:10.6f} | "
                f"server={data['latency_ms']:7.4f} ms | "
                f"client={client_latency_ms:7.3f} ms"
            )

    print(f"requests: {total}")
    print(f"average client latency: {sum(latencies) / total:.3f} ms")
    print(f"min client latency: {min(latencies):.3f} ms")
    print(f"max client latency: {max(latencies):.3f} ms")


if __name__ == "__main__":
    main()
```

Скрипт отправил 20 запросов к работающему контейнеру, используя 5 различных значений признака по 4 повторения каждое.

#img("assets/17.png", [Вывод клиентского скрипта `client.py`, серия запросов и статистика времени отклика])

#align(center)[
  #tbl(
    [Статистика времени отклика по результатам работы `client.py`],
    columns: 2,
    inset: 6pt,
    align: center,
    [*Показатель*],
    [*Значение*],
    [Число запросов],
    [20],
    [Среднее время отклика на стороне клиента],
    [3.324 мс],
    [Минимальное время отклика на стороне клиента],
    [2.789 мс],
    [Максимальное время отклика на стороне клиента],
    [5.291 мс],
    [Среднее время инференса на стороне сервера],
    [0.4412 мс],
  )
]

Среднее время инференса на стороне сервера составило менее половины миллисекунды, что ожидаемо для модели линейной регрессии с единственным признаком. Разница между временем отклика на стороне клиента и временем инференса на стороне сервера объясняется накладными расходами на сетевое взаимодействие и сериализацию JSON, а не вычислительной сложностью самой модели.

#pagebreak()
= Проблемы и их решения

Ограничение диапазона входного признака. Поскольку модель обучалась на выборке с ограниченным диапазоном значений признака, подача на вход значений далеко за пределами этого диапазона привела бы к ненадёжной экстраполяции предсказания. Для предотвращения такой ситуации в схему `PredictRequest` добавлено ограничение `ge` и `le`, благодаря чему некорректные запросы отклоняются на этапе валидации Pydantic с кодом `422` ещё до обращения к модели.

Сетевое взаимодействие с контейнером. Для упрощения локальной демонстрации сервиса контейнер запускался с сетевым режимом хоста вместо явного проброса порта через флаг `-p`, что позволило обращаться к сервису по адресу `127.0.0.1:8000` так же, как и при локальном запуске без контейнера.

Повторная инициализация модели при каждом запросе. На этапе разработки было учтено требование загружать модель единственный раз при старте приложения. Загрузка весов вынесена в обработчик `lifespan` и выполняется до того, как сервис начинает принимать запросы, что подтверждается сообщением `Model loaded successfully` в логе контейнера, появляющимся один раз при старте.

#pagebreak()
= Репозиторий

Исходные коды всех заданий доступны по #link("https://github.com/fymious/modern-ai/tree/main/lab3/")[ссылке].
