# Лабораторная № 7. MLflow Model Registry

На данных Titanic обучены две модели: логистическая регрессия и случайный лес. API загружает модель с алиасом `champion` при запуске. Чтобы переключить модель, достаточно поменять алиас и перезапустить Deployment.

Команды ниже рассчитаны на PowerShell. Запускайте их из корня репозитория. Нужны Python 3.10, Docker и локальный Kubernetes с настроенным `kubectl` и StorageClass по умолчанию.

## Запуск MLflow

```powershell
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/mlflow
kubectl -n mlflow-lab7 rollout status deployment/mlflow --timeout=300s
kubectl -n mlflow-lab7 port-forward svc/mlflow 5000:5000
```

Оставьте этот терминал открытым. Интерфейс MLflow будет доступен по адресу http://127.0.0.1:5000.

## Обучение и запуск API

В другом терминале обучите логистическую регрессию и назначьте ей алиас `champion`.

```powershell
python -m venv .venv
$py = '.venv/Scripts/python.exe'
& $py -m pip install -r training/requirements.txt
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
& $py training/train.py logreg --register
& $py training/champion.py 1
```

При первом запуске реестр присвоит модели версию 1. Если в реестре уже есть версии, подставьте номер из вывода `train.py`.

```powershell
docker build -t inference-api:v4.0 app
```

Для k3d импортируйте образ командой `k3d image import inference-api:v4.0 --cluster amo-lab6 --mode direct`. Если кластер называется иначе, укажите его имя. Для minikube используйте `minikube image load inference-api:v4.0`.

```powershell
kubectl apply -f k8s/inference
kubectl -n mlflow-lab7 rollout status deployment/inference-api --timeout=300s
kubectl -n mlflow-lab7 port-forward svc/inference-api 8080:80
```

Пока открыт порт API, отправьте запрос из отдельного терминала. В заголовке `X-Model-Version` будет номер версии.

```powershell
curl.exe -si -H "Content-Type: application/json" --data-binary "@app/passenger.json" http://127.0.0.1:8080/infer
```

## Переключение модели

Остановите проброс порта API через Ctrl+C. В терминале, где задан `MLFLOW_TRACKING_URI`, обучите случайный лес и переключите алиас.

```powershell
& $py training/train.py forest --register
& $py training/champion.py 2
kubectl -n mlflow-lab7 rollout restart deployment/inference-api
kubectl -n mlflow-lab7 rollout status deployment/inference-api --timeout=300s
kubectl -n mlflow-lab7 port-forward svc/inference-api 8080:80
```

Повторите запрос. Для примера из `app/passenger.json` версия 1 вернула `survived: 0`, а версия 2 — `survived: 1`. Чтобы вернуться к первому ответу, остановите проброс порта API, выполните `& $py training/champion.py 1`, затем повторите перезапуск, проброс порта и запрос.

В MLflow версии показаны в **Models → titanic-survival**. Чтобы сравнить метрики, откройте эксперимент **titanic-logs**, отметьте `logreg` и `forest` и нажмите **Compare**.

## Базовый образ v3.0

В базовом образе модель хранится в `model.pkl`. Его можно запустить локально на порту 8081 и проверить тем же запросом, поменяв порт в URL.

```powershell
& $py training/train.py logreg --export app/model.pkl
docker build -f app/Dockerfile.v3 -t inference-api:v3.0 app
docker run --rm -p 127.0.0.1:8081:8000 inference-api:v3.0
```
