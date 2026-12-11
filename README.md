# Лабораторная №7. Model Registry в MLflow

Вариант А. Бинарная классификация выживания пассажира Titanic. Обе модели используют одно стратифицированное разбиение 80/20 с seed 42. Медианы для пропусков обучаются на тренировочной части и хранятся внутри пайплайна модели. Контракт POST /infer одинаков у v3.0 и v4.0. Версия загруженной модели доступна в заголовке X-Model-Version и в GET /health.

## 1. Воспроизвести базовую версию v3.0

Команды выполняются в PowerShell из корня проекта. Требуются Python 3.10 (как в образе MLflow 3.5.1), Docker и локальный Kubernetes с StorageClass по умолчанию. Настройте kubectl на нужный локальный контекст.

```powershell
python -m venv .venv
$py = '.venv/Scripts/python.exe'
& $py -m pip install -r app/requirements.txt
& $py training/train.py logreg --export app/model.pkl
docker build -f app/Dockerfile.v3 -t inference-api:v3.0 app
docker run --rm -p 127.0.0.1:8080:8000 inference-api:v3.0
```

Из другого терминала отправьте запрос. После проверки v3.0 остановите контейнер, чтобы освободить порт 8080.

```powershell
curl.exe -si -H "Content-Type: application/json" --data-binary "@app/passenger.json" http://127.0.0.1:8080/infer
```

## 2. MLflow и первая версия

```powershell
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/mlflow
kubectl -n mlflow-lab7 rollout status deployment/mlflow --timeout=300s
kubectl -n mlflow-lab7 port-forward svc/mlflow 5000:5000
```

Оставьте port-forward открытым. UI доступен по адресу http://127.0.0.1:5000. В первом терминале зарегистрируйте LogisticRegression. На чистом реестре результатом будет версия 1. Повторный запуск обучения добавляет следующую версию, поэтому при повторении используйте номера из вывода.

```powershell
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
& $py training/train.py logreg --register
& $py training/champion.py 1
```

## 3. Деплой образа v4.0

```powershell
docker build -t inference-api:v4.0 app
docker run --rm --entrypoint sh inference-api:v4.0 -c 'test ! -e /app/model.pkl'
kubectl apply -f k8s/inference
kubectl -n mlflow-lab7 rollout status deployment/inference-api --timeout=300s
kubectl -n mlflow-lab7 port-forward svc/inference-api 8080:80
```

В k3d импортируйте образ перед применением манифеста (например, `k3d image import inference-api:v4.0 --cluster amo-lab6 --mode direct`). В minikube используется `minikube image load inference-api:v4.0`.

Снимите первый ответ `POST /infer` командой из шага 1. После окончания первого запроса port-forward можно завершить. При перезапуске пода уже открытый port-forward может закрыться.

## 4. Смена и возврат версии

```powershell
& $py training/train.py forest --register
& $py training/champion.py 2
kubectl -n mlflow-lab7 rollout restart deployment/inference-api
kubectl -n mlflow-lab7 rollout status deployment/inference-api --timeout=300s
kubectl -n mlflow-lab7 port-forward svc/inference-api 8080:80
```

Снимите ответ версии 2 тем же запросом. Затем остановите текущий port-forward и верните первую версию.

```powershell
& $py training/champion.py 1
kubectl -n mlflow-lab7 rollout restart deployment/inference-api
kubectl -n mlflow-lab7 rollout status deployment/inference-api --timeout=300s
kubectl -n mlflow-lab7 port-forward svc/inference-api 8080:80
```

Повторите запрос и проверьте, что заголовок X-Model-Version снова равен 1, а ответ совпадает с первым. Загрузка алиаса происходит при старте пода. SQLite и артефакты хранятся на одном PVC, артефакты передаются через сервер MLflow.

В разделе Experiments откройте эксперимент `titanic-logs`, отметьте оба run и выберите Compare. В разделе Models откройте `titanic-survival` для просмотра версий и текущего алиаса.

Источник данных указан в [скрипте загрузки лабораторной №1](https://github.com/datasciencedojo/datasets/blob/master/titanic.csv). В проект скопирован исходный CSV из лабораторной №1 с контрольной суммой MD5 `2e0e4b0aeeb40b47ee0915eba73534bc`.
