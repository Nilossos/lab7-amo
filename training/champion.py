import argparse

from mlflow import MlflowClient

parser = argparse.ArgumentParser(description="Point champion at a registered Titanic version.")
parser.add_argument("version", type=int)
args = parser.parse_args()
client = MlflowClient()
client.set_registered_model_alias("titanic-survival", "champion", args.version)
version = client.get_model_version_by_alias("titanic-survival", "champion")
print(f"{version.name}@champion -> {version.version} (run {version.run_id})")
