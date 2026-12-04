from pathlib import Path
from mlflow.tracking import MlflowClient

db_path = Path("mlflow.db").resolve()

client = MlflowClient(
    tracking_uri=f"sqlite:///{db_path.as_posix()}"
)

experiment = client.get_experiment_by_name(
    "Indian_Air_Pollution_PM25"
)

runs = client.search_runs(
    experiment_ids=[experiment.experiment_id],
    max_results=100
)

for run in runs:
    print("\n" + "=" * 50)
    print("RUN NAME:", run.info.run_name)
    print("RUN ID:", run.info.run_id)
    print("STATUS:", run.info.status)

    print("\nPARAMETERS:")
    for key, value in run.data.params.items():
        print(key, ":", value)

    print("\nTAGS:")
    for key, value in run.data.tags.items():
        print(key, ":", value)

    print("\nMETRICS:")
    for key, value in run.data.metrics.items():
        print(key, ":", value)