import dagshub
import mlflow
from mlflow_utils import get_metrics_from_runs
import numpy as np
from pathlib import Path
import json

ROOT_DIR = Path(__file__).parent
THRESH_PATH = ROOT_DIR/ "thresholds.json"

def save_thresholds(json_path, stds, historical_thresholds):
    if json_path.exists():
        with open(json_path, "r") as file:
            thresholds = json.load(file)
    else:
        thresholds = {}

    thresholds["noise_thresholds"] = stds
    thresholds["historical_thresholds"] = historical_thresholds

    with open(json_path, "w") as file:
        json.dump(thresholds, file, indent=4)

def calculate_noise_threshold(metrics= list[dict[str, float]]): 
    all_metrics = []

    for metric in metrics:
        #print('metric 124', metric)
        metric_names = list(metric.keys())
        metric_values = list(metric.values())
        all_metrics.append(metric_values)
        #print(all_metrics)

    matrix = np.array(all_metrics)
    #print(matrix)
    stds= np.std(matrix, axis= 0, ddof = 1).tolist() #sample std. deviation calculate so set ddof as 1
    #print(stds, stds.shape) #axis = 0 because calculate the std. by columnswise
    
    return {key: val for key, val in zip(metric_names, stds)}



#initialize dagshub and mlflow
dagshub.init(repo_owner='Manishgholam28', repo_name='llmops_rag_app', mlflow=True)


#set the tracking server
mlflow.set_tracking_uri("https://dagshub.com/Manishgholam28/llmops_rag_app.mlflow")  

experiment_id = mlflow.get_experiment_by_name("rag-app").experiment_id

#get the metrics across noise thresh runs
all_metrics = get_metrics_from_runs(tag_name = "noise-threshold",
                      experiment_id = experiment_id)

print("all_metrics",all_metrics)

historical_all_metrics = get_metrics_from_runs(tag_name = "historical-threshold",
                      experiment_id = experiment_id)
#print("threshold path", THRESH_PATH.resolve(), THRESH_PATH.exists())
print("historical_all_metrics",historical_all_metrics)

stds = calculate_noise_threshold(all_metrics)
print("stds", stds)


historical_thresholds = calculate_noise_threshold(historical_all_metrics)
print("historical_thresholds", historical_thresholds)

save_thresholds(THRESH_PATH, stds, historical_thresholds)

