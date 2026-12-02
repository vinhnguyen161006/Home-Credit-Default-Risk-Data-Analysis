# Notebook Guide

All notebooks are written in English. They are for exploration, orchestration, and presentation; production transformations and model logic live in `src/hcr/`.

| Notebook | Purpose |
| --- | --- |
| `01_data_exploration.ipynb` | Explore the Silver application and credit-history tables. |
| `02_feature_engineering.ipynb` | Review feature declarations and optionally build matrices and run feature gates. |
| `03_model_training.ipynb` | Run and review the Task 8 baseline models recorded in MLflow. |
| `04_serving_workflow.ipynb` | Build and publish the serving mart. |

Feature building, feature gates, and baseline training have explicit switches and are disabled by default where they can overwrite or create large artifacts. Review each notebook's setup and input checks before enabling a workflow.