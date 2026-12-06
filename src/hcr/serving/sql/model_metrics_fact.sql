SELECT Model_Version, Dataset, Metric, Value, CI_Low, CI_High
FROM source_model_metrics
ORDER BY Model_Version, Dataset, Metric
