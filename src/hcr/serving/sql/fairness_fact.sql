WITH proxy_rows AS (
    SELECT Attribute, "Group", Dataset, N, Positives, AUC, CI_Low, CI_High
    FROM source_gender_proxy
),
holdout_rows AS (
    SELECT
        attribute AS Attribute,
        "group" AS "Group",
        'Holdout' AS Dataset,
        CAST(rows AS BIGINT) AS N,
        CAST(positives AS BIGINT) AS Positives,
        CASE WHEN isnan(auc) THEN NULL ELSE auc END AS AUC,
        CASE WHEN isnan(auc_ci_lower) THEN NULL ELSE auc_ci_lower END AS CI_Low,
        CASE WHEN isnan(auc_ci_upper) THEN NULL ELSE auc_ci_upper END AS CI_High
    FROM source_fairness_holdout
)
SELECT Attribute, "Group", Dataset, N, Positives, AUC, CI_Low, CI_High
FROM proxy_rows
UNION ALL
SELECT Attribute, "Group", Dataset, N, Positives, AUC, CI_Low, CI_High
FROM holdout_rows
ORDER BY Attribute, "Group", Dataset
