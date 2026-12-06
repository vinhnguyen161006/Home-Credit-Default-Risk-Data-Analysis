WITH univariate_checks AS (
    SELECT
        CheckType,
        Configuration,
        Feature,
        AUC,
        NullFraction,
        IsSuspicious,
        Rank,
        CAST(NULL AS DOUBLE) AS DeltaAUC
    FROM source_univariate_auc
),
ablation_checks AS (
    SELECT
        'Ablation' AS CheckType,
        'full' AS Configuration,
        removed_feature AS Feature,
        auc_without AS AUC,
        CAST(NULL AS DOUBLE) AS NullFraction,
        CAST(review_required AS TINYINT) AS IsSuspicious,
        CAST(ROW_NUMBER() OVER (ORDER BY auc_delta DESC, removed_feature) AS INTEGER) AS Rank,
        auc_delta AS DeltaAUC
    FROM source_ablation
),
all_checks AS (
    SELECT CheckType, Configuration, Feature, AUC, NullFraction, IsSuspicious, Rank, DeltaAUC FROM univariate_checks
    UNION ALL
    SELECT CheckType, Configuration, Feature, AUC, NullFraction, IsSuspicious, Rank, DeltaAUC FROM ablation_checks
)
SELECT
    CheckType,
    Configuration,
    Feature,
    AUC,
    NullFraction,
    IsSuspicious,
    Rank,
    regexp_replace(Feature, '_[0-9]+M$', '') AS MetricFamily,
    TRY_CAST(regexp_extract(Feature, '_([0-9]+)M$', 1) AS INTEGER) AS WindowMonths,
    DeltaAUC
FROM all_checks
ORDER BY CheckType DESC, Rank
