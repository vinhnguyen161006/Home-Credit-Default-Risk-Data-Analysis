SELECT
    Model_Version,
    Dataset,
    CAST(Threshold AS DECIMAL(4, 2)) AS Threshold,
    TotalCount,
    ApprovedCount,
    ApprovedDefaultCount,
    ApprovedDefaultCredit,
    RejectedRepaidCredit
FROM source_threshold_report
ORDER BY Model_Version, Dataset, Threshold
