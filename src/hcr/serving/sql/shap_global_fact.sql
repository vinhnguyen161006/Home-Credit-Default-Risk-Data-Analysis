SELECT Model_Version, Feature, SourcePrefix, Family, MeanAbsSHAP, Rank
FROM source_shap_global
ORDER BY Model_Version, Rank
