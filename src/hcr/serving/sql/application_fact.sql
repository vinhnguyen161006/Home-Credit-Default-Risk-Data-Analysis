WITH application_bands AS (
    SELECT
        SK_ID_CURR,
        TARGET,
        OCCUPATION_TYPE,
        ORGANIZATION_TYPE,
        NAME_EDUCATION_TYPE,
        NAME_CONTRACT_TYPE,
        NAME_HOUSING_TYPE,
        NAME_FAMILY_STATUS,
        NAME_INCOME_TYPE,
        CODE_GENDER,
        FLAG_OWN_CAR,
        FLAG_OWN_REALTY,
        FLAG_NO_EMPLOYMENT,
        FLAG_MISSING_EXT_SOURCE_1,
        FLAG_MISSING_OWN_CAR_AGE,
        EMPLOYMENT_YEARS,
        REGION_RATING_CLIENT,
        AMT_CREDIT,
        AMT_ANNUITY,
        AMT_INCOME_TOTAL,
        AMT_GOODS_PRICE,
        CASE
            WHEN AGE_YEARS IS NULL THEN 'Unknown'
            WHEN AGE_YEARS < 25 THEN '<25'
            WHEN AGE_YEARS < 35 THEN '25-34'
            WHEN AGE_YEARS < 45 THEN '35-44'
            WHEN AGE_YEARS < 55 THEN '45-54'
            WHEN AGE_YEARS < 65 THEN '55-64'
            ELSE '65+'
        END AS AGE_BAND,
        CASE
            WHEN AMT_INCOME_TOTAL IS NULL THEN 'Unknown'
            WHEN AMT_INCOME_TOTAL < 50000 THEN '<50K'
            WHEN AMT_INCOME_TOTAL < 100000 THEN '50K-<100K'
            WHEN AMT_INCOME_TOTAL < 150000 THEN '100K-<150K'
            WHEN AMT_INCOME_TOTAL < 250000 THEN '150K-<250K'
            ELSE '250K+'
        END AS INCOME_BAND
    FROM source_application
),
history_bands AS (
    SELECT
        SK_ID_CURR,
        FLAG_NO_BUREAU_HISTORY,
        FLAG_NO_PREVIOUS_APPLICATION,
        FLAG_NO_POS_CASH_HISTORY,
        FLAG_NO_INSTALMENT_HISTORY,
        FLAG_NO_CREDIT_CARD_HISTORY,
        PREV_STATUS_IS_REFUSED_SUM,
        INST_PAYMENT_DELAY_DAYS_MAX_MAX,
        INST_IS_LATE_MEAN_MEAN,
        CC_UTILIZATION_MEAN_MEAN,
        CASE
            WHEN FLAG_NO_BUREAU_HISTORY = 1 THEN NULL
            WHEN BURO_CREDIT_DAY_OVERDUE_MAX > 0 OR BURO_AMT_CREDIT_SUM_OVERDUE_MAX > 0 THEN 1
            ELSE 0
        END AS FLAG_BURO_OVERDUE,
        CASE
            WHEN FLAG_NO_INSTALMENT_HISTORY = 1 THEN 'No instalment history'
            WHEN INST_PAYMENT_DELAY_DAYS_MAX_MAX IS NULL THEN 'Unknown'
            WHEN INST_PAYMENT_DELAY_DAYS_MAX_MAX <= 0 THEN 'Never late'
            WHEN INST_PAYMENT_DELAY_DAYS_MAX_MAX <= 30 THEN '1-30 days'
            WHEN INST_PAYMENT_DELAY_DAYS_MAX_MAX <= 60 THEN '31-60 days'
            WHEN INST_PAYMENT_DELAY_DAYS_MAX_MAX <= 90 THEN '61-90 days'
            ELSE '90+ days'
        END AS DELINQUENCY_BAND,
        CASE
            WHEN FLAG_NO_PREVIOUS_APPLICATION = 1 THEN 'No previous application'
            WHEN PREV_STATUS_IS_REFUSED_SUM IS NULL THEN 'Unknown'
            WHEN PREV_STATUS_IS_REFUSED_SUM = 0 THEN 'Never refused'
            WHEN PREV_STATUS_IS_REFUSED_SUM = 1 THEN 'Refused once'
            ELSE 'Refused 2+'
        END AS PREV_REFUSAL_BAND
    FROM source_features
)
SELECT
    app.SK_ID_CURR,
    dim_customer.CustomerKey,
    COALESCE(dim_occupation.OccupationKey, -1) AS OccupationKey,
    COALESCE(dim_organization.OrgKey, -1) AS OrgKey,
    COALESCE(dim_education.EducationKey, -1) AS EducationKey,
    COALESCE(dim_contract_type.ContractKey, -1) AS ContractKey,
    COALESCE(dim_housing_type.HousingKey, -1) AS HousingKey,
    COALESCE(dim_family_status.FamilyKey, -1) AS FamilyKey,
    COALESCE(dim_age_band.AgeBandKey, -1) AS AgeBandKey,
    COALESCE(dim_income_band.IncomeBandKey, -1) AS IncomeBandKey,
    CAST(-1 AS INTEGER) AS RiskBandKey,
    COALESCE(dim_gender.GenderKey, -1) AS GenderKey,
    COALESCE(dim_income_type.IncomeTypeKey, -1) AS IncomeTypeKey,
    COALESCE(dim_ext_source_band.ExtSourceBandKey, -1) AS ExtSourceBandKey,
    COALESCE(dim_delinquency_band.DelinquencyBandKey, -1) AS DelinquencyBandKey,
    COALESCE(dim_prev_refusal_band.PrevRefusalBandKey, -1) AS PrevRefusalBandKey,
    app.AMT_CREDIT,
    app.AMT_ANNUITY,
    app.AMT_INCOME_TOTAL,
    app.AMT_GOODS_PRICE,
    app.AMT_CREDIT / NULLIF(app.AMT_INCOME_TOTAL, 0) AS CREDIT_INCOME_RATIO,
    app.AMT_ANNUITY / NULLIF(app.AMT_INCOME_TOTAL, 0) AS ANNUITY_INCOME_RATIO,
    ext_source.EXT_SOURCE_1,
    ext_source.EXT_SOURCE_2,
    ext_source.EXT_SOURCE_3,
    ext_source.EXT_SOURCE_MEAN,
    app.REGION_RATING_CLIENT,
    CASE app.FLAG_OWN_CAR WHEN 'Y' THEN CAST(1 AS TINYINT) WHEN 'N' THEN CAST(0 AS TINYINT) END
        AS FLAG_OWN_CAR,
    CASE app.FLAG_OWN_REALTY WHEN 'Y' THEN CAST(1 AS TINYINT) WHEN 'N' THEN CAST(0 AS TINYINT) END
        AS FLAG_OWN_REALTY,
    app.FLAG_NO_EMPLOYMENT,
    app.EMPLOYMENT_YEARS AS YEARS_EMPLOYED,
    app.FLAG_MISSING_EXT_SOURCE_1,
    app.FLAG_MISSING_OWN_CAR_AGE,
    history_bands.FLAG_NO_BUREAU_HISTORY,
    history_bands.FLAG_NO_PREVIOUS_APPLICATION,
    history_bands.FLAG_NO_POS_CASH_HISTORY,
    history_bands.FLAG_NO_INSTALMENT_HISTORY,
    history_bands.FLAG_NO_CREDIT_CARD_HISTORY,
    history_bands.FLAG_BURO_OVERDUE,
    history_bands.PREV_STATUS_IS_REFUSED_SUM,
    history_bands.INST_PAYMENT_DELAY_DAYS_MAX_MAX,
    history_bands.INST_IS_LATE_MEAN_MEAN,
    history_bands.CC_UTILIZATION_MEAN_MEAN,
    app.TARGET,
    NULL::DOUBLE AS PD_Predicted,
    NULL::INTEGER AS CreditScore,
    NULL::VARCHAR AS Model_Version,
    CAST(holdout.SK_ID_CURR IS NOT NULL AS TINYINT) AS IsHoldout
FROM application_bands AS app
LEFT JOIN application_ext_source AS ext_source
    ON app.SK_ID_CURR = ext_source.SK_ID_CURR
LEFT JOIN income_type_groups
    ON app.NAME_INCOME_TYPE = income_type_groups.NAME_INCOME_TYPE
LEFT JOIN history_bands
    ON app.SK_ID_CURR = history_bands.SK_ID_CURR
LEFT JOIN source_holdout_ids AS holdout
    ON app.SK_ID_CURR = holdout.SK_ID_CURR
LEFT JOIN dim_customer
    ON app.SK_ID_CURR = dim_customer.SK_ID_CURR
LEFT JOIN dim_occupation
    ON COALESCE(NULLIF(app.OCCUPATION_TYPE, 'Unknown'), 'Unknown')
        = dim_occupation.OCCUPATION_TYPE
LEFT JOIN dim_organization
    ON COALESCE(app.ORGANIZATION_TYPE, 'Unknown') = dim_organization.ORGANIZATION_TYPE
LEFT JOIN dim_education
    ON COALESCE(app.NAME_EDUCATION_TYPE, 'Unknown') = dim_education.NAME_EDUCATION_TYPE
LEFT JOIN dim_contract_type
    ON COALESCE(app.NAME_CONTRACT_TYPE, 'Unknown') = dim_contract_type.NAME_CONTRACT_TYPE
LEFT JOIN dim_housing_type
    ON COALESCE(app.NAME_HOUSING_TYPE, 'Unknown') = dim_housing_type.NAME_HOUSING_TYPE
LEFT JOIN dim_family_status
    ON COALESCE(app.NAME_FAMILY_STATUS, 'Unknown') = dim_family_status.NAME_FAMILY_STATUS
LEFT JOIN dim_age_band
    ON app.AGE_BAND = dim_age_band.AGE_BAND
LEFT JOIN dim_income_band
    ON app.INCOME_BAND = dim_income_band.INCOME_BAND
LEFT JOIN dim_gender
    ON COALESCE(app.CODE_GENDER, 'Unknown') = dim_gender.CODE_GENDER
LEFT JOIN dim_income_type
    ON COALESCE(income_type_groups.INCOME_TYPE_GROUP, 'Unknown') = dim_income_type.INCOME_TYPE_GROUP
LEFT JOIN dim_ext_source_band
    ON dim_ext_source_band.ExtSourceBandKey <> -1
    AND ext_source.EXT_SOURCE_MEAN IS NOT NULL
    AND (dim_ext_source_band.LowerBound IS NULL OR ext_source.EXT_SOURCE_MEAN >= dim_ext_source_band.LowerBound)
    AND (dim_ext_source_band.UpperBound IS NULL OR ext_source.EXT_SOURCE_MEAN < dim_ext_source_band.UpperBound)
LEFT JOIN dim_delinquency_band
    ON COALESCE(history_bands.DELINQUENCY_BAND, 'Unknown') = dim_delinquency_band.DELINQUENCY_BAND
LEFT JOIN dim_prev_refusal_band
    ON COALESCE(history_bands.PREV_REFUSAL_BAND, 'Unknown') = dim_prev_refusal_band.PREV_REFUSAL_BAND
ORDER BY app.SK_ID_CURR
