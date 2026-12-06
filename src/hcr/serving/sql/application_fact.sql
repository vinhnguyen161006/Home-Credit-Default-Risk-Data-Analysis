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
        CNT_CHILDREN,
        CNT_FAM_MEMBERS,
        DEF_30_CNT_SOCIAL_CIRCLE,
        AMT_REQ_CREDIT_BUREAU_YEAR,
        REG_REGION_NOT_LIVE_REGION,
        REG_REGION_NOT_WORK_REGION,
        LIVE_REGION_NOT_WORK_REGION,
        REG_CITY_NOT_LIVE_CITY,
        REG_CITY_NOT_WORK_CITY,
        LIVE_CITY_NOT_WORK_CITY,
        HOUR_APPR_PROCESS_START,
        WEEKDAY_APPR_PROCESS_START,
        CASE WEEKDAY_APPR_PROCESS_START
            WHEN 'MONDAY' THEN 1
            WHEN 'TUESDAY' THEN 2
            WHEN 'WEDNESDAY' THEN 3
            WHEN 'THURSDAY' THEN 4
            WHEN 'FRIDAY' THEN 5
            WHEN 'SATURDAY' THEN 6
            WHEN 'SUNDAY' THEN 7
        END::TINYINT AS WEEKDAY_ORDER,
        AMT_CREDIT / NULLIF(AMT_INCOME_TOTAL, 0) AS CREDIT_INCOME_RATIO,
        AMT_ANNUITY / NULLIF(AMT_INCOME_TOTAL, 0) AS ANNUITY_INCOME_RATIO,
        AMT_CREDIT / NULLIF(AMT_ANNUITY, 0) AS CREDIT_ANNUITY_RATIO,
        AMT_CREDIT / NULLIF(AMT_GOODS_PRICE, 0) AS CREDIT_GOODS_RATIO,
        CASE
            WHEN FLAG_NO_EMPLOYMENT = 1 THEN 'Not employed'
            WHEN EMPLOYMENT_YEARS IS NULL THEN 'Unknown'
            WHEN EMPLOYMENT_YEARS < 1 THEN '<1 year'
            WHEN EMPLOYMENT_YEARS < 3 THEN '1-3 years'
            WHEN EMPLOYMENT_YEARS < 5 THEN '3-5 years'
            WHEN EMPLOYMENT_YEARS < 10 THEN '5-10 years'
            WHEN EMPLOYMENT_YEARS < 20 THEN '10-20 years'
            ELSE '20+ years'
        END AS EMPLOYMENT_BAND,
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
        END AS PREV_REFUSAL_BAND,
        CASE
            WHEN FLAG_NO_CREDIT_CARD_HISTORY = 1 THEN 'No credit card'
            WHEN CC_UTILIZATION_MEAN_MEAN IS NULL THEN 'Unknown'
            WHEN CC_UTILIZATION_MEAN_MEAN = 0 THEN '0%'
            WHEN CC_UTILIZATION_MEAN_MEAN < 0.3 THEN '0-30%'
            WHEN CC_UTILIZATION_MEAN_MEAN < 0.5 THEN '30-50%'
            WHEN CC_UTILIZATION_MEAN_MEAN < 0.8 THEN '50-80%'
            WHEN CC_UTILIZATION_MEAN_MEAN <= 1.0 THEN '80-100%'
            ELSE 'Over 100%'
        END AS UTILIZATION_BAND,
        CASE
            WHEN FLAG_NO_INSTALMENT_HISTORY = 1 THEN 'No instalment history'
            WHEN INST_PAYMENT_RATIO_MEAN_MEAN IS NULL THEN 'Unknown'
            WHEN INST_PAYMENT_RATIO_MEAN_MEAN < 0.5 THEN 'Under 50%'
            WHEN INST_PAYMENT_RATIO_MEAN_MEAN < 0.9 THEN '50-90%'
            WHEN INST_PAYMENT_RATIO_MEAN_MEAN < 0.99 THEN '90-99%'
            WHEN INST_PAYMENT_RATIO_MEAN_MEAN <= 1.01 THEN 'Paid in full'
            ELSE 'Overpaid'
        END AS PAYMENT_RATIO_BAND
    FROM source_features
),
credit_income_quintiles AS (
    SELECT SK_ID_CURR, NTILE(5) OVER (ORDER BY CREDIT_INCOME_RATIO, SK_ID_CURR)::TINYINT AS QUINTILE
    FROM application_bands
    WHERE CREDIT_INCOME_RATIO IS NOT NULL
),
annuity_income_quintiles AS (
    SELECT SK_ID_CURR, NTILE(5) OVER (ORDER BY ANNUITY_INCOME_RATIO, SK_ID_CURR)::TINYINT AS QUINTILE
    FROM application_bands
    WHERE ANNUITY_INCOME_RATIO IS NOT NULL
),
credit_annuity_quintiles AS (
    SELECT SK_ID_CURR, NTILE(5) OVER (ORDER BY CREDIT_ANNUITY_RATIO, SK_ID_CURR)::TINYINT AS QUINTILE
    FROM application_bands
    WHERE CREDIT_ANNUITY_RATIO IS NOT NULL
),
credit_goods_quintiles AS (
    SELECT SK_ID_CURR, NTILE(5) OVER (ORDER BY CREDIT_GOODS_RATIO, SK_ID_CURR)::TINYINT AS QUINTILE
    FROM application_bands
    WHERE CREDIT_GOODS_RATIO IS NOT NULL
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
    CAST(COALESCE(predictions.RiskBandKey, -1) AS INTEGER) AS RiskBandKey,
    COALESCE(dim_gender.GenderKey, -1) AS GenderKey,
    COALESCE(dim_income_type.IncomeTypeKey, -1) AS IncomeTypeKey,
    COALESCE(dim_ext_source_band.ExtSourceBandKey, -1) AS ExtSourceBandKey,
    COALESCE(dim_delinquency_band.DelinquencyBandKey, -1) AS DelinquencyBandKey,
    COALESCE(dim_prev_refusal_band.PrevRefusalBandKey, -1) AS PrevRefusalBandKey,
    COALESCE(dim_utilization_band.UtilizationBandKey, -1) AS UtilizationBandKey,
    COALESCE(dim_employment_band.EmploymentBandKey, -1) AS EmploymentBandKey,
    COALESCE(dim_payment_ratio_band.PaymentRatioBandKey, -1) AS PaymentRatioBandKey,
    app.AMT_CREDIT,
    app.AMT_ANNUITY,
    app.AMT_INCOME_TOTAL,
    app.AMT_GOODS_PRICE,
    app.CREDIT_INCOME_RATIO,
    app.ANNUITY_INCOME_RATIO,
    app.CREDIT_ANNUITY_RATIO,
    app.CREDIT_GOODS_RATIO,
    credit_income_quintiles.QUINTILE AS CREDIT_INCOME_QUINTILE,
    annuity_income_quintiles.QUINTILE AS ANNUITY_INCOME_QUINTILE,
    credit_annuity_quintiles.QUINTILE AS CREDIT_ANNUITY_QUINTILE,
    credit_goods_quintiles.QUINTILE AS CREDIT_GOODS_QUINTILE,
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
    app.CNT_CHILDREN,
    app.CNT_FAM_MEMBERS,
    app.DEF_30_CNT_SOCIAL_CIRCLE,
    app.AMT_REQ_CREDIT_BUREAU_YEAR,
    app.REG_REGION_NOT_LIVE_REGION,
    app.REG_REGION_NOT_WORK_REGION,
    app.LIVE_REGION_NOT_WORK_REGION,
    app.REG_CITY_NOT_LIVE_CITY,
    app.REG_CITY_NOT_WORK_CITY,
    app.LIVE_CITY_NOT_WORK_CITY,
    app.HOUR_APPR_PROCESS_START,
    app.WEEKDAY_APPR_PROCESS_START,
    app.WEEKDAY_ORDER,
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
    CAST(predictions.PD_Predicted AS DOUBLE) AS PD_Predicted,
    CAST(predictions.CreditScore AS INTEGER) AS CreditScore,
    predictions.Model_Version,
    CAST(predictions.DecileKey AS TINYINT) AS DecileKey,
    CAST(holdout.SK_ID_CURR IS NOT NULL AS TINYINT) AS IsHoldout
FROM application_bands AS app
LEFT JOIN source_predictions AS predictions
    ON app.SK_ID_CURR = predictions.SK_ID_CURR
LEFT JOIN application_ext_source AS ext_source
    ON app.SK_ID_CURR = ext_source.SK_ID_CURR
LEFT JOIN income_type_groups
    ON app.NAME_INCOME_TYPE = income_type_groups.NAME_INCOME_TYPE
LEFT JOIN history_bands
    ON app.SK_ID_CURR = history_bands.SK_ID_CURR
LEFT JOIN source_holdout_ids AS holdout
    ON app.SK_ID_CURR = holdout.SK_ID_CURR
LEFT JOIN credit_income_quintiles
    ON app.SK_ID_CURR = credit_income_quintiles.SK_ID_CURR
LEFT JOIN annuity_income_quintiles
    ON app.SK_ID_CURR = annuity_income_quintiles.SK_ID_CURR
LEFT JOIN credit_annuity_quintiles
    ON app.SK_ID_CURR = credit_annuity_quintiles.SK_ID_CURR
LEFT JOIN credit_goods_quintiles
    ON app.SK_ID_CURR = credit_goods_quintiles.SK_ID_CURR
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
LEFT JOIN dim_utilization_band
    ON COALESCE(history_bands.UTILIZATION_BAND, 'Unknown') = dim_utilization_band.UTILIZATION_BAND
LEFT JOIN dim_employment_band
    ON app.EMPLOYMENT_BAND = dim_employment_band.EMPLOYMENT_BAND
LEFT JOIN dim_payment_ratio_band
    ON COALESCE(history_bands.PAYMENT_RATIO_BAND, 'Unknown') = dim_payment_ratio_band.PAYMENT_RATIO_BAND
ORDER BY app.SK_ID_CURR
