WITH previous_with_children AS (
{{JOINED_SOURCE}}
)
SELECT
{{SELECT_LIST}}
FROM previous_with_children
GROUP BY {{GROUP_BY}}
