-- Revenue per customer for the last quarter, including customers with no orders.
SELECT c.id,
       c.name,
       COALESCE(SUM(o.total), 0) AS revenue,
       COUNT(o.id)               AS orders
FROM customers AS c
LEFT JOIN orders AS o
       ON o.customer_id = c.id
      AND o.placed_at >= CURRENT_DATE - INTERVAL '90 days'
GROUP BY c.id, c.name
ORDER BY revenue DESC;

-- The join condition carries the date filter so that customers without recent
-- orders still appear with a zero, which a WHERE clause would have removed.
