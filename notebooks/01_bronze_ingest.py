# Databricks notebook source
# Upload the locally generated bronze_documents.jsonl to a Unity Catalog Volume,
# then set the widgets below to that path and the destination catalog/schema.

# COMMAND ----------

dbutils.widgets.text("input_path", "/Volumes/workspace/default/legal_rag/bronze_documents.jsonl")
dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "default")

input_path = dbutils.widgets.get("input_path")
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

import re
for value in (catalog, schema):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError("Catalog and schema must be simple SQL identifiers")

spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{catalog}`.`{schema}`")
bronze = spark.read.json(input_path)

# Keep failures and duplicates for inspection; do not filter silently.
bronze.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(
    f"{catalog}.{schema}.bronze_documents"
)
display(bronze.groupBy("parse_status").count())

# COMMAND ----------

# MAGIC %md
# MAGIC Review parse_status and parse_error before continuing. The source PDF remains local;
# MAGIC bronze raw_text is derived text for this prototype. Never upload confidential material.
