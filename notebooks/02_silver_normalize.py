# Databricks notebook source

# COMMAND ----------

dbutils.widgets.text("catalog", "workspace")
dbutils.widgets.text("schema", "default")
catalog, schema = dbutils.widgets.get("catalog"), dbutils.widgets.get("schema")

import re
from pyspark.sql import functions as F
from pyspark.sql.types import StringType

for value in (catalog, schema):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
        raise ValueError("Catalog and schema must be simple SQL identifiers")

bronze = spark.table(f"{catalog}.{schema}.bronze_documents")

@F.udf(returnType=StringType())
def normalize_legal_text(value):
    if value is None:
        return None
    value = value.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"[ \t\f\v]+", " ", value)
    value = re.sub(r"\n[ \t]+", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()

silver = (
    bronze
    .withColumn("text", normalize_legal_text(F.col("raw_text")))
    .withColumn("quality_status", F.when(F.length(F.trim(F.col("text"))) > 0, "ok").otherwise("empty_or_unreadable"))
    .withColumn("source_document_id", F.col("source_document_id").cast("string"))
)
silver.write.format("delta").mode("overwrite").option("overwriteSchema", "true").saveAsTable(
    f"{catalog}.{schema}.silver_documents"
)
display(silver.groupBy("quality_status", "document_type").count())

# COMMAND ----------

# MAGIC %md
# MAGIC Inspect the normalized sample against each original. This cleanup deliberately
# MAGIC does not rewrite statutory wording or infer missing dates/citations.
