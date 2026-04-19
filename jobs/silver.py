from pyspark.sql import SparkSession;

from pyspark.sql.functions import col, sum, to_date


spark = SparkSession.builder.appName("Finance").getOrCreate()

df = spark.read.csv("data/raw/transactions.csv", header=True, inferSchema= True)

df = df.select(
    col("cc_num").alias("user_id"),
    col("trans_date_trans_time").alias("transaction_date"),
    col("amt").alias("amount"),
    col("category"),
    col("merchant"),
    col("city"),
    col("state"),
    col("zip"),
    col("job"),
    col("trans_num").alias("transaction_id"),
    col("is_fraud"),
    col("merch_zipcode")
)

for i in df.columns:
    print(i, df.filter(df[i].isNull()).count())

df = df.dropDuplicates()
df = df.withColumn("date", to_date(col("transaction_date")))

df.write \
  .mode("overwrite") \
  .partitionBy("date") \
  .parquet("data/silver/")