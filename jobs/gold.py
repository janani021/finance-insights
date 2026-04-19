from pyspark.sql import SparkSession
from pyspark.sql.functions import countDistinct,row_number, col, sum, month, year, count, avg, max
from pyspark.sql.window import Window

spark = SparkSession.builder.appName("GoldLayer").getOrCreate()

df = spark.read.parquet("data/silver/")


df.groupBy("is_fraud").count().show()

monthly_spending = df.groupBy(
    year("date").alias("year"),
    month("date").alias("month")
).agg(
    sum("amount").alias("total_spent")
)

monthly_spending.show(5)

category_spending = df.groupBy("category").agg(sum("amount").alias("total_spent"))

category_spending.show(5)

fraud_by_month = df.groupBy(
    year("date").alias("year"),
    month("date").alias("month")
).agg(sum("is_fraud").alias("fraud_count"))

fraud_by_month.show()


user_monthly_summary = df.groupBy(
    "user_id",
    year("date").alias("year"),
    month("date").alias("month")
).agg(
    sum("amount").alias("total_spent"),
    count("transaction_id").alias("transaction_count"),
    avg("amount").alias("average_transaction_amount"),
    max("amount").alias("max_transaction_amount"),
    sum("is_fraud").alias("fraud_count")
).withColumn("fraud_rate", col("fraud_count") / col("transaction_count"))

user_monthly_summary.show(5)

merchant_activity_summary = df.groupBy(
    "merchant",
    "category",
    year("date").alias("year"),
    month("date").alias("month")    
).agg(
    sum("amount").alias("total_amount"),
    count("transaction_id").alias("transaction_count"),
    countDistinct("user_id").alias("unique_users"),
    avg("amount").alias("average_transaction_amount"),
    sum("is_fraud").alias("fraud_count")
).withColumn("fraud_rate", col("fraud_count") / col("transaction_count"))

merchant_activity_summary.show(5)


user_spending = df.groupBy(
    "user_id",
    year("date").alias("year"),
    month("date").alias("month"),
).agg(
    sum("amount").alias("total_spent"),
    count("transaction_id").alias("transaction_count"),
    avg("amount").alias("average_transaction_amount"),
    sum("is_fraud").alias("fraud_count")
).withColumn("fraud_rate", col("fraud_count") / col("transaction_count"))


user_category_counts = df.groupBy(
    "user_id",
    "category"
).agg(count("*").alias("category_count"))

windowcategory = Window.partitionBy("user_id").orderBy(col("category_count").desc(), col("category").asc())

top_category = user_category_counts.withColumn(
    "category_rank",
    row_number().over(windowcategory)
).filter(col("category_rank") == 1).select(
    "user_id",
    col("category").alias("most_used_category")
)

user_merchant_counts = df.groupBy(
    "user_id",
    "merchant"
).agg(count("*").alias("merchant_count"))


merchantwindow = Window.partitionBy("user_id").orderBy(col("merchant_count").desc(), col("merchant").asc())

top_merchant = user_merchant_counts.withColumn(
    "merchant_rank",
    row_number().over(merchantwindow)
).filter(col("merchant_rank")==1).select(
    "user_id",
    col("merchant").alias("most_used_merchant")
)

user_behavior_features = user_spending.join(
    top_category, on="user_id", how="left" 
).join(
    top_merchant, on="user_id", how="left"
)

user_behavior_features.show(5)

monthly_spending.write.mode("overwrite").partitionBy(
    "year", "month").parquet(
        "data/gold/monthly_spending/")

category_spending.write \
    .mode("overwrite").parquet("data/gold/category_spending/")

fraud_by_month.write \
    .mode("overwrite").partitionBy(
    "year", "month").parquet("data/gold/fraud_by_month/")

user_monthly_summary.write \
    .mode("overwrite").partitionBy(
    "year", "month").parquet("data/gold/user_monthly_summary/")

merchant_activity_summary.write \
    .mode("overwrite").partitionBy(
    "year", "month").parquet("data/gold/merchant_activity_summary/")

user_behavior_features.write \
    .mode("overwrite").partitionBy(
    "year", "month").parquet("data/gold/user_behavior_features/")

# user_id
# transaction_date
# amount
# category
# merchant
# city
# state
# zip
# job
# transaction_id
# is_fraud
# merch_zipcode
# date