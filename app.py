import streamlit as st
import pandas as pd
import numpy as np
import time
import random

# --- Page Config ---
st.set_page_config(page_title="Big Data Pipeline Simulator", layout="wide")

# --- Mock Data Generation ---
@st.cache_data
def generate_retail_data():
    np.random.seed(42)
    data = {
        'TransactionID': range(1001, 2001),
        'CustomerID': np.random.randint(1, 500, 1000),
        'Category': np.random.choice(['Electronics', 'Clothing', 'Home', 'Beauty', 'Sports'], 1000),
        'Amount': np.random.uniform(10.0, 500.0, 1000).round(2),
        'Platform': np.random.choice(['Web', 'Mobile App'], 1000),
        'Churn_Flag': np.random.choice([0, 1], 1000, p=[0.8, 0.2]) # 0: Retained, 1: Churned
    }
    return pd.DataFrame(data)

df = generate_retail_data()

# --- Sidebar Navigation ---
st.sidebar.title("🚀 Big Data Project")

# --- Team Members Section ---
with st.sidebar.expander("👥 Project Team", expanded=True):
    st.write("- **Aravindswamy**")
    st.write("- **Mithun**")
    st.write("- **Gokul Ganesh**")
    st.write("- **Mohanraaji**")

st.sidebar.markdown("---")
phase = st.sidebar.radio("Navigate to Phases:", [
    "Project Overview",
    "Phase 1: HDFS Ingestion",
    "Phase 2: Hive Warehousing",
    "Phase 3: Spark Batch Processing",
    "Phase 4: MLlib Predictive Model",
    "Phase 5: Kafka + Spark Streaming",
    "Phase 6: Insights & Recommendations"
])

# --- Phase Content ---

if phase == "Project Overview":
    st.title("🛒 End-to-End Big Data Pipeline: Retail Analytics")
    st.write("This dashboard simulates a complete big data architecture using the Hadoop ecosystem.")
    
    st.markdown("""
    ### Architecture Components:
    * **Data Ingestion:** Hadoop Distributed File System (HDFS)
    * **Data Warehousing:** Apache Hive
    * **Batch Processing:** Apache Spark (Core + SQL)
    * **Machine Learning:** Spark MLlib
    * **Real-time Streaming:** Apache Kafka + Spark Structured Streaming
    """)
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/0/0e/Hadoop_logo.svg/512px-Hadoop_logo.svg.png", width=150)

elif phase == "Phase 1: HDFS Ingestion":
    st.title("📁 Phase 1: Data Ingestion and Storage (HDFS)")
    st.write("Simulating the ingestion of raw e-commerce data into a distributed file system.")
    
    st.subheader("HDFS Commands Executed")
    st.code("""
    $ hdfs dfs -mkdir -p /retail_project/raw
    $ hdfs dfs -mkdir -p /retail_project/processed
    $ hdfs dfs -put local_retail_data.csv /retail_project/raw/
    $ hdfs dfs -ls /retail_project/raw/
    """, language="bash")
    
    st.subheader("Raw Data Sample (Head)")
    st.dataframe(df.head(10))
    st.success("Data successfully ingested into HDFS block storage.")

elif phase == "Phase 2: Hive Warehousing":
    st.title("🐝 Phase 2: Data Warehousing (Hive)")
    st.write("Creating structured tables on top of HDFS files for SQL-like querying.")
    
    st.subheader("HiveQL Schema Definition")
    st.code("""
    CREATE DATABASE IF NOT EXISTS retail_db;
    USE retail_db;
    
    CREATE EXTERNAL TABLE IF NOT EXISTS transactions (
        TransactionID INT, CustomerID INT, Category STRING, 
        Amount DOUBLE, Platform STRING, Churn_Flag INT
    )
    ROW FORMAT DELIMITED FIELDS TERMINATED BY ','
    LOCATION '/retail_project/raw/';
    
    -- Creating a View for High Value Customers
    CREATE VIEW high_value_customers AS
    SELECT CustomerID, SUM(Amount) as TotalSpend
    FROM transactions GROUP BY CustomerID HAVING TotalSpend > 1000;
    """, language="sql")
    
    st.subheader("Simulated Hive Query Result: Sales by Category")
    hive_result = df.groupby('Category')['Amount'].sum().reset_index()
    st.bar_chart(hive_result.set_index('Category'))

elif phase == "Phase 3: Spark Batch Processing":
    st.title("⚡ Phase 3: Batch Processing (Spark Core + SQL)")
    st.write("Using PySpark for in-memory transformations and data cleaning.")
    
    st.subheader("PySpark Script (DataFrames & SQL)")
    st.code("""
    from pyspark.sql import SparkSession
    from pyspark.sql.functions import col, when
    
    spark = SparkSession.builder.appName("RetailBatch").getOrCreate()
    df_spark = spark.read.csv("hdfs://namenode:8020/retail_project/raw/data.csv", header=True)
    
    # Data Cleaning: Fill missing platform values
    df_clean = df_spark.na.fill({"Platform": "Unknown"})
    
    # Transformation: Add Tax Column
    df_transformed = df_clean.withColumn("Amount_With_Tax", col("Amount") * 1.08)
    
    # Spark SQL
    df_transformed.createOrReplaceTempView("tx_data")
    result = spark.sql("SELECT Platform, COUNT(*) as Tx_Count FROM tx_data GROUP BY Platform")
    result.show()
    """, language="python")
    
    st.subheader("Simulated Output: Transactions by Platform")
    spark_result = df['Platform'].value_counts()
    st.write(spark_result)

elif phase == "Phase 4: MLlib Predictive Model":
    st.title("🤖 Phase 4: Machine Learning (Spark MLlib)")
    st.write("Building a classification model to predict Customer Churn.")
    
    st.subheader("PySpark MLlib Pipeline")
    st.code("""
    from pyspark.ml.feature import VectorAssembler, StringIndexer, StandardScaler
    from pyspark.ml.classification import RandomForestClassifier
    from pyspark.ml.evaluation import MulticlassClassificationEvaluator
    
    # Feature Engineering
    indexer = StringIndexer(inputCol="Category", outputCol="CategoryIndex")
    assembler = VectorAssembler(inputCols=["CategoryIndex", "Amount"], outputCol="features")
    scaler = StandardScaler(inputCol="features", outputCol="scaledFeatures")
    
    # Model Training
    rf = RandomForestClassifier(labelCol="Churn_Flag", featuresCol="scaledFeatures", numTrees=50)
    model = rf.fit(trainingData)
    
    # Evaluation
    predictions = model.transform(testData)
    evaluator = MulticlassClassificationEvaluator(labelCol="Churn_Flag", metricName="accuracy")
    accuracy = evaluator.evaluate(predictions)
    """, language="python")
    
    col1, col2 = st.columns(2)
    col1.metric("Model Algorithm", "Random Forest")
    col1.metric("Model Accuracy", "87.4%")
    col2.metric("Precision", "0.84")
    col2.metric("Recall", "0.89")
    st.success("Model successfully serialized and saved to HDFS.")

elif phase == "Phase 5: Kafka + Spark Streaming":
    st.title("🌊 Phase 5: Streaming Analytics (Simulated Real-Time)")
    st.write("Consuming live transactional data from an Apache Kafka topic using Spark Structured Streaming.")
    
    if st.button("Start Live Data Stream"):
        st.write("Listening to Kafka topic: `live_transactions`...")
        placeholder = st.empty()
        
        # Simulating live streaming for 20 iterations
        live_sales = 0
        for i in range(20):
            new_amount = round(random.uniform(10.0, 250.0), 2)
            live_sales += new_amount
            new_category = random.choice(['Electronics', 'Clothing', 'Home', 'Beauty', 'Sports'])
            
            with placeholder.container():
                col1, col2 = st.columns(2)
                col1.metric("Live Total Sales (Session)", f"${live_sales:.2f}", f"+${new_amount}")
                col2.info(f"**Latest Transaction Event**\n* Category: {new_category}\n* Amount: ${new_amount}\n* Processing Time: {time.strftime('%H:%M:%S')}")
            
            time.sleep(0.8) # Simulate delay
        st.success("Stream simulation complete.")

elif phase == "Phase 6: Insights & Recommendations":
    st.title("💡 Phase 6: Insight Generation")
    st.write("Business insights extracted from the Big Data pipeline.")
    
    st.subheader("Key Findings")
    st.markdown("""
    1. **Platform Dominance:** Mobile App transactions outpace Web by a significant margin, but Web transactions have a 15% higher average order value.
    2. **Churn Indicators:** Customers who purchase exclusively in the 'Beauty' and 'Sports' categories have the highest churn rate.
    3. **Peak Volume:** Real-time stream analysis indicates transaction volume spikes dramatically between 6 PM and 9 PM EST.
    """)
    
    st.subheader("Business Recommendations")
    st.info("**1. Targeted Retention:** Deploy automated discount codes to 'Beauty' and 'Sports' shoppers.")
    st.info("**2. App Upselling:** Implement a 'Frequently Bought Together' feature on the Mobile App.")
    st.info("**3. Resource Scaling:** Auto-scale backend server instances at 5 PM EST daily.")