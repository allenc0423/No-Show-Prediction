# Spark MLlib vs scikit-learn for no-show prediction

Final project for Big Data Analytics (NC A&T, Fall 2026) - Cameron Allen, Josh Cole.

We trained the same models (logistic regression, linear SVM, random forest, gradient-boosted trees) in Spark MLlib and scikit-learn on the Kaggle medical appointment no-show data and compared accuracy and training time, including different data sizes, numbers of partitions and RF settings.

Data: https://www.kaggle.com/datasets/joniarroba/noshowappointments (`KaggleV2-May-2016.csv`, not included here)

To run: open `noshow_spark_vs_sklearn.ipynb` in Colab and run all (it installs PySpark and asks for the CSV). Our run is in `results/` (12 vCPUs, Spark 4.3.0, scikit-learn 1.6.1).

`python plots.py results report` remakes the figures and tables. The report source is in `report/`, and the final PDF and slides are in `docs/`.
