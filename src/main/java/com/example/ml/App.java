package com.example.ml;

import com.example.ml.eval.Metrics;
import com.example.ml.model.LogisticRegressionGD;
import com.example.ml.preprocessing.DataLoader;
import com.example.ml.preprocessing.Preprocessor;

import java.util.Random;

public class App {

    public static void main(String[] args) throws Exception {

        String csvPath = "data/churn.csv";

        // 1) Load
        var raw = DataLoader.load(csvPath);

        // 2) Preprocess
        var processed = new Preprocessor(raw).process();

        // 3) Split
        var split = processed.trainTestSplit(0.8, new Random(42));

        // 4) Hyperparameter tuning (2+ settings)
        double[] learningRates = {0.05, 0.1};
        double[] lambdas = {0.0, 0.1, 1.0};

        Metrics.Report best = null;
        String bestCfg = "";

        for (double lr : learningRates) {
            for (double lambda : lambdas) {

                LogisticRegressionGD model = new LogisticRegressionGD(
                        split.xTrain()[0].length,
                        lr,
                        lambda,
                        800
                );

                model.fit(split.xTrain(), split.yTrain());

                int[] pred = model.predict(split.xTest());
                Metrics.Report rep = Metrics.classificationReport(split.yTest(), pred);

                System.out.println("\n==== Logistic Regression (GD) ====");
                System.out.println("learningRate=" + lr + ", lambda=" + lambda);
                System.out.printf("Accuracy: %.4f%n", rep.accuracy());
                System.out.println("Confusion Matrix [ [TN FP] [FN TP] ]:");
                System.out.println("[" + rep.tn() + " " + rep.fp() + "]");
                System.out.println("[" + rep.fn() + " " + rep.tp() + "]");
                System.out.printf("F1-score: %.4f%n", rep.f1());

                if (best == null || rep.f1() > best.f1()) {
                    best = rep;
                    bestCfg = "learningRate=" + lr + ", lambda=" + lambda;
                }
            }
        }

        System.out.println("\n===== BEST MODEL =====");
        System.out.println(bestCfg);
        System.out.printf("Best Accuracy: %.4f%n", best.accuracy());
        System.out.printf("Best F1-score: %.4f%n", best.f1());
    }
}