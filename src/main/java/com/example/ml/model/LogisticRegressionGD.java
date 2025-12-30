package com.example.ml.model;

public class LogisticRegressionGD {

    private final int d;
    private final double lr;
    private final double lambda;
    private final int epochs;

    private final double[] w;
    private double b;

    public LogisticRegressionGD(int numFeatures, double learningRate, double lambda, int epochs) {
        this.d = numFeatures;
        this.lr = learningRate;
        this.lambda = lambda;
        this.epochs = epochs;
        this.w = new double[d];
        this.b = 0.0;
    }

    public void fit(double[][] X, int[] y) {
        int n = X.length;

        for (int epoch = 0; epoch < epochs; epoch++) {
            double[] gradW = new double[d];
            double gradB = 0.0;

            for (int i = 0; i < n; i++) {
                double z = dot(w, X[i]) + b;
                double p = sigmoid(z);
                double diff = (p - y[i]);

                for (int j = 0; j < d; j++) gradW[j] += diff * X[i][j];
                gradB += diff;
            }

            for (int j = 0; j < d; j++) gradW[j] /= n;
            gradB /= n;

            // L2 regularization
            for (int j = 0; j < d; j++) gradW[j] += (lambda / n) * w[j];

            for (int j = 0; j < d; j++) w[j] -= lr * gradW[j];
            b -= lr * gradB;
        }
    }

    public int predict(double[] x) {
        return predictProba(x) >= 0.5 ? 1 : 0;
    }

    public int[] predict(double[][] X) {
        int[] out = new int[X.length];
        for (int i = 0; i < X.length; i++) out[i] = predict(X[i]);
        return out;
    }

    public double predictProba(double[] x) {
        return sigmoid(dot(w, x) + b);
    }

    private static double dot(double[] a, double[] x) {
        double s = 0.0;
        for (int i = 0; i < a.length; i++) s += a[i] * x[i];
        return s;
    }

    private static double sigmoid(double z) {
        if (z >= 0) {
            double ez = Math.exp(-z);
            return 1.0 / (1.0 + ez);
        } else {
            double ez = Math.exp(z);
            return ez / (1.0 + ez);
        }
    }
}
